"""Deterministic simulation of dependency-aware recovery plans.

Ground rules
------------
* Plans run **strictly in order**: one new cold start at a time, only after
  every dependency is RUNNING and only when at least ``stagger_s`` has passed
  since the previous start.  Capacity loss therefore delays later starts, and
  the order decides which services receive the remaining capacity.
* Capacity is a shared pool.  Loss stages remove units for their window.
  Cold-starting services reserve ``cold_start_units`` on top of running
  footprints.  When over-subscribed, each running service serves only
  ``min(1, usable/running)`` of its nominal rps.
* Requests are counted individually and success is measured **per original
  request**: a request succeeds if it is served on its first attempt or on a
  retry.  Attempts are also tallied separately.
* Unserved requests wait in an SLO-bounded queue and are abandoned once
  serving them would breach the SLO.
* An *active exit* removes a service from the graph.  Affected consumers
  either PAUSE (queue original requests until the service returns) or CONTINUE
  (serve from degraded fallback immediately; rejects are permanently failed
  or re-offered per ``retry_fraction``).  Both policies run against identical
  traffic, and the decision can be made per customer class.
* Success rate = (served originals + served retries) / offered originals,
  reported per class and per capacity-loss window.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Deque, Dict, List, Optional, Tuple

from .model import PausePolicy, Scenario, ServiceState, Strategy, plan, transitive_dependents

Batch = Tuple[float, float]  # (arrival second, request count)


@dataclass
class LaneRuntime:
    cls: str
    service: str
    rps: float
    slo: float
    queue: Deque[Batch] = field(default_factory=deque)
    retry_queue: Deque[Batch] = field(default_factory=deque)
    original_arrived: float = 0.0
    original_served: float = 0.0
    original_failed: float = 0.0
    retry_scheduled: float = 0.0
    retry_injected: float = 0.0
    retry_served: float = 0.0
    retry_failed: float = 0.0
    attempts_served: float = 0.0
    attempts_rejected: float = 0.0
    served_wait_sum: float = 0.0
    abandoned_wait_sum: float = 0.0
    retry_wait_sum: float = 0.0

    def pending(self) -> float:
        return sum(c for _, c in self.queue)

    def retry_pending(self) -> float:
        return sum(c for _, c in self.retry_queue)

    @staticmethod
    def _draw(queue: Deque[Batch], need: float, now: float) -> Tuple[float, float]:
        taken = 0.0
        wait = 0.0
        while need > 1e-12 and queue:
            ts, count = queue[0]
            take = min(count, need)
            taken += take
            wait += take * (now - ts)
            count -= take
            need -= take
            if count <= 1e-12:
                queue.popleft()
            else:
                queue[0] = (ts, count)
        return taken, wait

    def _abandon(self, queue: Deque[Batch], now: float) -> Tuple[float, float]:
        dropped = 0.0
        wait = 0.0
        while queue and now - queue[0][0] >= self.slo:
            ts, count = queue.popleft()
            dropped += count
            wait += count * (now - ts)
        return dropped, wait


@dataclass
class ActionRecord:
    index: int
    service: str
    depends_on: List[str]
    unlocks: List[str]
    eligible_at_s: Optional[float] = None
    started_at_s: Optional[float] = None
    running_at_s: Optional[float] = None
    blockers: List[str] = field(default_factory=list)

    def delay_s(self) -> float:
        if self.started_at_s is None or self.eligible_at_s is None:
            return 0.0
        return max(0.0, self.started_at_s - self.eligible_at_s)

    def delayed_by(self) -> str:
        return self.blockers[-1] if self.blockers else "none"

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "service": self.service,
            "depends_on": list(self.depends_on),
            "unlocks": list(self.unlocks),
            "eligible_at_s": _r(self.eligible_at_s),
            "started_at_s": _r(self.started_at_s),
            "running_at_s": _r(self.running_at_s),
            "delay_s": _r(self.delay_s()),
            "delayed_by": self.delayed_by(),
        }


@dataclass
class Window:
    name: str
    start_s: float
    end_s: float
    kind: str  # "normal" | "loss"
    loss_units: float = 0.0


@dataclass
class RunResult:
    label: str
    strategy: Optional[Strategy]
    order: List[str]
    actions: List[ActionRecord]
    steps: List[dict]
    success: Dict[str, object]
    windows: List[dict]
    wait_windows: List[dict]
    dependency_actions: List[dict]
    capacity_stages: List[dict]
    exit_behaviour: Optional[dict]

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "strategy": self.strategy.value if self.strategy else None,
            "order": list(self.order),
            "actions": [a.as_dict() for a in self.actions],
            "success": dict(self.success),
            "windows": list(self.windows),
            "wait_windows": list(self.wait_windows),
            "dependency_actions": list(self.dependency_actions),
            "capacity_stages": list(self.capacity_stages),
            "exit_behaviour": None if self.exit_behaviour is None else dict(self.exit_behaviour),
            "steps": list(self.steps),
        }


def _r(value: Optional[float], nd: int = 3) -> Optional[float]:
    return None if value is None else round(value, nd)


def capacity_at(scenario: Scenario, t: float) -> float:
    lost = sum(st.loss_units for st in scenario.loss_stages if st.at_s <= t < st.end_s)
    return max(0.0, scenario.initial_capacity_units - lost)


def _availability(scenario: Scenario, state: Dict[str, ServiceState]) -> Dict[str, bool]:
    services = scenario.service_map()
    avail = {n: False for n in services}
    changed = True
    while changed:
        changed = False
        for name, svc in services.items():
            if avail[name] or state[name] is not ServiceState.RUNNING:
                continue
            if all(avail.get(d, False) for d in svc.depends_on):
                avail[name] = True
                changed = True
    return avail


def build_windows(scenario: Scenario) -> List[Window]:
    """Split the run at every loss-stage boundary (before/during/after each)."""
    cuts = {0.0, float(scenario.duration_s)}
    for st in scenario.loss_stages:
        cuts.add(max(0.0, st.at_s))
        cuts.add(min(float(scenario.duration_s), st.end_s))
    ordered = sorted(cuts)
    raw: List[Window] = []
    for i in range(len(ordered) - 1):
        start, end = ordered[i], ordered[i + 1]
        active = [st for st in scenario.loss_stages if st.at_s <= start < st.end_s]
        if active:
            st = active[0]
            raw.append(Window(f"{st.name}", start, end, "loss", st.loss_units))
        else:
            raw.append(Window("normal", start, end, "normal", 0.0))
    merged: List[Window] = []
    for w in raw:
        if merged and merged[-1].kind == w.kind and abs(merged[-1].end_s - w.start_s) < 1e-9:
            prev = merged[-1]
            merged[-1] = Window(
                f"{w.kind}[{prev.start_s:g}-{w.end_s:g}]",
                prev.start_s, w.end_s, w.kind, w.loss_units,
            )
        else:
            merged.append(Window(
                f"{w.kind}[{w.start_s:g}-{w.end_s:g}]", w.start_s, w.end_s, w.kind, w.loss_units
            ))
    return merged


def simulate(
    scenario: Scenario,
    order: Optional[List[str]] = None,
    *,
    strategy: Optional[Strategy] = None,
    pause_policy: PausePolicy = PausePolicy.PAUSE,
    class_policies: Optional[Dict[str, PausePolicy]] = None,
    preloaded: bool = False,
    apply_losses: bool = True,
    apply_exit: bool = True,
    label: Optional[str] = None,
) -> RunResult:
    """Run one plan against the scenario's traffic."""
    services = scenario.service_map()
    dt = scenario.dt_s
    n_steps = int(round(scenario.duration_s / dt))
    run_order = list(order) if order is not None else (plan(scenario, strategy) if strategy else [])
    class_policies = class_policies or {}

    state = {n: (ServiceState.RUNNING if preloaded else ServiceState.STOPPED) for n in services}
    cold_begin: Dict[str, float] = {}
    records = {
        name: ActionRecord(
            index=rank,
            service=name,
            depends_on=list(services[name].depends_on),
            unlocks=sorted(transitive_dependents(name, services)),
        )
        for rank, name in enumerate(run_order)
    }
    next_rank = 0
    last_start_t = float("-inf")

    exit_ev = scenario.active_exit if apply_exit else None
    exit_started = False
    exit_blocked = (
        {exit_ev.service} | transitive_dependents(exit_ev.service, services) if exit_ev else set()
    )
    if exit_ev is None:
        exit_window_end = float("-inf")
    elif exit_ev.resume_at_s is None:
        exit_window_end = float("inf")
    else:
        exit_window_end = exit_ev.resume_at_s + services[exit_ev.service].cold_start_s

    lanes = [LaneRuntime(l.cls, l.service, l.rps, l.slo_wait_s) for l in scenario.lanes]
    windows = build_windows(scenario)
    steps: List[dict] = []
    retry_fraction = exit_ev.retry_fraction if exit_ev else 0.0
    retry_window = exit_ev.retry_window_s if exit_ev else 1.0

    def policy_for(cls: str) -> PausePolicy:
        return class_policies.get(cls, pause_policy)

    for step_i in range(n_steps):
        t = step_i * dt
        notes: List[str] = []

        # ---- active exit and scheduled restart --------------------------------
        if exit_ev is not None and exit_started and exit_ev.resume_at_s is not None \
                and t >= exit_ev.resume_at_s - 1e-12 \
                and state[exit_ev.service] is ServiceState.EXITED:
            state[exit_ev.service] = ServiceState.COLD_START
            cold_begin[exit_ev.service] = t
            rec = records.get(exit_ev.service)
            if rec is None:
                rec = records[exit_ev.service] = ActionRecord(
                    index=len(records), service=exit_ev.service,
                    depends_on=list(services[exit_ev.service].depends_on),
                    unlocks=sorted(transitive_dependents(exit_ev.service, services)),
                )
            rec.started_at_s = rec.started_at_s or t
            notes.append(f"{exit_ev.service} restart admitted")
        if exit_ev is not None and not exit_started and t >= exit_ev.at_s - 1e-12 \
                and state[exit_ev.service] is ServiceState.RUNNING:
            state[exit_ev.service] = ServiceState.EXITED
            exit_started = True
            notes.append(f"{exit_ev.service} exited")

        # ---- cold-start completion --------------------------------------------
        for name, st in state.items():
            if st is ServiceState.COLD_START and \
                    t - cold_begin.get(name, t) + dt >= services[name].cold_start_s - 1e-12:
                state[name] = ServiceState.RUNNING
                rec = records.get(name)
                if rec is not None and rec.running_at_s is None:
                    rec.running_at_s = t

        # ---- capacity ----------------------------------------------------------
        cap = capacity_at(scenario, t) if apply_losses else scenario.initial_capacity_units
        used = sum(
            services[n].cold_start_units if st is ServiceState.COLD_START else services[n].footprint_units
            for n, st in state.items()
            if st in (ServiceState.COLD_START, ServiceState.RUNNING)
        )
        free = max(0.0, cap - used)
        reserve = sum(services[n].cold_start_units for n, st in state.items()
                      if st is ServiceState.COLD_START)
        running = [n for n, st in state.items() if st is ServiceState.RUNNING]
        running_demand = sum(services[n].footprint_units for n in running)
        usable = max(0.0, cap - reserve)
        stress = 1.0 if running_demand <= 0 else min(1.0, usable / running_demand)

        # ---- admit the next planned start ----------------------------------------
        if not preloaded and next_rank < len(run_order):
            name = run_order[next_rank]
            rec = records[name]
            svc = services[name]
            deps_ready = all(state[d] is ServiceState.RUNNING for d in svc.depends_on)
            prev_ready = next_rank == 0 or records[run_order[next_rank - 1]].started_at_s is not None
            if deps_ready and prev_ready and rec.eligible_at_s is None:
                dep_done = max([records[d].running_at_s or 0.0 for d in svc.depends_on] or [0.0])
                prev_started = records[run_order[next_rank - 1]].started_at_s if next_rank > 0 else 0.0
                rec.eligible_at_s = max(dep_done, prev_started or 0.0)
            stagger_ok = t - last_start_t + 1e-12 >= scenario.stagger_s
            enough = free + 1e-12 >= svc.cold_start_units
            if deps_ready and prev_ready and enough and stagger_ok:
                state[name] = ServiceState.COLD_START
                cold_begin[name] = t
                rec.started_at_s = t
                next_rank += 1
                last_start_t = t
                notes.append(f"{name} cold start admitted")
                if svc.cold_start_s <= 0:
                    state[name] = ServiceState.RUNNING
                    rec.running_at_s = t
            else:
                blockers = []
                if not deps_ready:
                    blockers.append("dependency-not-running")
                if not prev_ready:
                    blockers.append("previous-plan-action")
                if not enough:
                    blockers.append("capacity")
                if not stagger_ok:
                    blockers.append("stagger")
                if blockers and rec.eligible_at_s is not None:
                    rec.blockers.append(blockers[0])
                notes.append(f"{name} start deferred: " + ", ".join(blockers))

        # ---- traffic -------------------------------------------------------------
        avail = {n: True for n in services} if preloaded else _availability(scenario, state)
        in_exit = exit_ev is not None and exit_started and t < exit_window_end - 1e-12
        ok = offered = queued = rejected = abandoned = 0.0
        retried = 0.0

        for lane in lanes:
            arrival = lane.rps * dt
            lane.original_arrived += arrival
            offered += arrival
            affected = in_exit and lane.service in exit_blocked

            # ---- PAUSE consumers hold their originals through the outage -----
            if affected and policy_for(lane.cls) is PausePolicy.PAUSE:
                lane.queue.append((t, arrival))
                queued += arrival
                continue

            # ---- CONTINUE consumers serve from degraded fallback -------------
            if affected and policy_for(lane.cls) is PausePolicy.CONTINUE:
                entry_up = state[lane.service] is ServiceState.RUNNING
                ceiling = services[lane.service].rps * exit_ev.degraded_ratio * stress if entry_up else 0.0
                budget = ceiling * dt
                pend = lane.pending()
                served_q, wait = lane._draw(lane.queue, min(pend, budget), t)
                budget -= served_q
                served_new = min(arrival, max(0.0, budget))
                served = served_q + served_new
                lane.original_served += served
                lane.attempts_served += served
                lane.served_wait_sum += wait
                ok += served
                rest = lane.pending() + arrival - served
                lane.queue.clear()
                retry_part = rest * retry_fraction
                lane.retry_scheduled += retry_part
                lane.original_failed += rest - retry_part
                lane.attempts_rejected += rest
                rejected += rest
                continue

            # ---- retries scheduled during the outage become due at its end ---
            if exit_ev is not None and exit_started and t >= exit_window_end - 1e-12 \
                    and lane.service in exit_blocked \
                    and lane.retry_injected < lane.retry_scheduled - 1e-9:
                window_left = retry_window - (t - exit_window_end)
                rate = lane.retry_scheduled / max(retry_window, dt)
                inject = min(lane.retry_scheduled - lane.retry_injected,
                             rate * dt if window_left > 0 else lane.retry_scheduled)
                if inject > 1e-9:
                    lane.retry_queue.append((t, inject))
                    lane.retry_injected += inject
                    retried += inject
                    offered += inject

            if avail.get(lane.service, False):
                # Abandon queued originals rather than serve them after their
                # SLO: a late answer counts as a failure, not a success.
                dropped, wait = lane._abandon(lane.queue, t + dt)
                if dropped:
                    lane.original_failed += dropped
                    lane.abandoned_wait_sum += wait
                    abandoned += dropped
                dropped_r, wait_r = lane._abandon(lane.retry_queue, t + dt)
                if dropped_r:
                    lane.retry_failed += dropped_r
                    lane.retry_wait_sum += wait_r
                    abandoned += dropped_r

                ceiling = services[lane.service].rps * stress
                budget = ceiling * dt
                served_q, wait = lane._draw(lane.queue, min(lane.pending(), budget), t)
                budget -= served_q
                served_r, wait_r = lane._draw(lane.retry_queue, min(lane.retry_pending(), budget), t)
                budget -= served_r
                served_new = min(arrival, max(0.0, budget))
                lane.original_served += served_q + served_new
                lane.retry_served += served_r
                lane.attempts_served += served_q + served_r + served_new
                lane.served_wait_sum += wait
                lane.retry_wait_sum += wait_r
                ok += served_q + served_r + served_new
                unserved_new = arrival - served_new
                if unserved_new > 1e-12:
                    lane.queue.append((t, unserved_new))
                    queued += unserved_new
            else:
                lane.queue.append((t, arrival))
                queued += arrival

            # Request that waited longer than its SLO is lost, not queued.
            dropped, wait = lane._abandon(lane.queue, t + dt)
            if dropped:
                lane.original_failed += dropped
                lane.abandoned_wait_sum += wait
                abandoned += dropped
            dropped_r, wait_r = lane._abandon(lane.retry_queue, t + dt)
            if dropped_r:
                lane.retry_failed += dropped_r
                lane.retry_wait_sum += wait_r
                abandoned += dropped_r

        steps.append({
            "t_s": round(t, 3),
            "capacity_units": round(cap, 3),
            "free_capacity_units": round(free, 3),
            "stress": round(stress, 3),
            "states": {n: st.value for n, st in state.items()},
            "available": sorted(n for n, v in avail.items() if v),
            "ok_rps": round(ok / dt, 3),
            "offered_rps": round(offered / dt, 3),
            "queued_rps": round(queued / dt, 3),
            "rejected_rps": round(rejected / dt, 3),
            "abandoned_rps": round(abandoned / dt, 3),
            "retries_rps": round(retried / dt, 3),
            "notes": notes,
        })

    # ---- finalize ------------------------------------------------------------
    original_total = sum(l.original_arrived for l in lanes)
    request_success = sum(l.original_served + l.retry_served for l in lanes)
    attempt_total = original_total + sum(l.retry_injected for l in lanes)
    attempt_ok = sum(l.attempts_served for l in lanes)
    pending_at_end = sum(l.pending() + l.retry_pending() for l in lanes)

    by_class: Dict[str, dict] = {}
    for cls in sorted({l.cls for l in lanes}):
        lanes_c = [l for l in lanes if l.cls == cls]
        off = sum(l.original_arrived for l in lanes_c)
        okc = sum(l.original_served + l.retry_served for l in lanes_c)
        by_class[cls] = {
            "offered_requests": round(off, 1),
            "served_requests": round(okc, 1),
            "success_rate": round(okc / off, 4) if off else 0.0,
            "rejected_requests": round(sum(l.attempts_rejected for l in lanes_c), 1),
            "abandoned_requests": round(sum(l.original_failed for l in lanes_c), 1),
            "retried_requests": round(sum(l.retry_injected for l in lanes_c), 1),
        }

    window_reports = []
    for w in windows:
        rows = [s for s in steps if w.start_s <= s["t_s"] < w.end_s]
        off = sum(s["offered_rps"] for s in rows)
        okw = sum(s["ok_rps"] for s in rows)
        starts = [
            n for n, rec in records.items()
            if rec.started_at_s is not None and w.start_s <= rec.started_at_s < w.end_s
        ]
        window_reports.append({
            "name": w.name,
            "kind": w.kind,
            "start_s": w.start_s,
            "end_s": w.end_s,
            "loss_units": w.loss_units,
            "offered_requests": round(off, 1),
            "served_requests": round(okw, 1),
            "success_rate": round(okw / off, 4) if off else None,
            "min_free_capacity_units": round(min((s["free_capacity_units"] for s in rows), default=0.0), 3),
            "mean_stress": round(sum(s["stress"] for s in rows) / len(rows), 3) if rows else None,
            "starts": starts,
        })

    wait_windows = []
    for lane in lanes:
        wait_windows.append({
            "class": lane.cls,
            "service": lane.service,
            "slo_wait_s": lane.slo,
            "mean_served_wait_s": round(lane.served_wait_sum / max(lane.original_served, 1e-9), 3)
            if lane.original_served > 1e-9 else 0.0,
            "mean_abandoned_wait_s": round(lane.abandoned_wait_sum / max(lane.original_failed, 1e-9), 3)
            if lane.original_failed > 1e-9 else 0.0,
            "mean_retry_wait_s": round(lane.retry_wait_sum / max(lane.retry_served + lane.retry_failed, 1e-9), 3)
            if lane.retry_served + lane.retry_failed > 1e-9 else 0.0,
            "rejected_requests": round(lane.attempts_rejected, 1),
            "abandoned_requests": round(lane.original_failed, 1),
            "retried_requests": round(lane.retry_injected, 1),
            "pending_at_end": round(lane.pending() + lane.retry_pending(), 1),
        })

    dependency_actions = [
        rec.as_dict() for rec in sorted(records.values(), key=lambda r: r.index)
        if rec.started_at_s is not None
    ]

    exit_behaviour = None
    if scenario.active_exit is not None:
        exit_behaviour = {
            "service": scenario.active_exit.service,
            "at_s": scenario.active_exit.at_s,
            "resume_at_s": scenario.active_exit.resume_at_s,
            "pause_policy": pause_policy.value,
            "class_policies": {k: v.value for k, v in class_policies.items()},
            "degraded_ratio": scenario.active_exit.degraded_ratio,
            "retry_fraction": scenario.active_exit.retry_fraction,
            "retry_window_s": scenario.active_exit.retry_window_s,
            "triggered": exit_started,
            "affected_entries": sorted({l.service for l in scenario.lanes if l.service in exit_blocked}),
            "success_rate": 1.0 if preloaded else round(
                request_success / original_total if original_total else 0.0, 4),
            "pending_at_end": round(pending_at_end, 1),
        }

    return RunResult(
        label=label or f"{strategy.value if strategy else 'manual'}:{pause_policy.value}",
        strategy=strategy,
        order=run_order,
        actions=sorted(records.values(), key=lambda r: r.index),
        steps=steps,
        success={
            "overall": 1.0 if preloaded else round(request_success / original_total, 4)
            if original_total else 0.0,
            "served_requests": round(request_success, 1),
            "offered_requests": round(original_total, 1),
            "attempt_success_rate": round(1.0 if preloaded else attempt_ok / attempt_total, 4)
            if attempt_total else 0.0,
            "attempt_offered": round(attempt_total, 1),
            "pending_at_end": round(pending_at_end, 1),
            "by_class": by_class,
        },
        windows=window_reports,
        wait_windows=wait_windows,
        dependency_actions=dependency_actions,
        capacity_stages=[
            {
                "name": st.name,
                "at_s": st.at_s,
                "duration_s": st.duration_s,
                "end_s": round(st.end_s, 3),
                "loss_units": st.loss_units,
                "capacity_units": round(max(0.0, scenario.initial_capacity_units - st.loss_units), 3),
            }
            for st in scenario.loss_stages
        ],
        exit_behaviour=exit_behaviour,
    )


def compare_exit_policies(
    scenario: Scenario,
    strategy: Strategy,
    *,
    include_hybrid: bool = True,
) -> Dict[str, RunResult]:
    """PAUSE, CONTINUE, and a measured per-class hybrid on identical traffic.

    The hybrid does not assume which behaviour is right.  It reads the real
    per-class success rates out of the PAUSE and CONTINUE runs and picks the
    better one **for each customer class**, then runs that mixed policy as its
    own simulation so its number is measured too.  This is what makes the
    answer load-dependent: a class whose SLO outlasts the outage prefers
    pausing, a tight-SLO or high-volume class prefers continuing.
    """
    runs = {
        p.value: simulate(scenario, strategy=strategy, pause_policy=p, label=f"exit-{p.value}")
        for p in PausePolicy
    }
    if include_hybrid and scenario.active_exit is not None:
        pause_run = runs[PausePolicy.PAUSE.value]
        cont_run = runs[PausePolicy.CONTINUE.value]
        decisions = {}
        for cls, p_stats in pause_run.success["by_class"].items():
            c_stats = cont_run.success["by_class"].get(cls, {})
            decisions[cls] = (
                PausePolicy.PAUSE
                if p_stats["success_rate"] >= c_stats.get("success_rate", 0.0)
                else PausePolicy.CONTINUE
            )
        runs["hybrid"] = simulate(
            scenario, strategy=strategy,
            pause_policy=PausePolicy.PAUSE, class_policies=decisions,
            label="exit-hybrid",
        )
        runs["hybrid"].exit_behaviour["per_class_decision"] = {
            cls: {
                "policy": policy.value,
                "pause_success_rate": pause_run.success["by_class"][cls]["success_rate"],
                "continue_success_rate": cont_run.success["by_class"].get(cls, {}).get("success_rate", 0.0),
            }
            for cls, policy in decisions.items()
        }
    return runs


def _exit_duration(scenario: Scenario) -> float:
    ev = scenario.active_exit
    if ev is None:
        return 0.0
    if ev.resume_at_s is None:
        return float("inf")
    return ev.resume_at_s + scenario.service_map()[ev.service].cold_start_s - ev.at_s


def policy_crossover(
    scenario: Scenario,
    strategy: Strategy,
    *,
    factors: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0),
) -> Dict[str, object]:
    """Sweep offered load and report where pause stops being the right answer.

    For each class this returns the measured success rate of PAUSE and
    CONTINUE at every load factor, plus the factor band where the winner
    flips.  This is the load evidence behind the pause-vs-continue call:
    no rule of thumb, just real simulated traffic at each load.
    """
    rows = {}
    for factor in factors:
        lanes = tuple(replace(l, rps=round(l.rps * factor, 6)) for l in scenario.lanes)
        scaled = replace(scenario, lanes=lanes, name=f"{scenario.name}@{factor:.2f}x")
        runs = compare_exit_policies(scaled, strategy, include_hybrid=False)
        for policy, result in runs.items():
            for cls, stats in result.success["by_class"].items():
                rows.setdefault(cls, {}).setdefault(factor, {})[policy] = stats["success_rate"]

    classes = {}
    for cls, by_factor in rows.items():
        points = []
        for factor, vals in sorted(by_factor.items()):
            pause = vals.get("pause", 0.0)
            cont = vals.get("continue", 0.0)
            winner = "pause" if pause >= cont else "continue"
            points.append({
                "load_factor": factor,
                "pause_success_rate": round(pause, 4),
                "continue_success_rate": round(cont, 4),
                "winner": winner,
                "margin": round(abs(pause - cont), 4),
            })
        flips = [p["load_factor"] for i, p in enumerate(points[1:], start=1)
                 if p["winner"] != points[i - 1]["winner"]]
        classes[cls] = {
            "points": points,
            "flip_factors": flips,
            "crossover_load_factor": flips[0] if flips else None,
        }
    return {
        "scenario": scenario.name,
        "exit_duration_s": _exit_duration(scenario),
        "class_results": classes,
    }


def pre_orchestration(scenario: Scenario) -> RunResult:
    """No recovery actions; losses and exit still happen."""
    return simulate(scenario, order=[], label="pre-orchestration")


def healthy_reference(scenario: Scenario) -> RunResult:
    """All services up from t=0 and no losses/exits: the normal success rate."""
    base = replace(scenario, loss_stages=(), active_exit=None)
    return simulate(base, order=[], preloaded=True, label="healthy")
