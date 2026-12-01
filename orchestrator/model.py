"""Domain model for dependency-aware recovery orchestration.

Problem modelled
----------------
* Several interdependent local services must be recovered after a cold stop.
  A dependent cannot serve traffic until every dependency is actually
  **running** (cold start finished), not merely scheduled.
* Cold starting reserves shared capacity for the duration of the start, so
  recovering services in a burst slows everyone down, and a capacity loss
  during the window blocks further starts.
* Capacity is lost in stages.  A stage lowers both the capacity available for
  new cold starts **and** the throughput factor of running services, so
  partial recovery is what keeps upstream backlog draining.
* A recovered service can *actively exit* later.  Consumers that need it then
  either pause (hold queued work until it returns, abandoning at SLO) or
  continue (serve from a degraded fallback and reject the excess).  Which one
  wins is read off the real offered load, not asserted up front.

The code is deterministic: no randomness, no wall-clock dependence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class ServiceState(str, Enum):
    STOPPED = "stopped"
    COLD_START = "cold_start"
    RUNNING = "running"
    EXITED = "exited"


class PausePolicy(str, Enum):
    """Consumer behaviour while an exited dependency is unavailable."""

    PAUSE = "pause"
    CONTINUE = "continue"


class Strategy(str, Enum):
    DEPTH = "depth"
    BACKLOG_BENEFIT = "backlog_benefit"


@dataclass(frozen=True)
class Service:
    name: str
    depends_on: Tuple[str, ...] = ()
    cold_start_s: float = 0.0
    # Capacity reserved while this service is cold starting, on top of its
    # running footprint.
    cold_start_units: float = 1.0
    # Capacity this service occupies once running.
    footprint_units: float = 1.0
    # Full steady-state request capacity of this service as a lane entry.
    rps: float = 10.0


@dataclass(frozen=True)
class Lane:
    """Traffic offered to one entry service by one customer class."""

    cls: str
    service: str
    rps: float
    slo_wait_s: float = 10.0


@dataclass(frozen=True)
class LossStage:
    """A capacity-loss phase: ``loss_units`` are gone during the window.

    Capacity is restored when the window closes.  Two stages in one run model
    the two capacity-loss phases the orchestrator has to survive.
    """

    name: str
    at_s: float
    duration_s: float
    loss_units: float

    @property
    def end_s(self) -> float:
        return self.at_s + self.duration_s


@dataclass(frozen=True)
class ExitEvent:
    """A recovered service leaving on its own after having served."""

    service: str
    at_s: float
    resume_at_s: Optional[float] = None
    # Share of nominal entry capacity available from fallback (cache, replica,
    # degraded mode) while the service is down.
    degraded_ratio: float = 0.4
    # Fraction of rejected requests that clients re-offer after the window.
    retry_fraction: float = 0.5
    # Time over which those retries are spread.
    retry_window_s: float = 30.0


@dataclass(frozen=True)
class Scenario:
    name: str
    services: Tuple[Service, ...]
    lanes: Tuple[Lane, ...]
    duration_s: float = 240.0
    dt_s: float = 1.0
    stagger_s: float = 2.0
    initial_capacity_units: float = 10.0
    loss_stages: Tuple[LossStage, ...] = ()
    active_exit: Optional[ExitEvent] = None

    def service_map(self) -> Dict[str, Service]:
        return {s.name: s for s in self.services}

    def lane_nominal_rps(self, service_name: str) -> float:
        return sum(l.rps for l in self.lanes if l.service == service_name)


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------


def dependency_depth(name: str, services: Dict[str, Service], _stack: Optional[Set[str]] = None) -> int:
    """Roots are depth 0; one hop above a root is depth 1, and so on."""
    stack = set(_stack or ())
    if name in stack:
        raise ValueError(f"dependency cycle involving {name!r}")
    svc = services[name]
    if not svc.depends_on:
        return 0
    return 1 + max(dependency_depth(d, services, stack | {name}) for d in svc.depends_on)


def transitive_dependents(name: str, services: Dict[str, Service]) -> Set[str]:
    found: Set[str] = set()
    frontier = [s for s, svc in services.items() if name in svc.depends_on]
    while frontier:
        cur = frontier.pop()
        if cur in found:
            continue
        found.add(cur)
        frontier.extend(s for s, svc in services.items() if cur in svc.depends_on)
    return found


def transitive_dependencies(name: str, services: Dict[str, Service]) -> Set[str]:
    found: Set[str] = set()
    frontier = list(services[name].depends_on)
    while frontier:
        cur = frontier.pop()
        if cur in found:
            continue
        found.add(cur)
        frontier.extend(services[cur].depends_on)
    return found


def validate_scenario(scenario: Scenario) -> List[str]:
    """Return a list of problems; empty means the scenario is usable."""
    problems: List[str] = []
    services = scenario.service_map()
    if scenario.dt_s <= 0:
        problems.append("dt_s must be positive")
    if scenario.duration_s <= 0:
        problems.append("duration_s must be positive")
    if scenario.initial_capacity_units <= 0:
        problems.append("initial_capacity_units must be positive")
    if scenario.stagger_s < 0:
        problems.append("stagger_s must be non-negative")
    if not services:
        problems.append("scenario has no services")
    for svc in scenario.services:
        for d in svc.depends_on:
            if d not in services:
                problems.append(f"{svc.name} depends on unknown service {d}")
            if d == svc.name:
                problems.append(f"{svc.name} depends on itself")
        if svc.cold_start_s < 0:
            problems.append(f"{svc.name} has negative cold_start_s")
        if svc.cold_start_units < 0:
            problems.append(f"{svc.name} has negative cold_start_units")
        if svc.footprint_units < 0:
            problems.append(f"{svc.name} has negative footprint_units")
    try:
        for svc in scenario.services:
            dependency_depth(svc.name, services)
    except KeyError as exc:
        problems.append(f"dependency depth cannot resolve unknown service {exc.args[0]}")
    except ValueError as exc:
        problems.append(str(exc))
    for lane in scenario.lanes:
        if lane.service not in services:
            problems.append(f"lane targets unknown service {lane.service}")
        if lane.rps < 0:
            problems.append(f"lane {lane.cls}:{lane.service} has negative rps")
        if lane.slo_wait_s < 0:
            problems.append(f"lane {lane.cls}:{lane.service} has negative SLO")
    for stage in scenario.loss_stages:
        if stage.loss_units < 0:
            problems.append(f"loss stage {stage.name} has negative loss")
        if stage.duration_s <= 0:
            problems.append(f"loss stage {stage.name} has non-positive duration")
        if stage.at_s < 0:
            problems.append(f"loss stage {stage.name} starts before zero")
    # Losses are applied while their windows overlap; capacity must survive the
    # worst overlap, not just the sum across time.
    boundaries = sorted({st.at_s for st in scenario.loss_stages} | {st.end_s for st in scenario.loss_stages})
    for start in boundaries[:-1]:
        overlap = sum(st.loss_units for st in scenario.loss_stages if st.at_s <= start < st.end_s)
        if overlap > scenario.initial_capacity_units:
            problems.append(
                f"simultaneous losses ({overlap}u at t={start}s) exceed "
                f"initial capacity ({scenario.initial_capacity_units}u)"
            )
    if scenario.active_exit:
        if scenario.active_exit.service not in services:
            problems.append("active_exit targets unknown service")
        if scenario.active_exit.at_s < 0:
            problems.append("active_exit starts before zero")
        if scenario.active_exit.degraded_ratio < 0:
            problems.append("active_exit degraded_ratio is negative")
        if not 0 <= scenario.active_exit.retry_fraction <= 1:
            problems.append("active_exit retry_fraction must be in [0, 1]")
    return problems


# ---------------------------------------------------------------------------
# Ordering strategies
# ---------------------------------------------------------------------------


def offered_rps_on(name: str, scenario: Scenario) -> float:
    """Real traffic blocked while ``name`` is unavailable.

    A lane is blocked when its entry service transitively depends on ``name``
    or *is* ``name``.
    """
    blocked = {name} | transitive_dependents(name, scenario.service_map())
    return sum(lane.rps for lane in scenario.lanes if lane.service in blocked)


def cold_start_cost(svc: Service) -> float:
    """Capacity-seconds consumed by the service's cold start."""
    return svc.cold_start_units * svc.cold_start_s


def backlog_benefit(scenario: Scenario, name: str) -> float:
    """Real blocked load released per capacity-unit-second of cold start.

    ``blocked_rps * (1 + dependents_unlocked) / cold_start_cost``.  A zero-cost
    cold start is charged one unit so pure topology cannot dominate.
    """
    svc = scenario.service_map()[name]
    blocked = offered_rps_on(name, scenario)
    unlock = 1.0 + len(transitive_dependents(name, scenario.service_map()))
    cost = cold_start_cost(svc) or 1.0
    return blocked * unlock / cost


def select_by_depth(scenario: Scenario) -> List[str]:
    """Every dependency before its dependents.

    Tie-break: the service that unblocks more dependents first, then name.
    """
    services = scenario.service_map()

    def key(n: str) -> Tuple[int, int, str]:
        return (dependency_depth(n, services), -len(transitive_dependents(n, services)), n)

    return sorted(services, key=key)


def select_by_backlog_benefit(scenario: Scenario) -> List[str]:
    """Greedy: repeatedly recover the runnable service with the best benefit.

    A service is runnable once every dependency has already been selected,
    which makes the plan dependency-respecting by construction.
    """
    services = scenario.service_map()
    selected: List[str] = []
    done: Set[str] = set()
    while len(selected) < len(services):
        runnable = [n for n in services if n not in done and all(d in done for d in services[n].depends_on)]
        if not runnable:
            break
        pick = max(runnable, key=lambda n: (backlog_benefit(scenario, n), n))
        selected.append(pick)
        done.add(pick)
    return selected


def unconstrained_backlog_ranking(scenario: Scenario) -> List[str]:
    """Pure benefit ranking ignoring dependencies; diagnostic only."""
    return sorted(scenario.service_map(), key=lambda n: (-backlog_benefit(scenario, n), n))


def ordering_is_valid(order: List[str], scenario: Scenario) -> bool:
    """True when every dependency appears before its dependent."""
    seen: Set[str] = set()
    for name in order:
        if any(d not in seen for d in scenario.service_map()[name].depends_on):
            return False
        seen.add(name)
    return True


STRATEGY_SELECTOR = {
    Strategy.DEPTH: select_by_depth,
    Strategy.BACKLOG_BENEFIT: select_by_backlog_benefit,
}


def plan(scenario: Scenario, strategy: Strategy) -> List[str]:
    if strategy not in STRATEGY_SELECTOR:
        raise ValueError(f"unknown strategy {strategy!r}")
    return STRATEGY_SELECTOR[strategy](scenario)
