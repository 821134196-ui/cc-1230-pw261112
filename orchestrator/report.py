"""End-to-end report: plan comparison, before/after rates, waits, dependencies.

Run::

    python -m orchestrator.report                # human-readable, both scenarios
    python -m orchestrator.report --json         # machine-readable
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List

from .model import (
    PausePolicy,
    Strategy,
    backlog_benefit,
    dependency_depth,
    offered_rps_on,
    plan,
    validate_scenario,
    unconstrained_backlog_ranking,
)
from .scenarios import exit_scenario, recovery_scenario
from .simulator import (
    compare_exit_policies,
    healthy_reference,
    policy_crossover,
    pre_orchestration,
    simulate,
)


def _load_report(scenario, *, exit_comparison: bool) -> dict:
    problems = validate_scenario(scenario)
    if problems:
        raise SystemExit(f"invalid scenario {scenario.name}: {problems}")
    services = scenario.service_map()
    orders = {s.value: plan(scenario, s) for s in Strategy}

    runs = {
        "healthy_reference": healthy_reference(scenario),
        "pre_orchestration": pre_orchestration(scenario),
    }
    for strategy in Strategy:
        runs[strategy.value] = simulate(scenario, strategy=strategy, label=strategy.value)

    exit_runs = {}
    crossover = None
    if exit_comparison and scenario.active_exit is not None:
        exit_runs = compare_exit_policies(scenario, Strategy.BACKLOG_BENEFIT)
        crossover = policy_crossover(scenario, Strategy.BACKLOG_BENEFIT)

    return {
        "scenario": scenario.name,
        "duration_s": scenario.duration_s,
        "initial_capacity_units": scenario.initial_capacity_units,
        "stagger_s": scenario.stagger_s,
        "capacity_stages": [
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
        "services": [
            {
                "name": svc.name,
                "depends_on": list(svc.depends_on),
                "depth": dependency_depth(svc.name, services),
                "cold_start_s": svc.cold_start_s,
                "cold_start_units": svc.cold_start_units,
                "blocked_rps": offered_rps_on(svc.name, scenario),
                "backlog_benefit": round(backlog_benefit(scenario, svc.name), 3),
            }
            for svc in scenario.services
        ],
        "orders": orders,
        "unconstrained_ranking": unconstrained_backlog_ranking(scenario),
        "runs": {k: v.as_dict() for k, v in runs.items()},
        "exit_comparison": {k: v.as_dict() for k, v in exit_runs.items()},
        "exit_crossover": crossover,
    }


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def print_report(report: dict) -> None:
    print(f"Scenario: {report['scenario']}  "
          f"(duration={report['duration_s']}s, capacity={report['initial_capacity_units']}u, "
          f"stagger={report['stagger_s']}s)")
    print("\nServices (dependency depth, real blocked traffic, cold-start benefit):")
    print(f"  {'service':<10} {'depth':>5} {'cold_s':>6} {'cold_u':>6} {'blocked_rps':>11} {'benefit':>8}  deps")
    for svc in report["services"]:
        print(f"  {svc['name']:<10} {svc['depth']:>5} {svc['cold_start_s']:>6} {svc['cold_start_units']:>6} "
              f"{svc['blocked_rps']:>11} {svc['backlog_benefit']:>8}  {', '.join(svc['depends_on']) or '-'}")

    print("\nCapacity-loss stages:")
    for st in report["capacity_stages"]:
        print(f"  {st['name']}: t={st['at_s']}s..{st['end_s']}s  -{st['loss_units']}u "
              f"(pool {st['capacity_units']}u)")

    print("\nPlans:")
    for name, order in report["orders"].items():
        print(f"  {name:<16} {' -> '.join(order)}")
    print(f"  {'unconstrained':<16} {' -> '.join(report['unconstrained_ranking'])}  (diagnostic; ignores deps)")

    print("\nReal request success (served originals+retries / offered originals):")
    for name, run in report["runs"].items():
        s = run["success"]
        print(f"  {name:<18} overall={_pct(s['overall'])}  served={s['served_requests']}/{s['offered_requests']}  "
              f"attempts={_pct(s['attempt_success_rate'])}  pending={s['pending_at_end']}")
        for cls, v in s["by_class"].items():
            print(f"    {cls:<12} {_pct(v['success_rate'])}  served={v['served_requests']}/{v['offered_requests']} "
                  f"rejected={v['rejected_requests']} abandoned={v['abandoned_requests']} "
                  f"retried={v['retried_requests']}")

    print("\nCapacity windows (before/during each loss) and actions started inside them:")
    for name in ("depth", "backlog_benefit"):
        run = report["runs"][name]
        print(f"  [{name}]")
        for w in run["windows"]:
            print(f"    {w['name']:<22} success={_pct(w['success_rate'])}  "
                  f"min_free={w['min_free_capacity_units']}u stress={w['mean_stress']}  "
                  f"starts={w['starts'] or '-'}")

    print("\nRecovery actions, dependency prerequisites and delays:")
    for name in ("depth", "backlog_benefit"):
        run = report["runs"][name]
        print(f"  [{name}]")
        for a in run["actions"]:
            print(f"    {a['service']:<10} eligible={a['eligible_at_s']} start={a['started_at_s']} "
                  f"ready={a['running_at_s']} delay={a['delay_s']}s by={a['delayed_by']}  "
                  f"deps={a['depends_on']}  unlocks={a['unlocks'] or '-'}")

    print("\nWait windows per lane (mean served wait vs abandoned/retry wait):")
    for name in ("depth", "backlog_benefit"):
        run = report["runs"][name]
        for w in run["wait_windows"]:
            print(f"  {name:<16} {w['class']:<12} {w['service']:<9} SLO={w['slo_wait_s']:>3}s  "
                  f"served_wait={w['mean_served_wait_s']}s  abandoned_wait={w['mean_abandoned_wait_s']}s  "
                  f"retry_wait={w['mean_retry_wait_s']}s  rejected={w['rejected_requests']} "
                  f"pending_end={w['pending_at_end']}")

    if report["exit_comparison"]:
        print("\nActive-exit consumer behaviour (same plan, same traffic):")
        for policy, run in report["exit_comparison"].items():
            s = run["success"]
            print(f"  {policy:<10} overall={_pct(s['overall'])}  served={s['served_requests']}/{s['offered_requests']}  "
                  f"pending={s['pending_at_end']}")
            for cls, v in s["by_class"].items():
                print(f"    {cls:<12} {_pct(v['success_rate'])}  rejected={v['rejected_requests']} "
                      f"abandoned={v['abandoned_requests']} retried={v['retried_requests']}")
            for w in run["wait_windows"]:
                if w["service"] in run["exit_behaviour"]["affected_entries"]:
                    print(f"    wait {w['class']}/{w['service']}: served={w['mean_served_wait_s']}s "
                          f"abandoned={w['mean_abandoned_wait_s']}s retry={w['mean_retry_wait_s']}s "
                          f"SLO={w['slo_wait_s']}s rejected={w['rejected_requests']}")
            decision = run["exit_behaviour"].get("per_class_decision")
            if decision:
                print("    measured per-class choice:")
                for cls, d in decision.items():
                    print(f"      {cls:<12} -> {d['policy']} "
                          f"(pause {_pct(d['pause_success_rate'])} vs continue "
                          f"{_pct(d['continue_success_rate'])}")

    if report.get("exit_crossover"):
        print("\nLoad crossover: at what offered load does pause stop winning?")
        print(f"  (active exit lasts {report['exit_crossover']['exit_duration_s']}s)")
        for cls, data in report["exit_crossover"]["class_results"].items():
            print(f"  {cls:<12} crossover at load_factor="
                  f"{data['crossover_load_factor'] if data['crossover_load_factor'] is not None else 'none'}")
            for p in data["points"]:
                print(f"    {p['load_factor']:>5.2f}x  pause={_pct(p['pause_success_rate'])}  "
                      f"continue={_pct(p['continue_success_rate'])}  winner={p['winner']}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dependency-aware recovery report")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--scenario", choices=["recovery", "exit", "both"], default="both")
    args = parser.parse_args(argv)

    reports = {}
    if args.scenario in ("recovery", "both"):
        reports["two-stage-capacity-loss"] = _load_report(recovery_scenario(), exit_comparison=False)
    if args.scenario in ("exit", "both"):
        reports["active-exit-under-two-stage-loss"] = _load_report(exit_scenario(), exit_comparison=True)

    if args.json:
        json.dump(reports, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    for name, report in reports.items():
        print("=" * 110)
        print_report(report)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
