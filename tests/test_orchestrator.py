"""Tests for the dependency-aware recovery model and simulator.

Run::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

from orchestrator.model import (
    ExitEvent,
    Lane,
    LossStage,
    PausePolicy,
    Scenario,
    Service,
    ServiceState,
    Strategy,
    backlog_benefit,
    cold_start_cost,
    dependency_depth,
    offered_rps_on,
    ordering_is_valid,
    plan,
    select_by_backlog_benefit,
    select_by_depth,
    transitive_dependencies,
    transitive_dependents,
    validate_scenario,
)
from dataclasses import replace

from orchestrator.scenarios import SERVICES, exit_scenario, low_load, recovery_scenario
from orchestrator.simulator import (
    capacity_at,
    healthy_reference,
    pre_orchestration,
    simulate,
    compare_exit_policies,
)


def tiny_scenario(**kwargs) -> Scenario:
    services = (
        Service("a", (), cold_start_s=2, cold_start_units=1, footprint_units=1, rps=10),
        Service("b", ("a",), cold_start_s=3, cold_start_units=1, footprint_units=1, rps=10),
        Service("c", ("b",), cold_start_s=2, cold_start_units=1, footprint_units=1, rps=10),
    )
    lanes = (Lane("interactive", "c", 8, slo_wait_s=5),)
    base = dict(services=services, lanes=lanes, duration_s=40, dt_s=1, stagger_s=1,
                initial_capacity_units=8)
    base.update(kwargs)
    return Scenario(name="tiny", **base)


class GraphTests(unittest.TestCase):
    def test_depths(self):
        services = {s.name: s for s in SERVICES}
        self.assertEqual(dependency_depth("config", services), 0)
        self.assertEqual(dependency_depth("db", services), 1)
        self.assertEqual(dependency_depth("auth", services), 2)
        self.assertEqual(dependency_depth("payments", services), 3)
        self.assertEqual(dependency_depth("checkout", services), 4)
        self.assertEqual(dependency_depth("gateway", services), 5)

    def test_cycle_detection(self):
        services = {
            "a": Service("a", ("b",)),
            "b": Service("b", ("a",)),
        }
        with self.assertRaises(ValueError):
            dependency_depth("a", services)

    def test_dependents_and_dependencies(self):
        services = {s.name: s for s in SERVICES}
        self.assertEqual(transitive_dependents("db", services),
                         {"auth", "catalog", "ledger", "inventory", "payments", "checkout", "gateway", "search"})
        self.assertEqual(transitive_dependencies("checkout", services),
                         {"auth", "inventory", "payments", "config", "db", "ledger"})

    def test_offered_load_is_real_traffic(self):
        scenario = recovery_scenario()
        # db blocks every lane: 40 + 15 + 30 + 8 + 5
        self.assertEqual(offered_rps_on("db", scenario), 98)
        # search blocks its own lane plus gateway's (gateway depends on it)
        self.assertEqual(offered_rps_on("search", scenario), 70)
        # config blocks everything except search (catalog->db->config...)
        self.assertEqual(offered_rps_on("config", scenario), 98)


class OrderingTests(unittest.TestCase):
    def setUp(self):
        self.scenario = recovery_scenario()

    def test_depth_order_respects_dependencies(self):
        order = select_by_depth(self.scenario)
        self.assertTrue(ordering_is_valid(order, self.scenario))
        self.assertEqual(order[0], "config")

    def test_benefit_order_respects_dependencies(self):
        order = select_by_backlog_benefit(self.scenario)
        self.assertTrue(ordering_is_valid(order, self.scenario))
        self.assertEqual(order[0], "config")

    def test_orders_differ(self):
        depth = select_by_depth(self.scenario)
        benefit = select_by_backlog_benefit(self.scenario)
        self.assertNotEqual(depth, benefit)

    def test_benefit_is_load_per_cost(self):
        scenario = self.scenario
        db = backlog_benefit(scenario, "db")
        catalog = backlog_benefit(scenario, "catalog")
        # db blocks 98 rps and unlocks 8 dependents at cost 12 unit-seconds.
        self.assertAlmostEqual(db, 98 * 9 / 12)
        # catalog blocks gateway + search + its own batch lane (78 rps), unlocks
        # gateway and search (1+2), at cost 1*5 = 5.
        self.assertAlmostEqual(catalog, 78 * 3 / 5)

    def test_every_service_appears_once(self):
        for strategy in Strategy:
            order = plan(self.scenario, strategy)
            self.assertEqual(len(order), len(SERVICES))
            self.assertEqual(set(order), {s.name for s in SERVICES})


class CapacityTests(unittest.TestCase):
    def test_capacity_loss_windows(self):
        scenario = recovery_scenario()
        self.assertEqual(capacity_at(scenario, 0), 14)
        self.assertEqual(capacity_at(scenario, 10), 8)    # stage-1 (-6)
        self.assertEqual(capacity_at(scenario, 24), 14)   # stage-1 ended
        self.assertEqual(capacity_at(scenario, 40), 7)    # stage-2 (-7)
        self.assertEqual(capacity_at(scenario, 200), 14)  # all ended

    def test_validation_rejects_unknown_dependency(self):
        scenario = tiny_scenario(services=(Service("a", ("nope",)),))
        self.assertIn("unknown service", " ".join(validate_scenario(scenario)))

    def test_validation_rejects_excess_overlapping_loss(self):
        scenario = tiny_scenario(loss_stages=(
            LossStage("x", 0, 100, 5),
            LossStage("y", 10, 100, 5),
        ))
        problems = validate_scenario(scenario)
        self.assertIn("exceed", " ".join(problems))

    def test_validation_allows_large_losses_that_do_not_overlap(self):
        scenario = tiny_scenario(loss_stages=(
            LossStage("x", 0, 10, 7),
            LossStage("y", 20, 10, 7),
        ))
        self.assertEqual(validate_scenario(scenario), [])

    def test_validation_rejects_bad_exit_retry_fraction(self):
        scenario = tiny_scenario(active_exit=ExitEvent("a", 10, retry_fraction=1.5))
        self.assertIn("retry_fraction", " ".join(validate_scenario(scenario)))


class SimulationTests(unittest.TestCase):
    def test_healthy_reference_is_full_success(self):
        run = healthy_reference(tiny_scenario())
        self.assertEqual(run.success["overall"], 1.0)
        self.assertEqual(run.success["served_requests"], run.success["offered_requests"])

    def test_pre_orchestration_has_no_success(self):
        run = pre_orchestration(tiny_scenario())
        self.assertEqual(run.success["overall"], 0.0)
        self.assertEqual(run.dependency_actions, [])

    def test_plan_recovers_and_serves(self):
        scenario = tiny_scenario()
        run = simulate(scenario, strategy=Strategy.DEPTH)
        self.assertGreater(run.success["overall"], 0.5)
        self.assertLessEqual(run.success["overall"], 1.0)

    def test_dependency_delays_are_real(self):
        scenario = tiny_scenario(stagger_s=1)
        run = simulate(scenario, strategy=Strategy.DEPTH)
        # b cannot start before a is RUNNING (a cold start takes 2s).
        b = next(a for a in run.actions if a.service == "b")
        a = next(a for a in run.actions if a.service == "a")
        self.assertGreaterEqual(b.started_at_s, satisfied(a.running_at_s))

    def test_colder_starts_are_serialized(self):
        """One cold start per step: starts must obey capacity."""
        scenario = tiny_scenario(initial_capacity_units=1, stagger_s=0)
        run = simulate(scenario, strategy=Strategy.DEPTH)
        state_steps = [s for s in run.steps if s["capacity_units"] < 1]
        self.assertEqual(state_steps, [])

    def test_loss_stage_delays_later_starts(self):
        scenario = tiny_scenario(
            initial_capacity_units=2,
            stagger_s=0,
            loss_stages=(LossStage("loss", at_s=4, duration_s=4, loss_units=1),),
        )
        run = simulate(scenario, strategy=Strategy.DEPTH)
        delayed = [a for a in run.actions if a.delayed_by != "none"]
        self.assertTrue(delayed, "expected at least one start delayed by the capacity loss")


def satisfied(x):
    return 0.0 if x is None else x


if __name__ == "__main__":
    unittest.main()


def _batch_only(scenario, factor=1.0, slo=60):
    lanes = tuple(Lane("batch", l.service, round(l.rps * factor, 6), slo) for l in scenario.lanes)
    return replace(scenario, lanes=lanes, name=f"{scenario.name}-batch")


class ExitPolicyTests(unittest.TestCase):
    def setUp(self):
        self.scenario = exit_scenario()

    def test_both_policies_are_measured_on_same_traffic(self):
        runs = compare_exit_policies(self.scenario, Strategy.BACKLOG_BENEFIT)
        offered = {r.success["offered_requests"] for r in runs.values()}
        self.assertEqual(len(offered), 1, "offered load must be identical across policies")
        self.assertEqual(set(runs), {"pause", "continue", "hybrid"})

    def test_active_exit_costs_success(self):
        with_exit = simulate(self.scenario, strategy=Strategy.BACKLOG_BENEFIT)
        no_exit = simulate(replace(self.scenario, active_exit=None),
                           strategy=Strategy.BACKLOG_BENEFIT)
        self.assertLess(with_exit.success["overall"], no_exit.success["overall"])

    def test_retry_accounting_is_non_negative(self):
        for policy in PausePolicy:
            run = simulate(self.scenario, strategy=Strategy.BACKLOG_BENEFIT, pause_policy=policy)
            for cls, stats in run.success["by_class"].items():
                self.assertGreaterEqual(stats["abandoned_requests"], 0, cls)
                self.assertGreaterEqual(stats["rejected_requests"], 0, cls)
                self.assertGreaterEqual(stats["retried_requests"], 0, cls)

    def test_low_load_batch_prefers_pause(self):
        # With long SLOs and low load, holding the work through the outage
        # loses nothing, while degraded fallback rejects work outright.
        scenario = _batch_only(self.scenario, factor=0.1)
        runs = compare_exit_policies(scenario, Strategy.BACKLOG_BENEFIT, include_hybrid=False)
        pause = runs["pause"].success["by_class"]["batch"]["success_rate"]
        cont = runs["continue"].success["by_class"]["batch"]["success_rate"]
        self.assertGreater(pause, cont)

    def test_crossover_reports_load_dependence(self):
        from orchestrator.simulator import policy_crossover
        result = policy_crossover(_batch_only(self.scenario, factor=1.0),
                                  Strategy.BACKLOG_BENEFIT,
                                  factors=(0.1, 0.5, 1.0, 2.0))
        batch = result["class_results"]["batch"]
        self.assertIsNotNone(batch["crossover_load_factor"])
        winners = {p["load_factor"]: p["winner"] for p in batch["points"]}
        self.assertEqual(winners[0.1], "pause")
        self.assertEqual(winners[1.0], "continue")


class ReportTests(unittest.TestCase):
    def test_report_json_is_serializable_and_complete(self):
        import json
        from orchestrator.report import _load_report
        report = _load_report(exit_scenario(), exit_comparison=True)
        text = json.dumps(report)
        self.assertGreater(len(text), 1000)
        self.assertIn("exit_crossover", report)
        self.assertIn("dependency_actions", report["runs"]["depth"])
