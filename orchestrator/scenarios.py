"""Example scenarios: a small but realistic interdependent service graph.

Topology (dependency arrows point at what a service needs)::

    config
    db        -> config
    auth      -> config, db
    catalog   -> db
    ledger    -> db
    inventory -> db, config
    payments  -> auth, ledger
    checkout  -> auth, inventory, payments
    search    -> catalog
    gateway   -> auth, catalog, checkout, search

Entry points carrying real traffic: gateway (interactive), checkout
(standard), search (standard), payments (standard), catalog (batch).

Two capacity-loss phases happen while the plan is running, and ``catalog``
actively exits mid-run in the exit-focused scenario.
"""

from __future__ import annotations

from dataclasses import replace

from .model import ExitEvent, Lane, LossStage, Scenario, Service

SERVICES = (
    Service("config", (), cold_start_s=3, cold_start_units=1, footprint_units=1),
    Service("db", ("config",), cold_start_s=6, cold_start_units=2, footprint_units=2),
    Service("auth", ("config", "db"), cold_start_s=4, cold_start_units=1, footprint_units=1),
    Service("catalog", ("db",), cold_start_s=5, cold_start_units=1, footprint_units=1, rps=8),
    Service("ledger", ("db",), cold_start_s=4, cold_start_units=1, footprint_units=1),
    Service("inventory", ("db", "config"), cold_start_s=5, cold_start_units=1, footprint_units=1),
    Service("payments", ("auth", "ledger"), cold_start_s=6, cold_start_units=2, footprint_units=2, rps=5),
    Service("checkout", ("auth", "inventory", "payments"), cold_start_s=4, cold_start_units=1, footprint_units=1, rps=15),
    Service("search", ("catalog",), cold_start_s=3, cold_start_units=1, footprint_units=1, rps=30),
    Service("gateway", ("auth", "catalog", "checkout", "search"), cold_start_s=5, cold_start_units=2, footprint_units=2, rps=40),
)

LANES = (
    Lane("interactive", "gateway", 40, slo_wait_s=3),
    Lane("standard", "checkout", 15, slo_wait_s=8),
    Lane("standard", "search", 30, slo_wait_s=10),
    Lane("batch", "catalog", 8, slo_wait_s=60),
    Lane("standard", "payments", 5, slo_wait_s=8),
)


def recovery_scenario() -> Scenario:
    """Two capacity-loss stages that both land during recovery."""
    return Scenario(
        name="two-stage-capacity-loss",
        services=SERVICES,
        lanes=LANES,
        duration_s=300,
        dt_s=1,
        stagger_s=2,
        initial_capacity_units=14,
        loss_stages=(
            LossStage("stage-1", at_s=6, duration_s=18, loss_units=6),
            LossStage("stage-2", at_s=28, duration_s=30, loss_units=7),
        ),
    )


def exit_scenario() -> Scenario:
    """Same two stages; catalog actively exits after recovery completes."""
    return Scenario(
        name="active-exit-under-two-stage-loss",
        services=SERVICES,
        lanes=LANES,
        duration_s=300,
        dt_s=1,
        stagger_s=2,
        initial_capacity_units=14,
        loss_stages=(
            LossStage("stage-1", at_s=6, duration_s=18, loss_units=6),
            LossStage("stage-2", at_s=28, duration_s=30, loss_units=7),
        ),
        active_exit=ExitEvent("catalog", at_s=120, resume_at_s=165, degraded_ratio=0.4,
                              retry_fraction=0.5, retry_window_s=30),
    )


def low_load(scenario: Scenario, factor: float = 0.25) -> Scenario:
    """Same topology and losses, a quarter of the offered traffic."""
    return replace(
        scenario,
        name=f"{scenario.name}-low-load",
        lanes=tuple(replace(lane, rps=round(lane.rps * factor, 3)) for lane in scenario.lanes),
    )
