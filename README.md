# Dependency-aware recovery orchestrator

A deterministic simulator that answers four questions about recovering a set
of interdependent local services after a cold stop:

1. **Which order?** Dependency-depth order vs. backlog-benefit order.
2. **What does partial recovery buy under two capacity-loss stages?** Real
   served/offered request counts per window, not estimates.
3. **What are the waiting windows?** Mean served wait, abandoned wait, retry
   wait and SLO breaches per customer class.
4. **When a recovered service actively exits, should consumers pause or keep
   going?** Both are simulated on identical traffic, at several load levels,
   and the crossover load is reported per customer class.

## Model

* **Capacity** — one shared pool (default 16 units). Cold-starting a service
  reserves `cold_start_units` on top of running footprints; when the pool is
  over-subscribed every running service serves `min(1, usable/running)` of its
  nominal rps. This is what makes partial recovery and ordering matter.
* **Dependencies** — availability is a fixpoint: a service serves only when
  it is RUNNING *and* every dependency is available. Plans are executed
  strictly in order, one cold start per `stagger_s`, and a service only becomes
  eligible once its dependencies are RUNNING.
* **Requests** — counted individually. Unserved requests queue; a request whose
  SLO wait is exceeded is abandoned (a late answer counts as a failure). During
  an active exit, affected consumers either PAUSE (hold queued originals until
  the service returns) or CONTINUE (serve from a degraded fallback and reject
  the rest, with `retry_fraction` of rejects re-offered).
* **Success rate** — served originals plus served retries over offered originals,
  reported overall and per class, before recovery, after each plan, and inside
  each capacity-loss window.

## Ordering strategies

| strategy | rule |
|---|---|
| `depth` | every dependency before its dependents; tie-break = more dependents unlocked |
| `backlog_benefit` | greedy: recover the runnable service maximizing `blocked_rps × (1+dependents) / cold_start_cost`, where `blocked_rps` is real traffic that cannot be served while it is down |

Both are dependency-respecting by construction; `unconstrained_backlog_ranking`
is available as a diagnostic showing what a cost ranking would pick if it
ignored the graph.

## Run

```bash
python3 -m orchestrator.report                 # human-readable, both scenarios
python3 -m orchestrator.report --json          # machine-readable
python3 -m orchestrator.report --scenario recovery
python3 -m orchestrator.report --scenario exit
python3 -m unittest discover -s tests -v
```

No third-party dependencies; Python 3.11+ standard library only.

## Files

- `orchestrator/model.py` — service graph, validation, ordering strategies
- `orchestrator/simulator.py` — capacity/queue/SLO/exit simulation, run
  comparison, load crossover analysis
- `orchestrator/scenarios.py` — 10-service graph with two capacity-loss stages
  and an active-exit variant
- `orchestrator/report.py` — text/JSON report
- `tests/test_orchestrator.py` — 26 tests covering graph, ordering, capacity
  windows, recovery sequencing, exit behaviour and the load crossover
