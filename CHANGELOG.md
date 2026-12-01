# Changelog

## 2.0.0 (2026-12-01)

Framework release: the evaluation harness, exact bound and renderer become part of an
installable package. The previous `main` is tagged `v1.0.0`.

### Added
- `pyproject.toml`: installable package `multi-uav-ta` (`mUAV_TA`, `TaskAllocation`), with
  extras `viz`, `viewer`, `plots` and `dev`.
- `mUAV_TA.eval` harness:
  - methods `<Info>-<Solver>[-Feas]` with `Local`, `Team` and `Global` information models;
  - replanning grammar `P<k>`, `S<k>`, `E`, `D`, `A`;
  - idle postures `rtb` and `patrol`;
  - disjoint seed splits and common random numbers;
  - per-episode CSV;
  - paired statistics (`stats`, `contrasts`).
- Allocators and benchmarks:
  - time-extended CBBA `CBBA-L<n>`;
  - commitment-keeping matching `HungarianCommit`;
  - rolling-horizon MILP routing `RollingMILP`;
  - `Oracle-Clairvoyant` and `Oracle-MILPReplay`;
  - exact MILP upper bound (`TaskAllocation/OptimizationBased/wps_bound.py`).
- Environment options: `separate_outcome_rng` (common random numbers), `preserve_progress`,
  `idle_policy="patrol"`, planner waypoints (`_goto`), `spawn_log`, and the stressors
  `retask_delay` and `fusion_latency` with `known_history`.
- Churn metrics at replan instants: `n_abandoned` and `n_dropped_enroute`.
- `mUAV_TA.viz`:
  - episode recorder;
  - APP-6-style publication renderer (snapshot, timeline, animation);
  - `webreplay` exporter for the 3D viewer.
- Docs: `docs/architecture.md`, `evaluation.md`, `scenarios.md` and `visualization.md`;
  `CITATION.cff`.
- Tests for harness identities, CRN, legacy reproduction, the bound, the stressors and CBBA
  clock semantics.

### Changed
- The harness moved from `experiments/taes/` to `mUAV_TA/eval/`. The scenario registry moved
  from `experiments/paper_scenarios.py` to `mUAV_TA/scenarios.py`, and env construction from
  `experiments/env_factory.py` to `mUAV_TA/eval/env_factory.py`.
- `UrgencyPair` moved to `TaskAllocation/Heuristic/urgency_pair.py`; it has identical
  behaviour and no longer depends on PyTorch.
- The environment no longer imports PyTorch, seaborn or matplotlib at import time (plot helpers
  import them lazily).
- The 3D viewer reads replays produced by `python -m mUAV_TA.viz.webreplay` (any method and
  policy) from `results/replay.json`.

### Fixed
- CBBA results depended on `PYTHONHASHSEED`: a set of string slot keys was iterated before the
  seeded shuffle. The order is now fixed, so CBBA and PI are deterministic given the seed.
- CBBA scored path times from `next_free_time`, which is 0 for a free vehicle, so its deadline
  test was not on the simulator clock. `CBBA-L<n>` uses clock-correct times; `CBBA` keeps the
  1.x behaviour for comparability.

### Removed (available at tag `v1.0.0`)
- Learned and RL code: `TaskAllocation/RL_Policies`, `TaskAllocation/Hybrid` (attention, MLP
  and GNN hybrids), `Training/`, `Evaluations/`, `dqn_Custom/` and `ppo_Custom/` checkpoints,
  notebooks, `main.py`, `benchmark.py`, `RL_EXPERIMENT_PLAN.md`.
- Unintegrated heuristics: `TaskAllocation/BehaviourBased` (greedy, capability-greedy, swarm
  GAP), `genetic_algorithm.py`, `ilp_oracle.py`.
- Paper-specific scripts and results under `experiments/` and `paper/`. Manuscripts now live in
  their own repositories, built on a tagged framework release.

### Migration from 1.x
| 1.x | 2.0 |
|---|---|
| `python -m experiments.taes.run …` | `python -m mUAV_TA.eval.run …` |
| `from experiments.taes.run import run_episode` | `from mUAV_TA.eval import run_episode` |
| `from experiments.paper_scenarios import CASE_SPECS` | `from mUAV_TA.scenarios import CASE_SPECS` |
| `from TaskAllocation.Hybrid.PairCostHybrid import UrgencyPair` | `from TaskAllocation.Heuristic.urgency_pair import UrgencyPair` |
| `run_episode(..., ckpt_dir=...)` | removed (no learned methods) |
| `experiments/generate_simulation_replay.py` | `python -m mUAV_TA.viz.webreplay` |
