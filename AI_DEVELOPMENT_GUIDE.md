# Multi-UAV-TA: development guide (for people and AI assistants)

Read this before changing the architecture. Background: [docs/architecture.md](docs/architecture.md),
[docs/evaluation.md](docs/evaluation.md).

## 1. Domains and rules

1. **Environment** (`mUAV_TA/`): PettingZoo `ParallelEnv`, headless.
   Rule: no rendering loops, UI or blocking I/O in the step loop. Visualisation reads recorded
   traces (`mUAV_TA/viz`).
2. **Rust core** (`core_sim/`): geometry via PyO3.
   Rule: Python loops over many vehicles doing geometry belong in `core_sim`.
3. **Allocators** (`TaskAllocation/`): combinatorial engines (assignment, auctions, MILP) and
   cost shaping on top of them.
   Rule: an allocator returns `[(agent_name, task)]` and never mutates the environment.
4. **Evaluation harness** (`mUAV_TA/eval/`): methods, information models, replanning policies,
   seeds, CSV, statistics.
   Rule: every method is driven by the *same* `ReplanPolicy`, seeds and common random numbers.
   Never give a method its own cadence.
5. **Visualisation** (`mUAV_TA/viz/`, `server/`, `frontend/`): recorder, renderer, web viewer.

## 2. Single sources of truth

- Scenarios: `mUAV_TA/scenarios.py` (`CASE_SPECS`). Import it; do not redefine cases in scripts.
- Seeds: `mUAV_TA/eval/seeds.py` (test 0–199, validation 5000–5199, training ≥ 100000).
  Model or parameter selection uses validation seeds only.
- Method names: `mUAV_TA/eval/methods.py::build_method`.
- CSV schema: `mUAV_TA/eval/run.py::FIELDS`.

## 3. Comparisons

- Compare methods at a matched information model, replanning policy and posture, paired by seed.
- Report paired differences with bootstrap CIs and Holm-corrected sign-flip tests
  (`mUAV_TA/eval/stats.py`).
- Do not claim "A beats B" unless the corrected test supports it on the stated scenario and
  metric.
- Use outcome counts (`n_on_time`, `n_missed_windows`); `S_WPS` is a composite kept for
  continuity.

## 4. Determinism

- Given the seed, everything is deterministic except MILP solves with wall-clock limits.
- Do not iterate over Python `set`s of strings where order affects decisions: string hashing
  is randomised per process (this made 1.x CBBA non-reproducible). Sort, or use a list order.
- Keep `separate_outcome_rng=True` (default in the harness). New stochastic outcomes must draw
  from the outcome stream, not from the spawn stream.
- After a change that should not alter behaviour, compare a few episodes per method before and
  after: same seeds, identical rows.

## 5. Extending

| Change | Where |
|---|---|
| Vehicle or task attribute | `DroneEnvComponents.py`, `MultiDroneEnvData.py` |
| Configuration flag | `agentEnvOptions` in `MultiDroneEnvUtils.py`; default must keep old behaviour |
| Scenario | `mUAV_TA/scenarios.py` |
| Allocator | `TaskAllocation/…`, then register a solver in `build_method` |
| CSV column | `FIELDS` and the row dict in `run.py` |
| Visualised field | `viz/recorder.py` (publication renderer), `viz/webreplay.py` (3D viewer) |

## 6. Tooling

- Python ≥ 3.10: `pip install ./core_sim && pip install -e ".[viz,dev]"`; tests: `pytest -q`.
- Rust: `cargo` + `maturin` in `core_sim/`. On Python 3.13 set
  `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`.
- Frontend: `npm` in `frontend/`.

## 7. Troubleshooting

- `ModuleNotFoundError: core_sim`: build the Rust core (`pip install ./core_sim`).
- PettingZoo `agent_selector`: use `from pettingzoo.utils.agent_selector import agent_selector`.
- Gym vs Gymnasium: use `gymnasium`.
- MP4 export fails: install `ffmpeg`, or write `.gif`.
