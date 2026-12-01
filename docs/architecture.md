# Architecture

```
mUAV_TA/                 environment package
  DroneEnv.py            MultiUAVEnv (PettingZoo ParallelEnv): step loop, tasks, threats, sensing, metrics
  DroneEnvComponents.py  UAV, Task, Threat, Obstacle, SquareArea
  MultiDroneEnvData.py   SceneData: vehicle types, capability table, speeds, engagement ranges
  MultiDroneEnvUtils.py  agentEnvOptions (configuration), geometry helpers, ACMI exporter
  scenarios.py           CASE_SPECS scenario registry and WPS_ENV_FLAGS
  eval/                  evaluation harness (see evaluation.md)
  viz/                   recorder, publication renderer, web-replay exporter (see visualization.md)
TaskAllocation/          allocators (Hungarian, CBBA, PI, urgency shaping, MILP bound / routing)
core_sim/                Rust geometry core (PyO3): distances, line of sight, obstacle avoidance
server/, frontend/       3D web viewer (FastAPI + React/Three Fiber)
tests/                   harness identities, determinism, regression to 1.x
```

The environment is headless. Visualisation reads recorded traces and never runs inside the step
loop.

## World

- **Area and time.** A 1200 × 700 rectangle with a single base at (400, 680); episodes last
  150 steps.
- **Vehicles.** Types come from `SceneData`. Per-step speed and engagement range are
  F1 40 / 40, F2 30 / 30, R1 10 / 0 and R2 16 / 0. Capability per task class comes from
  `UavCapTable`: F1 delivers 0.7 attack per pass and F2 1.0; R1 delivers 1.0 reconnaissance
  and R2 0.6; both fighter types intercept.
- **Attrition.** A random failure time is drawn per UAV from the scenario's `fail_rate` and a
  type factor.
- **Tasks.** `Rec` (reconnaissance) and `Att` (attack) are static points. Some exist at
  `t = 0`; pop-ups arrive with probability `arrival_rate` per step. Service takes 10 and 5
  steps, and partial capability accumulates over passes.
  - `Int` tasks are intercepts of **threats**. Threats spawn in bursts from threat groups,
    pursue the nearest reconnaissance UAV, and are completed by an engagement within range
    whose success is stochastic. Two fighters are required.
  - `Det` tasks are persistent bookkeeping markers for each threat group's entry sector.
- **Windows.** With `hard_windows`, every pop-up has a deadline `t_spawn + window_length`. A
  windowed task closes on time or as a miss (`n_on_time`, `n_missed_windows`).

### UAV states

| `state` | Meaning |
|---|---|
| −1 | lost (attrition) |
| 0 | idle, no task |
| 1 | navigating to its task |
| 2 | in service / engaging |
| 3 | returning to base (idle posture `rtb`) |
| 4 | patrolling its cell (idle posture `patrol`) or flying to a planner waypoint (`_goto`) |

### Knowledge (information models)

Each UAV holds a known-task set `env.agent_known_tasks[name]`; `env.agent_visibility_map()`
returns these sets.

- Static tasks are known to all UAVs at `t = 0`.
- A pop-up enters a UAV's set when the UAV comes within `sense_radius` of it.
- With `share_knowledge`, a pop-up also enters every UAV's set `threat_delay` steps after it
  appears (the team cue).
- With `sense_radius = 0` and `threat_delay = 0`, every task is known to all UAVs at once
  (AWACS-style picture).

The harness derives three pictures from these sets: `Local` uses each UAV's own set, `Team`
uses the union of all sets, and `Global` uses all open tasks. With `fusion_latency = d`, the
team picture merges the other UAVs' sets as they were `d` steps earlier
(`env.known_history`).

## Step loop

`env.step(actions)` takes `{agent_name: index}` into `env.last_tasks_info` (the open-task list
of the previous step); an empty dict means "no new assignment". Each step:

1. Applies assignments (`UAV.allocate`), allocation resets and failures, and emits events into
   `info["events"]` (`New_Threat`, `Agent_Fail`, `Reset_Allocation`, …).
2. Moves each live UAV according to its state. Avoidance is handled by `core_sim`. With
   `retask_delay = k`, a UAV whose commanded target changes holds position for `k` steps.
3. Progresses service and engagements, and closes tasks (on time or missed).
4. Spawns pop-ups and threat bursts (logged in `env.spawn_log`), moves threats, and updates
   sensing.
5. Snapshots the knowledge sets (`env.known_history`).

## Configuration flags of note (`agentEnvOptions`)

| Flag | Effect |
|---|---|
| `separate_outcome_rng` | Draw engagement outcomes from their own RNG stream (common random numbers) |
| `preserve_progress` | A UAV released by an allocation reset and re-assigned the task it was serving resumes it |
| `idle_policy` | `rtb` or `patrol` (area-partition loops, see evaluation.md) |
| `retask_delay`, `fusion_latency` | Stressors for robustness studies (default 0) |
| `share_knowledge`, `sense_radius`, `threat_delay` | Information model of the scenario |
| `hard_windows`, `window_length`, `arrival_rate`, `burst_mode`, `burst_size`, `dual_region_bursts` | Task dynamics |
| `commit_horizon`, `reassign_penalty`, `escort_*` | Scenario-specific dynamics (`WPS_commit`, `WPS_escort`) |

Scenarios set these through `mUAV_TA/scenarios.py`; `mUAV_TA.eval.make_env` builds an
environment from a scenario name with the harness defaults.

## Metrics

- `n_on_time`, `n_missed_windows`, `n_windowed_tasks`: primary outcome counts.
- `S_WPS = 12·on_time − 30·missed − 0.01·distance/L − reassign_penalty·switches`. This is a
  composite score kept for continuity; the harness reports counts.
- `n_task_switches`, `n_reallocations`, `total_distance`, `threats_intercepted` and losses.
  The harness adds replans by trigger, broken commitments (`n_abandoned`,
  `n_dropped_enroute`), decision times, bound and solver statistics.

## Rust core

`core_sim` (PyO3 0.21, `maturin`) provides distance, line-of-sight and obstacle-avoidance
routines that the step loop calls synchronously. Build it with `pip install ./core_sim` (or
`maturin develop --release` inside `core_sim/`). On Python 3.13 set
`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`.

## Extending

- New task or vehicle attributes: `DroneEnvComponents.py`; configuration: `agentEnvOptions`
  in `MultiDroneEnvUtils.py`; scenario knobs: `scenarios.py`.
- Geometry that loops over many vehicles: port it to `core_sim` instead of writing Python loops.
- New allocator: implement it in `TaskAllocation/` and register a solver name in
  `mUAV_TA/eval/methods.py::build_method`, so it inherits the information models, replanning
  policies, seeds and CSV schema (see evaluation.md).
- Fields to visualise: add them to `mUAV_TA/viz/recorder.py` (publication renderer) and
  `mUAV_TA/viz/webreplay.py` (3D viewer).
