# Multi-UAV-TA 2.0

An open simulator and evaluation framework for **dynamic multi-UAV task allocation with an
incomplete picture**: heterogeneous fighters and reconnaissance UAVs serve strike,
reconnaissance and intercept tasks that pop up during the mission and must be served inside hard
time windows, while each vehicle knows only what its own sensors (or a delayed cue) revealed.

The framework treats the C2 tasking loop as the object of study, not just the allocator:

- **information model**: what each vehicle's planner may know (`Local`, `Team`, `Global`);
- **replanning policy**: when the assignment is recomputed (clock, events, discovery, every step);
- **idle posture**: where unassigned vehicles wait (return to base or area patrol);
- **allocator**: Hungarian matching, CBBA (bundle length 1–3), performance impact, urgency
  cost shaping, deadline masking, commitment keeping, rolling-horizon MILP routing.

These factors combine on identical scenario realisations (common random numbers). The results
can be compared against an **exact MILP upper bound**, and any instant can be rendered as a
publication figure.

![Scenario snapshot](docs/img/snapshot.png)

*One instant of a multi-front episode drawn under ground truth, the fused team picture and one
UAV's own picture (`python -m mUAV_TA.viz`).*

## Installation

Requires Python ≥ 3.10 and a Rust toolchain (for the geometry core).

```bash
git clone https://github.com/andrekuros/Multi-UAV-TA-gym-env && cd Multi-UAV-TA-gym-env
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install maturin
pip install ./core_sim                                    # Rust core (PyO3)
pip install -e ".[viz,dev]"                               # framework + renderer + tests
```

Python 3.13: PyO3 0.21 needs `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` when building `core_sim`.
Extras: `viz` (renderer: matplotlib, pillow; MP4 needs `ffmpeg` on PATH), `viewer` (3D web
viewer backend), `plots` (legacy environment plot helpers), `dev` (pytest).

## Quick start

Run one episode through the harness:

```python
from mUAV_TA.eval import run_episode

row = run_episode(case="WPS_attn", method="Team-Hungarian", replan="S20+E+D",
                  idle="patrol", seed=1)
print(row["n_on_time"], "of", row["n_windowed_tasks"], "windowed tasks served on time")
```

Run a factorial grid and test it (one CSV row per episode):

```bash
python -m mUAV_TA.eval.run --cases WPS_attn \
    --methods Local-Hungarian,Team-Hungarian,Global-Hungarian \
    --replan S20+E,S20+E+D --idle rtb,patrol --n 200 --out results/grid.csv
python -m mUAV_TA.eval.stats results/grid.csv --baseline "Local-Hungarian|S20+E|rtb"
python -m mUAV_TA.eval.contrasts results/grid.csv
```

Render an instant, or the whole episode:

```bash
python -m mUAV_TA.viz record   --case WPS_attn --method Team-Hungarian --replan S20+E+D --idle patrol --seed 1 --out trace.json
python -m mUAV_TA.viz snapshot trace.json --t 60 --views global,team,local:R1_agent0 --out snapshot.pdf
python -m mUAV_TA.viz animate  trace.json --views global,team,local:R1_agent0 --out episode.mp4
```

Use the environment directly (PettingZoo `ParallelEnv`):

```python
from mUAV_TA.eval import make_env

env = make_env("WPS_attn", idle="patrol", crn=True)
obs, info = env.reset(seed=0)
obs, rewards, terms, truncs, info = env.step({})   # actions: {agent_name: task index}
```

## What is in the box

| Component | Where | Docs |
|---|---|---|
| Environment: kinematics, tasks, windows, threats, attrition, sensing, knowledge sets | `mUAV_TA/DroneEnv.py`, `DroneEnvComponents.py` | [architecture](docs/architecture.md) |
| Scenario registry (33 cases) | `mUAV_TA/scenarios.py` | [scenarios](docs/scenarios.md) |
| Evaluation harness: methods, information models, replanning grammar, seeds, CRN, stressors | `mUAV_TA/eval/` | [evaluation](docs/evaluation.md) |
| Allocators and the exact MILP bound | `TaskAllocation/` | [evaluation](docs/evaluation.md#methods) |
| Paired statistics (bootstrap CIs, sign-flip tests, Holm) | `mUAV_TA/eval/stats.py`, `contrasts.py` | [evaluation](docs/evaluation.md#statistics) |
| Publication renderer and episode recorder | `mUAV_TA/viz/` | [visualization](docs/visualization.md) |
| 3D web viewer | `frontend/`, `server/api.py` | [frontend/README](frontend/README.md) |
| Rust geometry core | `core_sim/` | [architecture](docs/architecture.md#rust-core) |

## Methods at a glance

Methods are named `<Info>-<Solver>[-Feas]`, for example `Team-Hungarian`, `Local-CBBA-L3`,
`Global-RollingMILP` or `Local-Hungarian-Feas`.

| Solver | Description |
|---|---|
| `Hungarian` | Rectangular assignment (SciPy) over visible, capable agent–task edges |
| `HungarianCommit` | Hungarian on uncommitted UAVs only; UAVs en route to or serving an open task keep it |
| `CBBA` | Consensus-based bundle auction, bundle length 1 (1.x configuration) |
| `CBBA-L<n>` | Time-extended CBBA: bundles of up to *n* tasks, clock-correct arrival times and deadline test, receding horizon |
| `PI` | Performance-impact task inclusion/removal |
| `UrgencyPair` | Hungarian with hand-designed urgency/scarcity/distance edge shaping (local picture) |
| `RollingMILP` | Rolling-horizon routing: re-solves the conservative orienteering MILP over known tasks at each replan |
| `-Feas` suffix | Remove edges that cannot finish before the task's hard deadline |
| `Oracle-Clairvoyant`, `Oracle-MILPReplay` | Benchmarks that know the seed's future pop-ups |

Replanning policies are `+`-joined tokens: `P<k>` (clock), `S<k>` (k steps since the last
replan), `E` (events), `D` (discovery: a UAV's known set grew) and `A` (every step), for
example `S20+E+D`. See [evaluation](docs/evaluation.md#replanning-policies).

## Reproducibility

- Seeds: test `0–199`, validation `5000–5199`, training `≥100000` (`mUAV_TA/eval/seeds.py`).
- Common random numbers (default): engagement outcomes use their own RNG stream, so pop-up
  spawns, types and positions are identical across methods for a seed (regression-tested).
- All methods are deterministic given the seed except `RollingMILP`, whose MILP solves have a
  1 s wall-clock limit.
- `--no-crn --legacy-reset` reproduces 1.x results seed for seed (`tests/`).

```bash
pytest -q
```

## Research using this framework

- A. R. Kuroswiski, *When and Where to Replan: Information, Replanning Policy, and Search
  Posture in Multi-UAV Allocation of Perishable Tasks* (submitted to IEEE TAES). Manuscript,
  results and reproduction scripts are kept in a separate repository, built on v2.0.0.

## Versions

- **2.0.0**: framework release; see [CHANGELOG](CHANGELOG.md) for changes and migration from 1.x.
- **1.0.0**: the previous `main` (learned TBTA/RL hybrids, training scripts, earlier paper
  material); see tag `v1.0.0`.

## Citing

See [`CITATION.cff`](CITATION.cff).
