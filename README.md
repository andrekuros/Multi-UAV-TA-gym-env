# Multi-UAV-TA Framework (v02.0)

Open-source PettingZoo environment and hybrid task-allocation stack for heterogeneous multi-UAV Target Assignment under delayed sensing, hard time windows, and coalition escort dynamics.

## Architecture

```
mUAV_TA/          PettingZoo ParallelEnv (headless; S_WPS / S_ESC metrics)
core_sim/         Rust (PyO3) physics: LoS, distances, obstacle avoidance
TaskAllocation/   Classical + hybrid allocators
experiments/      Scenario registry, train/eval, figures, replay JSON
server/ + frontend/   FastAPI WebSocket + React/Three Fiber 3D dashboard
```

1. **Environment** (`mUAV_TA/DroneEnv.py`) — multi-agent state, steps, rewards, WPS/escort metrics.
2. **Rust core** (`core_sim/`) — compiled geometry; called synchronously from Python.
3. **Allocators** (`TaskAllocation/`) — Hungarian, CBBA, PI, Cap-Greedy, and hybrids (Att-RAH, Att-Commit, Att-Coalition).
4. **Experiments** (`experiments/`) — canonical scenarios in `paper_scenarios.py`; train/eval scripts.
5. **Visualization** (`server/`, `frontend/`) — decoupled replay dashboard (does not block training).

Legacy entry points (`main.py`, `Training/`, `Evaluations/`) remain for older TBTA/UCF workflows; prefer `experiments/` for new work.

## Installation

### 1. Python environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install gymnasium pettingzoo tianshou torch numpy fastapi uvicorn scipy
```

### 2. Rust core
```bash
pip install maturin
cd core_sim && maturin develop --release && cd ..
```

### 3. Frontend (optional, for 3D viz)
```bash
cd frontend && npm install && cd ..
```

## Scenarios

Canonical registry: [`experiments/paper_scenarios.py`](experiments/paper_scenarios.py).

| Suite | Purpose |
|-------|---------|
| Static / D1–D3 | Legacy UCF-style strike, attrition, pop-up threats |
| `WPS_easy` / `WPS_hard` / `WPS_burst` | Windowed Pop-up Strike (primary confirmatory suite: `WPS_hard`) |
| `WPS_attn` | Multi-front attention stress (no knowledge sharing) |
| `WPS_commit` | Dual-front + timed commits + rematch penalty |
| `WPS_escort` | Coalition escort: protect Rec UAVs; multi-fighter slots |

Env presets: `WPS_ENV_FLAGS` (full horizon, time windows on).

**Primary metrics:** `S_WPS` (on-time / miss / distance); escort uses `S_ESC` = `S_WPS` + protected-rec bonus − recon-loss penalty + coverage term.

**Claim boundaries (see `paper/README.md`):** on `WPS_hard` (\(N{=}100\)), Att-Pair / MLP-Pair / Urgency-Pair do not significantly beat Local-Hungarian; `WPS_commit` / `WPS_escort` do not support attention-specific gains vs matched MLP or market baselines.

## Hybrid methods

All hybrids keep a classical assignment engine; learning only reshapes inputs.

| Method | Module | Interface |
|--------|--------|-----------|
| Att-Pair / MLP-Pair / Urgency-Pair | `PairCostHybrid.py` | Visibility-masked edge scores → Local-Hungarian (primary WPS_hard) |
| Att-RAH / MLP-RAH | `AttentionRAH.py`, `ReserveAwareHybrid.py` | Task priorities + soft reserve → Local-Hungarian (legacy) |
| Att-Commit / MLP-Commit / Urgency-Commit | `AttentionCommit.py` | Priorities + per-agent commit locks → Hungarian on free agents |
| Att-Coalition / MLP-Coalition / Urgency-Coalition | `AttentionEscort.py` (v2) | Local tokens → cross-attention pair logits → coalition Hungarian |

Import Attention\* / PairCost classes from their modules (not `Hybrid/__init__.py`).

**Classical baselines:** Local/Global Hungarian, Cap-Greedy, CBBA-Replan; for escort also Coalition-Hungarian, Local-CBBA-Coalition, Local-PI-Coalition.

## TAES study harness (`experiments/taes/`, branch `taes-rework`)

The TAES rework treats the **replanning policy**, **information model** and **idle posture** as explicit
experimental factors applied identically to every allocator.

| Factor | Options |
|--------|---------|
| Method `<Info>-<Solver>[-Feas]` | Info: `Local` (per-UAV mask), `Team` (fused C2 picture), `Global` (no mask). Solver: `Hungarian`, `CBBA`, `PI`, `UrgencyPair`, `AttContextPair`/`MLPContextPair`/`GNNContextPair` (local only). `-Feas`: drop edges that cannot finish before the hard deadline. |
| Replan `--replan` | `P<k>` every k steps (clock), `S<k>` k steps since last replan (legacy), `E` events, `D` discovery (a UAV's known set grew), `A` every step; join with `+`, e.g. `S20+E+D`. Legacy Local/Global/CBBA/PI = `S20+E`; legacy hybrids = `P15+E`. |
| Idle `--idle` | `rtb` (legacy: return to base) or `patrol` (area-partition patrol loops). |
| Seeds `--split` | `test` = 0–199, `val` = 5000–5199; training uses ≥100000 (`experiments/taes/seeds.py`). |
| CRN | On by default: engagement outcomes use a separate RNG stream so each seed's scenario is identical across methods (`--no-crn` = legacy). |
| Progress | On by default: a UAV released by an allocation reset and re-assigned the task it was servicing resumes it (`--legacy-reset` = legacy restart-from-zero; with `--no-crn --legacy-reset` the original numbers are reproduced seed-for-seed, see `tests/`). |

**Benchmarks and bound.**
- `Oracle-Clairvoyant`: knows the seed's whole pop-up script (two-pass: a recording run, then the planned run), full information, deadline mask, and pre-positions idle UAVs at upcoming spawns. A strong heuristic, not a proof of optimality.
- `WPS_attn_det`: WPS_attn with static pop-ups only (no moving threats / stochastic engagements), same fleet, fronts, windows, sensing and attrition.
- `TaskAllocation/OptimizationBased/wps_bound.py`: exact MILP (multi-vehicle orienteering with time windows, multi-pass service) built as a *relaxation* of the simulator, so its optimum/dual bound upper-bounds the on-time count of any policy on `WPS_attn_det`. `Oracle-MILPReplay` executes the routes of a conservative version of the same MILP in the simulator (an achievable clairvoyant value); the CSV reports `milp_bound`.

```bash
python -m experiments.taes.run --cases WPS_attn \
  --methods Local-Hungarian,Local-Hungarian-Feas,Team-Hungarian,Global-Hungarian,Local-UrgencyPair \
  --replan S20+E,P15+E,S20+E+D --idle rtb,patrol --split test --n 200 \
  --out experiments/results/taes/attn_grid.csv
python -m experiments.taes.stats experiments/results/taes/attn_grid.csv \
  --baseline "Local-Hungarian|S20+E|rtb" --metric n_on_time
python -m pytest tests -q   # harness identities (AWACS, CRN, replan grammar)
```

Python 3.13: build the Rust core with `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release`
(PyO3 0.21 officially supports up to 3.12). The TAES harness does not need `tianshou`.

## Train / eval quick-start

Checkpoints write to `dqn_Custom/` (gitignored). Result CSVs under `experiments/results/` are generated locally (`*.csv` gitignored).

```bash
# Pair-cost hybrid on WPS_hard (primary)
python experiments/train_pair_cost.py --phase il --episodes 240 --case WPS_hard
python experiments/train_pair_cost.py --phase il --mlp --episodes 240 --case WPS_hard
python experiments/train_pair_cost.py --phase rl --episodes 200 --case WPS_hard
python experiments/train_pair_cost.py --phase rl --mlp --episodes 200 --case WPS_hard
python experiments/wps_eval.py --suite WPS_hard --episodes 100 \
  --algorithms "Local-Hungarian,Urgency-Pair,MLP-Pair,Att-Pair,Global-Hungarian"

# Legacy Att-RAH on WPS_hard
python experiments/train_att_rah.py --episodes 400 --case WPS_hard
python experiments/wps_eval.py --suite WPS_hard --episodes 100

# Att-Commit on WPS_commit
python experiments/train_att_commit.py --episodes 280 --case WPS_commit
python experiments/wps_eval.py --suite WPS_commit --episodes 100 \
  --algorithms "Local-Hungarian,Urgency-Commit,MLP-Commit,Att-Commit,Global-Hungarian"

# Att-Coalition v2 on WPS_escort
python experiments/train_escort.py --episodes 400 --case WPS_escort
python experiments/train_escort.py --mlp --episodes 400 --case WPS_escort
python experiments/escort_eval.py --episodes 100 --tag att_v2_n100
```

Optional Att-Coalition hyperparam search: `python experiments/search_att_escort.py`.

Smoke tests: `python experiments/test_escort.py`.

Metric-weight sensitivity (offline, from episode CSVs):

```bash
python experiments/wps_eval.py --suite WPS_hard --episodes 100 \
  --algorithms "Local-Hungarian,Att-RAH" --att-rah dqn_Custom/policy_AttRAH_WPS_hard_taes.pth \
  --episodes-out experiments/results/wps_final_eval_episodes.csv
python experiments/wps_metric_sensitivity.py \
  --csv experiments/results/wps_final_eval_episodes.csv
```

## Publication renderer (`mUAV_TA/viz/`)

Records an episode with the TAES harness (ground truth, every UAV's known-task set, assignments,
window outcomes, replan instants) and draws any information picture of any instant as a vector
figure or an animation. Views: `global`, `team` (union of the UAV pictures), `local:<uav name>`.

```bash
python -m mUAV_TA.viz record   --case WPS_attn --method Team-Hungarian --replan S20+E+D \
                               --idle patrol --seed 1 --out trace.json
python -m mUAV_TA.viz snapshot trace.json --t 60 --views global,team,local:R1_agent0 --out snap.pdf
python -m mUAV_TA.viz animate  trace.json --views global,team,local:R1_agent0 --out episode.mp4
```

From Python: `run_episode(..., trace=EpisodeRecorder())`, then `snapshot_figure(trace, t, views)`
or `draw_frame(ax, trace, i, view)` for custom layouts. The trace is plain JSON (schema in
`recorder.py`). Paper Fig. 1 is `experiments/taes/plot_taes.py::snapshot`.

## 3D visualization

The API prefers `experiments/results/wps_escort_replay.json`, then `wps_commit_replay.json`.

```bash
python experiments/generate_simulation_replay.py --scenario WPS_escort --seed 0
# or: --scenario WPS_commit
```

**Terminal 1 — API** (`http://localhost:8000`):
```bash
python server/api.py
```

**Terminal 2 — dashboard:**
```bash
cd frontend && npm run dev
```

Play/pause, scrubbing, event timeline, sensing/assignment overlays, JSON download.

## Paper

IEEE-style draft: [`paper/main.tex`](paper/main.tex). See [`paper/README.md`](paper/README.md) for compile steps and claim boundaries.

Standalone (Overleaf-friendly) mirror: [andrekuros/Multi-UAV-TA-paper](https://github.com/andrekuros/Multi-UAV-TA-paper) — synced from `paper/` via `git subtree` (Cursor keeps this full monorepo):

```bash
git subtree push --prefix=paper paper main   # after committing paper changes here
git subtree pull --prefix=paper paper main --squash
```

## AI development

See [`AI_DEVELOPMENT_GUIDE.md`](AI_DEVELOPMENT_GUIDE.md) for architectural rules when extending the env, Rust core, or hybrids.

## Legacy TBTA track

[`RL_EXPERIMENT_PLAN.md`](RL_EXPERIMENT_PLAN.md) documents the older shared-DQN / `F_Reward` / UCF scaling experiments. Prefer the WPS hybrid pipeline above for publication work.
