# Multi-UAV-TA 3D viewer

React + Vite + Three Fiber viewer that plays back a recorded episode served by the FastAPI
backend in `server/api.py`. It is an interactive companion to the publication renderer
(`python -m mUAV_TA.viz`, see [`../docs/visualization.md`](../docs/visualization.md)).

## Prerequisites

- Node.js 18+
- The Python package installed with the `viewer` extra (`pip install -e ".[viewer]"`) and
  `core_sim` built (see the main [README](../README.md#installation))

## 1. Record a replay

From the repository root, run any method / replanning policy / posture through the harness:

```bash
python -m mUAV_TA.viz.webreplay --case WPS_attn --method Team-Hungarian \
    --replan S20+E+D --idle patrol --seed 1 --out results/replay.json
```

## 2. Serve it

```bash
python server/api.py                                # http://localhost:8000, reads results/replay.json
UAV_REPLAY_PATH=other.json python server/api.py     # or point it at another file
```

## 3. Open the viewer

```bash
cd frontend
npm install   # first time
npm run dev
```

Open the URL printed by Vite. Controls: play/pause, scrubbing, speed, event timeline,
sensing and assignment overlays, JSON download.

## Layout

- `src/App.jsx`: scene, HUD and REST client.
- The replay schema is produced by `mUAV_TA/viz/webreplay.py` (`metadata`, `events`, `frames`
  with `agents`, `tasks`, `threats`, `decision`, `metrics`). Keep UI changes aligned with it.
