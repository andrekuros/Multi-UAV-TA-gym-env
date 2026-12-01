# Visualization (`mUAV_TA.viz`)

There are two tools, both fed by recorded episodes rather than by the simulation loop.

| Tool | Output | Use |
|---|---|---|
| Publication renderer (`python -m mUAV_TA.viz`) | Vector PDF/SVG, PNG, MP4/GIF | Figures and supplementary animations; draws any information picture |
| 3D web viewer (`frontend/` + `server/api.py`) | Interactive browser playback | Exploring an episode, demos ([frontend/README](../frontend/README.md)) |

## Record → render

```bash
python -m mUAV_TA.viz record   --case WPS_attn --method Team-Hungarian --replan S20+E+D \
                               --idle patrol --seed 1 --out trace.json
python -m mUAV_TA.viz snapshot trace.json --t 60 --views global,team,local:R1_agent0 --out fig.pdf
python -m mUAV_TA.viz animate  trace.json --views global,team,local:R1_agent0 --fps 8 --out ep.mp4
```

From Python:

```python
from mUAV_TA.viz import record, snapshot_figure, draw_frame, draw_timeline
row, trace = record("WPS_attn", "Team-Hungarian", "S20+E+D", "patrol", seed=1)
fig = snapshot_figure(trace, t=60, views=["global", "team", "local:R1_agent0"])   # 2x2 with timeline
fig.savefig("fig.pdf")
```

You can also attach the recorder to any harness run with
`run_episode(..., trace=EpisodeRecorder())`, and compose custom layouts with
`draw_frame(ax, trace, i, view)` and `draw_timeline(ax, trace, views, t_mark)`.

### Views

| View | Shows as known |
|---|---|
| `global` | Every open task (ground truth) |
| `team` | The union of the UAVs' known-task sets |
| `local:<uav name>` | One UAV's own set; the UAV is circled and its sensing footprint outlined |

Tasks absent from the view's picture are drawn with a dashed, empty frame. Own-force positions
are always drawn.

### Symbology

The renderer follows APP-6 / MIL-STD-2525 frame conventions. Shape carries identity; colour is
the standard light fill.

| Symbol | Meaning |
|---|---|
| Friendly air (dome), letter F or R | Fighter or reconnaissance UAV; a cross marks a lost UAV |
| Hostile air (half diamond) | Threat (intercept task); a red arrow points to the UAV it pursues |
| Hostile ground (diamond) | Attack pop-up |
| Unknown ground (quatrefoil) | Reconnaissance pop-up |
| Friendly ground (rectangle, B) | Base |
| Ring around a task | Window clock: the dark arc is the share of the window left |
| ✓ / ✗ | Task just closed on time / missed |
| Faint line / dark line | Last 10 steps of track / current assignment |

Map furniture: west/east front labels, threat axes (entry sectors) and a scale bar. Panels are
sized for IEEE double-column width (7.16 in). Fonts are Times-like serif when available and
are embedded as TrueType (`pdf.fonttype 42`).

### Trace schema (version 1)

`EpisodeRecorder.to_dict()` and `trace.json` contain:

```
{"version": 1, "meta": {case, method, replan, idle, seed, sense_radius, threat_delay, horizon, window, n_on_time, ...},
 "area": [W, H], "bases": [[x, y]],
 "frames": [{"t", "replan",
             "agents": [{"name", "type", "x", "y", "alive", "target"}],
             "tasks":  [{"id", "type", "x", "y", "open", "t0", "deadline", "req", "pursuing"}],
             "known":  {agent_name: [task ids]} | null}],
 "outcomes": {task_id: {"t", "on_time"}}}
```

The trace is plain JSON, so other tools can consume it.

## 3D web viewer

```bash
python -m mUAV_TA.viz.webreplay --case WPS_attn --method Team-Hungarian --replan S20+E+D \
    --idle patrol --seed 1 --out results/replay.json
python server/api.py            # serves results/replay.json (or $UAV_REPLAY_PATH) on :8000
cd frontend && npm install && npm run dev
```

The replay format (`metadata`, `events`, `frames` with `agents`, `tasks`, `threats`,
`decision`, `metrics`) is written by `mUAV_TA/viz/webreplay.py`.
