"""Episode recorder: a JSON-serialisable per-step trace of a MultiUAVEnv episode.

The trace holds ground truth (all UAVs and tasks), each UAV's known-task set, current
assignments, window outcomes, and replan instants, so any information view (Global, Team,
Local of one UAV) can be rendered afterwards without re-running the simulation.

Usage::

    rec = EpisodeRecorder()
    run_episode(case, method, replan, idle, seed, trace=rec)   # experiments.taes.run
    rec.save("trace.json")

Schema (version 1)::

    {"version": 1, "meta": {...}, "area": [w, h], "bases": [[x, y], ...],
     "frames": [{"t": int, "replan": bool,
                 "agents": [{"name", "type", "x", "y", "alive", "target"}],
                 "tasks":  [{"id", "type", "x", "y", "open", "t0", "deadline", "req",
                             "pursuing"}],
                 "known":  {agent_name: [task ids]} | null}],
     "outcomes": {task_id: {"t": int, "on_time": bool}}}
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

FIGHTER_TYPES = ("F1", "F2")
RECON_TYPES = ("R1", "R2")


def _xy(p) -> List[float]:
    return [round(float(p[0]), 2), round(float(p[1]), 2)]


class EpisodeRecorder:
    """Collects frames from a running env. Attach with ``begin(env)`` after reset and call
    ``after_step(env, replanned)`` after each ``env.step``; ``run_episode(..., trace=rec)``
    does both."""

    def __init__(self, meta: Optional[Dict[str, Any]] = None):
        self.meta: Dict[str, Any] = dict(meta or {})
        self.frames: List[Dict[str, Any]] = []
        self.outcomes: Dict[int, Dict[str, Any]] = {}
        self.area: List[float] = [0.0, 0.0]
        self.bases: List[List[float]] = []
        self._env = None

    # -- attachment ---------------------------------------------------------------------------
    def begin(self, env) -> None:
        self._env = env
        self.area = [float(env.area_width), float(env.area_height)]
        self.bases = [_xy(b) for b in (getattr(env, "bases", None) or [])]
        self.meta.setdefault("sense_radius", float(getattr(env, "sense_radius", 0.0) or 0.0))
        self.meta.setdefault("threat_delay", int(getattr(env, "threat_delay", 0) or 0))
        self.meta.setdefault("horizon", int(getattr(env, "max_time_steps", 0) or 0))
        self.meta.setdefault("window", int(getattr(env, "window_length", 0) or 0))
        orig = env._wps_mark_window_outcome
        rec = self

        def hooked(task, success, _orig=orig):
            counted = getattr(task, "_wps_outcome_counted", False)
            _orig(task, success)
            if not counted and getattr(task, "_wps_outcome_counted", False):
                hd = getattr(task, "hard_deadline", None)
                rec.outcomes[int(task.id)] = {
                    "t": int(env.time_steps),
                    "on_time": bool(success and hd is not None and env.time_steps <= hd)}

        env._wps_mark_window_outcome = hooked
        self.frames.append(self._frame(env, replanned=False))

    def after_step(self, env, replanned: bool = False) -> None:
        self.frames.append(self._frame(env, replanned))

    # -- frame extraction ---------------------------------------------------------------------
    def _frame(self, env, replanned: bool) -> Dict[str, Any]:
        w, h = self.area
        agents = []
        for a in env.agents_obj:
            tgt = a.tasks[0].id if getattr(a, "tasks", None) else 0
            agents.append({"name": a.name, "type": a.type, "x": _xy(a.position)[0],
                           "y": _xy(a.position)[1], "alive": int(a.state) != -1,
                           "target": int(tgt)})
        tasks = []
        for t in env.tasks:
            x, y = float(t.position[0]), float(t.position[1])
            on_map = -1e-6 <= x <= w + 1e-6 and -1e-6 <= y <= h + 1e-6
            if not on_map and t.status != 2:
                continue  # threats parked off-map before they spawn
            win = getattr(t, "task_window", None)
            th = getattr(t, "relative_threat", None) if t.type == "Int" else None
            pursuing = getattr(getattr(th, "target_agent", None), "name", None)
            tasks.append({"pursuing": pursuing,"id": int(t.id), "type": t.type, "x": round(x, 2), "y": round(y, 2),
                          "open": int(t.status) != 2 and on_map,
                          "t0": int(win[0]) if win else int(getattr(t, "created_at", 0) or 0),
                          "deadline": None if getattr(t, "hard_deadline", None) is None
                          else int(t.hard_deadline),
                          "req": int(getattr(t, "required_agents", 1) or 1)})
        vis = env.agent_visibility_map()
        known = None if vis is None else {k: sorted(int(i) for i in v) for k, v in vis.items()}
        return {"t": int(env.time_steps), "replan": bool(replanned), "agents": agents,
                "tasks": tasks, "known": known}

    # -- io -----------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {"version": 1, "meta": self.meta, "area": self.area, "bases": self.bases,
                "frames": self.frames,
                "outcomes": {str(k): v for k, v in self.outcomes.items()}}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, separators=(",", ":"))


def load_trace(path: str) -> Dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    d["outcomes"] = {int(k): v for k, v in d.get("outcomes", {}).items()}
    return d


def record(case: str, method: str, replan: str, idle: str, seed: int, **kw) -> Dict[str, Any]:
    """Run one episode with the TAES harness and return (metrics row, trace dict)."""
    from experiments.taes.run import run_episode
    rec = EpisodeRecorder({"case": case, "method": method, "replan": replan, "idle": idle,
                           "seed": seed})
    row = run_episode(case, method, replan, idle, seed, trace=rec, **kw)
    rec.meta["n_on_time"] = row["n_on_time"]
    rec.meta["n_windowed_tasks"] = row["n_windowed_tasks"]
    trace = rec.to_dict()
    trace["outcomes"] = dict(rec.outcomes)
    return row, trace
