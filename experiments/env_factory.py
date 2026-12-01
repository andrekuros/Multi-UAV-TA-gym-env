"""Lightweight env construction helpers (no RL-framework imports).

Shared by the legacy paper_eval harness and the TAES harness so evaluation does not
depend on tianshou being installed.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mUAV_TA.MultiDroneEnvUtils import agentEnvOptions


def make_config(spec: Dict[str, Any], env_flags: Dict[str, Any]) -> agentEnvOptions:
    return agentEnvOptions(
        render_speed=-1,
        simulation_frame_rate=0.01,
        max_time_steps=150,
        action_mode="TaskAssign",
        agents=dict(spec["agents"]),
        tasks=dict(spec["tasks"]),
        random_init_pos=False,
        num_obstacles=0,
        multiple_tasks_per_agent=False,
        multiple_agents_per_task=True,
        fail_rate=float(spec.get("fail_rate", 0.0)),
        threats_list=list(spec.get("threats_list") or []),
        fixed_seed=-1,
        early_terminate=bool(env_flags.get("early_terminate", True)),
        capability_mask=bool(env_flags.get("capability_mask", False)),
        saturate_mask=bool(env_flags.get("saturate_mask", False)),
        reward_weights=env_flags.get("reward_weights"),
        arrival_rate=float(spec.get("arrival_rate", 0.0)),
        include_time_windows=bool(env_flags.get("include_time_windows", False)),
        dynamic_idle_penalty=float(env_flags.get("dynamic_idle_penalty", 0.0)),
        sense_radius=float(spec.get("sense_radius", 0.0) or 0.0),
        threat_delay=int(spec.get("threat_delay", 0) or 0),
        hard_windows=bool(spec.get("hard_windows", False)),
        window_length=int(spec.get("window_length", 30) or 30),
        burst_mode=bool(spec.get("burst_mode", False)),
        burst_size=int(spec.get("burst_size", 3) or 3),
        miss_penalty=float(spec.get("miss_penalty", 25.0) or 0.0),
        on_time_bonus=float(spec.get("on_time_bonus", 10.0) or 0.0),
        dual_region_bursts=bool(spec.get("dual_region_bursts", False)),
        share_knowledge=bool(spec.get("share_knowledge", True)),
        commit_horizon=int(spec.get("commit_horizon", 0) or 0),
        reassign_penalty=float(spec.get("reassign_penalty", 0.0) or 0.0),
        escort_enabled=bool(spec.get("escort_enabled", False)),
        escort_radius=float(spec.get("escort_radius", 70.0) or 70.0),
        escort_requirement=float(spec.get("escort_requirement", 1.2) or 1.2),
        escort_intercept_radius=float(spec.get("escort_intercept_radius", 100.0) or 100.0),
        mutual_support_radius=float(spec.get("mutual_support_radius", 80.0) or 80.0),
        escort_agent_types=tuple(spec.get("escort_agent_types", ("F1", "F2")) or ("F1", "F2")),
    )


def _task_residual(task) -> float:
    if getattr(task, "kind", None) == "Escort" or float(getattr(task, "required_agents", 0) or 0) > 0:
        required = float(getattr(task, "required_agents", 1) or 1)
        allocated = len(getattr(task, "allocationDetails", {}) or {})
        return max(required - allocated, 0.0)
    return max(
        float(task.currentReqs[task.typeIdx] - task.allocatedReqs[task.typeIdx]),
        0.0,
    )


def _open_tasks(env):
    return [
        t
        for t in env.tasks
        if t.id != 0 and t.status != 2 and _task_residual(t) > 0
    ]


def _events(info) -> list:
    if isinstance(info, dict):
        return list(info.get("events") or [])
    return []
