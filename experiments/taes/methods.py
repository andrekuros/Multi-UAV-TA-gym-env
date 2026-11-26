"""Allocator registry for the TAES study.

Every method is a callable ``plan(env, events) -> list[(agent_name, task)]`` that is
invoked only when the shared ReplanPolicy fires, so cadence is identical across
methods. Information models:

    Local-*   per-UAV visibility mask K_{a,t} (env.agent_visibility_map())
    Team-*    union of all UAVs' knowledge (a C2 node that fuses every detection)
    Global-*  no mask (full information; a myopic heuristic, NOT an upper bound)

``-Feas`` variants additionally drop edges a UAV cannot complete before the task's
hard deadline (straight-line ETA at max speed + task duration).
"""
from __future__ import annotations

import math
import os
from typing import Callable, Dict, Optional, Set

import numpy as np

from experiments.env_factory import _open_tasks
from TaskAllocation.OptimizationBased.HungarianAllocator import HungarianAllocator


# ---------------------------------------------------------------- information
def visibility(env, info_model: str) -> Optional[Dict[str, Set[int]]]:
    vis = env.agent_visibility_map()
    if info_model == "global" or vis is None:
        return None
    if info_model == "team":
        union: Set[int] = set()
        for ids in vis.values():
            union |= ids
        return {name: set(union) for name in vis}
    return vis  # "local"


def eta_steps(agent, task) -> float:
    reach = float(agent.engage_range) if getattr(task, "type", None) == "Int" else 0.0
    dist = max(float(np.linalg.norm(agent.position - task.position)) - reach, 0.0)
    travel = math.ceil(dist / max(float(agent.max_speed), 1e-9))
    duration = 0.0 if getattr(task, "type", None) == "Int" else float(getattr(task, "task_duration", 0.0) or 0.0)
    return travel + duration


def feasible_mask(env, base: Optional[Dict[str, Set[int]]], tasks) -> Dict[str, Set[int]]:
    """Restrict each agent's edges to tasks it could finish before the hard deadline."""
    t = env.time_steps
    out: Dict[str, Set[int]] = {}
    for agent in env.get_live_agents():
        allowed = base.get(agent.name, set()) if base is not None else {tk.id for tk in tasks}
        keep = set()
        for task in tasks:
            if task.id not in allowed:
                continue
            dl = getattr(task, "hard_deadline", None)
            if dl is None or t + eta_steps(agent, task) <= dl:
                keep.add(task.id)
        out[agent.name] = keep
    return out


# ---------------------------------------------------------------- registry
def build_method(name: str, env, ckpt_dir: Optional[str] = None, seed: int = 0) -> Callable:
    """Return plan(env, events) for a freshly reset env. ``name`` grammar:
    <Info>-<Solver>[-Feas] with Info in {Local, Team, Global}."""
    parts = name.split("-")
    info = parts[0].lower()
    feas = parts[-1] == "Feas"
    solver = "-".join(parts[1:-1] if feas else parts[1:])
    if info not in ("local", "team", "global"):
        raise ValueError(f"unknown information model in {name!r}")

    hung = HungarianAllocator(replan_interval=10**9, max_coord=env.max_coord)

    def mask_for(tasks):
        m = visibility(env, info)
        return feasible_mask(env, m, tasks) if feas else m

    if solver == "Hungarian":
        def plan(env, events):
            tasks = _open_tasks(env)
            return hung.allocate_tasks(env.get_live_agents(), tasks, time_step=env.time_steps,
                                       events=events, force=True, agent_known_ids=mask_for(tasks))
        return plan

    if solver in ("CBBA", "PI"):
        if solver == "CBBA":
            from TaskAllocation.MarketBased.CBBA_Replan import CBBAReplan
            alloc = CBBAReplan(env.agents_obj, env.tasks, env.max_coord, seed=seed, replan_interval=10**9)
        else:
            from TaskAllocation.MarketBased.PerformanceImpact import PerformanceImpact
            alloc = PerformanceImpact(max_coord=env.max_coord, seed=seed, replan_interval=10**9)

        def plan(env, events):
            tasks = _open_tasks(env)
            return alloc.allocate_tasks(env.get_live_agents(), tasks, time_step=env.time_steps, events=events,
                                        force=True, agent_known_ids=mask_for(tasks), max_tasks_per_agent=1)
        return plan

    if solver == "UrgencyPair":
        if info != "local" or feas:
            raise ValueError("UrgencyPair is defined on the local mask only")
        from TaskAllocation.Hybrid.PairCostHybrid import UrgencyPair
        urg = UrgencyPair()

        def plan(env, events):
            result, _, _ = urg.plan(env, hung, events=events, force=True)
            return result
        return plan

    if solver in ("AttContextPair", "MLPContextPair", "GNNContextPair"):
        if info != "local" or feas:
            raise ValueError("ContextPair hybrids are defined on the local mask only")
        if ckpt_dir is None:
            raise ValueError(f"{name} needs --ckpt-dir")
        from TaskAllocation.Hybrid.ContextPairHybrid import ContextPairHybrid
        from TaskAllocation.Hybrid.GNNPairHybrid import GNNContextPairHybrid
        fname = {"AttContextPair": "policy_AttContextPairRaw_WPS_attn.pth",
                 "MLPContextPair": "policy_MLPContextPairRaw_WPS_attn.pth",
                 "GNNContextPair": "policy_GNNContextPairRawGnn_WPS_attn.pth"}[solver]
        net = GNNContextPairHybrid() if solver == "GNNContextPair" else ContextPairHybrid(use_attention=solver == "AttContextPair")
        net.load(os.path.join(ckpt_dir, fname))

        def plan(env, events):
            result, *_ = net.plan(env, hung, events=events, explore=False, force=True)
            return result
        return plan

    raise ValueError(f"unknown solver {solver!r} in {name!r}")
