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


# ---------------------------------------------------------------- clairvoyant oracle
def build_clairvoyant(env, script, lookahead: int = 30) -> Callable:
    """Clairvoyant planner benchmark (not a proof of optimality).

    Knows the seed's full scenario script (every future pop-up: spawn time, type, position),
    has full information about current tasks, drops deadline-infeasible edges, and sends
    UAVs that are idle after the current matching to the spawn points of upcoming pop-ups
    (one UAV per upcoming task, Hungarian on distance) so they are in place when they appear.
    """
    from scipy.optimize import linear_sum_assignment

    hung = HungarianAllocator(replan_interval=10**9, max_coord=env.max_coord)
    caps = env.sceneData.UavCapTable
    tidx = env.sceneData.TaskIndex
    W = int(getattr(env, "window_length", 22))

    def plan(env, events):
        t = env.time_steps
        tasks = _open_tasks(env)
        live = env.get_live_agents()
        res = hung.allocate_tasks(live, tasks, time_step=t, events=events, force=True,
                                  agent_known_ids=feasible_mask(env, None, tasks))
        assigned = {name for name, _ in (res or [])}
        free = []
        for a in live:
            if a.name in assigned:
                a._goto = None
            elif not a.tasks or a.tasks[0].id == 0:
                free.append(a)
            else:
                a._goto = None
        upcoming = [e for e in script if t < e["t"] <= t + lookahead]
        for a in free:
            a._goto = None
        if free and upcoming:
            cost = np.full((len(free), len(upcoming)), 1e6)
            for i, a in enumerate(free):
                for j, e in enumerate(upcoming):
                    if caps[a.type][tidx[e["type"]]] <= 0:
                        continue
                    pos = np.array([e["x"], e["y"]])
                    dist = float(np.linalg.norm(a.position - pos))
                    dur = 0 if e["type"] == "Int" else env.sceneData.getTaskDuration(e["type"])
                    if dist / float(a.max_speed) > (e["t"] - t) + W - dur:
                        continue
                    cost[i, j] = dist / env.max_coord
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    free[r]._goto = np.array([upcoming[c]["x"], upcoming[c]["y"]], dtype=float)
        return res

    return plan


# ---------------------------------------------------------------- MILP route replay
def build_route_replay(env, script, time_limit: float = 60.0) -> Callable:
    """Replay the offline-optimal routes of the MILP bound in the simulator.

    Each UAV pre-positions at the next pop-up on its route, takes it as soon as it spawns,
    and is re-assigned until the task completes (multi-pass). Static tasks are ignored.
    The resulting on-time count is an achievable clairvoyant value; the gap between it and
    the MILP bound measures how loose the relaxation is.
    """
    from TaskAllocation.OptimizationBased.wps_bound import build_instance, solve_bound

    inst = build_instance(env, script)
    ub = solve_bound(inst, time_limit=time_limit)                       # valid upper bound
    plan_sol = solve_bound(inst, time_limit=time_limit, conservative=True)  # executable routes
    routes = {name: list(seq) for name, seq in plan_sol["routes"].items()}
    pos = {e["id"]: np.array([e["x"], e["y"]], dtype=float) for e in script}
    env._milp_solution = {"bound": ub["bound"], "incumbent": plan_sol["incumbent"],
                          "secs": ub["secs"] + plan_sol["secs"]}

    def plan(env, events):
        by_id = {t.id: t for t in env.tasks}
        out = []
        for a in env.get_live_agents():
            seq = routes.get(a.name, [])
            while seq and seq[0] in by_id and by_id[seq[0]].status == 2:
                seq.pop(0)
            if not seq:
                a._goto = None
                continue
            tid = seq[0]
            task = by_id.get(tid)
            if task is None:
                a._goto = pos[tid]
                continue
            a._goto = None
            if not a.tasks or a.tasks[0].id != tid:
                out.append((a.name, task))
        return out

    return plan


# ---------------------------------------------------------------- registry
def build_method(name: str, env, ckpt_dir: Optional[str] = None, seed: int = 0, script=None) -> Callable:
    """Return plan(env, events) for a freshly reset env. ``name`` grammar:
    <Info>-<Solver>[-Feas] with Info in {Local, Team, Global}, or ``Oracle-Clairvoyant``
    (needs the seed's spawn script)."""
    if name == "Oracle-Clairvoyant":
        if script is None:
            raise ValueError("Oracle-Clairvoyant needs the scenario script")
        return build_clairvoyant(env, script)
    if name == "Oracle-MILPReplay":
        if script is None:
            raise ValueError("Oracle-MILPReplay needs the scenario script")
        return build_route_replay(env, script)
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
