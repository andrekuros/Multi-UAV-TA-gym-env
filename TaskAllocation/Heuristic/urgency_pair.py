"""Urgency-Pair: hand-designed cost shaping of the Hungarian assignment edges (no learning).

Each visible, capability-feasible agent-task edge receives the residual

    clip(0.5 * urgency + 0.3 * scarcity - 0.4 * distance / L, -0.35, 0.35)

where urgency = 1 - min((D_j - t) / 40, 1) for windowed tasks (0 otherwise), scarcity = one
minus the fraction of live UAVs that know the task, and L is the larger side of the area.
The residuals are passed to ``HungarianAllocator`` as ``edge_scores``.

Behaviour is identical to the 1.x ``TaskAllocation.Hybrid.PairCostHybrid.UrgencyPair``
(same task/agent truncation, masks and ordering), without the PyTorch dependency.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_MAX_TASKS = 32
DEFAULT_MAX_AGENTS = 16
SCORE_CLAMP = 0.35


def urgency(task, time_step: int) -> float:
    dl = getattr(task, "hard_deadline", None)
    if dl is None:
        return 0.0
    return 1.0 - min(max(dl - time_step, 0) / 40.0, 1.0)


def scarcity(task, vis, n_agents: int) -> float:
    if vis is None or n_agents <= 0:
        return 0.0
    n_know = sum(1 for s in vis.values() if task.id in s)
    return 1.0 - min(n_know / max(n_agents, 1), 1.0)


def _open_unfilled(env):
    return [t for t in env.tasks
            if t.id != 0 and t.status != 2 and t.allocatedReqs[t.typeIdx] < t.currentReqs[t.typeIdx]]


def edge_residuals(env, max_tasks: int = DEFAULT_MAX_TASKS,
                   max_agents: int = DEFAULT_MAX_AGENTS) -> Tuple[Dict, list, Optional[dict]]:
    """Return ({(agent_name, task_id): residual}, candidate tasks, visibility map)."""
    vis = env.agent_visibility_map()
    live = env.get_live_agents()
    n_agents = max(len(live), 1)
    tasks = _open_unfilled(env)[:max_tasks]
    max_coord = float(getattr(env, "max_coord", 1000.0) or 1000.0)
    edges: Dict[Tuple[str, int], float] = {}
    for a in live[:max_agents]:
        known = None if vis is None else vis.get(a.name, set())
        caps = getattr(a, "currentCap2Task", None)
        for t in tasks:
            if known is not None and t.id not in known:
                continue
            elig = getattr(t, "eligible_agent_types", None)
            if elig is not None:
                elig = {elig} if isinstance(elig, str) else set(elig)
                if getattr(a, "type", "") not in elig:
                    continue
            if caps is not None and len(caps) > getattr(t, "typeIdx", 0) and float(caps[t.typeIdx]) <= 0:
                continue
            dist = float(np.linalg.norm(a.position - t.position)) / max(max_coord, 1.0)
            score = 0.5 * urgency(t, env.time_steps) + 0.3 * scarcity(t, vis, n_agents) - 0.4 * dist
            edges[(a.name, int(t.id))] = float(np.float32(np.clip(score, -SCORE_CLAMP, SCORE_CLAMP)))
    return edges, tasks, vis


class UrgencyPair:
    """Hungarian matching with urgency/scarcity/distance edge residuals on the local picture."""

    def __init__(self, max_tasks: int = DEFAULT_MAX_TASKS, max_agents: int = DEFAULT_MAX_AGENTS):
        self.max_tasks = max_tasks
        self.max_agents = max_agents
        self.n_replans = 0

    def plan(self, env, hung, events=None, force: bool = True):
        edges, tasks, vis = edge_residuals(env, self.max_tasks, self.max_agents)
        result = hung.allocate_tasks(env.get_live_agents(), tasks, time_step=env.time_steps,
                                     events=events, force=force, agent_known_ids=vis,
                                     edge_scores=edges)
        if result:
            self.n_replans += 1
        return result, None, edges
