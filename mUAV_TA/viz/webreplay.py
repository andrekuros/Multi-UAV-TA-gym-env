"""Replay JSON for the 3D web viewer (``frontend/`` + ``server/api.py``).

Runs one episode through the evaluation harness (any method, replanning policy and idle
posture) and writes the frame/event log the viewer plays back:

    python -m mUAV_TA.viz.webreplay --case WPS_attn --method Team-Hungarian \
        --replan S20+E+D --idle patrol --seed 1 --out results/replay.json
    UAV_REPLAY_PATH=results/replay.json python server/api.py

For publication figures use ``python -m mUAV_TA.viz`` instead (vector, information views).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mUAV_TA.eval.env_factory import _events
from mUAV_TA.eval.methods import build_method
from mUAV_TA.eval.replan import ReplanPolicy
from mUAV_TA.eval.run import _apply, make_env
from mUAV_TA.scenarios import CASE_SPECS


def _task_key(task: dict) -> tuple:
    # Attack/detect tasks can share numeric ids; type+id is unique in the log.
    return (task["type"], int(task["id"]))


def _event_record(event, time_step: int) -> dict:
    if isinstance(event, (list, tuple)):
        kind = str(event[0]) if event else "Unknown"
        detail = [str(value) for value in event[1:]]
    else:
        kind, detail = str(event), []
    return {"time": time_step, "type": kind, "detail": detail}


def _infer_events(previous: dict, current: dict) -> list[dict]:
    """Create reviewer-friendly events for state changes the env does not emit."""
    time_step = current["time"]
    inferred = []
    prev_agents = {agent["name"]: agent for agent in previous["agents"]}
    prev_tasks = {_task_key(task): task for task in previous["tasks"]}
    prev_threats = {threat["id"] for threat in previous["threats"]}

    for agent in current["agents"]:
        old = prev_agents.get(agent["name"])
        if old and old["state"] != -1 and agent["state"] == -1:
            inferred.append(
                {"time": time_step, "type": "Agent_Fail", "detail": [agent["name"]]}
            )

    for task in current["tasks"]:
        key = _task_key(task)
        old = prev_tasks.get(key)
        label = f"{task['type']}{task['id']}"
        if old is None:
            region = "left" if task["position"][0] < 600 else "right"
            inferred.append(
                {
                    "time": time_step,
                    "type": "Task_Arrival",
                    "detail": [label, region],
                }
            )
        elif old["status"] != 2 and task["status"] == 2:
            missed = task["deadline"] is not None and time_step > task["deadline"]
            inferred.append(
                {
                    "time": time_step,
                    "type": "Window_Missed" if missed else "Task_Completed",
                    "detail": [label],
                }
            )
        if old and old["known_by"] == 0 and task["known_by"] > 0:
            inferred.append(
                {
                    "time": time_step,
                    "type": "Task_Discovered",
                    "detail": [label, f"by {task['known_by']} UAV(s)"],
                }
            )

    for threat in current["threats"]:
        if threat["id"] not in prev_threats:
            inferred.append(
                {"time": time_step, "type": "Threat_Spawn", "detail": [str(threat["id"])]}
            )

    for name in current["decision"]["new_commits"]:
        inferred.append({"time": time_step, "type": "Agent_Commit", "detail": [name]})
    if current["decision"]["replanned"]:
        inferred.append({"time": time_step, "type": "Replan", "detail": []})
    return inferred


def _frame(env, events: list, replanned: bool, committed: list[str]) -> dict:
    visibility = env.agent_visibility_map()
    visibility = visibility or {
        agent.name: {task.id for task in env.tasks if task.id != 0}
        for agent in env.get_live_agents()
    }
    known_count = {}
    for known in visibility.values():
        for task_id in known:
            known_count[task_id] = known_count.get(task_id, 0) + 1

    agents = []
    for agent in env.agents_obj:
        task = agent.tasks[0] if agent.tasks else env.task_idle
        agents.append(
            {
                "id": int(agent.id),
                "name": agent.name,
                "type": agent.type,
                "position": [float(agent.position[0]), float(agent.position[1])],
                "state": int(agent.state),
                "task_id": int(task.id),
                "commit_until": int(getattr(agent, "commit_until", 0) or 0),
                "known_tasks": len(visibility.get(agent.name, set())),
            }
        )

    tasks = []
    for task in env.tasks:
        if task.id == 0:
            continue
        required = float(task.currentReqs[task.typeIdx])
        allocated = float(task.allocatedReqs[task.typeIdx])
        deadline = getattr(task, "hard_deadline", None)
        kind = getattr(task, "kind", None)
        prot = getattr(task, "protected_agent", None)
        n_assigned = len(getattr(task, "allocationDetails", {}) or {})
        tasks.append(
            {
                "id": int(task.id),
                "type": task.type,
                "kind": kind,
                "position": [float(task.position[0]), float(task.position[1])],
                "status": int(task.status),
                "created_at": int(getattr(task, "created_at", 0) or 0),
                "deadline": None if deadline is None else int(deadline),
                "required": required,
                "allocated": allocated,
                "known_by": int(known_count.get(task.id, 0)),
                "is_dynamic": deadline is not None,
                "is_escort": kind == "Escort",
                "required_agents": int(getattr(task, "required_agents", 0) or 0),
                "assigned_agents": int(n_assigned),
                "protected_agent": None if prot is None else str(prot.name),
                "protected_position": None
                if prot is None
                else [float(prot.position[0]), float(prot.position[1])],
            }
        )

    threats = [
        {
            "id": int(threat.id),
            "position": [float(threat.position[0]), float(threat.position[1])],
            "status": int(threat.status),
            "group": int(threat.threat_group),
            "threat_type": getattr(threat, "threat_type", None),
            "mission_target": None
            if getattr(threat, "mission_target_agent", None) is None
            else str(threat.mission_target_agent.name),
            "intercepting": None
            if getattr(threat, "intercepting_agent", None) is None
            else str(threat.intercepting_agent.name),
        }
        for threat in env.threats
    ]

    escort_cov = float(
        getattr(env, "escort_covered_steps", 0)
        / max(getattr(env, "escort_required_steps", 0), 1)
    )
    return {
        "time": int(env.time_steps),
        "agents": agents,
        "tasks": tasks,
        "threats": threats,
        "events": [_event_record(event, env.time_steps) for event in events],
        "decision": {"replanned": replanned, "new_commits": committed},
        "metrics": {
            "s_wps": float(env.compute_s_wps()),
            "s_esc": float(env.compute_s_esc()) if hasattr(env, "compute_s_esc") else float(env.compute_s_wps()),
            "on_time": int(env.n_on_time),
            "missed": int(env.n_missed_windows),
            "switches": int(env.n_task_switches),
            "distance": float(env.total_distance),
            "active_agents": sum(1 for agent in env.agents_obj if agent.state != -1),
            "open_tasks": sum(1 for task in env.tasks if task.id != 0 and task.status != 2),
            "escort_coverage": escort_cov,
            "recon_losses": int(getattr(env, "recon_losses", 0)),
            "protected_rec": int(getattr(env, "protected_rec_completed", 0)),
            "mutual_support": int(getattr(env, "mutual_support_engagements", 0)),
        },
    }


def generate(case: str, method: str, replan: str, idle: str, seed: int, output: Path) -> dict:
    env = make_env(case, idle, True)
    _, info = env.reset(seed=seed)
    plan = build_method(method, env, seed=seed)
    policy = ReplanPolicy(replan)
    cfg = env.config
    done = {agent: False for agent in env.agents}
    truncated = {agent: False for agent in env.agents}
    frames = [_frame(env, [], False, [])]
    event_log = []
    while not all(done.values()) and not all(truncated.values()):
        previous_events = _events(info)
        actions = {}
        replanned = policy.should_replan(env.time_steps, previous_events, env.agent_visibility_map())
        if replanned:
            actions = _apply(env, plan(env, previous_events))
        _, _, done, truncated, info = env.step(actions)
        events = _events(info)
        current = _frame(env, events, replanned, [])
        records = [_event_record(event, env.time_steps) for event in events]
        inferred = _infer_events(frames[-1], current)
        current["events"].extend(inferred)
        records.extend(inferred)
        event_log.extend(records)
        frames.append(current)
    replay = {
        "metadata": {
            "title": f"{case}: {CASE_SPECS[case].get('label', case)}",
            "scenario": case,
            "algorithm": f"{method} \u00b7 replan {replan} \u00b7 idle {idle}",
            "seed": seed,
            "max_time_steps": int(cfg.max_time_steps),
            "area": [float(env.area_width), float(env.area_height)],
            "dynamics": {
                "arrival_rate": float(cfg.arrival_rate),
                "fail_rate": float(cfg.fail_rate),
                "sense_radius": float(cfg.sense_radius),
                "threat_delay": int(cfg.threat_delay),
                "hard_windows": bool(cfg.hard_windows),
                "window_length": int(cfg.window_length),
                "burst_mode": bool(cfg.burst_mode),
                "burst_size": int(cfg.burst_size),
                "dual_region_bursts": bool(cfg.dual_region_bursts),
                "share_knowledge": bool(cfg.share_knowledge),
                "commit_horizon": int(cfg.commit_horizon),
                "reassign_penalty": float(cfg.reassign_penalty),
                "escort_enabled": bool(getattr(cfg, "escort_enabled", False)),
                "escort_radius": float(getattr(cfg, "escort_radius", 0.0) or 0.0),
            },
        },
        "events": event_log,
        "frames": frames,
        "final_metrics": frames[-1]["metrics"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(replay), encoding="utf-8")
    return replay


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m mUAV_TA.viz.webreplay")
    ap.add_argument("--case", default="WPS_attn", choices=sorted(CASE_SPECS))
    ap.add_argument("--method", default="Team-Hungarian")
    ap.add_argument("--replan", default="S20+E+D")
    ap.add_argument("--idle", default="patrol")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results/replay.json"))
    a = ap.parse_args(argv)
    r = generate(a.case, a.method, a.replan, a.idle, a.seed, a.out)
    m = r["final_metrics"]
    print(f"{a.out}: {len(r['frames'])} frames, on-time {m['on_time']}, missed {m['missed']}")


if __name__ == "__main__":
    main()
