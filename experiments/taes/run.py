"""TAES evaluation harness: method x replan policy x idle posture x case, per-episode CSV.

Example:
  python -m experiments.taes.run --cases WPS_attn \
      --methods Local-Hungarian,Local-UrgencyPair,Local-Hungarian-Feas,Team-Hungarian,Global-Hungarian \
      --replan P20+E,P15+E,P20+E+D --idle rtb,patrol --split test --n 200 \
      --out experiments/results/taes/attn_main.csv

All methods share the same ReplanPolicy instance type, the same seeds and (with --crn,
the default) the same scenario realisation per seed: engagement outcomes come from a
separate RNG stream, so threat spawns do not depend on what the allocator did.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from experiments.env_factory import make_config, _events  # noqa: E402
from experiments.paper_scenarios import CASE_SPECS, WPS_ENV_FLAGS  # noqa: E402
from experiments.taes.methods import build_method  # noqa: E402
from experiments.taes.replan import ReplanPolicy  # noqa: E402
from experiments.taes.seeds import seeds_for  # noqa: E402
from mUAV_TA.DroneEnv import MultiUAVEnv  # noqa: E402

FIELDS = [
    "case", "method", "replan", "idle", "crn", "preserve", "seed",
    "S_WPS", "n_on_time", "n_missed_windows", "n_windowed_tasks", "on_time_rate",
    "replans", "trig_period", "trig_event", "trig_discovery", "trig_always",
    "n_task_switches", "n_reallocations", "total_distance", "reserve_idle_fraction",
    "threats_intercepted", "losses", "decision_ms_mean", "decision_ms_max", "script_match",
    "milp_bound", "milp_incumbent", "milp_secs", "rh_solves", "rh_secs_mean", "rh_secs_max",
    "retask", "latency", "n_abandoned", "n_dropped_enroute",
]


def _apply(env, pairs):
    actions = {}
    for item in pairs or []:
        if not item:
            continue
        name, payload = item[0], item[1]
        tasks = payload if isinstance(payload, list) else [payload]
        for task in tasks:
            if env.last_tasks_info and task in env.last_tasks_info and name not in actions:
                actions[name] = env.last_tasks_info.index(task)
    return actions


def _commitments(env) -> dict:
    """UAV -> (task, in_service) for UAVs committed to an open real task before a replan."""
    out = {}
    for a in env.get_live_agents():
        tk = a.tasks[0] if a.tasks else None
        if tk is None or tk.id == 0 or tk.status == 2:
            continue
        serving = (a.state == 2 and tk.type in ("Rec", "Att") and a.task_start >= 0
                   and env.time_steps - a.task_start < float(tk.task_duration or 0))
        out[a.name] = (tk, serving, a.state == 1)
    return out


def _count_redirects(env, before, churn) -> None:
    """After the step that applied a replan: a UAV whose pre-replan task is still open but is no
    longer its commanded task was abandoned (if in service) or redirected (if en route)."""
    live = {a.name: a for a in env.get_live_agents()}
    for name, (tk, serving, enroute) in before.items():
        a = live.get(name)
        if a is None or tk.status == 2:
            continue
        cur = a.tasks[0] if a.tasks else None
        if cur is tk:
            continue
        if serving:
            churn["abandoned"] += 1
        elif enroute:
            churn["redirected"] += 1


def make_env(case: str, idle: str, crn: bool, preserve: bool = True, retask: int = 0,
             latency: int = 0) -> MultiUAVEnv:
    flags = dict(WPS_ENV_FLAGS)
    flags["capability_mask"] = False
    flags["saturate_mask"] = False
    cfg = make_config(CASE_SPECS[case], flags)
    cfg.multiple_tasks_per_agent = True
    cfg.separate_outcome_rng = bool(crn)
    cfg.idle_policy = idle
    cfg.preserve_progress = bool(preserve)
    cfg.retask_delay = int(retask)
    cfg.fusion_latency = int(latency)
    return MultiUAVEnv(cfg)


def record_script(case: str, seed: int, crn: bool = True, preserve: bool = True) -> list:
    """Scenario script for a seed: run a cheap reference policy and log every pop-up spawn.
    Under CRN the script does not depend on the policy (see tests/test_taes_infra.py)."""
    env = make_env(case, "rtb", crn, preserve)
    _, info = env.reset(seed=seed)
    plan = build_method("Global-Hungarian", env, seed=seed)
    pol = ReplanPolicy("S20+E")
    done = {a: False for a in env.agents}
    trunc = {a: False for a in env.agents}
    while not all(done.values()) and not all(trunc.values()):
        ev = _events(info)
        act = _apply(env, plan(env, ev)) if pol.should_replan(env.time_steps, ev, env.agent_visibility_map()) else {}
        _, _, done, trunc, info = env.step(act)
    return list(env.spawn_log)


def _script_key(log):
    return [(e["t"], e["type"], round(e["x"], 3), round(e["y"], 3)) for e in log]


def run_episode(case: str, method: str, replan: str, idle: str, seed: int, crn: bool = True,
                ckpt_dir: str | None = None, preserve: bool = True, trace=None,
                retask: int = 0, latency: int = 0) -> dict:
    """preserve=True (TAES default): a UAV released by an allocation reset and re-assigned the
    task it was servicing resumes it; preserve=False is the legacy restart-from-zero."""
    script = record_script(case, seed, crn, preserve) if method.startswith("Oracle") else None
    env = make_env(case, idle, crn, preserve, retask, latency)
    _, info = env.reset(seed=seed)
    if trace is not None:
        trace.begin(env)
    plan = build_method(method, env, ckpt_dir=ckpt_dir, seed=seed, script=script)
    policy = ReplanPolicy(replan)
    done = {a: False for a in env.agents}
    trunc = {a: False for a in env.agents}
    dms, latest = [], {}
    churn = {"abandoned": 0, "redirected": 0}
    while not all(done.values()) and not all(trunc.values()):
        events = _events(info)
        actions = {}
        replanned = policy.should_replan(env.time_steps, events, env.agent_visibility_map())
        before = _commitments(env) if replanned else None
        if replanned:
            t0 = time.perf_counter()
            actions = _apply(env, plan(env, events))
            dms.append((time.perf_counter() - t0) * 1e3)
        _, _, done, trunc, info = env.step(actions)
        if before:
            _count_redirects(env, before, churn)
        if trace is not None:
            trace.after_step(env, replanned)
        if (all(done.values()) or all(trunc.values())) and isinstance(info, dict) and "metrics" in info:
            latest = info["metrics"]
    m = latest or {}
    n_on, n_miss = int(env.n_on_time), int(env.n_missed_windows)
    return {
        "case": case, "method": method, "replan": replan, "idle": idle, "crn": int(bool(crn)), "preserve": int(bool(preserve)), "seed": seed,
        "S_WPS": float(m.get("S_WPS", env.compute_s_wps())),
        "n_on_time": n_on, "n_missed_windows": n_miss, "n_windowed_tasks": int(env.n_windowed_tasks),
        "on_time_rate": n_on / max(n_on + n_miss, 1),
        "replans": sum(policy.n_triggers.values()),
        "trig_period": policy.n_triggers["period"], "trig_event": policy.n_triggers["event"],
        "trig_discovery": policy.n_triggers["discovery"], "trig_always": policy.n_triggers["always"],
        "n_task_switches": int(getattr(env, "n_task_switches", 0)), "n_reallocations": int(env.n_reallocations),
        "total_distance": float(env.total_distance),
        "reserve_idle_fraction": float(m.get("reserve_idle_fraction", 0.0)),
        "threats_intercepted": int(getattr(env, "threats_intercepted", 0)),
        "losses": int(m.get("Losses", 0)),
        "decision_ms_mean": float(np.mean(dms)) if dms else 0.0,
        "decision_ms_max": float(np.max(dms)) if dms else 0.0,
        "script_match": -1 if script is None else int(_script_key(script) == _script_key(env.spawn_log)),
        "milp_bound": float(getattr(env, "_milp_solution", {}).get("bound", float("nan"))),
        "milp_incumbent": float(getattr(env, "_milp_solution", {}).get("incumbent", float("nan"))),
        "milp_secs": float(getattr(env, "_milp_solution", {}).get("secs", float("nan"))),
        "rh_solves": int(getattr(env, "_rh_stats", {}).get("solves", 0)),
        "rh_secs_mean": float(getattr(env, "_rh_stats", {}).get("secs", 0.0)) / max(getattr(env, "_rh_stats", {}).get("solves", 0), 1),
        "rh_secs_max": float(getattr(env, "_rh_stats", {}).get("max_secs", 0.0)),
        "retask": int(retask), "latency": int(latency),
        "n_abandoned": churn["abandoned"], "n_dropped_enroute": churn["redirected"],
    }


def _star(args):
    return run_episode(*args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--replan", default="P20+E")
    ap.add_argument("--idle", default="rtb")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--no-crn", action="store_true", help="legacy shared RNG for outcomes and spawns")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--legacy-reset", action="store_true",
                    help="legacy: re-assigning a released UAV restarts its service timer")
    ap.add_argument("--retask", default="0", help="comma list: steps a re-tasked UAV holds")
    ap.add_argument("--latency", default="0", help="comma list: team-picture fusion latency")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    jobs = [
        (c, m, r, i, s, not a.no_crn, a.ckpt_dir, not a.legacy_reset, None, int(k), int(d))
        for c, m, r, i, k, d in itertools.product(a.cases.split(","), a.methods.split(","),
                                                  a.replan.split(","), a.idle.split(","),
                                                  a.retask.split(","), a.latency.split(","))
        for s in seeds_for(a.split, a.n)
    ]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        with Pool(a.workers) as pool:
            for k, row in enumerate(pool.imap(_star, jobs, chunksize=4), 1):
                w.writerow(row)
                if k % 200 == 0:
                    print(f"{k}/{len(jobs)} episodes  {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {len(jobs)} episodes -> {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
