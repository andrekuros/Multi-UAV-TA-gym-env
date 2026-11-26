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
    "case", "method", "replan", "idle", "crn", "seed",
    "S_WPS", "n_on_time", "n_missed_windows", "n_windowed_tasks", "on_time_rate",
    "replans", "trig_period", "trig_event", "trig_discovery", "trig_always",
    "n_task_switches", "n_reallocations", "total_distance", "reserve_idle_fraction",
    "threats_intercepted", "losses", "decision_ms_mean", "decision_ms_max",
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


def run_episode(case: str, method: str, replan: str, idle: str, seed: int, crn: bool = True,
                ckpt_dir: str | None = None) -> dict:
    spec = CASE_SPECS[case]
    flags = dict(WPS_ENV_FLAGS)
    flags["capability_mask"] = False
    flags["saturate_mask"] = False
    cfg = make_config(spec, flags)
    cfg.multiple_tasks_per_agent = True
    cfg.separate_outcome_rng = bool(crn)
    cfg.idle_policy = idle
    env = MultiUAVEnv(cfg)
    _, info = env.reset(seed=seed)
    plan = build_method(method, env, ckpt_dir=ckpt_dir, seed=seed)
    policy = ReplanPolicy(replan)
    done = {a: False for a in env.agents}
    trunc = {a: False for a in env.agents}
    dms, latest = [], {}
    while not all(done.values()) and not all(trunc.values()):
        events = _events(info)
        actions = {}
        if policy.should_replan(env.time_steps, events, env.agent_visibility_map()):
            t0 = time.perf_counter()
            actions = _apply(env, plan(env, events))
            dms.append((time.perf_counter() - t0) * 1e3)
        _, _, done, trunc, info = env.step(actions)
        if (all(done.values()) or all(trunc.values())) and isinstance(info, dict) and "metrics" in info:
            latest = info["metrics"]
    m = latest or {}
    n_on, n_miss = int(env.n_on_time), int(env.n_missed_windows)
    return {
        "case": case, "method": method, "replan": replan, "idle": idle, "crn": int(bool(crn)), "seed": seed,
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
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    jobs = [
        (c, m, r, i, s, not a.no_crn, a.ckpt_dir)
        for c, m, r, i in itertools.product(a.cases.split(","), a.methods.split(","), a.replan.split(","), a.idle.split(","))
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
