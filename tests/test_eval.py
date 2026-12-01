"""Sanity checks for the evaluation harness (run: pytest -q).

These are identities of the implementation, kept here rather than reported as results:
  * AWACS (R=0, d=0): the visibility map is None, so Local- and Global-Hungarian coincide.
  * Common random numbers: with separate_outcome_rng the scenario realisation (spawn time,
    type, position) is identical across methods for a given seed.
  * Replan-policy grammar and the legacy since-last semantics.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import pytest  # noqa: E402

import mUAV_TA.DroneEnv as D  # noqa: E402
from mUAV_TA.eval.replan import ReplanPolicy  # noqa: E402
from mUAV_TA.eval.run import run_episode  # noqa: E402


def test_replan_grammar():
    p = ReplanPolicy("P20+E+D")
    assert p.period == 20 and p.events and p.discovery and not p.always
    with pytest.raises(ValueError):
        ReplanPolicy("Q3")


def test_since_last_restarts_clock():
    p = ReplanPolicy("S20+E")
    fired = [t for t in range(60) if p.should_replan(t, [("New_Threat", 1)] if t == 7 else [], None)]
    assert fired == [0, 7, 27, 47]


def test_periodic_is_clock_aligned():
    p = ReplanPolicy("P20+E")
    fired = [t for t in range(60) if p.should_replan(t, [("New_Threat", 1)] if t == 7 else [], None)]
    assert fired == [0, 7, 20, 40]


def test_awacs_local_equals_global():
    for seed in range(3):
        a = run_episode("WPS_attn_AWACS", "Local-Hungarian", "S20+E", "rtb", seed)
        b = run_episode("WPS_attn_AWACS", "Global-Hungarian", "S20+E", "rtb", seed)
        assert a["S_WPS"] == b["S_WPS"]


def test_common_random_numbers(monkeypatch):
    spawns = {}
    orig = D.MultiUAVEnv._register_dynamic_task

    def reg(self, task):
        spawns.setdefault(self._tag, []).append(
            (self.time_steps, task.type, round(float(task.position[0]), 3), round(float(task.position[1]), 3)))
        return orig(self, task)

    monkeypatch.setattr(D.MultiUAVEnv, "_register_dynamic_task", reg)
    for seed in range(3):
        for method in ("Local-Hungarian", "Global-Hungarian"):
            monkeypatch.setattr(D.MultiUAVEnv, "_tag", f"{method}-{seed}", raising=False)
            run_episode("WPS_attn", method, "S20+E", "rtb", seed, crn=True)
        assert spawns[f"Local-Hungarian-{seed}"] == spawns[f"Global-Hungarian-{seed}"]


# Per-seed S_WPS of the ORIGINAL code (commit 7fb10c3, experiments/wps_eval.run_wps_episode).
LEGACY = {
    ("Local-Hungarian", "S20+E"): [-486.1061, -318.1038, -438.1136, -642.1015, -360.1024],
    ("Global-Hungarian", "S20+E"): [-150.1497, -108.1607, -150.13, -474.1181, -66.1161],
    ("Local-UrgencyPair", "P15+E"): [-612.104, -354.0991, -360.1139, -558.118, -276.0972],
}


def test_legacy_reproduction_exact():
    for (method, replan), ref in LEGACY.items():
        got = [round(run_episode("WPS_attn", method, replan, "rtb", s, crn=False, preserve=False)["S_WPS"], 4)
               for s in range(5)]
        assert got == ref, (method, got)


def test_milp_bound_dominates_replay():
    from mUAV_TA.eval.run import make_env, record_script
    from TaskAllocation.OptimizationBased.wps_bound import build_instance, solve_bound
    for seed in range(3):
        r = run_episode("WPS_attn_det", "Oracle-MILPReplay", "A", "rtb", seed)
        assert r["n_on_time"] <= r["milp_bound"]
        env = make_env("WPS_attn_det", "rtb", True)
        env.reset(seed=seed)
        b = solve_bound(build_instance(env, record_script("WPS_attn_det", seed)))
        assert b["bound"] == r["milp_bound"]


def test_rolling_milp_below_bound():
    from mUAV_TA.eval.run import make_env, record_script
    from TaskAllocation.OptimizationBased.wps_bound import build_instance, solve_bound
    for seed in range(3):
        r = run_episode("WPS_attn_det", "Global-RollingMILP", "S20+E+D", "patrol", seed)
        env = make_env("WPS_attn_det", "patrol", True)
        env.reset(seed=seed)
        b = solve_bound(build_instance(env, record_script("WPS_attn_det", seed)))
        assert r["rh_solves"] > 0 and r["n_on_time"] <= b["bound"]


def test_viz_recorder_and_render(tmp_path):
    from mUAV_TA.viz import record, snapshot_figure, known_set
    row, trace = record("WPS_attn", "Team-Hungarian", "S20+E+D", "patrol", 1)
    assert len(trace["frames"]) == 151
    assert sum(o["on_time"] for o in trace["outcomes"].values()) == row["n_on_time"]
    f = trace["frames"][60]
    team = known_set(f, "team")
    for name, ids in f["known"].items():          # local pictures are subsets of the team picture
        assert set(ids) <= team
    out = tmp_path / "snap.pdf"
    snapshot_figure(trace, 60, ["global", "team", "local:R1_agent0"], str(out))
    assert out.stat().st_size > 10_000


def test_fusion_latency_picture_is_lagged_union():
    from mUAV_TA.eval.run import make_env
    from mUAV_TA.eval.methods import visibility
    env = make_env("WPS_attn", "patrol", True, latency=3)
    env.reset(seed=2)
    for _ in range(70):
        env.step({})
        lag = visibility(env, "team")
        own = env.agent_visibility_map()
        now_union = set().union(*own.values())
        for name, ids in lag.items():
            assert own[name] <= ids <= now_union      # own detections current, others' delayed


def test_retask_stall_holds_position():
    import numpy as np
    from mUAV_TA.eval.run import make_env, _apply
    from mUAV_TA.eval.methods import build_method
    env = make_env("WPS_attn", "patrol", True, retask=4)
    _, info = env.reset(seed=4)
    plan = build_method("Team-Hungarian", env)
    stalled = held = 0
    for t in range(120):
        acts = _apply(env, plan(env, [])) if t % 3 == 0 else {}
        pos = {a.name: a.position.copy() for a in env.agents_obj}
        env.step(acts)
        for a in env.agents_obj:
            if a.state != -1 and getattr(a, "_stall_until", -1) > env.time_steps >= 1:
                stalled += 1
                held += int(np.allclose(a.position, pos[a.name]))
    assert stalled > 20 and held / stalled > 0.9


def test_cbba_time_aware_clock():
    from mUAV_TA.eval.run import make_env
    from TaskAllocation.MarketBased.CBBA import CBBA
    env = make_env("WPS_attn_det", "rtb", True)
    env.reset(seed=0)
    for _ in range(30):
        env.step({})
    c = CBBA(env.agents_obj, env.tasks, env.max_coord)
    a = env.get_live_agents()[0]
    c.time_origin = None
    legacy = c._start_time(a)
    c.time_origin = float(env.time_steps)
    assert c._start_time(a) >= env.time_steps >= legacy or c._start_time(a) == legacy


def test_cbba_independent_of_hash_seed():
    """CBBA must not depend on PYTHONHASHSEED (1.x iterated a set of string keys)."""
    import subprocess
    code = ("from mUAV_TA.eval.run import run_episode;"
            "print([run_episode('WPS_attn_det','Local-CBBA','A','rtb',s)['n_on_time'] for s in range(3)])")
    outs = set()
    for h in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=h, PYTHONPATH=ROOT)
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                text=True, check=True).stdout.strip().splitlines()[-1])
    assert len(outs) == 1


def test_urgency_pair_has_no_torch_dependency():
    import importlib, sys as _s
    importlib.import_module("TaskAllocation.Heuristic.urgency_pair")
    importlib.import_module("mUAV_TA.DroneEnv")
    assert "torch" not in _s.modules
