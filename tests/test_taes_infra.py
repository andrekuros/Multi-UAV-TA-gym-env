"""Sanity checks for the TAES harness (run: python -m pytest tests -q).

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
from experiments.taes.replan import ReplanPolicy  # noqa: E402
from experiments.taes.run import run_episode  # noqa: E402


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
    from experiments.taes.run import make_env, record_script
    from TaskAllocation.OptimizationBased.wps_bound import build_instance, solve_bound
    for seed in range(3):
        r = run_episode("WPS_attn_det", "Oracle-MILPReplay", "A", "rtb", seed)
        assert r["n_on_time"] <= r["milp_bound"]
        env = make_env("WPS_attn_det", "rtb", True)
        env.reset(seed=seed)
        b = solve_bound(build_instance(env, record_script("WPS_attn_det", seed)))
        assert b["bound"] == r["milp_bound"]


def test_rolling_milp_below_bound():
    from experiments.taes.run import make_env, record_script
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
