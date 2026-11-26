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
