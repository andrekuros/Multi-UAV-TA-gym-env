"""Paired statistics for TAES tables.

  python -m experiments.taes.stats experiments/results/taes/attn_main.csv \
      --baseline "Local-Hungarian|P20+E|rtb" --metric n_on_time

Prints, per (case, configuration): mean, paired mean difference vs baseline with a
percentile bootstrap 95% CI, and Holm-adjusted p-values (sign-flip permutation test)
over all contrasts in the file.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np


def paired_boot(d: np.ndarray, n_boot: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def signflip_p(d: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= obs).sum()) / (n_perm + 1))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj


def load(path):
    data = defaultdict(dict)  # (case, cfg) -> seed -> row
    with open(path) as fh:
        for r in csv.DictReader(fh):
            cfg = f"{r['method']}|{r['replan']}|{r['idle']}"
            k, d = int(r.get("retask") or 0), int(r.get("latency") or 0)
            if k or d:  # sensitivity runs: suffix keeps nominal keys unchanged
                cfg += f"|k{k}|d{d}"
            data[(r["case"], cfg)][int(r["seed"])] = r
    return data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--baseline", default="Local-Hungarian|P20+E|rtb")
    ap.add_argument("--metric", default="n_on_time")
    a = ap.parse_args(argv)
    data = load(a.csv)
    rows = []
    for (case, cfg), by_seed in sorted(data.items()):
        base = data.get((case, a.baseline))
        vals = np.array([float(r[a.metric]) for r in by_seed.values()])
        reps = np.mean([float(r["replans"]) for r in by_seed.values()])
        sw = np.mean([float(r["n_task_switches"]) for r in by_seed.values()])
        if base is None or cfg == a.baseline:
            rows.append((case, cfg, vals.mean(), reps, sw, None))
            continue
        common = sorted(set(by_seed) & set(base))
        d = np.array([float(by_seed[s][a.metric]) - float(base[s][a.metric]) for s in common])
        rows.append((case, cfg, vals.mean(), reps, sw, (*paired_boot(d), signflip_p(d))))
    ps = [r[5][3] for r in rows if r[5] is not None]
    adj = iter(holm(np.array(ps))) if ps else iter([])
    print(f"metric={a.metric}  baseline={a.baseline}")
    print(f"{'case':18s} {'method|replan|idle':42s} {'mean':>8s} {'replans':>8s} {'switch':>7s}  {'delta [95% CI]':>24s} {'p_holm':>7s}")
    for case, cfg, mean, reps, sw, c in rows:
        if c is None:
            print(f"{case:18s} {cfg:42s} {mean:8.2f} {reps:8.1f} {sw:7.1f}  {'(baseline)':>24s}")
        else:
            print(f"{case:18s} {cfg:42s} {mean:8.2f} {reps:8.1f} {sw:7.1f}  {c[0]:+7.2f} [{c[1]:+6.2f},{c[2]:+6.2f}] {next(adj):7.4f}")


if __name__ == "__main__":
    main()
