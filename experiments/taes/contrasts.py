"""Matched-condition contrasts: method A minus method B at the SAME replan policy and idle
posture, paired by seed (valid because of common random numbers).

  python -m experiments.taes.contrasts experiments/results/taes/attn_grid.csv --metric n_on_time
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from experiments.taes.stats import holm, load, paired_boot, signflip_p

DEFAULT_PAIRS = [
    ("Local-UrgencyPair", "Local-Hungarian"),
    ("Local-Hungarian-Feas", "Local-Hungarian"),
    ("Local-CBBA", "Local-Hungarian"),
    ("Local-PI", "Local-Hungarian"),
    ("Team-Hungarian", "Local-Hungarian"),
    ("Global-Hungarian", "Team-Hungarian"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--metric", default="n_on_time")
    ap.add_argument("--pairs", default=None, help="A:B,C:D (default: hybrids/market/info contrasts)")
    a = ap.parse_args(argv)
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",")] if a.pairs else DEFAULT_PAIRS
    data = load(a.csv)
    conds = defaultdict(set)
    for case, cfg in data:
        m, r, i = cfg.split("|")
        conds[case].add((r, i))
    out = []
    for case in sorted(conds):
        for (r, i) in sorted(conds[case]):
            for A, B in pairs:
                ka, kb = (case, f"{A}|{r}|{i}"), (case, f"{B}|{r}|{i}")
                if ka not in data or kb not in data:
                    continue
                common = sorted(set(data[ka]) & set(data[kb]))
                d = np.array([float(data[ka][s][a.metric]) - float(data[kb][s][a.metric]) for s in common])
                mean, lo, hi = paired_boot(d)
                out.append((case, r, i, f"{A} - {B}", mean, lo, hi, signflip_p(d), len(d)))
    adj = holm(np.array([o[7] for o in out])) if out else []
    print(f"metric={a.metric}  (Holm over {len(out)} contrasts)")
    print(f"{'case':14s} {'replan':9s} {'idle':7s} {'contrast':42s} {'delta':>7s} {'95% CI':>18s} {'p_holm':>7s}")
    for o, p in zip(out, adj):
        print(f"{o[0]:14s} {o[1]:9s} {o[2]:7s} {o[3]:42s} {o[4]:+7.2f} [{o[5]:+6.2f},{o[6]:+6.2f}] {p:7.4f}")


if __name__ == "__main__":
    main()
