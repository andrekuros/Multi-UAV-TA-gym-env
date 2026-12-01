"""TAES figures from the per-episode CSVs.

  python -m experiments.taes.plot_taes

fig_taes_pareto     on-time completions vs replans/episode and vs reassignments/episode for
                    each information model x replan policy (WPS_attn, return-to-base idle).
fig_taes_contrasts  matched paired contrasts (same replan policy, idle posture and seeds):
                    allocator/shaping changes vs information changes.
fig_taes_bound      share of the exact MILP upper bound achieved on WPS_attn_det.
fig_taes_sweep      on-time vs sensing radius and vs team cueing delay, per info model and
                    replan policy (needs sweep_grid.csv).
"""
from __future__ import annotations

import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.taes.stats import load, paired_boot  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results", "taes")
FIG = os.path.join(ROOT, "paper", "figures")

# Validated categorical slots 1-3 (light surface); contrast <3:1 for 2-3 is relieved by
# distinct markers + direct labels + legend.
C = {"Local": "#257de0", "Team": "#f47230", "Global": "#00b894"}
MK = {"Local": "o", "Team": "s", "Global": "D"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
POLICIES = ["S20+E", "P15+E", "P5+E", "S20+E+D", "A"]
PLABEL = {"S20+E": "20-step", "P15+E": "15-step", "P5+E": "5-step", "S20+E+D": "20-step+disc.", "A": "every step"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def _mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def pareto(data, case="WPS_attn", idle="rtb"):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
    for ax, xkey, xlabel in ((axes[0], "replans", "Replans per episode"),
                             (axes[1], "n_task_switches", "Reassignments per episode")):
        for info in ("Local", "Team", "Global"):
            pts = []
            for p in POLICIES:
                rows = list(data.get((case, f"{info}-Hungarian|{p}|{idle}"), {}).values())
                if rows:
                    pts.append((_mean(rows, xkey), _mean(rows, "n_on_time"), p))
            if not pts:
                continue
            pts.sort()
            xs, ys, ps = zip(*pts)
            ax.plot(xs, ys, color=C[info], lw=1.2, alpha=0.5, zorder=1)
            ax.scatter(xs, ys, color=C[info], marker=MK[info], s=26, zorder=3,
                       edgecolor="white", linewidth=1.2, label=f"{info} picture")
            if info == "Local":
                off = {"S20+E": (5, -3), "P15+E": (5, -6), "P5+E": (6, -11), "S20+E+D": (-10, 6), "A": (-22, -11)}
                for x, y, p in pts:
                    ax.annotate(PLABEL[p], (x, y), xytext=off[p], textcoords="offset points",
                                fontsize=6.5, color=INK2)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("On-time completions per episode")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    return fig


def contrasts(data, case="WPS_attn", replan="S20+E+D", idle="rtb"):
    pairs = [
        ("Local-UrgencyPair", "Local-Hungarian", "Urgency-Pair shaping"),
        ("Local-Hungarian-Feas", "Local-Hungarian", "Deadline-feasibility mask"),
        ("Local-CBBA", "Local-Hungarian", "CBBA instead of Hungarian"),
        ("Local-PI", "Local-Hungarian", "PI instead of Hungarian"),
        ("Team-Hungarian", "Local-Hungarian", "Fused team picture"),
        ("Global-Hungarian", "Team-Hungarian", "Full information vs team picture"),
    ]
    rows = []
    for A, B, lab in pairs:
        a, b = data.get((case, f"{A}|{replan}|{idle}")), data.get((case, f"{B}|{replan}|{idle}"))
        if not a or not b:
            continue
        s = sorted(set(a) & set(b))
        d = np.array([float(a[k]["n_on_time"]) - float(b[k]["n_on_time"]) for k in s])
        rows.append((lab, *paired_boot(d)))
    # replan-policy contrast for reference, same info model
    a, b = data.get((case, f"Local-Hungarian|{replan}|{idle}")), data.get((case, f"Local-Hungarian|S20+E|{idle}"))
    if a and b and replan != "S20+E":
        s = sorted(set(a) & set(b))
        d = np.array([float(a[k]["n_on_time"]) - float(b[k]["n_on_time"]) for k in s])
        rows.insert(4, ("Discovery-triggered replanning", *paired_boot(d)))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m, lo, hi) in zip(y, rows):
        col = INK2 if lo <= 0 <= hi else INK
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
        ax.scatter([m], [yi], color=col, s=18, zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(f"{m:+.2f}", (hi, yi), xytext=(4, -2.5), textcoords="offset points", fontsize=6.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Paired change in on-time completions")
    ax.set_xlim(min(r[2] for r in rows) - 0.3, max(r[3] for r in rows) + 0.9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def sweep(data, idle="rtb"):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), sharey=True)
    panels = [
        (axes[0], [60, 90, 150, 250], "WPS_attn_COP_R{}", "Sensing radius (local sensing, no sharing)"),
        (axes[1], [0, 6, 12, 18], "WPS_attn_COP_cue_d{}", "Team cueing delay (steps, shared)"),
    ]
    # Global ignores the mask, so its discovery variant only adds replans: show it as one
    # 20-step reference line. Under shared cueing the Local and Team pictures coincide.
    for ax, xs, pat, xlabel in panels:
        infos = ("Local", "Team", "Global") if "_R" in pat else ("Local", "Global")
        for info in infos:
            pols = (("S20+E", "--"),) if info == "Global" else (("S20+E", "--"), ("S20+E+D", "-"))
            for pol, ls in pols:
                ys = []
                for x in xs:
                    rows = list(data.get((pat.format(x), f"{info}-Hungarian|{pol}|{idle}"), {}).values())
                    ys.append(_mean(rows, "n_on_time") if rows else np.nan)
                if np.all(np.isnan(ys)):
                    continue
                lab = "Global (reference)" if info == "Global" else (
                    f"{'Local = Team' if '_cue' in pat and info == 'Local' else info}, {PLABEL[pol]}")
                ax.plot(xs, ys, color=C[info], ls=ls, lw=1.4, marker=MK[info], ms=4,
                        markeredgecolor="white", label=lab)
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
    axes[0].set_ylabel("On-time completions per episode")
    axes[0].legend(loc="lower right", fontsize=6.5, ncol=1)
    axes[1].legend(loc="lower left", fontsize=6.5, ncol=1)
    fig.tight_layout()
    return fig


def gap_to_bound(det_grid, det_oracle, case="WPS_attn_det"):
    """Share of the per-seed MILP upper bound achieved (mean of n_on_time / bound)."""
    bound = {s: float(r["milp_bound"]) for s, r in det_oracle.get((case, "Oracle-MILPReplay|A|rtb"), {}).items()}
    if not bound:
        return None
    entries = [
        ("Local, 20-step", det_grid, "Local-Hungarian|S20+E|rtb", "Local"),
        ("Local, 20-step+disc., patrol", det_grid, "Local-Hungarian|S20+E+D|patrol", "Local"),
        ("Team, 20-step+disc., patrol", det_grid, "Team-Hungarian|S20+E+D|patrol", "Team"),
        ("Global, every step", det_grid, "Global-Hungarian|A|rtb", "Global"),
        ("Global, 20-step, patrol", det_grid, "Global-Hungarian|S20+E|patrol", "Global"),
        ("Global + deadline mask, every step", det_oracle, "Global-Hungarian-Feas|A|rtb", "Global"),
        ("Clairvoyant heuristic", det_oracle, "Oracle-Clairvoyant|A|rtb", None),
        ("MILP routes replayed", det_oracle, "Oracle-MILPReplay|A|rtb", None),
    ]
    rows = []
    for lab, src, key, info in entries:
        by = src.get((case, key))
        if not by:
            continue
        fr = np.array([float(by[k]["n_on_time"]) / bound[k] for k in by if k in bound and bound[k] > 0])
        m, lo, hi = paired_boot(fr)
        rows.append((lab, m, lo, hi, info))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m, lo, hi, info) in zip(y, rows):
        col = C.get(info, INK) if info else INK
        ax.barh(yi, m, height=0.6, color=col, alpha=0.9 if info else 0.75)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1)
        ax.annotate(f"{100 * m:.0f}%", (hi, yi), xytext=(3, -2.5), textcoords="offset points", fontsize=6.5, color=INK2)
    ax.axvline(1.0, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of MILP upper bound achieved")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def framework():
    """Single-column schematic of the evaluation pipeline and the bound branch."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    ax.set_xlim(0, 10.7)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#f4f4f4", ec=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=6.6, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=5.6, color=INK2)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK))

    box(0.2, 7.7, 4.4, 1.4, "Scenario + seed", "fleet, fronts, windows,\nattrition (CRN streams)")
    box(5.4, 7.7, 4.4, 1.4, "Simulator", "kinematics, service,\nthreat pursuit, spawn log")
    box(0.2, 5.5, 4.4, 1.5, "Information model", "Local $\\mathcal{K}_{a,t}$ / Team / Global\n(sense radius, cue delay)", fc="#e8f1fc")
    box(5.4, 5.5, 4.4, 1.5, "Replanning policy", "periodic / since-last /\nevent / discovery / every step", fc="#fde9df")
    box(0.2, 3.3, 4.4, 1.5, "Allocator", "Hungarian, CBBA, PI,\nshaping, deadline mask")
    box(5.4, 3.3, 4.4, 1.5, "Idle posture", "return to base / patrol;\nclairvoyant pre-positioning")
    box(0.2, 0.3, 4.4, 2.2, "Outcome", "on-time completions,\nmisses, replans,\nreassignments (CSV)", fc="#e3f6f1")
    box(5.4, 0.3, 4.4, 2.2, "Exact MILP bound", "static-pop-up variant;\nrelaxed orienteering w/\ntime windows; route replay", fc="#ececec")
    arrow(4.6, 8.4, 5.4, 8.4)
    arrow(7.6, 7.7, 7.6, 7.0)
    arrow(5.4, 6.25, 4.6, 6.25)
    arrow(2.4, 5.5, 2.4, 4.8)
    arrow(5.4, 4.05, 4.6, 4.05)
    arrow(2.4, 3.3, 2.4, 2.5)
    ax.plot([9.8, 10.2, 10.2], [8.4, 8.4, 1.4], color=INK, lw=0.8)
    arrow(10.2, 1.4, 9.8, 1.4)
    arrow(5.4, 1.4, 4.6, 1.4)
    ax.text(10.3, 5.0, "spawn script", fontsize=5.4, color=INK2, rotation=90, va="center", ha="left")
    fig.tight_layout(pad=0.1)
    return fig


SNAPSHOT = dict(case="WPS_attn", method="Team-Hungarian", replan="S20+E+D", idle="patrol",
                seed=1, t=60, views=("global", "team", "local:R1_agent0"))


def snapshot(cfg=SNAPSHOT):
    """Scenario snapshot: one recorded test episode drawn under the three information models."""
    from mUAV_TA.viz import record, snapshot_figure
    _, trace = record(cfg["case"], cfg["method"], cfg["replan"], cfg["idle"], cfg["seed"])
    return snapshot_figure(trace, cfg["t"], list(cfg["views"]))


def main():
    os.makedirs(FIG, exist_ok=True)
    snap = snapshot()
    snap.savefig(os.path.join(FIG, "fig_taes_snapshot.pdf"), bbox_inches="tight", pad_inches=0.02)
    snap.savefig(os.path.join(FIG, "fig_taes_snapshot.png"), dpi=300, bbox_inches="tight",
                 pad_inches=0.02)
    print("wrote fig_taes_snapshot")
    fw = framework()
    fw.savefig(os.path.join(FIG, "fig_taes_framework.pdf"), bbox_inches="tight")
    fw.savefig(os.path.join(FIG, "fig_taes_framework.png"), dpi=220, bbox_inches="tight")
    print("wrote fig_taes_framework")
    grid = load(os.path.join(RES, "attn_grid.csv"))
    for name, fig in (("fig_taes_pareto", pareto(grid)), ("fig_taes_contrasts", contrasts(grid))):
        fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
        print("wrote", name)
    dg, do = os.path.join(RES, "det_grid.csv"), os.path.join(RES, "det_oracle.csv")
    if os.path.exists(dg) and os.path.exists(do):
        fig = gap_to_bound(load(dg), load(do))
        if fig is not None:
            fig.savefig(os.path.join(FIG, "fig_taes_bound.pdf"), bbox_inches="tight")
            fig.savefig(os.path.join(FIG, "fig_taes_bound.png"), dpi=200, bbox_inches="tight")
            print("wrote fig_taes_bound")
    sp = os.path.join(RES, "sweep_grid.csv")
    if os.path.exists(sp):
        fig = sweep(load(sp))
        fig.savefig(os.path.join(FIG, "fig_taes_sweep.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG, "fig_taes_sweep.png"), dpi=200, bbox_inches="tight")
        print("wrote fig_taes_sweep")


if __name__ == "__main__":
    main()
