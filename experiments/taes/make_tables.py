"""Generate every number in the TAES manuscript from the per-episode CSVs.

  python -m experiments.taes.make_tables

Writes paper/tables/*.tex (tables) and paper/tables/numbers.tex (\\newcommand macros used
in the text), so the manuscript never contains hand-copied results.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

from experiments.taes.stats import holm, load, paired_boot, signflip_p

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "experiments", "results", "taes")
OUT = os.path.join(ROOT, "paper", "tables")

POL = OrderedDict([("S20+E", "20-step"), ("P15+E", "15-step"), ("P5+E", "5-step"),
                   ("S20+E+D", "20-step + disc."), ("A", "every step")])
MACROS: "OrderedDict[str, str]" = OrderedDict()


def mac(name: str, value: str) -> None:
    MACROS[name] = value


def vals(data, case, key, metric="n_on_time"):
    by = data.get((case, key))
    if not by:
        raise KeyError((case, key))
    return {s: float(r[metric]) for s, r in by.items()}


def mean(data, case, key, metric="n_on_time"):
    return float(np.mean(list(vals(data, case, key, metric).values())))


def diff(data, case, ka, kb, metric="n_on_time"):
    a, b = vals(data, case, ka, metric), vals(data, case, kb, metric)
    s = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in s])
    m, lo, hi = paired_boot(d)
    return m, lo, hi, signflip_p(d)


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def ci(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def write(name, body):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(body)
    print("wrote", name)


# --------------------------------------------------------------------- tables
def table_main(g):
    case = "WPS_attn"
    rows = []
    for info in ("Local", "Team", "Global"):
        for p, plab in POL.items():
            key_r, key_p = f"{info}-Hungarian|{p}|rtb", f"{info}-Hungarian|{p}|patrol"
            rows.append(f"{info if p == 'S20+E' else ''} & {plab} & {f2(mean(g, case, key_r))} & "
                        f"{f2(mean(g, case, key_p))} & {f1(mean(g, case, key_r, 'replans'))} & "
                        f"{f1(mean(g, case, key_r, 'n_task_switches'))} \\\\")
        if info != "Global":
            rows.append("\\midrule")
    body = r"""\begin{table}[t]
\centering
\caption{Multi-front scenario: Hungarian matching under three information models and five replanning
policies ($N{=}200$ test seeds; on-time completions per episode, out of %s windowed tasks on
average). Replans and reassignments are per episode with idle UAVs returning to base.}
\label{tab:main}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
Picture & Replanning & \multicolumn{2}{c}{On-time} & Replans & Reassign. \\
 & & RTB & Patrol & & \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (f1(mean(g, case, 'Local-Hungarian|S20+E|rtb', 'n_windowed_tasks')), "\n".join(rows))
    write("tab_main.tex", body)
    # macros
    mac("NBase", f2(mean(g, case, "Local-Hungarian|S20+E|rtb")))
    mac("NWindowed", f1(mean(g, case, "Local-Hungarian|S20+E|rtb", "n_windowed_tasks")))
    mac("NLocDisc", f2(mean(g, case, "Local-Hungarian|S20+E+D|rtb")))
    mac("NLocDiscPatrol", f2(mean(g, case, "Local-Hungarian|S20+E+D|patrol")))
    mac("NLocEvery", f2(mean(g, case, "Local-Hungarian|A|rtb")))
    mac("NLocFifteen", f2(mean(g, case, "Local-Hungarian|P15+E|rtb")))
    mac("NReplDisc", f1(mean(g, case, "Local-Hungarian|S20+E+D|rtb", "replans")))
    mac("NReplEvery", f1(mean(g, case, "Local-Hungarian|A|rtb", "replans")))
    mac("NSwDisc", f1(mean(g, case, "Local-Hungarian|S20+E+D|rtb", "n_task_switches")))
    mac("NSwEvery", f1(mean(g, case, "Local-Hungarian|A|rtb", "n_task_switches")))
    mac("NTeamDiscPatrol", f2(mean(g, case, "Team-Hungarian|S20+E+D|patrol")))
    mac("NGlobBase", f2(mean(g, case, "Global-Hungarian|S20+E|rtb")))
    mac("NGlobFive", f2(mean(g, case, "Global-Hungarian|P5+E|rtb")))
    m, lo, hi, _ = diff(g, case, "Local-Hungarian|S20+E+D|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DDisc", ci(m, lo, hi))
    m, lo, hi, _ = diff(g, case, "Local-Hungarian|S20+E+D|rtb", "Local-Hungarian|A|rtb")
    mac("DDiscVsEvery", ci(m, lo, hi))
    m, lo, hi, _ = diff(g, case, "Local-Hungarian|S20+E|patrol", "Local-Hungarian|S20+E|rtb")
    mac("DPatrol", ci(m, lo, hi))
    # cadence confound of the legacy harness: hybrid at 15-step vs baseline at 20-step since-last
    m, lo, hi, _ = diff(g, case, "Local-UrgencyPair|P15+E|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DConfounded", ci(m, lo, hi))
    m, lo, hi, _ = diff(g, case, "Local-UrgencyPair|P15+E|rtb", "Local-Hungarian|P15+E|rtb")
    mac("DMatchedFifteen", ci(m, lo, hi))
    m, lo, hi, _ = diff(g, case, "Local-Hungarian|P15+E|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DCadenceOnly", ci(m, lo, hi))


def table_contrasts(g):
    case = "WPS_attn"
    pairs = [("Local-UrgencyPair", "Local-Hungarian", "Urgency-Pair shaping"),
             ("Local-Hungarian-Feas", "Local-Hungarian", "Deadline-feasibility mask"),
             ("Local-CBBA", "Local-Hungarian", "CBBA (bundle 1)"),
             ("Local-PI", "Local-Hungarian", "Performance impact"),
             ("Team-Hungarian", "Local-Hungarian", "Team vs local picture"),
             ("Global-Hungarian", "Team-Hungarian", "Full vs team picture")]
    conds = [(p, i) for p in POL for i in ("rtb", "patrol")]
    res = {}
    for A, B, _ in pairs:
        for p, i in conds:
            res[(A, p, i)] = diff(g, case, f"{A}|{p}|{i}", f"{B}|{p}|{i}")
    keys = list(res)
    adj = dict(zip(keys, holm(np.array([res[k][3] for k in keys]))))
    show = [("S20+E", "rtb"), ("S20+E+D", "rtb"), ("S20+E+D", "patrol"), ("A", "rtb")]
    short = {"S20+E": "20", "S20+E+D": "20+D", "A": "1", "P15+E": "15", "P5+E": "5"}
    head = " & ".join(f"{short[p]}/{('R' if i == 'rtb' else 'P')}" for p, i in show)
    rows = []
    for A, B, lab in pairs:
        cells = []
        for p, i in show:
            m, lo, hi, _ = res[(A, p, i)]
            star = "$^{*}$" if adj[(A, p, i)] < 0.05 else ""
            cells.append(f"${m:+.2f}${star}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if A == "Local-PI":
            rows.append("\\midrule")
    n_sig_alloc = sum(1 for (A, p, i), v in res.items()
                      if A in ("Local-UrgencyPair", "Local-Hungarian-Feas", "Local-CBBA", "Local-PI")
                      and adj[(A, p, i)] < 0.05 and v[0] > 0)
    n_alloc = sum(1 for (A, p, i) in res if A in ("Local-UrgencyPair", "Local-Hungarian-Feas", "Local-CBBA", "Local-PI"))
    n_sig_neg = sum(1 for (A, p, i), v in res.items()
                    if A in ("Local-UrgencyPair", "Local-Hungarian-Feas", "Local-CBBA", "Local-PI")
                    and adj[(A, p, i)] < 0.05 and v[0] < 0)
    mac("NAllocContrasts", str(n_alloc))
    mac("NAllocSigPos", str(n_sig_alloc))
    mac("NAllocSigNeg", str(n_sig_neg))
    mac("NHolm", str(len(keys)))
    body = r"""\begin{table}[t]
\centering
\caption{Matched paired contrasts, multi-front scenario: change in on-time completions when only the
named factor changes (same replanning policy, idle posture and seeds; $N{=}200$). Columns: replanning
(20: 20-step; 20+D: with discovery; 1: every step) / posture (R: RTB; P: patrol). $^{*}$: Holm-adjusted
$p<0.05$ over all %s contrasts (%s replanning policies $\times$ 2 postures $\times$ 6 pairs).}
\label{tab:contrasts}
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lcccc}
\toprule
Change & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (len(keys), len(POL), head, "\n".join(rows))
    write("tab_contrasts.tex", body)
    for A, nm in (("Team-Hungarian", "DTeam"), ("Global-Hungarian", "DGlobTeam")):
        m, lo, hi, _ = res[(A, "S20+E+D", "rtb")]
        mac(nm, ci(m, lo, hi))


def table_bound(dg, do):
    case = "WPS_attn_det"
    rep = do[(case, "Oracle-MILPReplay|A|rtb")]
    bound = {s: float(r["milp_bound"]) for s, r in rep.items()}
    entries = [
        ("Local, 20-step, RTB", dg, "Local-Hungarian|S20+E|rtb"),
        ("Local, 20-step + disc., patrol", dg, "Local-Hungarian|S20+E+D|patrol"),
        ("Local, every step, patrol", dg, "Local-Hungarian|A|patrol"),
        ("Team, 20-step + disc., patrol", dg, "Team-Hungarian|S20+E+D|patrol"),
        ("Global, 20-step, RTB", dg, "Global-Hungarian|S20+E|rtb"),
        ("Global, every step, RTB", dg, "Global-Hungarian|A|rtb"),
        ("Global, 20-step, patrol", dg, "Global-Hungarian|S20+E|patrol"),
        ("Global + deadline mask, every step", do, "Global-Hungarian-Feas|A|rtb"),
        ("Clairvoyant heuristic", do, "Oracle-Clairvoyant|A|rtb"),
        ("MILP routes replayed", do, "Oracle-MILPReplay|A|rtb"),
    ]
    rows = []
    shares = {}
    for lab, src, key in entries:
        v = vals(src, case, key)
        fr = np.array([v[s] / bound[s] for s in v if bound.get(s, 0) > 0])
        m, lo, hi = paired_boot(fr)
        shares[key] = m
        rows.append(f"{lab} & {f2(np.mean(list(v.values())))} & {100 * m:.0f}\\% [{100 * lo:.0f}, {100 * hi:.0f}] \\\\")
    viol = sum(1 for s, r in rep.items() if float(r["n_on_time"]) > float(r["milp_bound"]))
    body = r"""\begin{table}[t]
\centering
\caption{Static-pop-up scenario: on-time completions and share of the exact MILP upper bound
(per-seed ratio, mean and 95\%% bootstrap CI; $N{=}200$). Mean bound %s of %s windowed tasks.}
\label{tab:bound}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\toprule
Policy & On-time & Share of bound \\
\midrule
%s
\midrule
MILP upper bound & %s & 100\%% \\
\bottomrule
\end{tabular}
\end{table}
""" % (f2(np.mean(list(bound.values()))), f1(np.mean([float(r["n_windowed_tasks"]) for r in rep.values()])),
       "\n".join(rows), f2(np.mean(list(bound.values()))))
    write("tab_bound.tex", body)
    mac("NBound", f2(np.mean(list(bound.values()))))
    mac("NDetWindowed", f1(np.mean([float(r["n_windowed_tasks"]) for r in rep.values()])))
    mac("NBoundSecsMax", f1(max(float(r["milp_secs"]) for r in rep.values())))
    mac("NBoundViol", str(viol))
    mac("NDetSeeds", str(len(rep)))
    for key, nm in (("Oracle-MILPReplay|A|rtb", "SReplay"), ("Oracle-Clairvoyant|A|rtb", "SClair"),
                    ("Global-Hungarian|S20+E|patrol", "SGlobBest"), ("Local-Hungarian|S20+E|rtb", "SLocBase"),
                    ("Team-Hungarian|S20+E+D|patrol", "STeamBest"), ("Local-Hungarian|S20+E+D|patrol", "SLocBest")):
        mac(nm, f"{100 * shares[key]:.0f}\\%")
    mac("NDetGlobTwenty", f2(mean(dg, case, "Global-Hungarian|S20+E|rtb")))
    mac("NDetGlobEvery", f2(mean(dg, case, "Global-Hungarian|A|rtb")))
    mac("NDetLocTwenty", f2(mean(dg, case, "Local-Hungarian|S20+E|rtb")))
    mac("NDetLocEvery", f2(mean(dg, case, "Local-Hungarian|A|rtb")))
    m, lo, hi, _ = diff(dg, case, "Local-Hungarian|S20+E+D|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DDetDisc", ci(m, lo, hi))
    m, lo, hi, _ = diff(dg, case, "Local-Hungarian|S20+E|patrol", "Local-Hungarian|S20+E|rtb")
    mac("DDetPatrol", ci(m, lo, hi))


def table_fleet(sw, ao):
    rows = []
    cases = [("WPS_attn", "12"), ("WPS_attn_OS18", "18"), ("WPS_attn_OS24", "24")]
    for info in ("Local", "Team", "Global"):
        cells = []
        for case, _ in cases:
            src = sw if case != "WPS_attn" else None
            c = "WPS_attn_COP_R90" if case == "WPS_attn" else case     # R90 cell == WPS_attn
            cells.append(f2(mean(sw, c, f"{info}-Hungarian|S20+E|rtb")))
        for case, _ in cases:
            c = "WPS_attn_COP_R90" if case == "WPS_attn" else case
            cells.append(f2(mean(sw, c, f"{info}-Hungarian|S20+E+D|patrol")))
        rows.append(f"{info} & " + " & ".join(cells) + " \\\\")
    body = r"""\begin{table}[t]
\centering
\caption{Fleet size at fixed mission load (multi-front scenario; on-time completions, $N{=}200$).
Legacy setting: 20-step replanning, idle UAVs return to base. Revised: replanning on discovery, idle UAVs patrol.}
\label{tab:fleet}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Legacy (20-step, RTB)} & \multicolumn{3}{c}{Revised (disc., patrol)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Picture & 12 & 18 & 24 & 12 & 18 & 24 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)
    write("tab_fleet.tex", body)
    mac("NFleetLocLegacyTwelve", f2(mean(sw, "WPS_attn_COP_R90", "Local-Hungarian|S20+E|rtb")))
    mac("NFleetLocLegacyTwentyFour", f2(mean(sw, "WPS_attn_OS24", "Local-Hungarian|S20+E|rtb")))
    mac("NFleetTeamRevTwelve", f2(mean(sw, "WPS_attn_COP_R90", "Team-Hungarian|S20+E+D|patrol")))
    mac("NFleetTeamRevTwentyFour", f2(mean(sw, "WPS_attn_OS24", "Team-Hungarian|S20+E+D|patrol")))
    # sweeps (text numbers)
    mac("NRsixtyLoc", f2(mean(sw, "WPS_attn_COP_R60", "Local-Hungarian|S20+E|rtb")))
    mac("NRtwofiftyLoc", f2(mean(sw, "WPS_attn_COP_R250", "Local-Hungarian|S20+E|rtb")))
    mac("NRtwofiftyLocDisc", f2(mean(sw, "WPS_attn_COP_R250", "Local-Hungarian|S20+E+D|rtb")))
    mac("NCueZero", f2(mean(sw, "WPS_attn_COP_cue_d0", "Local-Hungarian|S20+E|rtb")))
    mac("NCueEighteen", f2(mean(sw, "WPS_attn_COP_cue_d18", "Local-Hungarian|S20+E|rtb")))
    mac("NCueEighteenDisc", f2(mean(sw, "WPS_attn_COP_cue_d18", "Local-Hungarian|S20+E+D|rtb")))
    m, lo, hi, _ = diff(sw, "WPS_hard", "Local-Hungarian|S20+E+D|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DHardDisc", ci(m, lo, hi))
    mac("NHardGlob", f2(mean(sw, "WPS_hard", "Global-Hungarian|S20+E|rtb")))
    mac("NHardLoc", f2(mean(sw, "WPS_hard", "Local-Hungarian|S20+E|rtb")))
    # clairvoyance on WPS_attn
    mac("NAttnClair", f2(mean(ao, "WPS_attn", "Oracle-Clairvoyant|A|rtb")))
    mac("NAttnGlobFeas", f2(mean(ao, "WPS_attn", "Global-Hungarian-Feas|A|rtb")))


def table_rh(g, dg, do, rh):
    """Rolling-horizon routing vs Hungarian at matched information, replanning and posture."""
    conds = [(r, i) for r in ("S20+E", "S20+E+D") for i in ("rtb", "patrol")]
    cases = [("WPS_attn", g, "Multi-front"), ("WPS_attn_det", dg, "Static pop-ups")]
    res = {}
    for case, base, _ in cases:
        for info in ("Local", "Team", "Global"):
            for r, i in conds:
                a = {s: float(x["n_on_time"]) for s, x in rh[(case, f"{info}-RollingMILP|{r}|{i}")].items()}
                b = vals(base, case, f"{info}-Hungarian|{r}|{i}")
                common = sorted(set(a) & set(b))
                d = np.array([a[s] - b[s] for s in common])
                res[(case, info, r, i)] = (*paired_boot(d), signflip_p(d), np.mean([a[s] for s in common]),
                                           np.mean([b[s] for s in common]))
    keys = list(res)
    adj = dict(zip(keys, holm(np.array([res[k][3] for k in keys]))))
    bound = {s: float(x["milp_bound"]) for s, x in do[("WPS_attn_det", "Oracle-MILPReplay|A|rtb")].items()}
    rows = []
    show = ("S20+E+D", "patrol")
    for case, base, lab in cases:
        for info in ("Local", "Team", "Global"):
            m, lo, hi, p, mr, mh = res[(case, info, *show)]
            star = "$^{*}$" if adj[(case, info, *show)] < 0.05 else ""
            share = ""
            if case == "WPS_attn_det":
                v = rh[(case, f"{info}-RollingMILP|{show[0]}|{show[1]}")]
                share = f"{100 * np.mean([float(v[s]['n_on_time']) / bound[s] for s in v if bound.get(s, 0) > 0]):.0f}\\%"
            rows.append(f"{lab if info == 'Local' else ''} & {info} & {f2(mh)} & {f2(mr)} & "
                        f"${m:+.2f}$ [{lo:+.2f}, {hi:+.2f}]{star} & {share or '--'} \\\\")
        if case == "WPS_attn":
            rows.append("\\midrule")
    n_sig_pos = sum(1 for k in keys if adj[k] < 0.05 and res[k][0] > 0)
    n_sig_neg = sum(1 for k in keys if adj[k] < 0.05 and res[k][0] < 0)
    n_sig_pos_det = sum(1 for k in keys if k[0] == "WPS_attn_det" and adj[k] < 0.05 and res[k][0] > 0)
    n_det = sum(1 for k in keys if k[0] == "WPS_attn_det")
    mac("NRHContrasts", str(len(keys)))
    mac("NRHSigPos", str(n_sig_pos))
    mac("NRHSigNeg", str(n_sig_neg))
    mac("NRHSigPosDet", str(n_sig_pos_det))
    mac("NRHDetContrasts", str(n_det))
    for case, tag in (("WPS_attn", "Attn"), ("WPS_attn_det", "Det")):
        for info in ("Local", "Team", "Global"):
            m, lo, hi, *_ = res[(case, info, *show)]
            mac(f"DRH{tag}{info}", ci(m, lo, hi))
    det_d = [res[k][0] for k in keys if k[0] == "WPS_attn_det"]
    mac("NRHDetMin", f"{min(det_d):+.2f}")
    mac("NRHDetMax", f"{max(det_d):+.2f}")
    att_d = [res[k][0] for k in keys if k[0] == "WPS_attn"]
    mac("NRHAttnMin", f"{min(att_d):+.2f}")
    mac("NRHAttnMax", f"{max(att_d):+.2f}")
    mac("NRHSigPosAttn", str(n_sig_pos - n_sig_pos_det))
    mac("NRHAttnContrasts", str(len(keys) - n_det))
    m, lo, hi, *_ = res[("WPS_attn", "Global", "S20+E", "patrol")]
    mac("DRHAttnGlobalTwentyPatrol", ci(m, lo, hi))
    sw_rh = np.mean([float(x["n_task_switches"]) for x in rh[("WPS_attn_det", "Global-RollingMILP|S20+E+D|patrol")].values()])
    sw_h = np.mean([float(x["n_task_switches"]) for x in dg[("WPS_attn_det", "Global-Hungarian|S20+E+D|patrol")].values()])
    mac("NRHSwDet", f1(sw_rh))
    mac("NHSwDet", f1(sw_h))
    # best rolling-horizon share of bound and its absolute value
    best = max(((info, r, i) for info in ("Local", "Team", "Global") for r, i in conds),
               key=lambda c: np.mean([float(x["n_on_time"]) for x in rh[("WPS_attn_det", f"{c[0]}-RollingMILP|{c[1]}|{c[2]}")].values()]))
    v = rh[("WPS_attn_det", f"{best[0]}-RollingMILP|{best[1]}|{best[2]}")]
    mac("SRHBest", f"{100 * np.mean([float(v[s]['n_on_time']) / bound[s] for s in v if bound.get(s, 0) > 0]):.0f}\\%")
    mac("NRHBestDet", f2(np.mean([float(x["n_on_time"]) for x in v.values()])))
    mac("NRHBestDetCfg", f"{best[0]}, {POL[best[1]]}, {'patrol' if best[2] == 'patrol' else 'RTB'}")
    allrows = [x for by in rh.values() for x in by.values()]
    mac("NRHSolveMean", f"{1e3 * np.mean([float(x['rh_secs_mean']) for x in allrows]):.0f}")
    mac("NRHSolveMax", f"{max(float(x['rh_secs_max']) for x in allrows):.1f}")
    mac("NRHSolves", f1(np.mean([float(x['rh_solves']) for x in allrows])))
    body = r"""\begin{table}[t]
\centering
\caption{Rolling-horizon routing (RH) versus Hungarian matching at matched information model,
replanning (20-step + discovery) and posture (patrol); $N{=}200$, paired by seed. $^{*}$: Holm-adjusted $p<0.05$
over %d contrasts (2 scenarios $\times$ 3 pictures $\times$ 2 replanning policies $\times$ 2 postures).
Last column: RH share of the exact bound.}
\label{tab:rh}
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{llcccc}
\toprule
Scenario & Picture & Hung. & RH & $\Delta$ [95\%% CI] & Bound \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (len(keys), "\n".join(rows))
    write("tab_rh.tex", body)


WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four"}


def table_sens(rk, rl):
    """Robustness of the lever ranking to a re-tasking stall (k steps) and team fusion latency."""
    C = "WPS_attn"

    def key(m, r, i, k=0, d=0):
        return f"{m}|{r}|{i}" + (f"|k{k}|d{d}" if (k or d) else "")

    def src(k, d):
        return rl if d else rk

    conds = [("nominal", 0, 0)] + [(f"$k{{=}}{k}$", k, 0) for k in (1, 2, 4)] + \
            [(f"$d{{=}}{d}$", 0, d) for d in (1, 2, 4)]
    cols = []
    res = {}
    for lab, k, d in conds:
        row = {}
        # discovery trigger (RTB), local and team picture
        if not d:
            a = vals(rk, C, key("Local-Hungarian", "S20+E+D", "rtb", k))
            b = vals(rk, C, key("Local-Hungarian", "S20+E", "rtb", k))
            row["discL"] = (a, b)
        a = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "rtb", k, d))
        b = vals(src(k, d), C, key("Team-Hungarian", "S20+E", "rtb", k, d))
        row["discT"] = (a, b)
        # team vs local picture (discovery, RTB); local is unaffected by fusion latency
        a = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "rtb", k, d))
        b = vals(rk, C, key("Local-Hungarian", "S20+E+D", "rtb", k))
        row["team"] = (a, b)
        # patrol vs RTB (team, discovery)
        a = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "patrol", k, d))
        b = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "rtb", k, d))
        row["patrol"] = (a, b)
        lvl = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "patrol", k, d))
        rs = vals(src(k, d), C, key("Team-Hungarian", "S20+E+D", "patrol", k, d), "n_task_switches")
        row["_lvl"] = (np.mean(list(lvl.values())), np.mean(list(rs.values())))
        for c, v in row.items():
            if c.startswith("_"):
                continue
            a, b = v
            sd = sorted(set(a) & set(b))
            dd = np.array([a[x] - b[x] for x in sd])
            res[(lab, c)] = (*paired_boot(dd), signflip_p(dd))
        cols.append((lab, k, d, row["_lvl"]))
    keys = list(res)
    adj = dict(zip(keys, holm(np.array([res[x][3] for x in keys]))))
    lines = []
    for lab, k, d, (lvl, sw) in cols:
        cells = []
        for c in ("discL", "discT", "team", "patrol"):
            if (lab, c) not in res:
                cells.append("--")
                continue
            m, lo, hi, _ = res[(lab, c)]
            cells.append(f"${m:+.2f}$" + ("$^{*}$" if adj[(lab, c)] < 0.05 else r"$^{\phantom{*}}$"))
        lines.append(f"{lab} & " + " & ".join(cells) + f" & {f2(lvl)} & {f1(sw)} \\\\")
        if lab == "nominal" or lab == "$k{=}4$":
            lines.append("\\midrule")
    n_sig = sum(1 for x in keys if adj[x] < 0.05 and res[x][0] > 0)
    n_neg = sum(1 for x in keys if adj[x] < 0.05 and res[x][0] < 0)
    mac("NSensContrasts", str(len(keys)))
    mac("NSensSigPos", str(n_sig))
    mac("NSensSigNeg", str(n_neg))
    for c, tag in (("discL", "DiscL"), ("discT", "DiscT"), ("team", "Team"), ("patrol", "Patrol")):
        ms = [res[(lab, c)][0] for lab, *_ in cols if (lab, c) in res]
        mac(f"NSens{tag}Min", f"{min(ms):+.2f}")
        mac(f"NSens{tag}Max", f"{max(ms):+.2f}")
    for lab, k, d in conds:
        tag = "Nom" if lab == "nominal" else (f"K{WORD[k]}" if k else f"D{WORD[d]}")
        for c, t2 in (("discL", "DiscL"), ("discT", "DiscT"), ("team", "Team"), ("patrol", "Patrol")):
            if (lab, c) in res:
                m, lo, hi, _ = res[(lab, c)]
                mac(f"DSens{t2}{tag}", ci(m, lo, hi))
    for lab, k, d, (lvl, sw) in cols:
        tag = "Nom" if lab == "nominal" else (f"K{WORD[k]}" if k else f"D{WORD[d]}")
        mac(f"NSensLvl{tag}", f2(lvl))
        mac(f"NSensSw{tag}", f1(sw))
    body = r"""\begin{table}[t]
\centering
\caption{Robustness of the levers (multi-front, $N{=}200$, paired by seed): on-time difference for
the discovery trigger (20-step + disc.\ vs 20-step, RTB) under the local and team pictures, the team
vs the local picture (20-step + disc., RTB), and patrol vs RTB (team, 20-step + disc.), when a
re-tasked UAV holds position for $k$ steps or the team picture lags by $d$ steps. Last columns:
on-time and reassignments per episode for team, 20-step + disc., patrol. $^{*}$: Holm-adjusted
$p<0.05$ over %d contrasts.}
\label{tab:sens}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Discovery} & Team vs & Patrol vs & On- & Re- \\
Condition & Local & Team & local & RTB & time & assign. \\
\midrule
__ROWS__
\bottomrule
\end{tabular}
\end{table}
"""
    body = body.replace("%d contrasts", f"{len(keys)} contrasts").replace("__ROWS__", "\n".join(lines))
    write("tab_sens.tex", body)


def table_cbba(g, dg, cb):
    """Time-extended CBBA (bundles of 1-3, clock-correct arrival times) vs Hungarian matching."""
    conds = [(r, i) for r in ("S20+E", "S20+E+D") for i in ("rtb", "patrol")]
    cases = [("WPS_attn", g, "Multi-front"), ("WPS_attn_det", dg, "Static pop-ups")]
    res = {}
    for case, base, _ in cases:
        for info in ("Local", "Team", "Global"):
            for L in (1, 2, 3):
                for r, i in conds:
                    a = {s_: float(x["n_on_time"]) for s_, x in cb[(case, f"{info}-CBBA-L{L}|{r}|{i}")].items()}
                    b = vals(base, case, f"{info}-Hungarian|{r}|{i}")
                    common = sorted(set(a) & set(b))
                    d = np.array([a[x] - b[x] for x in common])
                    res[(case, info, L, r, i)] = (*paired_boot(d), signflip_p(d),
                                                  float(np.mean([a[x] for x in common])),
                                                  float(np.mean([b[x] for x in common])))
    keys = list(res)
    adj = dict(zip(keys, holm(np.array([res[k][3] for k in keys]))))
    show = ("S20+E+D", "patrol")
    rows = []
    for case, base, lab in cases:
        for info in ("Local", "Team", "Global"):
            cells = []
            for L in (1, 2, 3):
                m, lo, hi, p, mc, mh = res[(case, info, L, *show)]
                mark = ""
                if adj[(case, info, L, *show)] < 0.05:
                    mark = "$^{+}$" if m > 0 else "$^{-}$"
                cells.append(f"{f2(mc)}{mark}")
            mh = res[(case, info, 1, *show)][5]
            rows.append(f"{lab if info == 'Local' else ''} & {info} & {f2(mh)} & " + " & ".join(cells) + r" \\")
        if case == "WPS_attn":
            rows.append(r"\midrule")
    pos = sum(1 for k in keys if adj[k] < 0.05 and res[k][0] > 0)
    neg = sum(1 for k in keys if adj[k] < 0.05 and res[k][0] < 0)
    mac("NCbbaContrasts", str(len(keys)))
    mac("NCbbaSigPos", str(pos))
    mac("NCbbaSigNeg", str(neg))
    best = max(keys, key=lambda k: res[k][0])
    mac("DCbbaBest", ci(*res[best][:3]))
    mac("NCbbaBestCfg", f"{best[1]}, bundle {best[2]}, {POL[best[3]]}, "
        f"{'patrol' if best[4] == 'patrol' else 'RTB'}, "
        f"{'static pop-ups' if best[0] == 'WPS_attn_det' else 'multi-front'}")
    # does a longer bundle help CBBA itself? L3 vs L1 at matched conditions
    d31 = []
    for case, _, _ in cases:
        for info in ("Local", "Team", "Global"):
            for r, i in conds:
                a = {s_: float(x["n_on_time"]) for s_, x in cb[(case, f"{info}-CBBA-L3|{r}|{i}")].items()}
                b = {s_: float(x["n_on_time"]) for s_, x in cb[(case, f"{info}-CBBA-L1|{r}|{i}")].items()}
                d31.append(np.mean([a[x] - b[x] for x in sorted(set(a) & set(b))]))
    mac("NCbbaLThreeMinusOneMin", f"{min(d31):+.2f}")
    mac("NCbbaLThreeMinusOneMax", f"{max(d31):+.2f}")
    body = r"""\begin{table}[t]
\centering
\caption{Time-extended CBBA with bundles of $L$ tasks (clock-correct arrival times and deadline
test, first bundle element executed) versus Hungarian matching at matched information model,
replanning (20-step + disc.) and posture (patrol): on-time completions per episode, $N{=}200$.
$^{+}$/$^{-}$: significantly better/worse than Hungarian (Holm over __N__ contrasts: 2 scenarios
$\times$ 3 pictures $\times$ 3 bundle lengths $\times$ 2 replanning policies $\times$ 2 postures).}
\label{tab:cbba}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llcccc}
\toprule
Scenario & Picture & Hung. & $L{=}1$ & $L{=}2$ & $L{=}3$ \\
\midrule
__ROWS__
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_cbba.tex", body.replace("__N__", str(len(keys))).replace("__ROWS__", "\n".join(rows)))


def churn_numbers(ch):
    """Mechanism of the every-step penalty on static pop-ups: commitments broken at replans."""
    C = "WPS_attn_det"
    for idle, it in (("rtb", "Rtb"), ("patrol", "Pat")):
        for rp, tag in (("S20+E", "Twenty"), ("S10+E", "Ten"), ("S5+E", "Five"), ("S2+E", "Two"),
                        ("A", "Every")):
            k = f"Global-Hungarian|{rp}|{idle}"
            mac(f"NCh{tag}{it}On", f2(mean(ch, C, k)))
            mac(f"NCh{tag}{it}Rep", f1(mean(ch, C, k, "replans")))
            mac(f"NCh{tag}{it}Sw", f1(mean(ch, C, k, "n_task_switches")))
            mac(f"NCh{tag}{it}Ab", f1(mean(ch, C, k, "n_abandoned")))
            mac(f"NCh{tag}{it}Re", f1(mean(ch, C, k, "n_dropped_enroute")))
    m, lo, hi, _ = diff(ch, C, "Global-Hungarian|A|rtb", "Global-Hungarian|S20+E|rtb", "n_abandoned")
    mac("DChAbEvery", ci(m, lo, hi))
    m, lo, hi, _ = diff(ch, C, "Global-Hungarian|A|rtb", "Global-Hungarian|S20+E|rtb", "n_dropped_enroute")
    mac("DChReEvery", ci(m, lo, hi))
    # across seeds: on-time deficit of every-step vs broken commitments (abandoned + redirected)
    a_on = vals(ch, C, "Global-Hungarian|A|rtb")
    b_on = vals(ch, C, "Global-Hungarian|S20+E|rtb")
    a_br = {s_: v + vals(ch, C, "Global-Hungarian|A|rtb", "n_dropped_enroute")[s_]
            for s_, v in vals(ch, C, "Global-Hungarian|A|rtb", "n_abandoned").items()}
    b_br = {s_: v + vals(ch, C, "Global-Hungarian|S20+E|rtb", "n_dropped_enroute")[s_]
            for s_, v in vals(ch, C, "Global-Hungarian|S20+E|rtb", "n_abandoned").items()}
    sd = sorted(set(a_on) & set(b_on))
    x = np.array([a_br[i] - b_br[i] for i in sd])
    y = np.array([a_on[i] - b_on[i] for i in sd])
    mac("NChCorr", f"{np.corrcoef(x, y)[0, 1]:.2f}")


def table_commit(ch, cm, g, ca):
    """Causal test of the churn mechanism: matching that never breaks a commitment."""
    res, order = {}, []
    det = [("S20+E", "20-step"), ("S5+E", "5-step"), ("S2+E", "2-step"), ("A", "every step"),
           ("S20+E+D", "20-step + disc.")]
    for rp, lab in det:
        for idle in ("rtb", "patrol"):
            a = vals(cm, "WPS_attn_det", f"Global-HungarianCommit|{rp}|{idle}")
            b = vals(ch, "WPS_attn_det", f"Global-Hungarian|{rp}|{idle}")
            k = ("det", rp, idle)
            sd = sorted(set(a) & set(b))
            d = np.array([a[x] - b[x] for x in sd])
            res[k] = (*paired_boot(d), signflip_p(d), np.mean([a[x] for x in sd]), np.mean([b[x] for x in sd]))
    for info in ("Local", "Global"):
        for rp in ("S20+E", "S20+E+D", "A"):
            a = vals(ca, "WPS_attn", f"{info}-HungarianCommit|{rp}|rtb")
            b = vals(g, "WPS_attn", f"{info}-Hungarian|{rp}|rtb")
            k = ("attn", info, rp)
            sd = sorted(set(a) & set(b))
            d = np.array([a[x] - b[x] for x in sd])
            res[k] = (*paired_boot(d), signflip_p(d), np.mean([a[x] for x in sd]), np.mean([b[x] for x in sd]))
    keys = list(res)
    adj = dict(zip(keys, holm(np.array([res[k][3] for k in keys]))))

    def cell(k):
        m, lo, hi, p, mc, mp = res[k]
        st = "$^{*}$" if adj[k] < 0.05 else ""
        return f"{f2(mp)} & {f2(mc)} & ${m:+.2f}${st}"

    rows = []
    for rp, lab in det:
        rows.append(f"{lab} & " + cell(("det", rp, "rtb")) + " & " + cell(("det", rp, "patrol")) + r" \\")
    body_det = "\n".join(rows)
    rows = []
    for rp, lab in (("S20+E", "20-step"), ("S20+E+D", "20-step + disc."), ("A", "every step")):
        rows.append(f"{lab} & " + cell(("attn", "Local", rp)) + " & " + cell(("attn", "Global", rp)) + r" \\")
    body_attn = "\n".join(rows)
    dd = [res[k][0] for k in keys if k[0] == "det"]
    mac("NCommitContrasts", str(len(keys)))
    mac("NCommitDetMin", f"{min(dd):+.2f}")
    mac("NCommitDetMax", f"{max(dd):+.2f}")
    mac("NCommitDetSig", str(sum(1 for k in keys if k[0] == "det" and adj[k] < 0.05 and res[k][0] > 0)))
    mac("NCommitDetN", str(sum(1 for k in keys if k[0] == "det")))
    mac("NCommitEvery", f2(res[("det", "A", "rtb")][4]))
    mac("NCommitTwenty", f2(res[("det", "S20+E", "rtb")][4]))
    a = vals(cm, "WPS_attn_det", "Global-HungarianCommit|A|rtb")
    b = vals(ch, "WPS_attn_det", "Global-Hungarian|S20+E|rtb")
    sd = sorted(set(a) & set(b))
    mac("DCommitEveryVsTwenty", ci(*paired_boot(np.array([a[x] - b[x] for x in sd]))))
    mac("NCommitEveryAb", f1(mean(cm, "WPS_attn_det", "Global-HungarianCommit|A|rtb", "n_abandoned")))
    best = max((k for k in keys if k[0] == "det"), key=lambda k: res[k][4])
    mac("NCommitBest", f2(res[best][4]))
    for info in ("Local", "Global"):
        for rp, tag in (("S20+E", "Twenty"), ("S20+E+D", "Disc"), ("A", "Every")):
            m, lo, hi, *_ = res[("attn", info, rp)]
            mac(f"DCommitAttn{info}{tag}", ci(m, lo, hi))
    body = r"""\begin{table}[t]
\centering
\caption{Commitment-keeping matching (UAVs en route to or serving an open task keep it; only
uncommitted UAVs are matched) versus plain Hungarian matching: on-time completions per episode,
$N{=}200$, paired by seed. $^{*}$: Holm-adjusted $p<0.05$ over __N__ contrasts.}
\label{tab:commit}
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lcccccc}
\toprule
\multicolumn{7}{l}{\emph{Static pop-ups, full information}} \\
 & \multicolumn{3}{c}{RTB} & \multicolumn{3}{c}{Patrol} \\
Replanning & plain & keep & $\Delta$ & plain & keep & $\Delta$ \\
\midrule
__DET__
\midrule
\multicolumn{7}{l}{\emph{Multi-front, RTB}} \\
 & \multicolumn{3}{c}{Local} & \multicolumn{3}{c}{Global} \\
\midrule
__ATTN__
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_commit.tex", body.replace("__N__", str(len(keys))).replace("__DET__", body_det)
          .replace("__ATTN__", body_attn))


def legacy_numbers():
    """Legacy-reset grid: confirms the main conclusions do not hinge on the reset fix."""
    g = load(os.path.join(RES, "attn_grid_resetlegacy.csv"))
    m, lo, hi, _ = diff(g, "WPS_attn", "Local-Hungarian|S20+E+D|rtb", "Local-Hungarian|S20+E|rtb")
    mac("DDiscLegacyReset", ci(m, lo, hi))
    m, lo, hi, _ = diff(g, "WPS_attn", "Local-UrgencyPair|S20+E+D|rtb", "Local-Hungarian|S20+E+D|rtb")
    mac("DUrgLegacyReset", ci(m, lo, hi))


def main():
    os.makedirs(OUT, exist_ok=True)
    g = load(os.path.join(RES, "attn_grid.csv"))
    sw = load(os.path.join(RES, "sweep_grid.csv"))
    dg = load(os.path.join(RES, "det_grid.csv"))
    do = load(os.path.join(RES, "det_oracle.csv"))
    ao = load(os.path.join(RES, "attn_oracle.csv"))
    table_main(g)
    table_contrasts(g)
    table_bound(dg, do)
    table_fleet(sw, ao)
    rhp = os.path.join(RES, "rh_grid.csv")
    if os.path.exists(rhp):
        table_rh(g, dg, do, load(rhp))
    sk, sl = os.path.join(RES, "sens_retask.csv"), os.path.join(RES, "sens_latency.csv")
    if os.path.exists(sk) and os.path.exists(sl):
        table_sens(load(sk), load(sl))
    cp = os.path.join(RES, "cbba_grid.csv")
    if os.path.exists(cp):
        table_cbba(g, dg, load(cp))
    chp = os.path.join(RES, "churn_det.csv")
    if os.path.exists(chp):
        churn_numbers(load(chp))
    cmp_, cap_ = os.path.join(RES, "churn_commit.csv"), os.path.join(RES, "churn_commit_attn.csv")
    if os.path.exists(cmp_) and os.path.exists(cap_) and os.path.exists(chp):
        table_commit(load(chp), load(cmp_), g, load(cap_))
    legacy_numbers()
    lines = ["% Auto-generated by experiments/taes/make_tables.py -- do not edit by hand."]
    for k, v in MACROS.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    write("numbers.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
