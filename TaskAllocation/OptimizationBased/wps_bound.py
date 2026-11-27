"""Exact offline upper bound on on-time completions for deterministic WPS instances.

Problem (multi-vehicle orienteering with time windows, team-orienteering style):
every windowed pop-up j has release r_j (spawn step), deadline D_j, location, type and
service duration p_j. UAV k starts at its base at t=0 with speed v_k, may fail at F_k,
and can deliver capability c_kj per pass. Task j is completed on time if the capability
delivered by passes finishing by D_j reaches its requirement (1.0). The objective is the
number of windowed tasks completed on time.

The model is a RELAXATION of the simulator, so its optimum (and HiGHS's dual bound when
the time limit is hit) upper-bounds the on-time count of ANY policy, including
full-information clairvoyant ones:
  * static (non-windowed) tasks are dropped, so UAVs are never forced to spend time there;
  * travel time is a lower bound, max(dist - v, 0) / v (the simulator snaps arrival once
    within one step, needs integer steps and ignores avoidance detours we drop);
  * passes start at max(arrival, release): UAVs may wait at a pop-up's location before it
    spawns (clairvoyance), and assignment latency is ignored;
  * a UAV with c_kj < 1 may stay for ceil(1/c_kj) consecutive passes (as the simulator
    allows by re-assignment), passes by different UAVs add up with no synchronisation;
  * sensing, cueing and communication limits are ignored (perfect information).
Moving threats with stochastic engagements are NOT covered: use the WPS_attn_det variant.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def build_instance(env, script: List[dict]) -> Dict:
    """Instance from a freshly reset env (agents) and the seed's spawn script (tasks)."""
    caps = env.sceneData.UavCapTable
    tidx = env.sceneData.TaskIndex
    agents = []
    for a in env.agents_obj:
        fe = int(getattr(a, "fail_event", -1) or -1)
        agents.append({"name": a.name, "type": a.type, "v": float(a.max_speed),
                       "pos": np.asarray(a.position, dtype=float).copy(),
                       "fail": fe if fe > 0 else None})
    tasks = []
    for e in script:
        if "deadline" not in e or e["type"] == "Int":
            continue
        tasks.append({"id": e["id"], "type": e["type"], "r": int(e["t"]), "D": int(e["deadline"]),
                      "p": float(env.sceneData.getTaskDuration(e["type"])),
                      "pos": np.array([e["x"], e["y"]], dtype=float),
                      "cap": {k: float(caps[ag["type"]][tidx[e["type"]]]) for k, ag in enumerate(agents)}})
    horizon = int(getattr(env, "max_time_steps", 150))
    for tk in tasks:                       # completions after the episode ends are never counted
        tk["D"] = min(tk["D"], horizon)
    n_int = sum(1 for e in script if "deadline" in e and e["type"] == "Int")
    return {"agents": agents, "tasks": tasks, "n_int_windowed": n_int, "horizon": horizon}


def solve_bound(inst: Dict, time_limit: float = 60.0, mip_rel_gap: float = 0.0,
                conservative: bool = False) -> Dict:
    """conservative=False: the relaxed model -> valid UPPER BOUND (report this).
    conservative=True: a planning model with integer travel steps, one extra step per pass and
    a one-step deadline margin, plus tiny penalties against redundant visits; its routes are
    meant to be executable by Oracle-MILPReplay (its value is NOT a bound)."""
    A, T = inst["agents"], inst["tasks"]
    nT = len(T)
    if nT == 0:
        return {"routes": {}, "bound": 0, "bound_raw": 0.0, "incumbent": 0.0, "status": "empty",
                "gap": 0.0, "secs": 0.0, "n_tasks": 0}
    if conservative:
        T = [dict(tk, p=tk["p"] + 1.0, D=tk["D"] - 1) for tk in T]

    # Optional fields used by the online rolling-horizon planner (absent for the bound):
    #   agent["ready"]  earliest time the UAV is free (default 0)
    #   task["req"]     residual requirement (default 1.0)
    #   task["reach"]   {k: engagement range} for intercepts (travel ends within reach)
    #   task["allowed"] set of agent indices that may serve the task (visibility)
    #   task["keep"]    set of agent indices currently assigned (small bonus against churn)
    #   task["single_pass"] no repeated passes by one UAV (requirement met by distinct UAVs)
    #   task["early"]       objective penalty per step of service-start delay (conservative mode)
    #   task["fractional"]  z_j continuous: partial credit per UAV (e.g. more interceptors
    #                       raise the engagement success probability)
    def tt(k, pi, pj, j=None):
        v = A[k]["v"]
        d = float(np.linalg.norm(pi - pj))
        if j is not None:
            d = max(d - float(T[j].get("reach", {}).get(k, 0.0)), 0.0)
        if conservative:
            return float(math.ceil(d / v))
        return max(d - v, 0.0) / v

    names: List[tuple] = []
    lb: List[float] = []
    ub: List[float] = []
    integ: List[int] = []

    def var(key, lo, hi, is_int):
        names.append(key)
        lb.append(lo)
        ub.append(hi)
        integ.append(1 if is_int else 0)
        return len(names) - 1

    z = [var(("z", j), 0, 1, not T[j].get("fractional", False)) for j in range(nT)]
    y, u, s, npass = {}, {}, {}, {}
    for k, ag in enumerate(A):
        for j, tk in enumerate(T):
            c = tk["cap"][k]
            if c <= 0 or ("allowed" in tk and k not in tk["allowed"]):
                continue
            req = float(tk.get("req", 1.0))
            n = 1 if tk.get("single_pass") else int(math.ceil(req / c - 1e-9))
            lo = max(tk["r"], float(ag.get("ready", 0.0)) + tt(k, ag["pos"], tk["pos"], j))
            hi_single = tk["D"] - tk["p"]
            if ag["fail"] is not None:
                hi_single = min(hi_single, ag["fail"] - tk["p"])
            if lo > hi_single + 1e-9:
                continue
            y[k, j] = var(("y", k, j), 0, 1, True)
            npass[k, j] = n
            if n > 1:
                u[k, j] = var(("u", k, j), 0, 1, True)
            s[k, j] = var(("s", k, j), lo, hi_single, False)

    x = {}
    for k, ag in enumerate(A):
        js = [j for j in range(nT) if (k, j) in y]
        for j in js:
            x[k, -1, j] = var(("x", k, -1, j), 0, 1, True)          # depot -> j
            x[k, j, -2] = var(("x", k, j, -2), 0, 1, True)          # j -> sink
        for i in js:
            for j in js:
                if i == j:
                    continue
                # earliest finish of i (single pass) + travel must allow j before its latest start
                if lb[s[k, i]] + T[i]["p"] + tt(k, T[i]["pos"], T[j]["pos"], j) > ub[s[k, j]] + 1e-9:
                    continue
                x[k, i, j] = var(("x", k, i, j), 0, 1, True)

    nv = len(names)
    rows: List[tuple] = []  # (coeff dict, lo, hi)

    def add(coef: Dict[int, float], lo: float, hi: float):
        rows.append((coef, lo, hi))

    for k in range(len(A)):
        js = [j for j in range(nT) if (k, j) in y]
        if not js:
            continue
        add({x[k, -1, j]: 1.0 for j in js}, 0, 1)                    # one route per UAV
        for j in js:
            cin = {x[k, -1, j]: 1.0}
            cout = {x[k, j, -2]: 1.0}
            for i in js:
                if (k, i, j) in x:
                    cin[x[k, i, j]] = 1.0
                if (k, j, i) in x:
                    cout[x[k, j, i]] = 1.0
            cin[y[k, j]] = -1.0
            cout[y[k, j]] = -1.0
            add(cin, 0, 0)
            add(cout, 0, 0)
            n = npass[k, j]
            if n > 1:
                add({u[k, j]: 1.0, y[k, j]: -1.0}, -np.inf, 0)        # u <= y
                # multi-pass must still finish by deadline / failure: s + n p <= hi + p ... ->
                # s + (n-1) p u <= ub_single
                add({s[k, j]: 1.0, u[k, j]: (n - 1) * T[j]["p"]}, -np.inf, ub[s[k, j]])
            for i in js:
                if (k, i, j) not in x:
                    continue
                pi = T[i]["p"]
                ni = npass[k, i]
                t_ij = tt(k, T[i]["pos"], T[j]["pos"], j)
                M = ub[s[k, i]] + pi * ni + t_ij - lb[s[k, j]]
                if M <= 0:
                    continue
                # s_j >= s_i + p_i (1 + (n_i-1) u_i) + t_ij - M (1 - x_ij)
                coef = {s[k, j]: 1.0, s[k, i]: -1.0, x[k, i, j]: -M}
                if ni > 1:
                    coef[u[k, i]] = -(ni - 1) * pi
                add(coef, pi + t_ij - M, np.inf)
    for j in range(nT):
        req = float(T[j].get("req", 1.0))
        coef = {z[j]: req}
        for k in range(len(A)):
            if (k, j) in y:
                c = min(T[j]["cap"][k], req)
                coef[y[k, j]] = coef.get(y[k, j], 0.0) - c
                if (k, j) in u:
                    coef[u[k, j]] = -(req - c)
        add(coef, -np.inf, 0)                                        # z_j <= delivered capability

    Am = lil_matrix((len(rows), nv))
    lo = np.empty(len(rows))
    hi = np.empty(len(rows))
    for r, (coef, a, b) in enumerate(rows):
        for idx, val in coef.items():
            Am[r, idx] = val
        lo[r], hi[r] = a, b
    cobj = np.zeros(nv)
    for j in z:
        cobj[j] = -1.0                                               # maximise sum z
    if conservative:                                                 # tie-breaks: no redundant passes, finish early
        for key, idx in y.items():
            cobj[idx] += 1e-3
        for key, idx in u.items():
            cobj[idx] += 1e-3
        for key, idx in s.items():
            cobj[idx] += 1e-6
        for (k, j), idx in y.items():
            if k in T[j].get("keep", ()):
                cobj[idx] -= 2e-3
        # task["early"]: value lost per step of delay in service start (time-critical tasks
        # such as intercepts of moving threats, whose state degrades while they are unserved)
        for (k, j), idx in s.items():
            if T[j].get("early", 0.0):
                cobj[idx] += float(T[j]["early"])
    t0 = time.time()
    res = milp(cobj, constraints=LinearConstraint(Am.tocsr(), lo, hi), integrality=np.array(integ),
               bounds=Bounds(np.array(lb), np.array(ub)),
               options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap), "disp": False})
    secs = time.time() - t0
    inc = float(sum(res.x[j] for j in z)) if res.x is not None else float("nan")
    dual = getattr(res, "mip_dual_bound", None)
    bound = float(-dual) if dual is not None and np.isfinite(dual) else inc
    if conservative:
        bound = float("nan")
    # On-time counts are integers: floor the (max) bound, guarding float noise.
    bound_int = math.floor(bound + 1e-6) if np.isfinite(bound) else float("nan")
    routes: Dict[str, List[int]] = {}
    if res.x is not None:
        for k, ag in enumerate(A):
            seq, cur, guard = [], -1, 0
            while guard < nT + 2:
                guard += 1
                nxt = [j for (kk, i, j) in x if kk == k and i == cur and j != -2 and res.x[x[kk, i, j]] > 0.5]
                if not nxt:
                    break
                cur = nxt[0]
                seq.append(T[cur]["id"])
            routes[ag["name"]] = seq
    return {"routes": routes, "bound": bound_int, "bound_raw": bound, "incumbent": inc, "status": int(res.status),
            "message": str(res.message), "secs": secs, "n_tasks": nT, "n_vars": nv, "n_rows": len(rows),
            "gap": (bound - inc) if np.isfinite(inc) else float("nan")}
