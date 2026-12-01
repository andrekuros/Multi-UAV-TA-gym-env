# Evaluation harness (`mUAV_TA.eval`)

The harness runs any method under any information model, replanning policy and idle posture
on the same seeds. One episode gives one CSV row, so every comparison is paired by seed.

```bash
python -m mUAV_TA.eval.run --cases WPS_attn,WPS_attn_det \
    --methods Local-Hungarian,Team-Hungarian,Global-Hungarian,Local-CBBA-L2 \
    --replan S20+E,S20+E+D,A --idle rtb,patrol \
    --split test --n 200 --workers 8 --out results/grid.csv
```

Every comma list is crossed: cases × methods × replanning policies × postures × stressors
× seeds.

| Flag | Meaning |
|---|---|
| `--cases` | Scenario names from `mUAV_TA/scenarios.py` (see [scenarios](scenarios.md)) |
| `--methods` | `<Info>-<Solver>[-Feas]` or an `Oracle-*` benchmark (below) |
| `--replan` | Replanning policy specs (below) |
| `--idle` | `rtb` or `patrol` |
| `--split`, `--n` | `test` (seeds 0–199) or `val` (5000–5199), first *n* seeds |
| `--retask k1,k2` | Re-tasking stall: a UAV whose commanded target changes holds position *k* steps |
| `--latency d1,d2` | Team-picture fusion latency (others' detections arrive *d* steps late) |
| `--no-crn` | Legacy shared RNG: engagement outcomes perturb later spawns (de-paired seeds) |
| `--legacy-reset` | Legacy reset: re-assigning a released UAV restarts its service timer |
| `--workers` | Parallel processes |

From Python, `run_episode(case, method, replan, idle, seed, crn=True, preserve=True,
trace=None, retask=0, latency=0)` returns the CSV row as a dict. `make_env(case, idle, crn)`
returns the configured environment.

## Information models

| `Info` | Picture used by the planner of UAV *a* at time *t* |
|---|---|
| `Local` | *a*'s own known-task set K<sub>a,t</sub> (static tasks, own sensing, team cue if the scenario shares) |
| `Team` | Union of all UAVs' sets (instant fusion; with `--latency d`, others' sets from *d* steps earlier) |
| `Global` | All open tasks (ground truth) |

Visibility is enforced by removing edges, or for routing by forbidding visits, to tasks
outside the picture.

## Replanning policies

`ReplanPolicy(spec)` (`mUAV_TA/eval/replan.py`); tokens are joined with `+`:

| Token | Trigger |
|---|---|
| `P<k>` | Clock: `t % k == 0` |
| `S<k>` | *k* steps since the previous replan (any trigger restarts it); `S20+E` is the 1.x baseline cadence |
| `E` | Events: new pop-up or threat, UAV failure, allocation reset |
| `D` | Discovery: some UAV's known-task set grew since the previous step |
| `A` | Every step |

Every policy also replans at `t = 0`. The CSV counts triggers by type (`trig_*`) and in total
(`replans`).

## Idle posture

- `rtb`: an idle UAV returns to base and waits.
- `patrol`: the area is divided at mission start into a C × R grid, with C = ⌈√(N·W/H)⌉ and
  R = ⌈N/C⌉ for N UAVs (5 × 3 for 12 UAVs). UAV *k* (by index, any type) owns cell *k* and,
  whenever idle, loops through four waypoints at ±0.3 of the cell width and height around the
  cell centre, resuming where it left off. The partition is not recomputed after losses.

## Methods

`build_method(name, env, seed, script)` in `mUAV_TA/eval/methods.py` returns
`plan(env, events) → [(agent_name, task | [tasks])]`; the harness applies the first task of
each entry.

| Solver | Implementation | Notes |
|---|---|---|
| `Hungarian` | `TaskAllocation/OptimizationBased/HungarianAllocator.py` | Rectangular assignment over visible, capable edges; cost combines distance, residual demand and urgency |
| `HungarianCommit` | `methods.py` | UAVs en route to or serving an open task keep it; only free UAVs are matched to uncovered tasks |
| `CBBA` | `TaskAllocation/MarketBased/CBBA.py` | Bundle length 1; path times from each UAV's last commitment (1.x configuration) |
| `CBBA-L<n>` | same, `time_aware=True` | Bundles of up to *n* tasks by marginal-score insertion; arrival times on the simulator clock; a task whose window would be missed scores −50; first bundle element executed, re-auctioned at the next replan |
| `PI` | `TaskAllocation/MarketBased/PerformanceImpact.py` | Performance-impact inclusion and removal with a deadline penalty |
| `UrgencyPair` | `TaskAllocation/Heuristic/urgency_pair.py` | Hungarian with edge residual clip(0.5·urgency + 0.3·scarcity − 0.4·distance/L, ±0.35); local picture only |
| `RollingMILP` | `methods.py::build_rolling_milp` + `wps_bound.solve_bound` | See below |
| `-Feas` | `methods.py::feasible_mask` | Drops edges with t + ⌈(‖p<sub>a</sub>−p<sub>j</sub>‖ − e<sub>a</sub>)/v<sub>a</sub>⌉ + s<sub>j</sub> > D<sub>j</sub> |

All methods are deterministic given the seed. CBBA and PI use seeded shuffles over a fixed key
order. `RollingMILP` is the exception: its MILP solves have a wall-clock limit.

### Rolling-horizon routing (`<Info>-RollingMILP`)

At every replan, the planner re-solves the conservative orienteering model of the bound over
the windowed tasks that are open and visible under the information model. It has no knowledge
of future pop-ups or failures.

- Each UAV starts from its position, or from the end of its current service.
- Requirements are residual: passes already under way count toward them.
- Intercepts need two distinct fighters with partial credit, and travel ends within engagement
  range.
- The objective adds a penalty of 0.01 per step on delayed intercepts, a small bonus for
  keeping current assignments, and tie-breaks.
- Only the first leg of each route is executed. UAVs without a route are matched by Hungarian.
- Solver: HiGHS via `scipy.optimize.milp`, with a 1 s limit by default.
- Environment overrides: `RH_TL` (time limit), `RH_EARLY` (delay penalty), `RH_INT_NEED`
  (fighters per intercept), `RH_CONS=0` (non-conservative timing).

### Benchmarks with knowledge of the future

These need the seed's spawn script; the harness records it with a cheap reference run, which
is valid because of common random numbers.

- `Oracle-Clairvoyant`: full information with the deadline mask, replanning every step, and
  idle UAVs pre-positioned at pop-ups due within 30 steps. A heuristic, not an optimum.
- `Oracle-MILPReplay`: executes in the simulator the routes of the conservative MILP over the
  whole script, pre-positioning each UAV at its next pop-up. The row also reports
  `milp_bound`, `milp_incumbent` and `milp_secs`.

### Exact upper bound (`TaskAllocation/OptimizationBased/wps_bound.py`)

`build_instance(env, script)` and `solve_bound(inst, time_limit, mip_rel_gap,
conservative=False)` formulate a multi-vehicle orienteering problem with time windows and
multi-pass service.

- **Why it is an upper bound.** The model is a relaxation of the simulator: travel-time lower
  bounds, waiting at a pop-up before its release, no sensing or communication limits, and
  unsynchronised accumulation of capability. Its optimum, or HiGHS's dual bound, therefore
  upper-bounds the on-time count of every policy on that seed.
- **Scope.** It is defined for static pop-ups (`WPS_attn_det`). Pursuing threats with
  stochastic engagements have no policy-independent instance.
- **Conservative mode.** `conservative=True` uses integer travel steps, one extra step per
  pass and a one-step deadline margin; replay uses it to obtain executable routes.

## Results CSV

One row per episode:

| Column(s) | Content |
|---|---|
| `case, method, replan, idle, crn, preserve, seed, retask, latency` | Configuration |
| `n_on_time, n_missed_windows, n_windowed_tasks, on_time_rate, S_WPS` | Outcomes |
| `replans, trig_period, trig_event, trig_discovery, trig_always` | Replanning activity |
| `n_task_switches, n_reallocations, n_abandoned, n_dropped_enroute` | Churn: reassignments, services abandoned and UAVs redirected en route at replans |
| `total_distance, threats_intercepted, losses, reserve_idle_fraction` | Mission statistics |
| `decision_ms_mean, decision_ms_max` | Planner time per replan |
| `script_match` | Oracle runs: whether the realised spawns equal the recorded script (CRN check) |
| `milp_bound, milp_incumbent, milp_secs, rh_solves, rh_secs_mean, rh_secs_max` | Bound and rolling-horizon solver statistics |

## Statistics

`mUAV_TA/eval/stats.py`: `load(csv)` returns `{(case, "method|replan|idle[|k|d]"): {seed:
row}}`. Helpers: `paired_boot(d)` (mean and percentile bootstrap 95% CI, 4000 resamples),
`signflip_p(d)` (sign-flip permutation test, 10 000 permutations) and `holm(p)`.

```bash
python -m mUAV_TA.eval.stats results/grid.csv --baseline "Local-Hungarian|S20+E|rtb" --metric n_on_time
python -m mUAV_TA.eval.contrasts results/grid.csv --pairs "Team-Hungarian:Local-Hungarian"
```

`contrasts` compares method pairs at the same replanning policy and posture, paired by seed,
with Holm correction over all contrasts in the file.

## Fair-comparison defaults (and how to undo them)

| Default | Why | Legacy switch |
|---|---|---|
| One replanning policy for every method | 1.x methods used different cadences, a confound as large as typical allocator gains | choose per method |
| Common random numbers | Without them, the first engagement perturbs all later spawns, so seeds stop being paired | `--no-crn` |
| Progress preserved on re-assignment | 1.x restarted service timers on every allocation reset | `--legacy-reset` |

With `--no-crn --legacy-reset` and the 1.x cadences, the harness reproduces 1.x results seed
for seed (`tests/test_taes_infra.py`).

## Adding a method

1. Implement an allocator with `allocate_tasks(agents, tasks, time_step, events, force,
   agent_known_ids)` returning `[(agent_name, task)]`, or any `plan(env, events)` callable.
2. Register a solver name in `build_method`, using `mask_for(tasks)` for visibility, so it
   works under `Local`, `Team`, `Global` and `-Feas`.
3. Add a regression test in `tests/`.
