# Response to pre-submission comments (internal, 2026-11-28)

All numbers below are generated from the per-episode CSVs by `experiments/taes/make_tables.py`
(200 paired test seeds per configuration, Holm-corrected sign-flip tests).

## 1a. CBBA baseline weakened (bundle length 1, no time windows)

**Done: new experiment, plus a narrowed claim.**
- Added time-extended CBBA (`CBBA-L`, L = 1, 2, 3): bundles built by marginal-score insertion along
  each vehicle's path, arrival times on the simulator clock, a penalty for any missed window,
  first bundle element executed, re-auctioned at the next replan (receding horizon).
  The legacy CBBA scored path times from `next_free_time` (0 for a free vehicle), so its deadline
  test was not on the simulator clock; `CBBA-L` fixes this. The legacy configuration is kept, and
  labelled as such, in Tables I–II.
- Grid: 2 scenarios × 3 pictures × 3 bundle lengths × 2 replanning policies × 2 postures (72 matched
  contrasts vs Hungarian). Result: 0 are significantly better and 61 significantly worse. Longer
  bundles change CBBA's own result by −1.34 to +0.35 (new Table IV).
- RQ4 is narrowed to single-assignment allocators and bundle auctions. Sequencing is evaluated by
  exact rolling-horizon routing (Sec. VII-F), which helps only against static tasks.

## 1b. Unsupported claim about learned allocators

**Done: claim removed.** Urgency-Pair is now described only as hand-designed cost shaping.
Learned scorers are listed as not evaluated (Limitations), and the related-work sentence is
reworded. The learned checkpoints are not in the repository, so the preliminary claim could not
be reproduced.

## 2. Idealized kinematics and communications

**Done: sensitivity study (new Sec. VII-G, Table VIII).**
- *Re-tasking stall*: a UAV whose commanded target changes holds position for k = 1, 2, 4 steps
  (k = 4 forgoes 160 units of F1 travel per redirect).
- *Fusion latency*: each UAV's own detections are current, the others' enter its picture
  d = 1, 2, 4 steps late.
- Contrasts: discovery trigger (local and team), team vs local, patrol vs RTB.
  **All 25 contrasts remain significantly positive.** The stall lowers absolute levels (team,
  discovery, patrol: 11.63 → 7.72 at k = 4) but does not reorder the levers. The discovery gain
  stays at +1.51 to +2.28 under the local picture even though it raises reassignments. The
  team-picture gain is the most sensitive lever (+0.42 at k = 4). Fusion latency up to 4 steps
  costs about 0.5 completions.
- Limitations now state what the stressors stand for and what is still not modelled (acceleration,
  endurance, bandwidth, loss, decentralized consensus).

## 3. Incomplete specifications

**Done.**
- Big-M defined: M_ij = τ̄_ai + n_ai s_i + θ_ij − τ_aj (with τ bounds from Eq. 6), plus the
  arc-pruning rule.
- The rolling-horizon model is now given formally: release and ready times, residual requirement,
  visibility, conservative timing, the intercept model (two distinct fighters, partial credit,
  engagement range), and the objective (new Eq. 7) with ε = 0.01, κ = 2·10⁻³, δ = 10⁻³ and
  η = 10⁻⁶.
- Patrol: C × R grid with C = ⌈√(N W/H)⌉ and R = ⌈N/C⌉ (5 × 3 for 12 UAVs). UAV k (by index,
  type-agnostic) owns cell k and loops four waypoints at ±0.3 of the cell size; the partition is
  not recomputed after losses.

## 4. Novelty framing and theoretical insight

**Done.**
- The introduction and contributions are reframed around the C2 tasking loop as a
  systems-engineering design problem (sensors and links, replanning doctrine, idle posture
  vs allocator), with the exact bound as a contribution.
- *Mechanism of the every-step penalty* (static pop-ups, full information, 6.47 vs 8.95), from
  counts at each replan: every-step replanning abandons 22.2 services in progress and redirects
  53.3 UAVs en route per episode, vs 3.8 and 8.5 with 20-step. Broken commitments grow
  monotonically with replanning frequency (2-step: 13.2 / 28.4).
- *Causal test*: commitment-keeping matching (committed UAVs keep their open task; only free UAVs
  are matched) removes the penalty (every step 9.90 vs 6.47; +0.95 over plain 20-step) and
  improves plain matching in all 10 static-pop-up conditions (+0.94 to +3.43, new Table II).
  On the multi-front scenario it helps with full information (+1.11 with discovery) but costs
  −2.87 (discovery) and −5.36 (every step) under the local picture, because locked vehicles cannot
  answer late detections. This gives a new design lever, the re-tasking authority of a replan,
  which is added to the C2 implications.
- Disclosed: much of RH's gain over plain matching on static pop-ups is stability, not sequencing.
  Commitment-keeping matching reaches 11.54 against RH's 11.62.

## Page budget

The paper fits in 10 pages (TAES limit before page charges) after moving two figures, the
pipeline diagram and the replans-vs-completions plot, to the supplementary material
(`SUPPLEMENTARY.md`).
