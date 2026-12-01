# Scenarios (`mUAV_TA/scenarios.py`)

`CASE_SPECS` is the single registry of scenarios; pass a name to `--cases`, `make_env(case, ...)`
or `run_episode(case, ...)`. Columns: fleet (vehicle type × count), static tasks present at
`t = 0`, threat groups (type × number of threats), pop-up arrival probability per step, sensing
radius *R*, cue delay *d*, window length *W*, team cue sharing, and attrition rate.
This table is generated from the registry (rows: `python docs/gen_scenarios.py`).

| Name | Label | Fleet | Static tasks | Threats | Arrival | *R* | *d* | *W* | Share | Fail |
|---|---|---|---|---|---|---|---|---|---|---|
| `static_strike` | Static Strike | F2×2 | Att×15 | – | 0.0 | – | – | – | – | 0.0 |
| `recon_strike_mix` | Recon-Strike Mix | F1×2 R1×4 | Att×6 Rec×12 | – | 0.0 | – | – | – | – | 0.0 |
| `agent_scaling_mid` | Agent Scaling | F1×3 R1×6 | Att×6 Rec×24 | – | 0.0 | – | – | – | – | 0.0 |
| `D1_attrition` | Attrition (fail_rate=0.1) | F1×2 R1×4 | Att×6 Rec×12 | – | 0.0 | – | – | – | – | 0.1 |
| `D2_popup_threats` | Pop-up Threats | F1×2 F2×2 R1×2 R2×2 | Att×4 Rec×8 | T1×3 T2×2 | 0.0 | – | – | – | – | 0.0 |
| `D3_combined` | Attrition+Threats | F1×2 F2×2 R1×2 R2×2 | Att×4 Rec×8 | T1×3 T2×2 | 0.02 | – | – | – | – | 0.1 |
| `WPS_easy` | WPS Easy (windows+delay) | F1×2 F2×2 R1×2 R2×2 | Att×4 Rec×6 | T1×4 T2×3 | 0.08 | 250.0 | 8 | 40 | – | 0.05 |
| `WPS_hard` | WPS Hard (tight+local+burst) | F1×2 F2×2 R1×2 R2×2 | Att×3 Rec×5 | T1×5 T2×4 | 0.12 | 120.0 | 15 | 25 | – | 0.08 |
| `WPS_burst` | WPS Burst stress | F1×2 F2×2 R1×2 R2×2 | Att×2 Rec×4 | T1×6 T2×4 | 0.15 | 150.0 | 12 | 20 | – | 0.1 |
| `WPS_attn` | WPS Attn stress (multi-front) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_AWACS` | WPS Attn + full COP (AWACS/ground) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 0.0 | 0 | 22 | yes | 0.08 |
| `WPS_attn_OS18` | WPS Attn oversized 18 agents (1.5x) | F1×6 F2×3 R1×6 R2×3 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_OS24` | WPS Attn oversized 24 agents (2x) | F1×8 F2×4 R1×8 R2×4 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_L` | WPS Attn L (~30 agents) | F1×10 F2×5 R1×10 R2×5 | Att×10 Rec×20 | T1×20 T2×15 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_XL` | WPS Attn XL (~40 agents) | F1×14 F2×6 R1×14 R2×6 | Att×13 Rec×26 | T1×26 T2×20 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_commit` | WPS Commit (dual-front + rematch) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_escort` | WPS Escort (coalition protect) | F1×5 F2×3 R1×4 R2×2 | Att×2 Rec×6 | T1×4 T2×6 | 0.15 | 100.0 | 15 | 28 | no | 0.03 |
| `WPS_attn_COP_R60` | WPS Attn COP R=60 d=18 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 60.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_COP_R90` | WPS Attn COP R=90 d=18 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_COP_R150` | WPS Attn COP R=150 d=18 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 150.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_COP_R250` | WPS Attn COP R=250 d=18 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 250.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_COP_d0` | WPS Attn COP R=90 d=0 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 0 | 22 | no | 0.08 |
| `WPS_attn_COP_d6` | WPS Attn COP R=90 d=6 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 6 | 22 | no | 0.08 |
| `WPS_attn_COP_d12` | WPS Attn COP R=90 d=12 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 12 | 22 | no | 0.08 |
| `WPS_attn_COP_d18` | WPS Attn COP R=90 d=18 | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 90.0 | 18 | 22 | no | 0.08 |
| `WPS_attn_COP_cue_d0` | WPS Attn COP cueing d=0 (share) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 0.0 | 0 | 22 | yes | 0.08 |
| `WPS_attn_COP_cue_d6` | WPS Attn COP cueing d=6 (share) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 0.0 | 6 | 22 | yes | 0.08 |
| `WPS_attn_COP_cue_d12` | WPS Attn COP cueing d=12 (share) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 0.0 | 12 | 22 | yes | 0.08 |
| `WPS_attn_COP_cue_d18` | WPS Attn COP cueing d=18 (share) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | T1×8 T2×6 | 0.18 | 0.0 | 18 | 22 | yes | 0.08 |
| `WPS_attn_det` | WPS Attn deterministic pop-ups (bound variant) | F1×4 F2×2 R1×4 R2×2 | Att×4 Rec×8 | – | 0.2 | 90.0 | 18 | 22 | no | 0.08 |
| `scal_None` | Static Strike | F2×2 | Att×15 | – | 0.0 | – | – | – | – | 0.0 |
| `train_mixed` | Recon-Strike Mix | F1×2 R1×4 | Att×6 Rec×12 | – | 0.0 | – | – | – | – | 0.0 |
| `scal_Agents_mid` | Agent Scaling | F1×3 R1×6 | Att×6 Rec×24 | – | 0.0 | – | – | – | – | 0.0 |

## Families

- **Static / D1–D3** (`static_strike`, `recon_strike_mix`, `agent_scaling_mid`, `D1_*`–`D3_*`, and
  the aliases `scal_*`, `train_mixed`): static task sets, optional attrition and pop-up threats,
  no time windows.
- **Windowed pop-up strike** (`WPS_easy`, `WPS_hard`, `WPS_burst`): hard windows, delayed cues,
  local sensing.
- **Multi-front** (`WPS_attn`): two fronts, bursts of four threats after *t* = 40, pop-ups on
  the same fronts, local sensing without sharing; the primary scenario of the TAES study.
  Variants:
  - `WPS_attn_AWACS`: instant full picture.
  - `WPS_attn_OS18`, `WPS_attn_OS24`: larger fleets at the same load; `WPS_attn_L`,
    `WPS_attn_XL`: larger missions.
  - `WPS_attn_COP_R*` / `_d*`: sensing-radius and delay sweeps without sharing;
    `WPS_attn_COP_cue_d*`: team-cue delay sweep with sharing and no local sensing.
  - `WPS_attn_det`: static pop-ups only at matched load, the scenario of the exact bound.
- **Commitment and escort** (`WPS_commit`, `WPS_escort`): timed commitments with a rematch
  penalty; coalition escort of reconnaissance UAVs.

The harness evaluates every scenario. The TAES study uses `WPS_attn` (and its sweeps),
`WPS_attn_det` and `WPS_hard`.
