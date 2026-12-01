#!/usr/bin/env bash
# Reproduce every CSV used in the TAES manuscript (200 test seeds each).
set -e
cd "$(dirname "$0")/../.."
R=experiments/results/taes
python3 -m experiments.taes.run --cases WPS_attn_det --methods Oracle-MILPReplay,Oracle-Clairvoyant,Global-Hungarian-Feas --replan A --idle rtb --n 200 --out $R/det_oracle.csv
python3 -m experiments.taes.run --cases WPS_attn --methods Oracle-Clairvoyant,Global-Hungarian-Feas --replan A --idle rtb,patrol --n 200 --out $R/attn_oracle.csv
python3 -m experiments.taes.run --cases WPS_attn_det --methods Local-Hungarian,Local-Hungarian-Feas,Team-Hungarian,Global-Hungarian,Local-UrgencyPair --replan S20+E,S20+E+D,A --idle rtb,patrol --n 200 --out $R/det_grid.csv
python3 -m experiments.taes.run --cases WPS_attn --methods Local-Hungarian,Local-Hungarian-Feas,Team-Hungarian,Global-Hungarian,Local-UrgencyPair,Local-CBBA,Local-PI --replan S20+E,P15+E,S20+E+D,P5+E,A --idle rtb,patrol --n 200 --out $R/attn_grid.csv
python3 -m experiments.taes.run --cases WPS_attn_COP_R60,WPS_attn_COP_R90,WPS_attn_COP_R150,WPS_attn_COP_R250,WPS_attn_COP_cue_d0,WPS_attn_COP_cue_d6,WPS_attn_COP_cue_d12,WPS_attn_COP_cue_d18,WPS_attn_OS18,WPS_attn_OS24,WPS_hard --methods Local-Hungarian,Team-Hungarian,Global-Hungarian --replan S20+E,S20+E+D --idle rtb,patrol --n 200 --out $R/sweep_grid.csv

# Rolling-horizon routing (online MILP), both scenarios
python3 -m experiments.taes.run --cases WPS_attn,WPS_attn_det --methods Local-RollingMILP,Team-RollingMILP,Global-RollingMILP --replan S20+E,S20+E+D --idle rtb,patrol --n 200 --out $R/rh_grid.csv
# Reviewer-driven additions: robustness (re-tasking stall, fusion latency), time-extended CBBA,
# churn mechanism and commitment-keeping ablation.
python3 -m experiments.taes.run --cases WPS_attn --methods Local-Hungarian,Team-Hungarian --replan S20+E,S20+E+D --idle rtb,patrol --retask 0,1,2,4 --n 200 --out $R/sens_retask.csv
python3 -m experiments.taes.run --cases WPS_attn --methods Team-Hungarian --replan S20+E,S20+E+D --idle rtb,patrol --latency 1,2,4 --n 200 --out $R/sens_latency.csv
python3 -m experiments.taes.run --cases WPS_attn,WPS_attn_det --methods Local-CBBA-L1,Local-CBBA-L2,Local-CBBA-L3,Team-CBBA-L1,Team-CBBA-L2,Team-CBBA-L3,Global-CBBA-L1,Global-CBBA-L2,Global-CBBA-L3 --replan S20+E,S20+E+D --idle rtb,patrol --n 200 --out $R/cbba_grid.csv
python3 -m experiments.taes.run --cases WPS_attn_det --methods Global-Hungarian --replan S20+E,S10+E,S5+E,S2+E,A,S20+E+D --idle rtb,patrol --n 200 --out $R/churn_det.csv
python3 -m experiments.taes.run --cases WPS_attn_det --methods Global-HungarianCommit --replan S20+E,S10+E,S5+E,S2+E,A,S20+E+D --idle rtb,patrol --n 200 --out $R/churn_commit.csv
python3 -m experiments.taes.run --cases WPS_attn --methods Local-HungarianCommit,Global-HungarianCommit --replan S20+E,S20+E+D,A --idle rtb --n 200 --out $R/churn_commit_attn.csv
python3 -m experiments.taes.make_tables
echo ALL_DONE
