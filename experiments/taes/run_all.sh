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
echo ALL_DONE
