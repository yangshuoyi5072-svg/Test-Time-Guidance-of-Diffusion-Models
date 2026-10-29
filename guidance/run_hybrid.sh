#!/usr/bin/env bash
# Re-run only the hybrid method with another switch point, chosen from figures/steps_*.png
# (e.g. the step where LiDAR's effective sample size drops to ~1, or where the cosine with the
# Tweedie gradient falls). Usage:
#   bash run_hybrid.sh 0.3                  # all 4 rewards, all 3 betas
#   bash run_hybrid.sh 0.3 lum mask         # only these rewards
#   bash run_hybrid.sh 0.3 lum -- tweedie   # gradient part = exact Tweedie instead of scaled
SWITCH=${1:-0.5}; shift
REWARDS=""; GRAD=tweedie_scaled
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then GRAD=$2; break; fi
  REWARDS="$REWARDS $1"; shift
done
REWARDS=${REWARDS:-"lum mask sym ir"}
declare -A BETAS=( [lum]="200 1000 5000" [mask]="200 1000 5000" [sym]="1000 5000 20000" [ir]="2 10 50" )
for R in $REWARDS; do
  for B in ${BETAS[$R]}; do
    echo "=== $(date +%H:%M:%S) hybrid $R beta=$B switch=$SWITCH grad=$GRAD ==="
    python run.py --method hybrid --reward "$R" --beta "$B" --switch "$SWITCH" --hybrid_grad "$GRAD" \
      --save_traj --out outputs || echo "!!! FAILED: hybrid $R $B"
  done
done
