#!/usr/bin/env bash
# Full overnight sweep, in two phases.
#   Phase 1: each method on its own, with per-step logs
#            4 rewards x {none, tweedie (baseline), tweedie_nounet (naive), tweedie_scaled (proposed), lidar} x 3 betas
#   Phase 2: hybrid = LiDAR for the first half of the steps, scaled Tweedie gradient afterwards (switch 0.5)
# A failing run (e.g. ImageReward not installed) is logged and skipped; the rest continues.
# A run is skipped only if it already finished WITH the per-step logs (older runs are redone).
#   nohup bash run_all.sh > log_all.txt 2>&1 &
# Then:  python eval.py && python make_figures.py
# To retry the hybrid with another switch point after looking at figures/steps_*.png:
#   bash run_hybrid.sh 0.3

METHODS="tweedie tweedie_nounet tweedie_scaled lidar"
declare -A BETAS=(
  [lum]="200 1000 5000"
  [mask]="200 1000 5000"
  [sym]="1000 5000 20000"
  [ir]="2 10 50"
)

run () {
  echo "=== $(date +%H:%M:%S) python run.py $* ==="
  python run.py "$@" --save_traj --out outputs || echo "!!! FAILED: $*"
}

done_already () {  # finished (16 images) and written by the version that logs per-step data
  [ -f "$1/results.jsonl" ] && [ "$(wc -l < "$1/results.jsonl")" -ge 16 ] && grep -q '"r_traj"' "$1/results.jsonl"
}

echo "##### PHASE 1: single methods #####"
for R in lum mask sym ir; do
  done_already "outputs/none_${R}_b0_eta0" || run --method none --reward "$R"
  for B in ${BETAS[$R]}; do
    for M in $METHODS; do
      D="outputs/${M}_${R}_b${B}_eta0"
      if done_already "$D"; then echo "--- skip $D (done)"; continue; fi
      run --method "$M" --reward "$R" --beta "$B"
    done
  done
done

echo "##### PHASE 2: hybrid (LiDAR -> scaled Tweedie gradient at 50% of the steps) #####"
for R in lum mask sym ir; do
  for B in ${BETAS[$R]}; do
    D="outputs/hybrid_${R}_b${B}_eta0_sw0.5_tweedie_scaled"
    if done_already "$D"; then echo "--- skip $D (done)"; continue; fi
    run --method hybrid --reward "$R" --beta "$B" --switch 0.5 --hybrid_grad tweedie_scaled
  done
done
echo "=== ALL DONE $(date +%H:%M:%S) ==="
