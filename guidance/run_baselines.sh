#!/usr/bin/env bash
# Baselines only, with full per-step logs:
#   4 rewards x {none, tweedie (Tweedie + backprop through UNet/VAE/R), lidar}
#   x 3 betas x 4 prompts x 4 seeds (16 images per setting).
# Older runs without per-step logs (e.g. the first tweedie_lum_b200 run) are redone automatically.
#   nohup bash run_baselines.sh > log_baselines.txt 2>&1 &
# Then:  python eval.py && python make_figures.py

set -o pipefail

METHODS="tweedie lidar"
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
echo "=== ALL RUNS COMPLETED $(date +%H:%M:%S) ==="

echo "=== Computing Metrics (eval.py) ==="
python eval.py --out outputs || echo "eval.py finished with warnings"

echo "=== Generating Step Diagnostic Figures & Summary Tables (make_figures.py) ==="
python make_figures.py --out outputs --fig figures || echo "make_figures.py finished with warnings"

echo "=== Uploading All Results and Figures to GitHub ==="
if [ -n "$GITHUB_TOKEN" ]; then
    python upload_results.py || echo "Upload failed, but outputs remain in volume"
else
    echo "GITHUB_TOKEN not set, outputs saved to local volume"
fi

echo "=================================================="
echo "ALL BASELINE EXPERIMENTS & FIGURES COMPLETED!"
echo "=================================================="
