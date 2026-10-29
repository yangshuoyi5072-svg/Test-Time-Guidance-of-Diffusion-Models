#!/usr/bin/env bash
# v4 experiments: the proposed trust-region method, the time-schedule ablation, and the missing small betas.
# Every setting = 4 prompts x 4 seeds = 16 images, with full per-step logs.
#
#   1. tweedie (baseline) at the small betas 100, 300 (the regime where images are not yet broken)
#   2. tweedie_tr (proposed: trust region on the step on x0_hat), rho = 0.2, betas 100, 300, 1000, 5000
#      + sensitivity: rho = 0.05 and 0.5 at beta = 1000
#   3. tweedie_ts (ablation: beta_t = beta * alphabar_t), betas 100, 300, 1000, 5000
#   Rewards: lum, mask, sym.  ImageReward only if RUN_IR=1 (needs the ImageReward weights / HF access).
# Existing runs (none, tweedie 200/1000/5000, lidar) are reused, not redone.
#
#   nohup bash run_v4.sh > log_v4.txt 2>&1 &
set -o pipefail

run () {
  echo "=== $(date +%H:%M:%S) python run.py $* ==="
  python run.py "$@" --save_traj --out outputs || echo "!!! FAILED: $*"
}

done_already () {  # finished (16 images) and written by a version that logs per-step data
  [ -f "$1/results.jsonl" ] && [ "$(wc -l < "$1/results.jsonl")" -ge 16 ] && grep -q '"r_traj"' "$1/results.jsonl"
}

maybe () {  # maybe <dir> <run.py args...>
  local D=$1; shift
  if done_already "$D"; then echo "--- skip $D (done)"; else run "$@"; fi
}

for R in lum mask sym; do
  maybe "outputs/none_${R}_b0_eta0" --method none --reward "$R"
  for B in 100 300; do
    maybe "outputs/tweedie_${R}_b${B}_eta0" --method tweedie --reward "$R" --beta "$B"
  done
  for B in 100 300 1000 5000; do
    maybe "outputs/tweedie_tr_${R}_b${B}_eta0_rho0.2" --method tweedie_tr --reward "$R" --beta "$B" --rho 0.2
    maybe "outputs/tweedie_ts_${R}_b${B}_eta0" --method tweedie_ts --reward "$R" --beta "$B"
  done
  for RHO in 0.05 0.5; do
    maybe "outputs/tweedie_tr_${R}_b1000_eta0_rho${RHO}" --method tweedie_tr --reward "$R" --beta 1000 --rho "$RHO"
  done
done

if [ "${RUN_IR:-0}" = "1" ]; then
  R=ir
  maybe "outputs/none_${R}_b0_eta0" --method none --reward "$R"
  for B in 2 10 50; do
    maybe "outputs/tweedie_${R}_b${B}_eta0" --method tweedie --reward "$R" --beta "$B"
    maybe "outputs/tweedie_tr_${R}_b${B}_eta0_rho0.2" --method tweedie_tr --reward "$R" --beta "$B" --rho 0.2
    maybe "outputs/tweedie_ts_${R}_b${B}_eta0" --method tweedie_ts --reward "$R" --beta "$B"
    maybe "outputs/lidar_${R}_b${B}_eta0" --method lidar --reward "$R" --beta "$B"
  done
fi
echo "=== ALL RUNS COMPLETED $(date +%H:%M:%S) ==="

echo "=== Computing Metrics (eval.py) ==="
python eval.py --out outputs || echo "eval.py finished with warnings"
echo "=== Figures & tables (make_figures.py) ==="
python make_figures.py --out outputs --fig figures || echo "make_figures.py finished with warnings"
echo "=== Uploading to GitHub ==="
if [ -n "$GITHUB_TOKEN" ]; then
  python upload_results.py || echo "Upload failed, but outputs remain in volume"
else
  echo "GITHUB_TOKEN not set, outputs saved to local volume"
fi
echo "=== V4 DONE $(date +%H:%M:%S) ==="
