#!/bin/bash
set -e

echo "=================================================="
echo "Starting Experiment 1/4: None (Baseline)"
echo "=================================================="
python run.py --method none --reward lum --save_traj

echo "=================================================="
echo "Starting Experiment 2/4: Tweedie (Exact)"
echo "=================================================="
python run.py --method tweedie --reward lum --beta 200 --save_traj

echo "=================================================="
echo "Starting Experiment 3/4: Tweedie No-UNet (Overshoot)"
echo "=================================================="
python run.py --method tweedie_nounet --reward lum --beta 20 --save_traj

echo "=================================================="
echo "Starting Experiment 4/4: LiDAR (Lookahead Baseline)"
echo "=================================================="
python run.py --method lidar --reward lum --beta 200 --lidar_n 32

echo "=================================================="
echo "Evaluating and Generating Summary Table"
echo "=================================================="
python eval.py --out outputs || echo "Eval finished with warnings"

echo "=================================================="
echo "Uploading Results to GitHub (if GITHUB_TOKEN set)"
echo "=================================================="
if [ -n "$GITHUB_TOKEN" ]; then
    python upload_results.py || echo "Upload failed, but outputs remain in volume"
else
    echo "GITHUB_TOKEN not set, outputs saved to local volume /workspace/outputs"
fi

echo "=================================================="
echo "ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
echo "=================================================="
