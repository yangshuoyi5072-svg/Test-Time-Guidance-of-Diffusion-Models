# Test-time guidance of Stable Diffusion 1.5 with reward gradients

Framework for the Davis assessment: steer SD 1.5 (DDIM, 50 steps, CFG 7.5) toward
high-reward samples, using ∇R, and compare with LiDAR.

## Setup

```bash
pip install -r requirements.txt
python -m tests.test_math        # CPU sanity checks of the sampler and guidance math (no GPU needed)
```

The model (`stable-diffusion-v1-5/stable-diffusion-v1-5`) is downloaded from Hugging Face on first run.

## Commands

| Result | Command |
|---|---|
| Unguided baseline (+ x̄0 trajectory strips) | `python run.py --method none --reward lum --save_traj` |
| Tweedie gradient, backprop through UNet | `python run.py --method tweedie --reward lum --beta 200 --save_traj` |
| Tweedie gradient, UNet Jacobian ignored | `python run.py --method tweedie_nounet --reward lum --beta 20` |
| LiDAR (Kim et al., 2026) | `python run.py --method lidar --reward lum --beta 200 --lidar_n 32` |
| Guidance only in late steps | add `--guide_start 0.5` |
| Stochastic sampler | add `--eta 1.0` |
| Held-out metrics + summary table | `python eval.py --out outputs` |

Each run writes `outputs/<method>_<reward>_b<beta>_eta<eta>/` with one PNG per (prompt, seed),
`results.jsonl` (reward, time, number of UNet calls, per-step guidance log) and `config.json`.
`eval.py` adds CLIP score and HPSv2 and writes `outputs/summary.csv`.

Rewards: `lum` (target luminance, `--lum_target`), `sym` (horizontal symmetry),
`mask` (bright centred disc), `ir` (ImageReward).

## Layout

```
src/sampler.py   DDIM/DDPM loop, Eqs. (4)-(5); guidance enters as eps_tilde = eps - sigma_t * g
src/sd.py        SD 1.5 wrapper: prompt encoding, CFG noise prediction, VAE decoding
src/rewards.py   the four differentiable rewards
src/guidance.py  TweedieGrad (through UNet / Jacobian ignored), LiDAR; add new methods here
src/metrics.py   CLIP score, HPSv2 (evaluation only)
run.py           generation for one setting
eval.py          held-out metrics and summary table
tests/           toy-Gaussian checks with exact answers
```

## Adding a method

Subclass `Guidance` in `src/guidance.py`, return `(eps, g)` with `g ≈ ∇_{x_t} log h_t(x_t)`,
and register it in `build_guidance` and in the `--method` choices of `run.py`.

## Notes / things to check

- **β depends on the reward.** The rewards have very different scales (R_lum ∈ [-1, 0], ImageReward ≈ [-2, 2]),
  so sweep β per reward.
- **`tweedie_nounet` overshoots at high noise.** It uses d x̄0/d x_t ≈ I/α_t. On the toy Gaussian
  (tests/test_math.py) the true Jacobian is α_t τ² / (α_t² τ² + σ_t²), much smaller than 1/α_t when
  σ_t ≈ 1, so the guided mean lands far beyond the target (14.2 instead of 1.5). Expect to need small β
  or `--guide_start`.
- **50-step sampling narrows the distribution** even with an exact score (toy test: std 0.475 for DDIM,
  0.452 for DDPM instead of 0.5; ≈0.5 with 1000 steps).
- **p_T is not exactly N(0, I)** for SD's schedule (α_T ≈ 0.07 at t = 981).
- **The VAE output is clamped to [0,1]**, which zeroes gradients on saturated pixels.
- **ImageReward:** the differentiable path uses `score_gard`. On first run, check that it agrees with
  `rm.score(prompt, pil_image)` on a saved image.
- **LiDAR in 16k dims:** the Gaussian weights of Eq. (16) are very peaked, so the softmax is close to one-hot
  except at very high noise. Log the effective number of lookahead samples if LiDAR behaves oddly.
- **Memory:** `tweedie` backprops through the UNet (CFG doubles the batch). Runs use batch size 1.
