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
| **Proposed: scaled Tweedie gradient** (no UNet backprop) | `python run.py --method tweedie_scaled --reward lum --beta 200` |
| LiDAR (Kim et al., 2026) | `python run.py --method lidar --reward lum --beta 200 --lidar_n 32` |
| **Hybrid**: LiDAR for the first half, scaled Tweedie gradient after | `python run.py --method hybrid --reward lum --beta 200 --switch 0.5` |
| **Full sweep**: phase 1 = each method alone (4 rewards × 4 methods × 3 β + unguided), phase 2 = hybrid | `nohup bash run_all.sh > log_all.txt 2>&1 &` |
| Hybrid again with another switch point | `bash run_hybrid.sh 0.3` |
| All tables and figures for the report | `python make_figures.py --out outputs --fig figures` |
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

## Proposed method: scaled Tweedie gradient

Gradient guidance needs ∂x̄0/∂x_t. The exact value requires backprop through the UNet (`tweedie`);
the naive shortcut uses I/α_t (`tweedie_nounet`), which overestimates it by orders of magnitude at
high noise (on the toy Gaussian: guided mean 14.2 instead of 1.5). `tweedie_scaled` uses
κ_t = α_t v / (α_t² v + σ_t²) instead: the exact Jacobian for Gaussian data with variance v
(second-order Tweedie). It tends to 1/α_t at low noise and to α_t v at high noise, costs the same as
the naive version (backprop through the VAE and R only), and is exact on the toy problem
(`python -m tests.test_math`).

## Proposed (v4): Tweedie gradient + trust region (`tweedie_tr`)

Per-step logs of the baseline show that the push of Tweedie gradient guidance on x̄0 is about
β·σ_t²·|∇R|: for every β, ≥ 77 % of the total push happens in the first 10 of 50 steps, and the
first step alone moves x̄0 further than the whole latent norm (≈128), exactly where the Tweedie
point estimate / first-order approximation is least valid (the LiDAR paper's critique; the
Jensen gap of DSG, Yang et al. 2024). `tweedie_tr` keeps the exact gradient but rescales each
step so that |Δx̄0| ≤ ρ·√d·r_t, with r_t the posterior std under a unit-variance prior
(r_t = σ_t for SD's schedule): the clean guess may move at most a fraction ρ of the radius of the
region the posterior considers plausible. `tweedie_ts` (β_t = β·ᾱ_t, TFG-style increasing schedule)
is the heuristic ablation. Run everything with `nohup bash run_experiments.sh > log_experiments.txt 2>&1 &`.

## Hybrid: LiDAR early, gradient late

The two families fail at opposite ends of the chain: early on, x̄0 is a blurry average and the Tweedie
gradient is unreliable, while LiDAR averages over many lookahead samples; late on, LiDAR's softmax
collapses onto one lookahead sample (gradient 0 or sudden jumps), while x̄0 is sharp and ∇R is accurate.
`--method hybrid` uses LiDAR for the first `--switch` fraction of the steps and `--hybrid_grad`
(default `tweedie_scaled`) afterwards.

## Per-step logs (for the step-by-step analysis)

Every run stores, for each image, in `results.jsonl`:
- `r_traj`: reward of the decoded clean guess x̄0 every 5 steps, for every method including `none`;
- `guidance_log`: per step `g_norm`, `dx0_norm` (= σ_t²/α_t · |g|, how far guidance moves x̄0),
  `r_x0hat`; for LiDAR also `ess` (effective number of lookahead samples) and, unless `--no_shadow`,
  `cos_tweedie` / `g_tweedie_norm`: the scaled Tweedie gradient computed at the same x_t but **not used**,
  to compare the two directions on the same trajectory; for the hybrid, `phase` (`lidar` / `grad`).

The time spent on this monitoring (decoding x̄0, shadow gradients) is excluded from `time_s`.
`make_figures.py` turns these logs into `figures/steps_<reward>.png`.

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
