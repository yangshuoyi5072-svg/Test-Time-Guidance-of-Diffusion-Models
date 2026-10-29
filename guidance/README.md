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

The report is `../REPORT.md` (Chinese version: `../REPORT_zh.md`) at the repository root; its figures are in `../figures/`
(regenerate them from here with `--fig ../figures`).
Run outputs (images, per-step logs, metrics) are in `outputs/` on the `results` branch; copy that folder
here as `guidance/outputs/` to re-run `eval.py`, `make_figures.py` or `analysis_error_cases.py`.

| Result in the report | Command |
|---|---|
| Toy-Gaussian checks of the sampler, Tweedie guidance, LiDAR Eq. 17, trust region (Section 2) | `python -m tests.test_math` |
| Baselines: unguided, plain Tweedie guidance at β = 200 / 1000 / 5000 (sym 1000 / 5000 / 20000), LiDAR (Section 3) | `nohup bash run_baselines.sh > log_baselines.txt 2>&1 &` |
| Proposed `tweedie_tr` (ρ = 0.2, β = 100–5000; ρ = 0.05 / 0.5 at β = 1000), ablation `tweedie_ts`, plain guidance at β = 100 / 300 (Section 6) | `nohup bash run_experiments.sh > log_experiments.txt 2>&1 &` |
| One setting, e.g. the proposed method | `python run.py --method tweedie_tr --reward sym --beta 1000 --rho 0.2 --save_traj` |
| CLIP score and HPSv2 for every run that lacks them | `python eval.py --out outputs` |
| Tables `figures/table_*.md`, trade-off plots, image grids, step plots `figures/steps_*.png` | `python make_figures.py --out outputs --fig ../figures` |
| Error-case statistics (Sections 4.2–4.5), `figures/per_image_stats.csv`, `figures/error_cases_traj.png` | `python analysis_error_cases.py --out outputs --fig ../figures` |
| Check ImageReward before running it (not run for the report) | `python check_imagereward.py`, then `RUN_IR=1 bash run_experiments.sh` |

Each run writes `outputs/<method>_<reward>_b<beta>_eta<eta>[_rho<rho>]/` with one PNG per (prompt, seed),
`results.jsonl` (reward, time, number of UNet calls, per-step guidance log), `config.json`, and after
`eval.py` a `metrics.jsonl` (CLIP, HPSv2).

Methods (`--method`): `none`, `tweedie` (gradient through UNet, VAE and reward), `tweedie_tr`
(proposed: same gradient, step on x̂0 clipped to ‖Δx̂0‖ ≤ ρ·√d·r_t), `tweedie_ts` (ablation: β_t = β·ᾱ_t),
`lidar` (Kim et al., 2026). Implemented but not used for the report's conclusions (Section 7 of the
report): `tweedie_nounet` (Jacobian replaced by I/α_t, one run), `tweedie_scaled` (Gaussian-prior
Jacobian), `hybrid` (LiDAR early, gradient late; `run_all.sh`, `run_hybrid.sh`).
Other options: `--eta 1.0` (stochastic sampler), `--guide_start 0.5` (guidance only in late steps).

Rewards (`--reward`): `lum` (target luminance, `--lum_target`), `sym` (horizontal symmetry),
`mask` (bright centred disc), `ir` (ImageReward).

## Layout

```
src/sampler.py   DDIM/DDPM loop, Eqs. (4)-(5); guidance enters as eps_tilde = eps - sigma_t * g
src/sd.py        SD 1.5 wrapper: prompt encoding, CFG noise prediction, VAE decoding
src/rewards.py   the four differentiable rewards
src/guidance.py  all guidance methods; add new methods here
src/metrics.py   CLIP score, HPSv2 (evaluation only)
run.py           generation for one setting
eval.py          held-out metrics and summary table
make_figures.py  tables and figures
analysis_error_cases.py  per-image statistics and error-case figure
check_imagereward.py     ImageReward sanity check
tests/           toy-Gaussian checks with exact answers
```

## Proposed: Tweedie gradient + trust region (`tweedie_tr`)

Per-step logs of the baseline show that the push of Tweedie gradient guidance on x̄0 is about
β·σ_t²·|∇R|: for every β ≥ 200, ≥ 77 % of the total push happens in the first 10 of 50 steps, and the
first step alone moves x̄0 further than the whole latent norm (≈128), exactly where the Tweedie
point estimate / first-order approximation is least valid (the LiDAR paper's critique; the
Jensen gap of DSG, Yang et al. 2024). `tweedie_tr` keeps the exact gradient but rescales each
step so that |Δx̄0| ≤ ρ·√d·r_t, with r_t the posterior std under a unit-variance prior
(r_t = σ_t for SD's schedule): the clean guess may move at most a fraction ρ of the radius of the
region the posterior considers plausible. `tweedie_ts` (β_t = β·ᾱ_t, TFG-style increasing schedule)
is the heuristic ablation.

## Per-step logs (for the step-by-step analysis)

Every run stores, for each image, in `results.jsonl`:
- `r_traj`: reward of the decoded clean guess x̄0 every 5 steps, for every method including `none`;
- `guidance_log`: per step `g_norm`, `dx0_norm` (= σ_t²/α_t · |g|, how far guidance moves x̄0),
  `r_x0hat`; for LiDAR also `ess` (effective number of lookahead samples) and, unless `--no_shadow`,
  `cos_tweedie` / `g_tweedie_norm`: the scaled Tweedie gradient computed at the same x_t but **not used**,
  to compare the two directions on the same trajectory (the baseline LiDAR runs logged this cosine with a
  float32 underflow, so it is not used in the report); for the hybrid, `phase` (`lidar` / `grad`).

The time spent on this monitoring (decoding x̄0, shadow gradients) is excluded from `time_s`.
`make_figures.py` turns these logs into `figures/steps_<reward>.png` (reward of x̄0, push per step, LiDAR ESS,
cumulative share of the push).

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
