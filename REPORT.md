# Test-time guidance of Stable Diffusion 1.5 with reward gradients

YANG Shuoyi — 29 October 2026

**Summary.** When the reward is differentiable, plain Tweedie gradient guidance (DPS-style) raises the reward far more than LiDAR while HPSv2 stays essentially unchanged (CLIP drops slightly, by 0.014–0.023), but at β = 1000 it starts to reward-hack and at larger β it destroys the images. Step-by-step logs show how: the guidance push on the clean estimate x̂0 is concentrated in the first few of 50 steps, where x̂0 is a blurry average and the first-order Tweedie approximation is least valid, and the concentration grows with β. The first step alone moves x̂0 further than the norm of a whole latent; the decoded x̂0 becomes an out-of-distribution colour blob, the layout is locked within ~5 steps, and the remaining steps can only refine it. LiDAR hardly changes the samples: in 16 384 dimensions its kernel weights collapse onto ~2 of 32 lookahead samples from the very first step, after which its guidance term is exactly zero. A trust region on the step taken by the clean estimate (proposed, Section 6) removes the collapse: up to β = 5000 the images stay natural, none of the 96 images at β = 1000 and 5000 loses more than 0.05 HPSv2, fully clipped pixels stay at 0.5–4 % instead of 31–56 %, and the reward becomes monotone in β again. The price is conservatism: at matched reward it is statistically indistinguishable from plain guidance with a well-chosen β (one luminance comparison favours it by 0.010). Its benefit is robustness to β, not a better reward/quality frontier, and my runs do not separate whether the collapse is caused by when the push happens or only by how strong the guidance is (Section 6.4).

**How I got there.** (1) Implement the three references (unguided, LiDAR, plain Tweedie gradient guidance) and check every formula on a toy problem with known answers. (2) Run them with per-step logs, so that a failure can be located in time, not only observed at the end. (3) Let the diagnosis choose the method: the logs pointed at the size of the early steps, so the proposed method bounds those steps; a time-schedule ablation moves the push later instead. (4) Report what the method costs as well as what it fixes. Ideas that were designed and then dropped when the data contradicted their premise are listed in Section 7.

All numbers are means over 4 GenEval prompts (horse, cat, dog, car) × 4 seeds (0–3) = 16 images per setting unless stated otherwise. Figures are in `figures/` next to this report; the raw runs (images, per-step logs, metrics) are in `outputs/` on the `results` branch (copy that folder to `guidance/outputs/` to re-run the analysis scripts). The Reproduce section gives the command behind every table and figure.

## 1. Problem and setup

I sample from π(x0) ∝ p(x0)·e^{βR(x0)} by adding ∇log h_t(x_t) to the score at every step (primer Eq. 12). The methods differ only in how this term is estimated.

| Item | Setting |
|---|---|
| Model | Stable Diffusion 1.5, DDIM 50 steps, η = 0, CFG 7.5, fp16, one H100 |
| Rewards used for guidance | luminance (target 0.8), centred bright-disc mask, horizontal symmetry |
| Held-out metrics | CLIP score (ViT-L/14, 2.5·max(cos, 0)), HPSv2 v2.1 |
| Pairing | every method starts from the same noise for each (prompt, seed), so images compare one to one |
| β grids | chosen per reward because the reward scales differ: lum and mask 100–5000, symmetry 100–20000 (their values lie in [−0.3, 0]), ImageReward 2–50 (values ≈ [−2, 2]; prepared, not run, see Section 10) |

### How effectiveness is measured

A higher reward alone is not the goal: the target is π, which only reweights what p can produce, and the reward can be raised by breaking the image. A method is therefore judged on four things:

1. **Reward against held-out quality** (CLIP for prompt alignment, HPSv2 for human preference, neither used for guidance), compared at several β: a method is better if it reaches a higher reward at the same quality.
2. **Consistency with π**: under π_β the expected reward must increase with β (Section 4.4). A reward that falls as β grows means the sampler has left π.
3. **Image statistics** that expose specific failures: the fraction of fully clipped pixels (over-exposure, pure black) and the luminance spread.
4. **Cost**: wall-clock time per image, since the number of UNet forward passes ignores backpropagation.

Per-step logs then explain *why* a method behaves as it does.

## 2. Methods

| Method | Estimate of log h_t | How it is used | Uses |
|---|---|---|---|
| `none` | — | unguided | — |
| `lidar` (Kim et al., 2026) | Gaussian-kernel average over 32 lookahead samples (10-step DDIM), primer Eq. 16 | closed-form gradient, Eq. 17 | R values |
| `tweedie` (DPS-style; Chung et al. 2023, Bansal et al. 2024) | β·R(D(x̂0(x_t))) (Eq. 14) | gradient w.r.t. x_t through UNet, VAE and R; ε̃ = ε − σ_t·g | ∇R |
| `tweedie_tr` (proposed) | same as `tweedie` | step rescaled so that ‖Δx̂0‖ ≤ ρ·√d·r_t (Section 6) | ∇R |
| `tweedie_ts` (ablation) | same as `tweedie` | strength β_t = β·ᾱ_t, increasing over time (TFG, Ye et al. 2024) | ∇R |

**Correctness checks** (`tests/test_math.py`, 4-D Gaussian toy with known answers): the DDIM step equals `diffusers.DDIMScheduler` to 1e-7; Tweedie guidance with a linear reward lands on the exact mean of π; LiDAR's Eq. 17 equals autograd to 2e-7; the trust region with a very large radius reproduces plain Tweedie guidance. Two side observations from the toy: with an exact score, 50 DDIM steps already shrink the standard deviation (0.475 instead of 0.5; 0.452 with η = 1), and SD's p_T is not exactly N(0, I) (α_T ≈ 0.07 at t = 981), so some loss of diversity is not caused by guidance.

**Per-step logs** (every run): reward of the decoded x̂0 every 5 steps; push of guidance on x̂0, σ_t²/α_t·‖g‖; for LiDAR the effective number of lookahead samples ESS = 1/Σw_i².

## 3. Main results (baselines)

| Reward | Method | β | Reward ↑ | CLIP ↑ | HPSv2 ↑ | s / image |
|---|---|---|---|---|---|---|
| lum | none | – | −0.165 | 0.600 | 0.268 | 1.3 |
| lum | tweedie | 200 | −0.075 | 0.586 | 0.265 | 4.8 |
| lum | tweedie | 1000 | −0.008 | 0.577 | 0.243 | 4.8 |
| lum | tweedie | 5000 | −0.002 | 0.546 | 0.153 | 4.9 |
| lum | lidar | 200 / 1000 / 5000 | −0.146 / −0.140 / −0.135 | ≈ 0.59–0.60 | ≈ 0.27 | 3.7 |
| mask | none | – | −0.242 | 0.600 | 0.268 | 1.3 |
| mask | tweedie | 200 | −0.107 | 0.577 | 0.261 | 4.8 |
| mask | tweedie | 1000 | −0.039 | 0.586 | 0.229 | 4.9 |
| mask | tweedie | 5000 | −0.032 | 0.500 | 0.116 | 4.9 |
| mask | lidar | 200 / 1000 / 5000 | −0.234 / −0.230 / −0.224 | ≈ 0.60 | ≈ 0.27 | 3.7 |
| sym | none | – | −0.126 | 0.600 | 0.268 | 1.3 |
| sym | tweedie | 1000 | −0.021 | 0.591 | 0.234 | 4.8 |
| sym | tweedie | 5000 | −0.039 | 0.535 | 0.130 | 4.8 |
| sym | tweedie | 20000 | −0.146 | 0.499 | 0.126 | 4.8 |
| sym | lidar | 1000 / 5000 / 20000 | −0.124 / −0.123 / −0.123 | ≈ 0.60 | ≈ 0.27 | 3.7 |

![Reward vs fully clipped pixels, vs HPSv2 and vs time, luminance](figures/tradeoff_lum.png)
![Reward vs fully clipped pixels, vs HPSv2 and vs time, mask](figures/tradeoff_mask.png)
![Reward vs fully clipped pixels, vs HPSv2 and vs time, symmetry](figures/tradeoff_sym.png)

The trade-off plots include the proposed method and the ablation of Section 6: left, fully clipped pixels (computed from the images); middle, HPSv2; right, time. Point labels are β.
![Images, symmetry (seed 0; columns car, cat, dog, horse)](figures/grid_sym.jpg)

Other grids: `figures/grid_lum.jpg`, `figures/grid_mask.jpg`.

**Reading.** Without breaking the images, gradient guidance wins clearly: on luminance at β = 200 it moves the reward from −0.165 to −0.075 with HPSv2 essentially unchanged (0.268 → 0.265, no image losing more than 0.05), while the best LiDAR setting reaches −0.135. On the mask, −0.242 → −0.107 against −0.224. CLIP is not entirely unaffected: paired over the same 16 images it drops by 0.014 [0.006, 0.022] on luminance at β = 200, 0.023 [−0.001, 0.048] on the mask at β = 200 and 0.018 [0.003, 0.033] on symmetry at β = 100, small next to the gap in reward to LiDAR. At β = 1000 HPSv2 falls by 9–15 %, at β = 5000 by 43–57 %, and 15–16 of 16 images lose more than 0.05 HPSv2.

## 4. Why gradient guidance breaks: analysis

### 4.1 Where: the push is front-loaded at every β

![Per-step diagnostics, symmetry](figures/steps_sym.png)
![Per-step diagnostics, luminance](figures/steps_lum.png)

*Evidence.* The first-step push divided by β is the same at every β (0.85 lum, 0.93 mask, 0.90 sym), because all runs start from the same noise. At the smallest β of the baseline runs (200, lum and mask), 77–87 % of the total push happens in the first 10 of 50 steps; at β = 5000, 96–98 %; on luminance the share grows from 87 % (β = 200) to 93 % (β = 1000) and 98 % (β = 5000). Step 0 alone moves x̂0 by 170 (lum) to 185 (mask) on average at β = 200, and by 134–1988 per image at sym β = 1000, against a latent norm of √16384 ≈ 128. The bottom-right panel of the step plots shows the cumulative share of the push (all guided methods at β = 1000); the dotted line marks step 10. In the top-right panel the push of plain guidance starts at about 10³ and decays by about five orders of magnitude.

*Explanation.* With ε̃ = ε − σ_t·g and g = β·∇_{x_t}R(D(x̂0)), the clean guess moves by Δx̂0 = (σ_t²/α_t)·g. The prefactor σ_t²/α_t falls from ≈ 15 at the first step (t = 981) to ≈ 0.002 at the last; the gradient itself also changes with t, and the net profile is the one measured above. Only the first step is exactly proportional to β, since all runs start from the same noise; after it the trajectories differ. The front-loading is nevertheless present at every β and grows with β, so a larger β makes the problem worse, not only larger.

*Why this is a fragile place to push.* The primer notes that h_T is roughly constant: at high noise x_t carries almost no information about x0, so the true ∇log h_t is small. The Tweedie estimate replaces the broad posterior p(x0 | x_t) by its mean, a blurry average, and differentiates the reward of that single image. It is most confident exactly where it should be least. This is the "first-order Taylor approximation" criticism of the LiDAR paper (error growing with λ), here measured step by step; DSG (Yang et al. 2024) calls the same effect the Jensen gap. Section 4.2 shows that it is through these steps that large β breaks the image. Whether the same amount of guidance would do less harm later in the chain is a separate question that my data do not settle (Section 6.4).

### 4.2 What it does to the sample: an out-of-distribution first step, then a locked layout

![x̂0 every 5 steps: selected failures of plain guidance, each followed by the trust region on the same noise](figures/error_cases_traj.png)

*Evidence* (x̂0 at steps 0, 5, …, 49). The failure rows were chosen to show each reward's failure mode. Each is followed by the trust region (Section 6) at the same β and from the same noise; those rows were not selected, and across the six settings at β = 1000 and 5000, none of the 96 trust-region images loses more than 0.05 HPSv2 against its unguided counterpart (worst −0.042). Without guidance, x̂0 at step 0 is a blurry dog and the face is formed by step 5. With plain guidance, x̂0 at step 0 is already a saturated neon blob in every failure row: the first step pushed the latent where the decoder produces no natural image. By step 5 the layout is fixed (a flat silhouette, a dark silhouette on a white field, two yellow discs on black) and the next 45 steps only sharpen it. Several final images keep a grainy texture, consistent with latents the denoiser does not recognise. The trust-region rows start like the unguided one and develop into natural images: a more frontal dog, a sharp car in a bright street, the same dog with darker surroundings.

*Overshoot.* On symmetry the reward of x̂0 right after the first guided step is −0.38 on average at β = 1000 (−0.41 at β = 5000, −0.43 at β = 20000), worse than −0.08 without guidance: the first step overshoots past the improvement it aims at.

### 4.3 How each reward gets satisfied: reward-specific hacking modes

| Reward | Setting | mean luminance | luminance std | fully clipped pixels | What the images show |
|---|---|---|---|---|---|
| — | none | 0.40 | 0.26 | 1.4 % | natural photos |
| lum | β = 200 / 1000 / 5000 | 0.53 / 0.72 / 0.81 | 0.30 / 0.31 / 0.29 | 2.8 / 10.9 / 35.1 % | brighter scenes, then blown-out white fields with dark object silhouettes |
| mask | β = 200 / 1000 / 5000 | 0.25 / 0.12 / 0.09 | 0.18 / 0.17 / 0.19 | 0.5 / 2.8 / 55.6 % | darker, flatter images; at 5000 black frames with yellow blobs at the disc |
| sym | β = 1000 / 5000 / 20000 | 0.31 / 0.26 / 0.32 | 0.22 / 0.26 / 0.31 | 6.3 / 30.6 / 32.3 % | frontal objects or flat symmetric silhouettes; at ≥ 5000 abstract symmetric colour fields |

(`figures/per_image_stats.csv`, from `analysis_error_cases.py`.)

- **Luminance is not reached by washing the image out.** Contrast goes *up* (std 0.26 → 0.31), and the clipped fraction grows 25×. The reward is satisfied by saturating large regions to white while keeping dark structure. A possible amplifier (hypothesis, not tested): the decoder output is clamped to [0, 1], so clipped pixels have zero gradient and further brightening must come from the remaining pixels, which pushes more of them into saturation.
- **The mask is reached by darkening everything outside the disc**, mean luminance 0.40 → 0.09, and at β = 5000 more than half of the pixels are pure black or white: the image becomes the target pattern itself.
- **Symmetry has two routes.** Either the object turns to face the camera, as the car of seeds 0 and 1 does, or it is sacrificed: the dog of seed 0 becomes a flat symmetric silhouette and the cat of seed 1 a small black silhouette in the centre. (The unguided cats are already frontal close-ups.) A third case: horse s3 keeps its side view, loses only 0.027 HPSv2, and the reward improves through a uniform green background, i.e. the reward is gained where it is cheapest, not on the object.

### 4.4 The sampler leaves π: reward is not monotone in β

On symmetry the final reward goes −0.021 → −0.039 → −0.146 for β = 1000 → 5000 → 20000. The drop from 5000 to 20000 is well beyond noise (paired difference −0.107 [−0.140, −0.072], 15 of 16 images lower); the one from 1000 to 5000 is borderline; at β = 20000 the reward is no better than without guidance. Under π_β ∝ p·e^{βR}, d/dβ E_π[R] = Var_π(R) ≥ 0, so the expected reward of exact samples can only increase with β. The decrease shows directly that at large β the sampler is not approximating π any more: the overshooting steps take samples off the data manifold, where the model can no longer produce a coherent image and even the reward it was pushed towards degrades.

### 4.5 What the data does not support

- **No evidence that the size of the first-step overshoot predicts which image collapses.** On sym β = 1000, Spearman correlations between the final HPSv2 and the reward of x̂0 after step 0, or the step-0 push, are both −0.10; with 16 images the 95 % interval is roughly −0.57 to 0.42, so a moderate relation cannot be excluded. Every image is overshot at step 0 (16 of 16); whether it recovers into a plausible image depends on something these logs do not show.

## 5. Why LiDAR barely moves: analysis

*Evidence.* ESS is 1.9 at step 0 (out of 32 lookahead samples), below 1.1 in 82–90 % of all steps, and never above 9 across all runs. When ESS ≈ 1, the push in `figures/steps_*.png` drops to 1e-9–1e-14. Most final images are nearly identical to the unguided ones; a few change composition in the first steps, where ESS ≈ 2 still lets the reward choose between two samples (e.g. the car at luminance β = 5000). The rewards move by at most 0.03.

*Explanation, mechanism 1 — weight collapse.* The log-weights are −‖x_t − α_t x̂0^i‖²/(2σ_t²). The difference between two lookahead samples is ≈ α_t⟨x_t, x̂0^i − x̂0^j⟩/σ_t² plus a norm term. At t = 981 (α_t ≈ 0.07), with ‖x_t‖ and ‖x̂0^i − x̂0^j‖ both of order 10² in 16 384 dimensions, the inner product is of order 10² and the log-weight gaps are of order 10 nats (back-of-envelope, not measured). A softmax over logits spread by ~10 nats keeps one or two samples, which matches the measured ESS of 1.9. As σ_t shrinks the gaps only grow. When the weights are exactly one-hot, w^R = w and Eq. 17 gives exactly zero: LiDAR then stops guiding entirely, whatever β is. This is why the LiDAR rows barely change between β = 200 and 20000. The collapse follows from the kernel width σ_t of primer Eq. 16; a wider kernel (a temperature) would keep more samples alive at the price of a more biased estimate of h_t. I did not test this, so the conclusion concerns LiDAR as specified in the primer.

*Mechanism 2 — the pool.* Even with working weights LiDAR can only pull towards its lookahead samples. I did not log their rewards; as a proxy, the best of the 16 unguided final images (same distribution) reaches −0.193 on the mask, where gradient guidance reaches −0.107, but −0.047 on symmetry. The pool is therefore a real limit for the mask and a weak one for symmetry; what stops LiDAR on all three rewards is the weight collapse.

*Caveat.* The LiDAR paper reports gains on SDXL with 3 lookahead samples, a 3-step solver and different (semantic, aesthetic) rewards. My rewards are pixel-level structural constraints and I use 32 samples and 10 steps. The conclusions hold for this setting only.

## 6. Proposed method: trust region on the clean guess (v4)

Sections 4.1–4.4 point at the size of the early steps, not at the gradient direction. `tweedie_tr` keeps the exact Tweedie gradient and rescales each step so that

‖Δx̂0‖ ≤ ρ·√d·r_t,  r_t = σ_t·√(v / (α_t² v + σ_t²)),

where r_t is the posterior standard deviation of x0 given x_t under a unit-variance prior (v = 1, so r_t = σ_t for SD's schedule). x̂0 is the posterior mean, and the posterior mass lies roughly within √d·r_t of it; a step that moves x̂0 further than a fraction ρ of that radius takes it to a region the model considers implausible. Unlike DSG, which always normalises the step onto a sphere of radius √n·σ_t, this only clips, so small (late) steps are unchanged and β keeps its meaning there. `tweedie_ts` (β_t = β·ᾱ_t) is the heuristic ablation: it moves the push later without any trust region.

**Questions for v4:** Is the first-step push capped as intended? Does `tweedie_tr` avoid the collapse at β = 5000? Is the symmetry reward monotone in β again? At matched reward, are its images better than those of plain guidance (HPSv2, paired over the 16 (prompt, seed) pairs)?

### 6.1 Results

| Reward | Method | β (ρ) | Reward ↑ | fully clipped px | step-0 push on x̂0 | push share, first 10 steps | reward of x̂0 after step 0 | HPSv2 |
|---|---|---|---|---|---|---|---|---|
| lum | none | – | −0.165 | 1.4 % | – | – | – | 0.268 |
| lum | tweedie | 100 / 300 / 1000 / 5000 | −0.108 / −0.053 / −0.008 / −0.001 | 2.6 / 4.5 / 10.9 / 35.1 % | 84 / 254 / 848 / 4236 | 0.87 / 0.89 / 0.93 / 0.98 | −0.074 / −0.029 / −0.017 / −0.016 | 0.266 / 0.257 / 0.243 / 0.153 |
| lum | tweedie_tr | 100 / 300 / 1000 / 5000 (0.2) | −0.121 / −0.097 / −0.072 / −0.044 | 2.7 / 2.4 / 2.6 / 4.0 % | 25.5 | 0.81 / 0.67 / 0.47 / 0.33 | −0.147 | 0.267 / 0.267 / 0.266 / 0.267 |
| lum | tweedie_ts | 100 / 300 / 1000 / 5000 | −0.162 / −0.157 / −0.142 / −0.081 | 1.3 / 1.3 / 1.3 / 2.8 % | 0.5 / 1.5 / 4.9 / 24.5 | 0.37–0.39 | −0.202 … −0.146 | 0.268 / 0.268 / 0.269 / 0.266 |
| mask | none | – | −0.242 | 1.4 % | – | – | – | 0.268 |
| mask | tweedie | 100 / 300 / 1000 / 5000 | −0.154 / −0.082 / −0.039 / −0.032 | 0.8 / 1.1 / 2.8 / 55.6 % | 94 / 278 / 931 / 4658 | 0.82 / 0.74 / 0.81 / 0.96 | −0.107 / −0.135 / −0.177 / −0.191 | 0.263 / 0.261 / 0.229 / 0.116 |
| mask | tweedie_tr | 100 / 300 / 1000 / 5000 (0.2) | −0.186 / −0.162 / −0.135 / −0.101 | 1.2 / 1.3 / 1.3 / 1.3 % | 25.5 | 0.77 / 0.59 / 0.42 / 0.31 | −0.148 | 0.268 / 0.268 / 0.265 / 0.259 |
| mask | tweedie_ts | 100 / 300 / 1000 / 5000 | −0.239 / −0.233 / −0.211 / −0.126 | 1.2–1.3 % | 0.5 / 1.6 / 5.4 / 26.9 | 0.38–0.41 | −0.196 … −0.147 | 0.268 / 0.267 / 0.265 / 0.264 |
| sym | none | – | −0.125 | 1.4 % | – | – | – | 0.268 |
| sym | tweedie | 100 / 300 / 1000 / 5000 | −0.054 / −0.026 / −0.021 / −0.039 | 1.4 / 1.0 / 6.3 / 30.6 % | 88 / 270 / 903 / 4522 | 0.83 / 0.84 / 0.91 / 0.96 | −0.087 / −0.263 / −0.381 / −0.408 | 0.268 / 0.262 / 0.234 / 0.130 |
| sym | tweedie_tr | 100 / 300 / 1000 / 5000 (0.2) | −0.081 / −0.066 / −0.051 / −0.030 | 1.5 / 1.2 / 0.9 / 0.5 % | 24.8 / 25.5 / 25.5 / 25.5 | 0.77 / 0.61 / 0.44 / 0.34 | −0.044 | 0.273 / 0.269 / 0.265 / 0.257 |
| sym | tweedie_ts | 100 / 300 / 1000 / 5000 | −0.123 / −0.116 / −0.094 / −0.031 | 0.4–1.3 % | 0.5 / 1.6 / 5.2 / 26.1 | 0.38–0.49 | −0.079 … −0.039 | 0.269 / 0.268 / 0.267 / 0.262 |

ρ sensitivity at β = 1000 (ρ = 0.05 / 0.2 / 0.5): lum −0.125 / −0.072 / −0.039, mask −0.196 / −0.135 / −0.085, sym −0.085 / −0.051 / −0.023, fully clipped pixels ≤ 2.8 % in every case; HPSv2 lum 0.269 / 0.266 / 0.261, mask 0.266 / 0.265 / 0.245, sym 0.266 / 0.265 / 0.251. Full tables with CLIP: `figures/table_*.md`. All three gradient variants take 4.8 s per image. Images: `figures/grid_*.jpg` (in the grids, `tweedie_tr` rows are ordered ρ = 0.05 at β = 1000, then ρ = 0.2 at β = 100 / 300 / 1000 / 5000, then ρ = 0.5 at β = 1000; the row labels show β only).

### 6.2 What the trust region achieves

- **It caps the first steps as designed.** The step-0 push is 25.5 for every β at ρ = 0.2 (0.2·√16384·σ_t with σ_t ≈ 1), instead of 84–4658. At β = 1000 the first 10 steps are scaled down to 10–15 % of their raw size on average (2–3 % at ρ = 0.05), and the share of the push spent in those steps falls from 0.81–0.93 to 0.42–0.47.
- **No first-step overshoot.** On symmetry the reward of x̂0 after step 0 is −0.044, better than unguided (−0.08), whereas plain guidance gives −0.26 to −0.41 at β = 300–5000.
- **No collapse up to β = 5000.** Fully clipped pixels stay at 0.5–4.0 % against 30.6–55.6 % for plain guidance at β = 5000 (left panel of the trade-off plots), HPSv2 stays at 0.259–0.267 against 0.116–0.153 for plain guidance and 0.268 unguided (paired difference to unguided −0.001, −0.009, −0.011 for lum, mask, sym), CLIP at 0.575–0.591 against 0.500–0.546 and 0.600, no image at β = 1000 or 5000 loses more than 0.05 HPSv2 against its unguided counterpart (worst −0.042), and the β = 5000 images in the grids are natural photos of the prompted object.
- **Brightening by content, not by over-exposure.** In the luminance grid, the trust region at every β ≥ 300 (and plain guidance at β = 300) makes images brighter by changing what is depicted: the brown-and-white horse becomes white, the car stands in a bright street. This is the kind of reweighting of p that π asks for, in contrast with the blown-out fields of plain guidance at β ≥ 1000.
- **The reward is monotone in β for all three rewards** (sym: −0.081, −0.066, −0.051, −0.030), as it must be under π_β (Section 4.4). This is consistent with staying closer to π, not a proof of it: clipping changes the sampler, and the trust-region sampler is not an exact sampler of π either.

### 6.3 What it costs: conservatism

- **Less reward per β.** At β = 1000, −0.072 vs −0.008 (lum), −0.135 vs −0.039 (mask), −0.051 vs −0.021 (sym). Once clipping is active, ρ rather than β sets the strength of the early steps.
- **It keeps the unguided composition.** On the mask, plain guidance at β = 300 (mask grid) satisfies the reward with natural images by re-composing the scene: the subject becomes smaller and centred and the surroundings darker (cat in a dark doorway, a small dog in the middle of a path). With the trust region the close-up framing of the unguided image is kept and only the edges darken, so even β = 5000 reaches −0.101. Section 4.2 showed that the layout is decided in the first ~5 steps: the same early push that breaks images at large β is what allows legitimate changes of composition at moderate β. Capping it removes both.
- **At matched reward the two look alike.** Plain guidance with a well-chosen β and the trust region give similar image statistics: lum −0.075 vs −0.072 (clipped 2.8 vs 2.6 %), mask −0.082 vs −0.085 (1.1 vs 0.9 %), sym −0.026 vs −0.023 (1.0 vs 0.6 %). HPSv2 agrees. Paired over the same 16 (prompt, seed) pairs, with 95 % bootstrap intervals:

| Reward | Trust region (ρ = 0.2) | Plain guidance | Rewards | ΔHPSv2 (trust − plain) | Images where trust is better |
|---|---|---|---|---|---|
| lum | β = 1000 | β = 200 | −0.072 vs −0.075 | +0.002 [−0.003, +0.007] | 10 / 16 |
| lum | β = 5000 | β = 300 | −0.044 vs −0.053 | +0.010 [+0.002, +0.019] | 12 / 16 |
| mask | β = 5000 | β = 200 | −0.101 vs −0.107 | −0.002 [−0.014, +0.010] | 6 / 16 |
| sym | β = 1000 | β = 100 | −0.051 vs −0.054 | −0.004 [−0.010, +0.002] | 6 / 16 |
| sym | β = 5000 | β = 300 | −0.030 vs −0.026 | −0.005 [−0.013, +0.004] | 6 / 16 |

  Only the luminance comparison at β = 5000 separates them (higher reward and higher HPSv2 for the trust region); the others are within noise. The trust region therefore does not move the reward/quality frontier in general; its benefit is that it removes the narrow window of safe β (100–300 here) and the collapse beyond it.
- **A looser radius is not better.** At ρ = 0.5, β = 1000 the reward approaches plain guidance at β = 300 (mask −0.085 vs −0.082, sym −0.023 vs −0.026) but HPSv2 is lower: −0.016 [−0.026, −0.005] on the mask, −0.010 [−0.020, −0.002] on symmetry (lum: +0.004, within noise). This setting combines a looser early cap with the full strength of β = 1000 in the late steps, where the cap is not active; these runs do not separate which of the two costs quality.

### 6.4 Time schedule (ablation)

β_t = β·ᾱ_t also avoids the collapse (clipped pixels ≤ 2.8 % at every β) and moves the push towards the middle of the chain (first-10-step share 0.37–0.49), but it needs a much larger β for a given reward: at β = 5000 it reaches −0.081 (lum) and −0.126 (mask), between plain guidance at β = 100 and β = 200, and less than the trust region at the same β (−0.044, −0.101); on symmetry the two are equal (−0.031 vs −0.030). HPSv2 stays at 0.262–0.269 for every β, and at matched reward it is indistinguishable from plain guidance (paired ΔHPSv2 within ±0.003: lum β = 5000 vs plain β = 200, mask β = 5000 vs β = 200, sym β = 5000 vs β = 300). Moving the push later is enough to stop the collapse, but this does not by itself show that timing is what matters: at matched reward the schedule behaves like plain guidance at a smaller β, and so does the trust region (Section 6.3). Both interventions also weaken the guidance overall, and these runs cannot separate the two effects. The evidence that the collapse happens through the early steps comes from the trajectories of Section 4.2; a direct test of timing would be plain guidance at large β with no guidance in the first k steps (`--guide_start`), which I did not run. Between the two interventions, bounding how large each step may be gives more reward for the same β than moving the push later.

## 7. Ideas tried and dropped

| Idea | Premise | Why it was dropped |
|---|---|---|
| **Gaussian-prior Jacobian** (`tweedie_scaled`): skip the UNet backpropagation and replace ∂x̂0/∂x_t by κ_t·I, κ_t = α_t/(α_t² + σ_t²) (exact for unit-variance Gaussian data), instead of the naive I/α_t | The naive shortcut overshoots by orders of magnitude at high noise (toy: guided mean 14.2 instead of 1.5), so a better Jacobian would make cheap guidance safe | It is exact on the Gaussian toy by construction, so the toy is no evidence. On SD, the *exact* gradient (full backprop) already moves x̂0 by 84–4658 in the first step (β = 100–5000): the Jacobian is not where the problem is. Not run on SD. |
| **Hybrid**: LiDAR for the first half of the steps, gradient guidance after | LiDAR averages over many lookahead samples early, when the Tweedie gradient is unreliable; the gradient takes over when x̂0 is sharp | ESS is already 1.9 at step 0: LiDAR has no early phase in which it averages, so there is nothing to hand over from. Implemented, not run. |
| **Smoothed estimate** (LGD-MC): average the reward over Gaussian samples around x̂0 instead of using the point x̂0 | A point estimate is overconfident early | For a linear reward and a Gaussian posterior, the smoothed gradient equals the Tweedie gradient exactly (the toy shows Tweedie guidance is exact there), so it cannot reduce the early push for luminance, the most linear of the three rewards. Kept as a next step for symmetry and the mask. |
| **Naive Jacobian-free guidance** (`tweedie_nounet`) | Cheapest gradient variant | One run at β = 20 only (reward −0.165 → −0.160); superseded once the exact gradient was shown to overshoot. |

## 8. Discussion

**Gradient guidance vs LiDAR in this setting.** LiDAR's motivation is to avoid backpropagation; here backpropagation costs 4.8 s per image against 3.7 s for LiDAR, and LiDAR's weights collapse in 16 384 dimensions. For pixel-level rewards on SD 1.5 the gradient is both affordable and far more effective; its weakness is stability, not cost.

**Why not just change the prompt?** "A bright photo of a cat" may brighten the image, but a prompt cannot state a target luminance, a centred disc or pixel-level symmetry, and SD 1.5's text encoder handles such attributes poorly. A reward is an exact, computable target, and β controls how far the sampler may move away from p to meet it.

**Why not fine-tune?** Fine-tuning on reward-weighted data targets the same π ∝ p·e^{βR}. The difference is where the compute is paid: once at training time (then sampling is as fast as plain SD) or at every sample (no training, but 3.7× slower here). Test-time guidance is preferable when the reward or β changes often; fine-tuning when one reward is used for many samples.

**Predictions for changes not tested** (reasoned, not measured):
- *Larger ρ* moves the trust region towards plain guidance (ρ → ∞ recovers it exactly, shown on the toy). Measured at β = 1000: the reward rises towards plain guidance and HPSv2 falls (Section 6.3). At ρ ≥ 1 the first-step cap (≥ 128) exceeds the raw push at β ≤ 100 and the method should be close to plain guidance there; at larger β it should collapse once ρ·√d·r_t allows an off-manifold first step.
- *More lookahead samples for LiDAR* (e.g. 256) should help little: the collapse comes from the dimension, not from the number of samples, so ESS should stay of order 1; only the "best of n" pool limit improves.
- *Stochastic sampling* (η > 0) adds fresh noise after each step, which may partly repair an off-manifold early step; plain guidance would probably collapse at a somewhat larger β.
- *Fewer sampling steps* make each step larger; the first-step push of plain guidance does not depend on the number of steps, so the collapse threshold in β should stay roughly the same, while the trust region's cap is per step and would allow less total push early.
- *ImageReward* (prepared, not run), the one semantic reward and the kind of reward the LiDAR paper reports gains on:
  - *LiDAR should still barely move.* The kernel weights w of Eq. 16 depend only on the distances between x_t and the lookahead samples, not on R; once w is one-hot, reweighting by e^{βR} leaves it one-hot and Eq. 17 is zero. The collapse is a property of the dimension, so it should hold for any reward. Only in the first few steps, where ESS ≈ 2, can the reward choose between the two surviving samples.
  - *Plain gradient guidance should again push mostly in the first steps*, since the prefactor σ_t²/α_t (≈ 15 at the first step, ≈ 0.002 at the last) does not depend on the reward; the exact share depends on how ‖∇R‖ changes with t, which is not known for ImageReward.
  - *Whether the trust region helps is open.* ImageReward is a neural network, and its gradient can raise the score through small adversarial changes that a person would not see as an improvement. The trust region limits how far each step moves x̂0, not in which direction, so it would not prevent such changes; HPSv2 would be the check.

## 9. Cost

Per image: 1.3 s unguided, 4.8 s for `tweedie` (3.7×), 3.7 s for LiDAR including its share of the lookahead samples (130 UNet calls per image). On this hardware the backpropagation that LiDAR avoids costs only 1.3× LiDAR itself. `tweedie_tr` and `tweedie_ts` add no network evaluation to `tweedie` and also take 4.8 s per image.

## 10. Limitations

- 16 images per setting, 4 per prompt: CLIP/HPSv2 differences of a few 1e-3 are within noise, and per-prompt observations are anecdotal.
- ImageReward was not run: its weights could not be downloaded in the first container, and there was no time left for a re-run. The code path exists (`--reward ir`, β grid 2–50) and `check_imagereward.py` compares the differentiable score with the official `rm.score()` before any run, but no result in this report concerns ImageReward, the one semantic reward of the four.
- CLIP and HPSv2 are themselves learned models; they detect gross failures, not subtle ones.
- No measure of distance to π itself: with 16 images, importance-weighted estimates of E_π[R] degenerate at the β used here.
- One `tweedie_nounet` run only (β = 20, Jacobian replaced by I/α_t), too little to conclude anything.
- The trust-region radius uses a unit-variance prior for the posterior spread (r_t = σ_t); real posteriors are neither isotropic nor Gaussian, and ρ is a hyperparameter like β (only 3 values tested, at one β).
- CLIP and HPSv2 of the baseline runs were computed on the GPU machine, those of the new runs on a different machine. The unguided-like run `tweedie_ts` at β = 100 (images nearly identical to unguided) scores 0.2682, the same as the unguided run, which suggests the two are comparable, but this is the only cross-check.
- Matched-reward comparisons pair settings whose rewards differ by up to 0.009, with 16 images each; the bootstrap intervals ignore that the 4 seeds of one prompt are correlated.
- The cosine between LiDAR's direction and the Tweedie gradient was logged with a float32 underflow (values up to 2·10⁵) and is not reported. The code is fixed, but LiDAR was not re-run, so there is no valid measurement of how the two directions agree.

## 11. Next steps

- Separate timing from strength: plain guidance at large β with guidance switched off for the first k steps (`--guide_start`), compared at matched reward with the trust region and the schedule.
- Estimate log h_t with uncertainty instead of a point mass: average the reward over samples from a Gaussian around x̂0 (LGD-MC, Song et al. 2023). For nearly linear rewards such as luminance this changes little, so it is most relevant to symmetry and the mask.
- Recurrence (re-noise and repeat a step, Universal Guidance / TFG) to let the model repair off-manifold steps.
- Gradient proposals inside SMC with importance weights (twisted diffusion sampler, Wu et al. 2023), to target π rather than just a high reward.
- ImageReward and more seeds per prompt.

## Reproduce

```bash
cd guidance
python -m tests.test_math                                # toy checks
nohup bash run_baselines.sh > log_baselines.txt 2>&1 &   # baselines (Section 3), then eval + figures
nohup bash run_experiments.sh > log_v4.txt 2>&1 &        # proposed method + ablation (Section 6)
python eval.py --out outputs                                 # CLIP / HPSv2 for every run that lacks them
python make_figures.py --out outputs --fig ../figures        # tables, trade-off plots, image grids, step plots
python analysis_error_cases.py --out outputs --fig ../figures  # Section 4.2–4.5 statistics and error-case figure
python check_imagereward.py                                  # before any ImageReward run (RUN_IR=1 bash run_experiments.sh)
```

## References

- Chung et al., Diffusion Posterior Sampling for General Noisy Inverse Problems, ICLR 2023.
- Bansal et al., Universal Guidance for Diffusion Models, ICLR 2024.
- Kim et al., Lookahead Sample Reward Guidance for Test-Time Scaling of Diffusion Models (LiDAR), ICML 2026, arXiv:2602.03211.
- Yang et al., Guidance with Spherical Gaussian Constraint for Conditional Diffusion (DSG), ICML 2024, arXiv:2402.03201.
- Ye et al., TFG: Unified Training-Free Guidance for Diffusion Models, NeurIPS 2024, arXiv:2409.15761.
- Song et al., Loss-Guided Diffusion Models for Plug-and-Play Controllable Generation, ICML 2023.
- Wu et al., Practical and Asymptotically Exact Conditional Sampling in Diffusion Models, NeurIPS 2023.
