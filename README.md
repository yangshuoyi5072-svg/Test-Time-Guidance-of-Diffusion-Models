# Test-time guidance of Stable Diffusion 1.5 with reward gradients

Framework for the Davis assessment: steer SD 1.5 (DDIM, 50 steps, CFG 7.5) toward high-reward samples using $\nabla R$, and compare with LiDAR.

## Reports & Documentation

- **Full Report (English)**: [REPORT.md](REPORT.md)
- **完整研究报告 (中文版)**: [REPORT_zh.md](REPORT_zh.md)
- **Figures & Visualizations**: [figures/](figures/)
- **Raw Experiment Runs**: available on the [`results`](https://github.com/yangshuoyi5072-svg/Test-Time-Guidance-of-Diffusion-Models/tree/results) branch under `outputs/`.

## Setup

```bash
cd guidance
pip install -r requirements.txt
python -m tests.test_math        # CPU sanity checks of the sampler and guidance math (no GPU needed)
```

The model (`stable-diffusion-v1-5/stable-diffusion-v1-5`) is automatically downloaded from Hugging Face on first run.

## Commands (run inside `guidance/`)

All execution scripts and code reside in [`guidance/`](guidance/).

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

Each run writes `outputs/<method>_<reward>_b<beta>_eta<eta>[_rho<rho>]/` with one PNG per (prompt, seed), `results.jsonl` (reward, time, number of UNet calls, per-step guidance log), `config.json`, and after `eval.py` a `metrics.jsonl` (CLIP, HPSv2).

Methods (`--method`):
- `none`: unguided generation
- `tweedie`: plain Tweedie gradient (backpropagation through UNet, VAE and reward)
- `tweedie_tr`: **proposed method** (Tweedie gradient with trust-region clipping $\|\Delta \hat{x}_0\| \le \rho \sqrt{d} r_t$)
- `tweedie_ts`: heuristic ablation ($\beta_t = \beta \cdot \bar{\alpha}_t$)
- `lidar`: LiDAR (Kim et al., 2026)
- Exploratory runs not used for main conclusions: `tweedie_nounet`, `tweedie_scaled`, `hybrid`.

Rewards (`--reward`):
- `lum`: target luminance (`--lum_target`)
- `sym`: horizontal reflection symmetry
- `mask`: bright centred disc
- `ir`: ImageReward (Xu et al., 2023)

## Layout

```
REPORT.md                Main report (English)
REPORT_zh.md             Main report (Chinese)
figures/                 All figures, image grids, and tables
guidance/
  src/sampler.py         DDIM/DDPM loop; guidance enters as eps_tilde = eps - sigma_t * g
  src/sd.py              SD 1.5 wrapper: prompt encoding, CFG noise prediction, VAE decoding
  src/guidance.py        Guidance methods: Tweedie, TweedieTrustRegion, LiDAR, Hybrid
  src/rewards.py         Differentiable rewards: lum, mask, sym, ir
  src/metrics.py         Held-out evaluation metrics: CLIPScore, HPSv2
  run.py                 CLI to run one sampling configuration
  run_experiments.sh     End-to-end execution script
  eval.py                Evaluates outputs/ with CLIP and HPSv2
  make_figures.py        Builds figures/ and summary tables from outputs/
  analysis_error_cases.py Analyzes error cases and per-image degradation
  tests/test_math.py     Unit tests for sampler and guidance algorithms
```
