"""Generate images for one (method, reward, beta) setting over all prompts x seeds.

Example:
  python run.py --method none --reward lum --save_traj
  python run.py --method tweedie_nounet --reward lum --beta 200
  python run.py --method lidar --reward lum --beta 200 --lidar_n 32
"""
import argparse
import json
import os
import re
import time

import torch
from PIL import Image

from src.guidance import build_guidance
from src.rewards import get_reward
from src.sampler import ddim_sample
from src.sd import SD


def to_pil(y):  # (3,H,W) in [0,1]
    return Image.fromarray((y.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype("uint8"))


def shadow_time(guidance):
    """Seconds spent on diagnostics-only shadow gradients (excluded from the reported time)."""
    if guidance is None:
        return 0.0
    parts = [guidance] + [getattr(guidance, k) for k in ("early", "late") if hasattr(guidance, k)]
    return sum(getattr(p, "shadow_time", 0.0) for p in parts)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


@torch.no_grad()
def make_lookahead(sd, eps_fn, reward, n, steps, seed_offset=10_000):
    """n samples from p with a cheap few-step DDIM sampler, and their rewards (computed once)."""
    full = sd.timesteps
    ts = sd.set_steps(steps)
    X, R = [], []
    for k in range(n):
        x_T, _ = sd.init_noise(seed_offset + k)
        x0 = ddim_sample(eps_fn, x_T, ts, sd.alphas_cumprod, eta=0.0)
        X.append(x0)
        R.append(reward(sd.decode(x0)))
    sd.set_steps(len(full))
    return torch.cat(X), torch.cat(R)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="none", choices=["none", "tweedie", "tweedie_nounet", "tweedie_scaled",
                                                         "tweedie_tr", "tweedie_ts", "lidar", "hybrid"])
    p.add_argument("--reward", default="lum", choices=["lum", "sym", "mask", "ir"])
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=7.5)
    p.add_argument("--prompts", default="prompts.txt")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--lum_target", type=float, default=0.8)
    p.add_argument("--guide_start", type=float, default=0.0, help="fraction of steps where guidance starts")
    p.add_argument("--guide_end", type=float, default=1.0)
    p.add_argument("--lidar_n", type=int, default=32)
    p.add_argument("--lidar_steps", type=int, default=10)
    p.add_argument("--rho", type=float, default=0.2,
                   help="tweedie_tr: trust-region radius as a fraction of sqrt(d) * posterior std")
    p.add_argument("--switch", type=float, default=0.5, help="hybrid: fraction of steps guided by LiDAR")
    p.add_argument("--hybrid_grad", default="tweedie_scaled", choices=["tweedie", "tweedie_scaled", "tweedie_nounet"],
                   help="hybrid: gradient method used after the switch")
    p.add_argument("--no_shadow", action="store_true",
                   help="LiDAR/hybrid: do not log the Tweedie gradient alongside (diagnostics only)")
    p.add_argument("--save_traj", action="store_true", help="save decoded x0_hat every 5 steps")
    p.add_argument("--out", default="outputs")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    device = "cuda"
    sd = SD(device, num_steps=a.steps, cfg_scale=a.cfg)
    reward = get_reward(a.reward, device, a.lum_target)
    prompts = [l.strip() for l in open(a.prompts) if l.strip()]

    run_name = f"{a.method}_{a.reward}_b{a.beta:g}_eta{a.eta:g}"
    if a.method == "hybrid":
        run_name += f"_sw{a.switch:g}_{a.hybrid_grad}"
    if a.method == "tweedie_tr":
        run_name += f"_rho{a.rho:g}"
    run_name += f"_{a.tag}" if a.tag else ""
    out_dir = os.path.join(a.out, run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    rec_f = open(os.path.join(out_dir, "results.jsonl"), "w")

    for prompt in prompts:
        emb = sd.encode_prompt(prompt)
        eps_fn = sd.make_eps_fn(emb)
        reward.set_prompt(prompt)

        lookahead, t_look, nfe_look = None, 0.0, 0
        if a.method in ("lidar", "hybrid"):
            sd.nfe = 0
            t0 = time.time()
            lookahead = make_lookahead(sd, eps_fn, reward, a.lidar_n, a.lidar_steps)
            t_look, nfe_look = time.time() - t0, sd.nfe  # shared by the seeds of this prompt

        for seed in a.seeds:
            guidance = build_guidance(a.method, sd, eps_fn, reward, a.beta,
                                      (a.guide_start, a.guide_end), lookahead,
                                      switch=a.switch, hybrid_grad=a.hybrid_grad, shadow=not a.no_shadow,
                                      rho=a.rho)
            traj, r_traj, diag = [], [], {"time": 0.0}

            def cb(i, t, x_t, x0_hat):
                # monitoring only (excluded from time_s): reward of the clean guess every 5 steps,
                # for every method including "none", so all trajectories can be compared step by step
                if i % 5 == 0 or i == a.steps - 1:
                    torch.cuda.synchronize()
                    t_cb = time.time()
                    with torch.no_grad():
                        y_hat = sd.decode(x0_hat)
                        r_traj.append({"i": i, "t": t, "r": reward(y_hat).mean().item()})
                    if a.save_traj:
                        traj.append(y_hat[0])
                    torch.cuda.synchronize()
                    diag["time"] += time.time() - t_cb

            x_T, gen = sd.init_noise(seed)
            sd.nfe = 0
            torch.cuda.synchronize()
            t0 = time.time()
            x0 = ddim_sample(eps_fn, x_T, sd.timesteps, sd.alphas_cumprod, eta=a.eta,
                             guidance=guidance, generator=gen, callback=cb)
            torch.cuda.synchronize()
            dt = time.time() - t0 - diag["time"] - shadow_time(guidance)

            with torch.no_grad():
                y = sd.decode(x0)
                r = reward(y).item()
            name = f"{slug(prompt)}_s{seed}"
            to_pil(y[0]).save(os.path.join(out_dir, name + ".png"))
            if traj:
                strip = torch.cat(traj, dim=2)  # side by side
                to_pil(torch.nn.functional.interpolate(strip[None], scale_factor=0.25)[0]).save(
                    os.path.join(out_dir, name + "_traj.png"))
            rec = {"prompt": prompt, "seed": seed, "file": name + ".png", "reward": r,
                   "time_s": dt + t_look / len(a.seeds), "nfe": sd.nfe + nfe_look / len(a.seeds),
                   "r_traj": r_traj, "guidance_log": guidance.log if guidance is not None else []}
            rec_f.write(json.dumps(rec) + "\n")
            rec_f.flush()
            print(f"[{run_name}] {prompt!r} seed={seed} R={r:.4f} time={dt:.1f}s")

    rec_f.close()


if __name__ == "__main__":
    main()
