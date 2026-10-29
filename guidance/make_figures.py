"""Build every table and figure for the report from outputs/.

  python make_figures.py --out outputs --fig figures

For each reward it writes:
  figures/table_<reward>.md        mean ± std of reward, CLIP, HPSv2, time, NFE per (method, beta)
  figures/tradeoff_<reward>.png    reward vs CLIP (and vs time) for every method and beta
  figures/grid_<reward>.jpg        rows = settings, columns = the 4 prompts (seed 0)
and figures/summary.csv with every row.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

ORDER = ["none", "tweedie", "tweedie_ts", "tweedie_tr", "tweedie_nounet", "tweedie_scaled", "lidar", "hybrid"]
LABEL = {"none": "No guidance", "tweedie": "Tweedie grad (UNet backprop)",
         "tweedie_nounet": "Tweedie grad (naive I/alpha)", "tweedie_scaled": "Ours: scaled Tweedie grad",
         "lidar": "LiDAR", "hybrid": "LiDAR -> grad (hybrid)",
         "tweedie_tr": "Ours: Tweedie grad + trust region", "tweedie_ts": "Tweedie grad, time schedule"}
COLOR = {"none": "black", "tweedie": "tab:blue", "tweedie_nounet": "tab:gray",
         "tweedie_scaled": "tab:pink", "lidar": "tab:green", "hybrid": "tab:purple",
         "tweedie_tr": "tab:red", "tweedie_ts": "tab:orange"}


def load_runs(out):
    runs = []
    for d in sorted(glob.glob(os.path.join(out, "*"))):
        cf, rf = os.path.join(d, "config.json"), os.path.join(d, "results.jsonl")
        if not (os.path.exists(cf) and os.path.exists(rf)):
            continue
        cfg = json.load(open(cf))
        recs = [json.loads(l) for l in open(rf)]
        mf = os.path.join(d, "metrics.jsonl")
        if os.path.exists(mf):
            met = {m["file"]: m for m in map(json.loads, open(mf))}
            for r in recs:
                r.update({k: v for k, v in met.get(r["file"], {}).items() if k in ("clip", "hpsv2")})
        runs.append({"dir": d, "method": cfg["method"], "reward": cfg["reward"],
                     "beta": cfg["beta"], "eta": cfg.get("eta", 0), "recs": recs,
                     "switch": (cfg.get("switch") if cfg["method"] == "hybrid"
                                else cfg.get("rho") if cfg["method"] == "tweedie_tr" else None),
                     "hybrid_grad": cfg.get("hybrid_grad")})
    return runs


def stat(recs, k):
    v = np.array([r[k] for r in recs if k in r], dtype=float)
    return (v.mean(), v.std(), len(v)) if len(v) else (np.nan, np.nan, 0)


def fmt(m, s):
    return "–" if np.isnan(m) else f"{m:.4f} ± {s:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--fig", default="figures")
    p.add_argument("--seed", type=int, default=0, help="seed shown in the image grids")
    a = p.parse_args()
    os.makedirs(a.fig, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    runs = load_runs(a.out)
    by_reward = defaultdict(list)
    for r in runs:
        by_reward[r["reward"]].append(r)

    rows_all = []
    for reward, rs in by_reward.items():
        rs.sort(key=lambda r: (ORDER.index(r["method"]) if r["method"] in ORDER else 99, r["switch"] or 0, r["beta"]))
        lines = [f"### Reward: {reward}\n",
                 "| Method | β | n | Reward ↑ | CLIP ↑ | HPSv2 ↑ | Time / image (s) | NFE / image |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            st = {k: stat(r["recs"], k) for k in ["reward", "clip", "hpsv2", "time_s", "nfe"]}
            name = LABEL.get(r["method"], r["method"])
            if r["method"] == "hybrid":
                name += f" (switch {r['switch']:g}, {r['hybrid_grad']})"
            if r["method"] == "tweedie_tr":
                name += f" (ρ={r['switch']:g})"
            lines.append(f"| {name} | {r['beta']:g} | {st['reward'][2]} | "
                         f"{fmt(*st['reward'][:2])} | {fmt(*st['clip'][:2])} | {fmt(*st['hpsv2'][:2])} | "
                         f"{st['time_s'][0]:.1f} | {st['nfe'][0]:.0f} |")
            rows_all.append({"reward": reward, "method": r["method"], "beta": r["beta"],
                             **{f"{k}_mean": st[k][0] for k in st}, **{f"{k}_std": st[k][1] for k in st}})
        open(os.path.join(a.fig, f"table_{reward}.md"), "w").write("\n".join(lines) + "\n")

        # trade-off plots: reward vs CLIP, reward vs time
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        groups = []
        for m in ORDER:
            for sw in sorted({r["switch"] for r in rs if r["method"] == m}, key=lambda v: (v is None, v)):
                groups.append((m, sw, [r for r in rs if r["method"] == m and r["switch"] == sw]))
        for m, sw, pts in groups:
            if not pts:
                continue
            x = [stat(r["recs"], "reward")[0] for r in pts]
            for ax, k in zip(axes, ["clip", "time_s"]):
                y = [stat(r["recs"], k)[0] for r in pts]
                if all(np.isnan(y)):
                    continue
                lab = LABEL[m] + (f" (switch {sw:g})" if m == "hybrid" else f" (ρ={sw:g})" if m == "tweedie_tr" else "")
                ax.plot(x, y, "o-" if m != "none" else "*", color=COLOR[m], label=lab, ms=9,
                        alpha=1.0 if m != "hybrid" or sw == 0.5 else 0.6)
                if m != "none":
                    for xi, yi, r in zip(x, y, pts):
                        ax.annotate(f"β={r['beta']:g}", (xi, yi), fontsize=7, xytext=(3, 3),
                                    textcoords="offset points")
        axes[0].set_xlabel(f"reward {reward} (higher is better)"); axes[0].set_ylabel("CLIP score (held-out)")
        axes[1].set_xlabel(f"reward {reward} (higher is better)"); axes[1].set_ylabel("time per image (s)")
        if axes[0].lines:
            axes[0].legend(fontsize=7)
        fig.suptitle(f"Reward vs prompt alignment and cost — {reward}")
        fig.tight_layout()
        fig.savefig(os.path.join(a.fig, f"tradeoff_{reward}.png"), dpi=130)
        plt.close(fig)

        # image grid: one row per setting, one column per prompt (fixed seed)
        prompts = sorted({rec["prompt"] for rec in rs[0]["recs"]})
        cell = 160
        grid = Image.new("RGB", (cell * len(prompts) + 230, cell * len(rs)), "white")
        from PIL import ImageDraw
        draw = ImageDraw.Draw(grid)
        for i, r in enumerate(rs):
            draw.text((5, i * cell + cell // 2 - 10), f"{r['method']}\nβ={r['beta']:g}", fill="black")
            for j, pr in enumerate(prompts):
                rec = next((x for x in r["recs"] if x["prompt"] == pr and x["seed"] == a.seed), None)
                if rec is None:
                    continue
                im = Image.open(os.path.join(r["dir"], rec["file"])).convert("RGB").resize((cell, cell))
                grid.paste(im, (230 + j * cell, i * cell))
        grid.save(os.path.join(a.fig, f"grid_{reward}.jpg"), quality=90)
        print(f"[figures] {reward}: {len(rs)} settings")

    if rows_all:
        with open(os.path.join(a.fig, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
            w.writeheader()
            w.writerows(rows_all)

    # per-step diagnostics, one figure per reward, at the middle beta of each method
    for reward, rs in by_reward.items():
        step_plots(rs, reward, a.fig, plt)


def mean_curve(recs, getter):
    """Average a per-step quantity over the images of a run -> (steps, values)."""
    curves = [getter(rec) for rec in recs]
    curves = [c for c in curves if c]
    if not curves:
        return None, None
    n = min(len(c) for c in curves)
    xs = [p[0] for p in curves[0][:n]]
    ys = np.array([[p[1] for p in c[:n]] for c in curves], dtype=float).mean(0)
    return xs, ys


def step_plots(rs, reward, figdir, plt):
    """4 panels vs sampling step: reward of x0_hat, how far guidance moves x0_hat, LiDAR effective
    sample size, agreement (cosine) between LiDAR's direction and the Tweedie gradient."""
    # compare all methods at the SAME beta when possible (middle of the betas shared by all guided methods)
    guided = [m for m in ORDER if m != "none" and any(r["method"] == m for r in rs)]
    shared = set.intersection(*[{r["beta"] for r in rs if r["method"] == m} for m in guided]) if guided else set()
    shared = sorted(shared)
    chosen = {}
    for m in ORDER:
        pts = sorted([r for r in rs if r["method"] == m], key=lambda r: (r["beta"], r["switch"] or 0))
        if not pts:
            continue
        if m != "none" and shared:
            b = shared[len(shared) // 2]
            pts = [r for r in pts if r["beta"] == b]
        chosen[m] = pts[len(pts) // 2]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for m, r in chosen.items():
        lab = f"{LABEL[m]} β={r['beta']:g}" if m != "none" else LABEL[m]
        xs, ys = mean_curve(r["recs"], lambda rec: [(p["i"], p["r"]) for p in rec.get("r_traj", [])])
        if xs:
            ax[0, 0].plot(xs, ys, "o-", ms=3, color=COLOR[m], label=lab)
        xs, ys = mean_curve(r["recs"], lambda rec: [(e["i"], e["dx0_norm"]) for e in rec.get("guidance_log", [])
                                                    if "dx0_norm" in e])
        if xs:
            ax[0, 1].plot(xs, ys, color=COLOR[m], label=lab)
        if m in ("lidar", "hybrid"):
            xs, ys = mean_curve(r["recs"], lambda rec: [(e["i"], e["ess"]) for e in rec.get("guidance_log", [])
                                                        if "ess" in e])
            if xs:
                ax[1, 0].plot(xs, ys, color=COLOR[m], label=lab)
            xs, ys = mean_curve(r["recs"], lambda rec: [(e["i"], e["cos_tweedie"]) for e in rec.get("guidance_log", [])
                                                        if "cos_tweedie" in e])
            if xs:
                ax[1, 1].plot(xs, ys, color=COLOR[m], label=lab)
    ax[0, 0].set_title("reward of the clean guess x0_hat"); ax[0, 0].set_ylabel(f"R_{reward}")
    ax[0, 1].set_title("how far guidance moves x0_hat per step"); ax[0, 1].set_yscale("log")
    ax[1, 0].set_title("LiDAR: effective # lookahead samples"); ax[1, 0].set_yscale("log")
    ax[1, 1].set_title("cosine(LiDAR direction, Tweedie gradient)"); ax[1, 1].axhline(0, color="gray", lw=0.8)
    for x in ax.flat:
        x.set_xlabel("sampling step (0 = pure noise, 49 = clean)")
        if x.lines:
            x.legend(fontsize=6)
    fig.suptitle(f"Step-by-step behaviour — {reward}")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, f"steps_{reward}.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
