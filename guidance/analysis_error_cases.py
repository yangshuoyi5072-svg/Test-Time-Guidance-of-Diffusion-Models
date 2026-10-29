"""Per-image error-case analysis of the existing runs (no GPU needed).

  python analysis_error_cases.py --out outputs --fig figures

Writes
  figures/per_image_stats.csv     one row per image: reward, CLIP, HPSv2, mean/std luminance,
                                  fraction of fully clipped pixels, step-0 push, reward of x0_hat at step 0
  figures/error_cases_traj.png    x0_hat every 5 steps for selected failure / success cases
and prints the summary numbers quoted in the report.
"""
import argparse
import collections
import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw

CASES = [  # (run folder, image stem, label)
    ("none_sym_b0_eta0", "a_photo_of_a_dog_s0", "no guidance (dog s0)"),
    ("tweedie_sym_b1000_eta0", "a_photo_of_a_dog_s0", "tweedie sym beta=1000 (dog s0)"),
    ("tweedie_sym_b1000_eta0", "a_photo_of_a_horse_s3", "tweedie sym beta=1000 (horse s3)"),
    ("tweedie_lum_b1000_eta0", "a_photo_of_a_car_s2", "tweedie lum beta=1000 (car s2)"),
    ("tweedie_lum_b5000_eta0", "a_photo_of_a_car_s2", "tweedie lum beta=5000 (car s2)"),
    ("tweedie_mask_b5000_eta0", "a_photo_of_a_dog_s0", "tweedie mask beta=5000 (dog s0)"),
]


def per_image(out):
    rows = []
    for d in sorted(os.listdir(out)):
        cf = os.path.join(out, d, "config.json")
        if not os.path.exists(cf):
            continue
        cfg = json.load(open(cf))
        recs = [json.loads(l) for l in open(os.path.join(out, d, "results.jsonl"))]
        mf = os.path.join(out, d, "metrics.jsonl")
        met = {m["file"]: m for m in map(json.loads, open(mf))} if os.path.exists(mf) else {}
        for r in recs:
            y = np.asarray(Image.open(os.path.join(out, d, r["file"])).convert("RGB"), dtype=np.float32) / 255
            lum = 0.299 * y[..., 0] + 0.587 * y[..., 1] + 0.114 * y[..., 2]
            gl = r.get("guidance_log", [])
            rows.append(dict(
                run=d, method=cfg["method"], reward_name=cfg["reward"], beta=cfg["beta"],
                prompt=r["prompt"].split()[-1], seed=r["seed"], reward=r["reward"],
                clip=met.get(r["file"], {}).get("clip"), hpsv2=met.get(r["file"], {}).get("hpsv2"),
                lum_mean=float(lum.mean()), lum_std=float(lum.std()),
                clipped=float(((y >= 0.99) | (y <= 0.01)).all(-1).mean()),
                push0=gl[0].get("dx0_norm") if gl else None,
                r_x0hat_step0=r["r_traj"][0]["r"] if r.get("r_traj") else None))
    return rows


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--fig", default="figures")
    a = p.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    rows = per_image(a.out)
    with open(os.path.join(a.fig, "per_image_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sel = lambda **k: [r for r in rows if all(r[x] == v for x, v in k.items())]
    base = {(r["reward_name"], r["prompt"], r["seed"]): r["hpsv2"] for r in rows if r["method"] == "none"}

    print("== Image statistics per setting (mean over 16 images)")
    for r_name in ["lum", "mask", "sym"]:
        for m in ["none", "tweedie", "lidar"]:
            for b in sorted({r["beta"] for r in sel(method=m, reward_name=r_name)}):
                rs = sel(method=m, reward_name=r_name, beta=b)
                print(f"  {r_name:4s} {m:8s} beta={b:<6g} lum_mean={np.mean([r['lum_mean'] for r in rs]):.3f} "
                      f"lum_std={np.mean([r['lum_std'] for r in rs]):.3f} "
                      f"clipped={100 * np.mean([r['clipped'] for r in rs]):.1f}%")

    print("== Images whose HPSv2 drops by more than 0.05 vs the unguided image with the same prompt and seed")
    for r_name in ["lum", "mask", "sym"]:
        for b in sorted({r["beta"] for r in sel(method="tweedie", reward_name=r_name)}):
            rs = [r for r in sel(method="tweedie", reward_name=r_name, beta=b)
                  if r["hpsv2"] is not None and base.get((r_name, r["prompt"], r["seed"])) is not None]
            if not rs:
                continue  # no HPSv2 for this run yet (run eval.py first)
            bad = [f"{r['prompt']}{r['seed']}" for r in rs if r["hpsv2"] - base[(r_name, r["prompt"], r["seed"])] < -0.05]
            by_prompt = collections.defaultdict(list)
            for r in rs:
                by_prompt[r["prompt"]].append(r["hpsv2"] - base[(r_name, r["prompt"], r["seed"])])
            print(f"  {r_name:4s} beta={b:<6g} {len(bad)}/16 {bad}  mean dHPS by prompt "
                  + str({k: round(float(np.mean(v)), 3) for k, v in by_prompt.items()}))

    rs = [r for r in sel(method="tweedie", reward_name="sym", beta=1000)
          if r["r_x0hat_step0"] is not None and r["hpsv2"] is not None]
    print("== Does the step-0 overshoot predict which image collapses? (sym, beta=1000)")
    if rs:
        print(f"  Spearman(reward of x0_hat at step 0, final HPSv2) = "
              f"{spearman([r['r_x0hat_step0'] for r in rs], [r['hpsv2'] for r in rs]):.2f}; "
              f"Spearman(step-0 push, final HPSv2) = {spearman([r['push0'] for r in rs], [r['hpsv2'] for r in rs]):.2f}")

    strips = []
    for d, stem, lab in CASES:
        path = os.path.join(a.out, d, stem + "_traj.png")
        if os.path.exists(path):
            strips.append((Image.open(path).convert("RGB"), lab))
    if strips:
        W = max(s.width for s, _ in strips)
        H = sum(s.height + 18 for s, _ in strips)
        canvas = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(canvas)
        y = 0
        for im, lab in strips:
            draw.text((4, y + 2), lab + "   (x0_hat at steps 0, 5, 10, ..., 45, 49)", fill="black")
            y += 18
            canvas.paste(im, (0, y))
            y += im.height
        canvas.save(os.path.join(a.fig, "error_cases_traj.png"))
        print(f"== wrote {os.path.join(a.fig, 'error_cases_traj.png')}")


if __name__ == "__main__":
    main()
