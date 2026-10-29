"""Score every run in outputs/ with the held-out metrics and print a summary table.

  python eval.py --out outputs
Writes outputs/<run>/metrics.jsonl and outputs/summary.csv.
"""
import argparse
import csv
import json
import os

import numpy as np

from src.metrics import HPSv2, ClipScore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--runs", nargs="*", help="run folders to score (default: all)")
    a = p.parse_args()

    clip, hps = ClipScore(), HPSv2()
    runs = a.runs or sorted(d for d in os.listdir(a.out) if os.path.isfile(os.path.join(a.out, d, "results.jsonl")))
    rows = []
    for run in runs:
        d = os.path.join(a.out, run)
        recs = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
        with open(os.path.join(d, "metrics.jsonl"), "w") as f:
            for r in recs:
                path = os.path.join(d, r["file"])
                r["clip"], r["hpsv2"] = clip(path, r["prompt"]), hps(path, r["prompt"])
                f.write(json.dumps({k: v for k, v in r.items() if k != "guidance_log"}) + "\n")
        row = {"run": run, "n": len(recs)}
        for k in ["reward", "clip", "hpsv2", "time_s", "nfe"]:
            v = np.array([r[k] for r in recs], dtype=float)
            row[k] = f"{v.mean():.4f} ± {v.std():.4f}"
        rows.append(row)
        print(row)

    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
