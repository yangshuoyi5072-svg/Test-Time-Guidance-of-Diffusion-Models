"""Score every run in outputs/ with the held-out metrics (CLIP score, HPSv2).

  python eval.py --out outputs
Writes outputs/<run>/metrics.jsonl. Runs already scored are skipped. If a metric package is
missing it is skipped (and left out of the tables) instead of crashing.
"""
import argparse
import json
import os


def load_metric(name):
    try:
        if name == "clip":
            from src.metrics import ClipScore
            return ClipScore()
        from src.metrics import HPSv2
        return HPSv2()
    except Exception as e:  # noqa
        print(f"[eval] {name} unavailable, skipped: {e}")
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    metrics = {k: load_metric(k) for k in ["clip", "hpsv2"]}
    metrics = {k: m for k, m in metrics.items() if m is not None}
    runs = sorted(d for d in os.listdir(a.out) if os.path.isfile(os.path.join(a.out, d, "results.jsonl")))
    for run in runs:
        d = os.path.join(a.out, run)
        if os.path.exists(os.path.join(d, "metrics.jsonl")) and not a.force:
            continue
        recs = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
        with open(os.path.join(d, "metrics.jsonl"), "w") as f:
            for r in recs:
                path = os.path.join(d, r["file"])
                out = {"file": r["file"], "prompt": r["prompt"], "seed": r["seed"]}
                for k, m in metrics.items():
                    out[k] = m(path, r["prompt"])
                f.write(json.dumps(out) + "\n")
        print(f"[eval] scored {run}")


if __name__ == "__main__":
    main()
