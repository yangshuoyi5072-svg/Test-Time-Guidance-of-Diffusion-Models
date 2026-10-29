"""Check ImageReward before running the IR experiments (GPU, ~1 min).

  python check_imagereward.py

1. ImageReward loads (weights download from Hugging Face; set HF_TOKEN if it fails).
2. The differentiable score used for guidance (src/rewards.py, via `score_gard`) matches the official
   `rm.score(prompt, image)` on a few existing images.
3. The gradient w.r.t. the image is finite and non-zero.
"""
import glob
import os

import numpy as np
import torch
from PIL import Image

from src.rewards import ImageRewardReward

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[1/3] loading ImageReward on {device} ...")
R = ImageRewardReward(device=device)
print("      ok")

files = sorted(glob.glob("outputs/none_*_b0_eta0/*_s0.png"))[:4]
if not files:
    raise SystemExit("no images in outputs/none_*_b0_eta0/ to compare on")
print("[2/3] differentiable score vs official rm.score()")
diffs = []
for f in files:
    stem = os.path.basename(f).rsplit("_s", 1)[0]          # a_photo_of_a_cat
    prompt = stem.replace("_", " ")
    R.set_prompt(prompt)
    y = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(device)
    ours = R(y).item()
    official = float(R.rm.score(prompt, f))
    diffs.append(abs(ours - official))
    print(f"      {prompt:22s} ours={ours:+.3f} official={official:+.3f} diff={ours - official:+.3f}")
print(f"      max |diff| = {max(diffs):.3f}  (small differences come from resizing; > 0.2 means something is wrong)")

print("[3/3] gradient check")
y = y.clone().requires_grad_(True)
g = torch.autograd.grad(R(y).sum(), y)[0]
print(f"      grad norm = {g.norm().item():.4g}, finite = {torch.isfinite(g).all().item()}")
ok = max(diffs) < 0.2 and torch.isfinite(g).all().item() and g.norm().item() > 0
print("ALL OK" if ok else "CHECK FAILED - do not run the IR experiments yet")
