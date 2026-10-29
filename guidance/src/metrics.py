"""Held-out metrics (never used for guidance): CLIP score and HPSv2."""
import numpy as np
import torch
from PIL import Image


class ClipScore:
    def __init__(self, device="cuda"):
        from torchmetrics.multimodal.clip_score import CLIPScore

        self.m = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, path, prompt):
        img = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)
        return float(self.m(img[None].to(self.device), [prompt]))


class HPSv2:
    def __init__(self):
        import hpsv2

        self.hpsv2 = hpsv2

    def __call__(self, path, prompt):
        return float(self.hpsv2.score([path], prompt, hps_version="v2.1")[0])
