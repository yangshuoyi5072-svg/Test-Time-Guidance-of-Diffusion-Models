"""Held-out metrics (never used for guidance): CLIP score and HPSv2."""
import numpy as np
import torch
from PIL import Image


class ClipScore:
    def __init__(self, device=None):
        from transformers import CLIPModel, CLIPProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.model.eval()

    @torch.no_grad()
    def __call__(self, path, prompt):
        img = Image.open(path).convert("RGB")
        inputs = self.processor(text=[prompt], images=img, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model(**inputs)
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        cos_sim = (image_embeds * text_embeds).sum().item()
        return 2.5 * max(float(cos_sim), 0.0)


class HPSv2:
    def __init__(self):
        import hpsv2

        self.hpsv2 = hpsv2

    def __call__(self, path, prompt):
        return float(self.hpsv2.score([path], prompt, hps_version="v2.1")[0])
