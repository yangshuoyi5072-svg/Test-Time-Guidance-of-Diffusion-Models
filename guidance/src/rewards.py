"""Differentiable rewards on images y in [0,1]^(B,3,H,W). Each returns a (B,) tensor.
Definitions follow Section 4.1 of the primer."""
import torch
import torch.nn.functional as F


def luminance(y):
    return 0.299 * y[:, 0] + 0.587 * y[:, 1] + 0.114 * y[:, 2]  # (B,H,W)


class Reward:
    name = "base"

    def set_prompt(self, prompt):
        self.prompt = prompt

    def __call__(self, y):
        raise NotImplementedError


class LuminanceReward(Reward):
    """R_lum(y) = -(mean luminance - target)^2"""
    name = "lum"

    def __init__(self, target=0.8):
        self.target = target

    def __call__(self, y):
        return -(luminance(y).mean(dim=(1, 2)) - self.target) ** 2


class SymmetryReward(Reward):
    """R_sym(y) = -1/(3HW) ||y - flip(y)||^2"""
    name = "sym"

    def __call__(self, y):
        return -((y - y.flip(-1)) ** 2).mean(dim=(1, 2, 3))


class MaskReward(Reward):
    """R_mask(y) = -1/(HW) ||l(y) - m||^2, m = bright disc in the centre on a dark background."""
    name = "mask"

    def __init__(self, radius=0.3, size=512, device="cuda"):
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
        self.m = ((xx**2 + yy**2) < radius**2).float().to(device)  # (H,W)

    def __call__(self, y):
        return -((luminance(y) - self.m) ** 2).mean(dim=(1, 2))


class ImageRewardReward(Reward):
    """Differentiable ImageReward (Xu et al., 2023), via ImageReward's `score_gard`.
    Verify on first run that the score matches `rm.score(prompt, pil_image)` (see README)."""
    name = "ir"
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, device="cuda"):
        import ImageReward as RM

        self.rm = RM.load("ImageReward-v1.0", device=device)
        self.rm.requires_grad_(False)
        self.rm.eval()
        self.device = device
        self.mean = torch.tensor(self.MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=device).view(1, 3, 1, 1)

    def set_prompt(self, prompt):
        self.prompt = prompt
        tok = self.rm.blip.tokenizer(prompt, padding="max_length", truncation=True,
                                     max_length=35, return_tensors="pt")
        self.ids = tok.input_ids.to(self.device)
        self.mask = tok.attention_mask.to(self.device)

    def __call__(self, y):
        x = F.interpolate(y, size=(224, 224), mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        B = x.shape[0]
        r = self.rm.score_gard(self.ids.expand(B, -1), self.mask.expand(B, -1), x)
        return r.view(B).float()


def get_reward(name, device="cuda", lum_target=0.8):
    if name == "lum":
        return LuminanceReward(lum_target)
    if name == "sym":
        return SymmetryReward()
    if name == "mask":
        return MaskReward(device=device)
    if name == "ir":
        return ImageRewardReward(device=device)
    raise ValueError(name)
