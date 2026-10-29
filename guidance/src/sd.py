"""Thin wrapper around Stable Diffusion 1.5 (frozen): prompt encoding, CFG noise
prediction eps(x_t, t), and VAE decoding to images in [0, 1]."""
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


class SD:
    def __init__(self, device="cuda", dtype=torch.float16, num_steps=50, cfg_scale=7.5):
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
        )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.to(device)
        for m in (pipe.unet, pipe.vae, pipe.text_encoder):
            m.requires_grad_(False)
            m.eval()
        self.pipe, self.unet, self.vae = pipe, pipe.unet, pipe.vae
        self.device, self.dtype = device, dtype
        self.cfg_scale = cfg_scale
        self.alphas_cumprod = pipe.scheduler.alphas_cumprod.to(device, torch.float32)
        self.nfe = 0  # number of UNet forward passes (CFG counts as 1 call on a doubled batch)
        self.set_steps(num_steps)

    def set_steps(self, num_steps):
        self.pipe.scheduler.set_timesteps(num_steps)
        # SD config uses steps_offset=1: 981, 961, ..., 1 for 50 steps
        return [int(t) for t in self.pipe.scheduler.timesteps]

    @property
    def timesteps(self):
        return [int(t) for t in self.pipe.scheduler.timesteps]

    @torch.no_grad()
    def encode_prompt(self, prompt):
        tok = self.pipe.tokenizer(
            ["", prompt], padding="max_length", truncation=True,
            max_length=self.pipe.tokenizer.model_max_length, return_tensors="pt",
        )
        return self.pipe.text_encoder(tok.input_ids.to(self.device))[0]  # (2, 77, 768): [uncond, cond]

    def make_eps_fn(self, emb):
        """eps(x_t, t) with classifier-free guidance, Eq. (6). x_t is float32 (B,4,64,64).
        Differentiable w.r.t. x_t when called under torch.enable_grad()."""

        def eps_fn(x_t, t):
            B = x_t.shape[0]
            x_in = torch.cat([x_t, x_t]).to(self.dtype)
            cond = torch.cat([emb[0:1].expand(B, -1, -1), emb[1:2].expand(B, -1, -1)])
            out = self.unet(x_in, t, encoder_hidden_states=cond).sample.float()
            self.nfe += 1
            e_uncond, e_cond = out.chunk(2)
            return e_uncond + self.cfg_scale * (e_cond - e_uncond)

        return eps_fn

    def decode(self, x0):
        """latent (B,4,64,64) -> image y in [0,1]^(B,3,512,512), differentiable."""
        img = self.vae.decode((x0 / self.vae.config.scaling_factor).to(self.dtype)).sample.float()
        # NOTE: clamp zeroes the gradient on saturated pixels. Keep in mind for bright/dark targets.
        return (img / 2 + 0.5).clamp(0, 1)

    def init_noise(self, seed, batch=1):
        g = torch.Generator(self.device).manual_seed(seed)
        return torch.randn((batch, 4, 64, 64), generator=g, device=self.device, dtype=torch.float32), g
