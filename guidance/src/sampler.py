"""DDIM / DDPM sampler written out by hand, following Eqs. (4)-(5) of the primer.

The sampler only sees the model through `eps_fn(x_t, t) -> eps` (equivalently the
score s = -eps / sigma_t). A guidance method changes the noise prediction to

    eps_tilde = eps - sigma_t * g,     g = grad_{x_t} log h_t(x_t),

i.e. it replaces the score s_theta by s_theta + g (Section 1, "The Sampler Is Driven
by the Score"). Everything else in the step is unchanged.
"""
import math
from typing import Callable, Optional

import torch


def coeffs(alphas_cumprod: torch.Tensor, t: int):
    """(alpha_t, sigma_t) with alpha_t = sqrt(abar_t), sigma_t = sqrt(1 - abar_t).
    t < 0 means the clean end of the chain: alpha = 1, sigma = 0."""
    if t < 0:
        return 1.0, 0.0
    a = float(alphas_cumprod[t])
    return math.sqrt(a), math.sqrt(1.0 - a)


def ddim_sample(
    eps_fn: Callable[[torch.Tensor, int], torch.Tensor],
    x_T: torch.Tensor,
    timesteps,
    alphas_cumprod: torch.Tensor,
    eta: float = 0.0,
    guidance=None,
    generator: Optional[torch.Generator] = None,
    callback: Optional[Callable] = None,
):
    """Run the reverse chain from x_T down to x_0.

    eta = 0 -> DDIM (deterministic), eta = 1 -> DDPM (stochastic).
    guidance: object with `active(i, n) -> bool` and
              `__call__(x_t, t, alpha_t, sigma_t, i) -> (eps, g)`.
    callback(i, t, x_t, x0_hat): called after every step (e.g. to save x0_hat).
    """
    timesteps = [int(t) for t in timesteps]
    n = len(timesteps)
    x = x_T
    for i, t in enumerate(timesteps):
        s = timesteps[i + 1] if i + 1 < n else -1  # last step lands on the clean sample
        a_t, s_t = coeffs(alphas_cumprod, t)
        a_s, s_s = coeffs(alphas_cumprod, s)

        if guidance is not None and guidance.active(i, n):
            eps, g = guidance(x, t, a_t, s_t, i)
            eps = eps - s_t * g  # eps_tilde = -sigma_t * (s_theta + g)
            if getattr(guidance, "log", None):
                # how far this step's guidance actually moves the clean guess: x0_hat += sigma_t^2 / alpha_t * g
                guidance.log[-1]["dx0_norm"] = (s_t**2 / a_t) * g.flatten(1).norm(dim=1).mean().item()
        else:
            with torch.no_grad():
                eps = eps_fn(x, t)

        with torch.no_grad():
            # Eq. (4): guess of the clean sample (Tweedie)
            x0_hat = (x - s_t * eps) / a_t
            if s < 0:
                x_next = x0_hat
            else:
                # Eq. (5)
                rho = eta * (s_s / s_t) * math.sqrt(max(0.0, 1.0 - a_t**2 / a_s**2))
                x_next = a_s * x0_hat + math.sqrt(max(0.0, s_s**2 - rho**2)) * eps
                if rho > 0:
                    z = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
                    x_next = x_next + rho * z

        if callback is not None:
            callback(i, t, x, x0_hat)
        x = x_next.detach()
    return x
