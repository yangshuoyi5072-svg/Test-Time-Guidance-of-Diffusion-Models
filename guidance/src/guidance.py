"""Guidance methods. Each returns (eps, g) with g ~ grad_{x_t} log h_t(x_t) (Eq. 12).
The sampler then uses eps_tilde = eps - sigma_t * g.

To add a method: subclass Guidance and implement __call__.
"""
import torch


class Guidance:
    def __init__(self, eps_fn, beta, step_range=(0.0, 1.0)):
        self.eps_fn = eps_fn
        self.beta = beta
        self.step_range = step_range  # fraction of the 50 steps where guidance is on
        self.log = []  # per-step diagnostics (|g|, reward of x0_hat, ...)

    def active(self, i, n):
        lo, hi = self.step_range
        return lo * n <= i < hi * n

    def __call__(self, x_t, t, a_t, s_t, i):
        raise NotImplementedError


class TweedieGrad(Guidance):
    """log h_t(x_t) ~ beta * R(D(x0_hat(x_t)))  (Eq. 14), differentiated w.r.t. x_t.

    through_unet=True : exact gradient of that approximation, backprop through the UNet
                        (x0_hat depends on x_t through eps_theta). Expensive.
    through_unet=False: approximate d x0_hat / d x_t by I / alpha_t (ignore the UNet
                        Jacobian). Only backprop through the VAE decoder and R.
    """

    def __init__(self, eps_fn, decode, reward, beta, through_unet=True, step_range=(0.0, 1.0)):
        super().__init__(eps_fn, beta, step_range)
        self.decode, self.reward, self.through_unet = decode, reward, through_unet

    def __call__(self, x_t, t, a_t, s_t, i):
        if self.through_unet:
            x = x_t.detach().requires_grad_(True)
            with torch.enable_grad():
                eps = self.eps_fn(x, t)
                x0 = (x - s_t * eps) / a_t
                r = self.reward(self.decode(x0))
                g = torch.autograd.grad(self.beta * r.sum(), x)[0]
            eps = eps.detach()
        else:
            with torch.no_grad():
                eps = self.eps_fn(x_t, t)
            x0 = ((x_t - s_t * eps) / a_t).detach().requires_grad_(True)
            with torch.enable_grad():
                r = self.reward(self.decode(x0))
                g = torch.autograd.grad(self.beta * r.sum(), x0)[0] / a_t
        self.log.append({"i": i, "t": t, "r_x0hat": r.detach().mean().item(),
                         "g_norm": g.flatten(1).norm(dim=1).mean().item()})
        return eps, g


class LiDAR(Guidance):
    """Lookahead-sample guidance (Kim et al., 2026), Eqs. (16)-(17).
    Never differentiates R. Needs lookahead latents X (n,4,64,64) and their rewards R (n,)."""

    def __init__(self, eps_fn, beta, X, R, step_range=(0.0, 1.0)):
        super().__init__(eps_fn, beta, step_range)
        self.X = X.flatten(1).float()  # (n, d)
        self.R = R.float()  # (n,)

    def __call__(self, x_t, t, a_t, s_t, i):
        with torch.no_grad():
            eps = self.eps_fn(x_t, t)
            g = lidar_grad(x_t.flatten(1).float(), self.X, self.R, self.beta, a_t, s_t)
        self.log.append({"i": i, "t": t, "g_norm": g.norm(dim=1).mean().item()})
        return eps, g.view_as(x_t)


def lidar_log_h(xf, X, R, beta, a_t, s_t):
    """log h_hat_t(x_t) of Eq. (16), up to an x_t-independent constant."""
    logw = -torch.cdist(xf, a_t * X) ** 2 / (2 * s_t**2)  # (B, n)
    return torch.logsumexp(logw + beta * R, 1) - torch.logsumexp(logw, 1)


def lidar_grad(xf, X, R, beta, a_t, s_t):
    """Eq. (17): alpha_t / sigma_t^2 * sum_i (w^R_i - w_i) x_hat_0^i."""
    logw = -torch.cdist(xf, a_t * X) ** 2 / (2 * s_t**2)  # (B, n)
    w = torch.softmax(logw, 1)
    wR = torch.softmax(logw + beta * R, 1)
    return (a_t / s_t**2) * (wR - w) @ X


def build_guidance(method, sd, eps_fn, reward, beta, step_range, lookahead=None):
    if method == "none":
        return None
    if method == "tweedie":
        return TweedieGrad(eps_fn, sd.decode, reward, beta, through_unet=True, step_range=step_range)
    if method == "tweedie_nounet":
        return TweedieGrad(eps_fn, sd.decode, reward, beta, through_unet=False, step_range=step_range)
    if method == "lidar":
        X, R = lookahead
        return LiDAR(eps_fn, beta, X, R, step_range=step_range)
    raise ValueError(method)
