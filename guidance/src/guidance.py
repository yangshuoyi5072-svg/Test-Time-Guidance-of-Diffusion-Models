"""Guidance methods. Each returns (eps, g) with g ~ grad_{x_t} log h_t(x_t) (Eq. 12).
The sampler then uses eps_tilde = eps - sigma_t * g.

To add a method: subclass Guidance and implement __call__.
"""
import time

import torch


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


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


class TweedieGradScaled(Guidance):
    """Proposed method: Tweedie gradient WITHOUT backprop through the UNet, but with a
    noise-level-aware Jacobian instead of the naive I/alpha_t.

    g = beta * kappa_t * grad_{x0} R(D(x0_hat)),   kappa_t = alpha_t v / (alpha_t^2 v + sigma_t^2)

    kappa_t is the exact d x0_hat / d x_t when the data are Gaussian with per-dim variance v
    (second-order Tweedie: Cov[x0|x_t] = v sigma_t^2 / (alpha_t^2 v + sigma_t^2), and
    d x0_hat/d x_t = alpha_t Cov[x0|x_t] / sigma_t^2). It matches both ends of the chain:
      - low noise (sigma_t -> 0): kappa_t -> 1/alpha_t  (same as the naive approximation)
      - high noise (sigma_t ~ 1): kappa_t ~ alpha_t v  (tiny: x0_hat barely moves with x_t)
    so it removes the early-step overshoot of the naive version at the cost of the naive version.
    SD latents are scaled to roughly unit variance, hence v = 1 by default.
    """

    def __init__(self, eps_fn, decode, reward, beta, v=1.0, step_range=(0.0, 1.0)):
        super().__init__(eps_fn, beta, step_range)
        self.decode, self.reward, self.v = decode, reward, v

    def __call__(self, x_t, t, a_t, s_t, i):
        with torch.no_grad():
            eps = self.eps_fn(x_t, t)
        x0 = ((x_t - s_t * eps) / a_t).detach().requires_grad_(True)
        with torch.enable_grad():
            r = self.reward(self.decode(x0))
            g0 = torch.autograd.grad(self.beta * r.sum(), x0)[0]
        kappa = a_t * self.v / (a_t**2 * self.v + s_t**2)
        g = kappa * g0
        self.log.append({"i": i, "t": t, "r_x0hat": r.detach().mean().item(), "kappa": kappa,
                         "g_norm": g.flatten(1).norm(dim=1).mean().item()})
        return eps, g


class TweedieTrustRegion(TweedieGrad):
    """Exact Tweedie gradient guidance (backprop through UNet, VAE and R), with a trust region on
    the step it induces on the clean guess.

    Diagnosis (per-step logs): the push on x0_hat is about beta * sigma_t^2 * |grad R|, so >= 77%
    of the total push happens in the first 10 of 50 steps for every beta, and the first step
    alone moves x0_hat further than the whole latent norm (~128). There, the Tweedie point estimate
    and the first-order (Taylor) approximation are least valid (LiDAR paper's critique; the
    "Jensen gap" of DSG, Yang et al. ICML 2024).

    Fix: x0_hat is the mean of p(x0 | x_t); under a unit-variance prior that posterior has std
    r_t = sigma_t * sqrt(v / (alpha_t^2 v + sigma_t^2)) per dimension, i.e. it lives in a shell of
    radius ~ sqrt(d) r_t. A step that moves x0_hat further than a fraction rho of that radius leaves
    the region the model considers plausible, so the step is rescaled to
        |delta x0_hat| <= rho * sqrt(d) * r_t.
    Like DSG's spherical constraint (radius sqrt(n) sigma_t), but as a clip: small steps are untouched,
    so beta keeps its meaning wherever the trust region is not active (mostly the late steps).
    """

    def __init__(self, eps_fn, decode, reward, beta, rho=0.2, v=1.0, step_range=(0.0, 1.0)):
        super().__init__(eps_fn, decode, reward, beta, through_unet=True, step_range=step_range)
        self.rho, self.v = rho, v

    def __call__(self, x_t, t, a_t, s_t, i):
        eps, g = super().__call__(x_t, t, a_t, s_t, i)
        d = g[0].numel()
        r_t = s_t * (self.v / (a_t**2 * self.v + s_t**2)) ** 0.5
        cap = self.rho * d**0.5 * r_t
        push = (s_t**2 / a_t) * g.flatten(1).norm(dim=1)  # how far the raw step would move x0_hat
        scale = torch.clamp(cap / push.clamp_min(1e-12), max=1.0)
        g = g * scale.view(-1, *([1] * (g.dim() - 1)))
        self.log[-1].update({"push_raw": push.mean().item(), "dx0_norm": (push * scale).mean().item(),
                             "cap": float(cap), "clip_scale": scale.mean().item()})
        return eps, g


class TweedieTimeSchedule(TweedieGrad):
    """Ablation / heuristic baseline: exact Tweedie gradient with a time-increasing strength
    beta_t = beta * alphabar_t (alphabar_t = alpha_t^2 goes from ~0.005 at the start to ~1 at the end),
    following TFG's finding that increasing schedules work best. Moves the push from the first steps
    to the middle of the chain, without any notion of a trust region."""

    def __call__(self, x_t, t, a_t, s_t, i):
        eps, g = super().__call__(x_t, t, a_t, s_t, i)
        w = float(a_t**2)
        self.log[-1]["w_t"] = w
        return eps, a_t**2 * g


class LiDAR(Guidance):
    """Lookahead-sample guidance (Kim et al., 2026), Eqs. (16)-(17).
    Never differentiates R. Needs lookahead latents X (n,4,64,64) and their rewards R (n,).

    shadow=True (diagnostics only, does NOT change the samples): at every step also compute the
    gradient the scaled Tweedie method would give at the same x_t, and log
      - r_x0hat: reward of the current Tweedie guess x0_hat
      - cos_tweedie: cosine between LiDAR's g and the Tweedie gradient (do they agree?)
      - g_tweedie_norm: size of the Tweedie gradient
    so LiDAR and gradient guidance can be compared step by step on the same trajectory.
    """

    def __init__(self, eps_fn, beta, X, R, step_range=(0.0, 1.0), decode=None, reward=None, shadow=False):
        super().__init__(eps_fn, beta, step_range)
        self.X = X.flatten(1).float()  # (n, d)
        self.R = R.float()  # (n,)
        self.decode, self.reward, self.shadow = decode, reward, shadow and decode is not None
        self.shadow_time = 0.0

    def __call__(self, x_t, t, a_t, s_t, i):
        with torch.no_grad():
            eps = self.eps_fn(x_t, t)
            xf = x_t.flatten(1).float()
            g = lidar_grad(xf, self.X, self.R, self.beta, a_t, s_t)
            w = torch.softmax(-torch.cdist(xf, a_t * self.X) ** 2 / (2 * s_t**2), 1)
            ess = (1.0 / (w**2).sum(1)).mean().item()  # effective number of lookahead samples
        entry = {"i": i, "t": t, "g_norm": g.norm(dim=1).mean().item(), "ess": ess}
        if self.shadow:
            _sync()
            t0 = time.time()
            r, g_tw = scaled_tweedie_grad(x_t, eps, a_t, s_t, self.decode, self.reward, self.beta)
            g_tw = g_tw.flatten(1)
            # float64: LiDAR's g is often ~1e-14 or exactly 0, and float32 norms underflow (|cos| >> 1 before this fix)
            g64, gt64 = g.double(), g_tw.double()
            denom = g64.norm(dim=1) * gt64.norm(dim=1)
            cos = torch.where(denom > 0, (g64 * gt64).sum(1) / denom.clamp_min(1e-300),
                              torch.zeros_like(denom)).clamp(-1, 1)
            entry.update({"r_x0hat": r.mean().item(), "cos_tweedie": cos.mean().item(),
                          "g_tweedie_norm": g_tw.norm(dim=1).mean().item()})
            _sync()
            self.shadow_time += time.time() - t0  # excluded from the reported time per image
        self.log.append(entry)
        return eps, g.view_as(x_t)


def scaled_tweedie_grad(x_t, eps, a_t, s_t, decode, reward, beta, v=1.0):
    """Reward of x0_hat and the scaled Tweedie gradient kappa_t * beta * grad_{x0} R (no UNet backprop)."""
    x0 = ((x_t - s_t * eps) / a_t).detach().requires_grad_(True)
    with torch.enable_grad():
        r = reward(decode(x0))
        g0 = torch.autograd.grad(beta * r.sum(), x0)[0]
    kappa = a_t * v / (a_t**2 * v + s_t**2)
    return r.detach(), kappa * g0


class Hybrid(Guidance):
    """LiDAR for the first `switch` fraction of the steps, gradient guidance afterwards.

    Motivation: the two fail at opposite ends of the chain.
      - early (high noise): x0_hat is a blurry average, so the Tweedie gradient is unreliable,
        while LiDAR averages over many real lookahead samples (high effective sample size);
      - late (low noise): LiDAR's softmax collapses onto one lookahead sample (gradient -> 0 or jumps),
        while x0_hat is sharp and the reward gradient is accurate.
    """

    def __init__(self, early, late, switch=0.5):
        super().__init__(early.eps_fn, early.beta, (0.0, 1.0))
        self.early, self.late, self.switch = early, late, switch
        self.n = 50

    def active(self, i, n):
        self.n = n
        return True

    def __call__(self, x_t, t, a_t, s_t, i):
        part, phase = (self.early, "lidar") if i < self.switch * self.n else (self.late, "grad")
        eps, g = part(x_t, t, a_t, s_t, i)
        self.log.append({**part.log[-1], "phase": phase})
        return eps, g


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


def build_guidance(method, sd, eps_fn, reward, beta, step_range, lookahead=None,
                   switch=0.5, hybrid_grad="tweedie_scaled", shadow=True, rho=0.2):
    if method == "none":
        return None
    if method == "tweedie":
        return TweedieGrad(eps_fn, sd.decode, reward, beta, through_unet=True, step_range=step_range)
    if method == "tweedie_nounet":
        return TweedieGrad(eps_fn, sd.decode, reward, beta, through_unet=False, step_range=step_range)
    if method == "tweedie_tr":
        return TweedieTrustRegion(eps_fn, sd.decode, reward, beta, rho=rho, step_range=step_range)
    if method == "tweedie_ts":
        return TweedieTimeSchedule(eps_fn, sd.decode, reward, beta, through_unet=True, step_range=step_range)
    if method == "tweedie_scaled":
        return TweedieGradScaled(eps_fn, sd.decode, reward, beta, step_range=step_range)
    if method == "lidar":
        X, R = lookahead
        return LiDAR(eps_fn, beta, X, R, step_range=step_range, decode=sd.decode, reward=reward, shadow=shadow)
    if method == "hybrid":
        X, R = lookahead
        early = LiDAR(eps_fn, beta, X, R, decode=sd.decode, reward=reward, shadow=shadow)
        late = build_guidance(hybrid_grad, sd, eps_fn, reward, beta, (0.0, 1.0))
        return Hybrid(early, late, switch)
    raise ValueError(method)
