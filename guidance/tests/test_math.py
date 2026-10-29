"""CPU sanity checks with a toy Gaussian 'data distribution' whose score is known exactly.
No Stable Diffusion needed.  Run:  python -m tests.test_math

Data: x0 ~ N(mu, tau^2 I) in d dims. Then p_t = N(alpha_t mu, (alpha_t^2 tau^2 + sigma_t^2) I)
and the exact noise predictor is eps(x_t) = sigma_t (x_t - alpha_t mu) / (alpha_t^2 tau^2 + sigma_t^2).

With a linear reward R(x) = c . x, the target pi = p e^{beta R} = N(mu + beta tau^2 c, tau^2 I),
and the Tweedie-gradient guidance is EXACT (posterior is Gaussian with x_t-independent covariance),
so guided sampling must land on the shifted mean. This checks every sign in the pipeline.
"""
import torch

from src.guidance import (LiDAR, Hybrid, TweedieGrad, TweedieGradScaled, TweedieTimeSchedule,
                          TweedieTrustRegion, lidar_grad, lidar_log_h)
from src.sampler import ddim_sample

torch.manual_seed(0)
betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000) ** 2  # SD "scaled_linear" schedule
acp = torch.cumprod(1 - betas, 0)
timesteps = list(range(981, 0, -20))  # 50 steps, like SD's DDIM
d, N = 4, 20000
mu, tau = torch.tensor([1.0, -2.0, 0.5, 0.0]), 0.5


def coeffs(t):
    a = acp[t]
    return a.sqrt(), (1 - a).sqrt()


def eps_fn(x, t):
    a, s = coeffs(t)
    return s * (x - a * mu) / (a**2 * tau**2 + s**2)


def exact_x_T(n):
    # start from the exact p_T (SD's schedule keeps ~7% signal at t=981, so p_T is only ~N(0,I))
    a, s = coeffs(timesteps[0])
    return a * mu + (a**2 * tau**2 + s**2).sqrt() * torch.randn(n, d)


def check(name, ok, msg):
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)
    assert ok


def test_unguided(eta):
    x_T = exact_x_T(N)
    x0 = ddim_sample(eps_fn, x_T, timesteps, acp, eta=eta, generator=torch.Generator().manual_seed(1))
    m, s = x0.mean(0), x0.std(0).mean()
    # std is slightly too small with 50 steps (discretisation; -> 0.5 with 1000 steps), hence 0.06
    check(f"unguided eta={eta}", (m - mu).abs().max() < 0.03 and abs(s - tau) < 0.06,
          f"mean={m.numpy().round(3)} (want {mu.numpy()}), std={s:.3f} (want {tau})")


def test_tweedie_guidance(through_unet, eta):
    c, beta = torch.tensor([1.0, 0.0, -1.0, 0.5]), 2.0
    reward = lambda y: (y * c).sum(1)
    guid = TweedieGrad(eps_fn, lambda x: x, reward, beta, through_unet=through_unet)
    x_T = exact_x_T(N)
    x0 = ddim_sample(eps_fn, x_T, timesteps, acp, eta=eta, guidance=guid,
                     generator=torch.Generator().manual_seed(2))
    target = mu + beta * tau**2 * c
    m = x0.mean(0)
    # through_unet=False ignores the UNet Jacobian -> biased; we only print it
    if through_unet:
        check(f"tweedie guidance eta={eta}", (m - target).abs().max() < 0.03,
              f"mean={m.numpy().round(3)} (want {target.numpy()})")
    else:
        print(f"INFO tweedie_nounet eta={eta}: mean={m.numpy().round(3)} vs exact target {target.numpy()} "
              f"(biased by design: Jacobian approximated by I/alpha_t)")


def test_scaled(eta):
    """Proposed method: no UNet backprop, Gaussian-prior Jacobian. Exact on Gaussian data (v = tau^2)."""
    c, beta = torch.tensor([1.0, 0.0, -1.0, 0.5]), 2.0
    reward = lambda y: (y * c).sum(1)
    guid = TweedieGradScaled(eps_fn, lambda x: x, reward, beta, v=tau**2)
    x0 = ddim_sample(eps_fn, exact_x_T(N), timesteps, acp, eta=eta, guidance=guid,
                     generator=torch.Generator().manual_seed(3))
    target = mu + beta * tau**2 * c
    m = x0.mean(0)
    check(f"tweedie_scaled eta={eta}", (m - target).abs().max() < 0.03,
          f"mean={m.numpy().round(3)} (want {target.numpy()})")


def test_hybrid_and_logging():
    """Hybrid = LiDAR for the first half, scaled Tweedie after; LiDAR also logs the shadow Tweedie gradient."""
    c, beta = torch.tensor([1.0, 0.0, -1.0, 0.5]), 2.0
    reward = lambda y: (y * c).sum(1)
    X = mu + tau * torch.randn(512, d)  # lookahead samples from p
    early = LiDAR(eps_fn, beta, X, reward(X), decode=lambda x: x, reward=reward, shadow=True)
    late = TweedieGradScaled(eps_fn, lambda x: x, reward, beta, v=tau**2)
    guid = Hybrid(early, late, switch=0.5)
    x0 = ddim_sample(eps_fn, exact_x_T(2000), timesteps, acp, eta=0.0, guidance=guid)
    phases = [e["phase"] for e in guid.log]
    keys_ok = all(k in guid.log[0] for k in ("ess", "cos_tweedie", "r_x0hat", "dx0_norm"))
    target = mu + beta * tau**2 * c
    m = x0.mean(0)
    ok = phases.count("lidar") == 25 and phases.count("grad") == 25 and keys_ok and (m - target).abs().max() < 0.1
    check("hybrid (LiDAR -> scaled Tweedie) + per-step logs", ok,
          f"mean={m.numpy().round(3)} (want {target.numpy()}), phases lidar/grad = "
          f"{phases.count('lidar')}/{phases.count('grad')}, early cos={guid.log[0]['cos_tweedie']:.2f}, "
          f"ess step0={guid.log[0]['ess']:.0f} step24={guid.log[24]['ess']:.1f}")


def test_trust_region():
    """Trust region: with a huge radius it equals plain Tweedie guidance (exact on the toy);
    with a small radius every step's push on x0_hat is <= rho * sqrt(d) * r_t."""
    c = torch.tensor([1.0, 0.0, -1.0, 0.5])
    reward = lambda y: (y * c).sum(1)
    target = mu + 2.0 * tau**2 * c
    big = TweedieTrustRegion(eps_fn, lambda x: x, reward, 2.0, rho=1e9, v=tau**2)
    m = ddim_sample(eps_fn, exact_x_T(N), timesteps, acp, guidance=big).mean(0)
    check("trust region, huge radius == Tweedie", (m - target).abs().max() < 0.03,
          f"mean={m.numpy().round(3)} (want {target.numpy()})")
    small = TweedieTrustRegion(eps_fn, lambda x: x, reward, 200.0, rho=0.2, v=tau**2)
    x0 = ddim_sample(eps_fn, exact_x_T(2000), timesteps, acp, guidance=small)
    within = all(e["dx0_norm"] <= e["cap"] * (1 + 1e-4) for e in small.log)
    n_clipped = sum(e["clip_scale"] < 1 for e in small.log)
    check("trust region, small radius caps every step", within and n_clipped > 0 and torch.isfinite(x0).all(),
          f"{n_clipped}/50 steps clipped, first-step push {small.log[0]['push_raw']:.1f} -> {small.log[0]['dx0_norm']:.2f}")


def test_time_schedule():
    c = torch.tensor([1.0, 0.0, -1.0, 0.5])
    reward = lambda y: (y * c).sum(1)
    ts = TweedieTimeSchedule(eps_fn, lambda x: x, reward, 2.0, through_unet=True)
    x0 = ddim_sample(eps_fn, exact_x_T(2000), timesteps, acp, guidance=ts)
    w = [e["w_t"] for e in ts.log]
    ok = all(b >= a for a, b in zip(w, w[1:])) and w[0] < 0.01 and w[-1] > 0.99 and torch.isfinite(x0).all()
    check("time schedule w_t = alphabar_t increases 0 -> 1", ok, f"w first={w[0]:.4f}, last={w[-1]:.4f}")


def test_lidar_grad():
    X, R = torch.randn(16, d), torch.randn(16)
    xf = torch.randn(3, d, requires_grad=True)
    a, s = coeffs(501)
    auto = torch.autograd.grad(lidar_log_h(xf, X, R, 1.5, float(a), float(s)).sum(), xf)[0]
    closed = lidar_grad(xf.detach(), X, R, 1.5, float(a), float(s))
    check("LiDAR Eq.(17) vs autograd", torch.allclose(auto, closed, atol=1e-4),
          f"max diff {(auto - closed).abs().max():.2e}")


if __name__ == "__main__":
    test_unguided(0.0)
    test_unguided(1.0)
    test_tweedie_guidance(True, 0.0)
    test_tweedie_guidance(True, 1.0)
    test_tweedie_guidance(False, 0.0)
    test_scaled(0.0)
    test_scaled(1.0)
    test_lidar_grad()
    test_hybrid_and_logging()
    test_trust_region()
    test_time_schedule()
    print("all checks passed")
