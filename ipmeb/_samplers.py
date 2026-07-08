"""
Likelihood samplers and log-likelihood evaluation for 1D latent θ.
Supported families cover all common exponential-family and heavy-tailed models.
"""
from __future__ import annotations
from typing import Any, Dict
import numpy as np
from scipy.special import gammaln

__all__ = [
    "sample_numpy", "sample_torch", "loglik_on_grid",
    "REPARAMETERIZABLE", "DISCRETE_FAMILIES",
    "discrete_support", "loglik_matrix_torch",
]

# Families where torch sampling is reparameterizable (rsample supported).
# All others fall back to scipy finite-difference for the Jacobian.
REPARAMETERIZABLE = frozenset({
    "gaussian", "gaussian location", "normal", "normal location",
    "gaussian scale", "normal scale",
    "student t", "t", "t location", "student t location",
    "laplace", "laplace location", "double exponential", "double-exponential",
    "gamma rate", "gamma shape",
    "weibull scale",
    "exponential",
})


# ── NumPy sampler ─────────────────────────────────────────────────────────────

def sample_numpy(
    family: str,
    theta: np.ndarray,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> np.ndarray:
    """Draw one y_i ~ p(y | θ_i) for each element of theta."""
    fam = family.lower().strip()
    th = np.asarray(theta, float)

    if fam in ("gaussian", "gaussian location", "normal", "normal location"):
        return th + rng.normal(0.0, float(params.get("sigma", 1.0)), size=th.shape)

    if fam in ("gaussian scale", "normal scale"):
        sigma = np.maximum(th, 1e-8)
        return float(params.get("mu", 0.0)) + sigma * rng.normal(size=th.shape)

    if fam in ("student t", "t", "t location", "student t location"):
        df = float(params.get("df", params.get("nu", 5.0)))
        return th + float(params.get("sigma", 1.0)) * rng.standard_t(df, size=th.shape)

    if fam in ("laplace", "laplace location", "double exponential", "double-exponential"):
        b = max(float(params.get("b", params.get("scale", params.get("sigma", 1.0)))), 1e-12)
        return rng.laplace(loc=th, scale=b, size=th.shape)

    if fam == "poisson":
        return rng.poisson(np.maximum(th, 1e-8)).astype(float)

    if fam == "gamma rate":
        a = float(params.get("shape", 10.0))
        return rng.gamma(shape=a, scale=1.0 / np.maximum(th, 1e-8), size=th.shape)

    if fam == "gamma shape":
        c = float(params.get("rate", 1.0))
        return rng.gamma(shape=np.maximum(th, 1e-8), scale=1.0 / c, size=th.shape)

    if fam == "binomial":
        n = int(params.get("n", 10))
        return rng.binomial(n=n, p=np.clip(th, 1e-8, 1 - 1e-8), size=th.shape).astype(float)

    if fam == "weibull scale":
        k = float(params.get("k", 1.5))
        return np.maximum(th, 1e-8) * rng.weibull(k, size=th.shape)

    if fam == "exponential":
        return rng.exponential(scale=1.0 / np.maximum(th, 1e-8), size=th.shape)

    if fam == "negative binomial":
        r = float(params.get("r", 10.0))
        return rng.negative_binomial(n=r, p=np.clip(th, 1e-8, 1 - 1e-8), size=th.shape).astype(float)

    if fam in ("negative binomial mean", "nb mean", "negbinom mean"):
        # theta = mean mu; fixed dispersion r. NB2: var = mu + mu^2/r (overdispersed).
        # numpy success-prob convention: p = r/(r+mu) gives mean r(1-p)/p = mu.
        r = float(params.get("r", 10.0))
        mu = np.maximum(th, 1e-8)
        p = r / (r + mu)
        return rng.negative_binomial(n=r, p=p, size=th.shape).astype(float)

    raise ValueError(f"Unknown likelihood family: '{family}'")


# ── PyTorch sampler ────────────────────────────────────────────────────────────

def sample_torch(
    family: str,
    theta_t,
    params: Dict[str, Any],
) -> "torch.Tensor":
    """
    Draw y_sim from p(y | theta_t). Uses rsample() for reparameterizable
    families so gradients flow back to theta_t. Discrete families use sample().
    """
    import torch
    import torch.distributions as D
    fam = family.lower().strip()
    dtype, device = theta_t.dtype, theta_t.device
    th = theta_t

    if fam in ("gaussian", "gaussian location", "normal", "normal location"):
        s = float(params.get("sigma", 1.0))
        return D.Normal(th, torch.full_like(th, s)).rsample()

    if fam in ("gaussian scale", "normal scale"):
        mu0 = float(params.get("mu", 0.0))
        sigma = torch.clamp(th, min=1e-8)
        return D.Normal(torch.full_like(sigma, mu0), sigma).rsample()

    if fam in ("student t", "t", "t location", "student t location"):
        df = float(params.get("df", params.get("nu", 5.0)))
        scale = float(params.get("sigma", 1.0))
        return D.StudentT(df, loc=th, scale=torch.full_like(th, scale)).rsample()

    if fam in ("laplace", "laplace location", "double exponential", "double-exponential"):
        b = max(float(params.get("b", params.get("scale", params.get("sigma", 1.0)))), 1e-12)
        return D.Laplace(th, torch.full_like(th, b)).rsample()

    if fam == "poisson":
        return D.Poisson(torch.clamp(th, min=1e-8)).sample().to(dtype)

    if fam == "gamma rate":
        a = float(params.get("shape", 10.0))
        return D.Gamma(torch.full_like(th, a), torch.clamp(th, min=1e-8)).rsample()

    if fam == "gamma shape":
        c = float(params.get("rate", 1.0))
        return D.Gamma(torch.clamp(th, min=1e-8), torch.full_like(th, c)).rsample()

    if fam == "binomial":
        n = int(params.get("n", 10))
        p = torch.clamp(th, 1e-8, 1 - 1e-8)
        return D.Binomial(torch.full_like(p, float(n)), p).sample().to(dtype)

    if fam == "weibull scale":
        k = float(params.get("k", 1.5))
        scale = torch.clamp(th, min=1e-8)
        return D.Weibull(scale, torch.full_like(scale, k)).rsample()

    if fam == "exponential":
        return D.Exponential(torch.clamp(th, min=1e-8)).rsample()

    if fam == "negative binomial":
        r = float(params.get("r", 10.0))
        p = torch.clamp(th, 1e-8, 1 - 1e-8)
        return D.NegativeBinomial(torch.full_like(p, r), p).sample().to(dtype)

    if fam in ("negative binomial mean", "nb mean", "negbinom mean"):
        # torch 'probs' is the FAILURE prob (opposite of numpy); probs = mu/(r+mu)
        # yields torch mean r*probs/(1-probs) = mu, matching the numpy sampler above.
        r = float(params.get("r", 10.0))
        mu = torch.clamp(th, min=1e-8)
        probs = mu / (r + mu)
        return D.NegativeBinomial(torch.full_like(mu, r), probs=probs).sample().to(dtype)

    raise ValueError(f"Unknown likelihood family: '{family}'")


# ── Log-likelihood on grid (for posterior) ─────────────────────────────────────

def loglik_on_grid(
    family: str,
    y: np.ndarray,
    theta_grid: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """
    Return L[i, j] = log p(y_i | theta_grid[j]).
    Shape: (n_obs, n_grid).
    """
    y = np.asarray(y, float).ravel()
    th = np.asarray(theta_grid, float).ravel()
    fam = family.lower().strip()

    def _log(x):
        return np.log(np.clip(x, 1e-300, None))

    if fam in ("gaussian", "gaussian location", "normal", "normal location"):
        s = float(params.get("sigma", 1.0))
        return -0.5 * np.log(2 * np.pi * s**2) - 0.5 * (y[:, None] - th[None, :]) ** 2 / s**2

    if fam in ("gaussian scale", "normal scale"):
        mu0 = float(params.get("mu", 0.0))
        th_p = np.maximum(th, 1e-12)
        return -np.log(th_p)[None, :] - 0.5 * np.log(2 * np.pi) - 0.5 * (y[:, None] - mu0) ** 2 / th_p[None, :] ** 2

    if fam in ("student t", "t", "t location", "student t location"):
        v = float(params.get("df", params.get("nu", 5.0)))
        s = float(params.get("sigma", 1.0))
        c = (gammaln(0.5 * (v + 1)) - gammaln(0.5 * v)
             - 0.5 * np.log(v * np.pi) - np.log(s))
        z2 = ((y[:, None] - th[None, :]) / s) ** 2
        return c - 0.5 * (v + 1) * np.log1p(z2 / v)

    if fam in ("laplace", "laplace location", "double exponential", "double-exponential"):
        b = max(float(params.get("b", params.get("scale", params.get("sigma", 1.0)))), 1e-12)
        return -np.log(2.0 * b) - np.abs(y[:, None] - th[None, :]) / b

    if fam == "poisson":
        th_p = np.maximum(th, 1e-300)
        return y[:, None] * _log(th_p)[None, :] - th_p[None, :] - gammaln(y[:, None] + 1.0)

    if fam == "gamma rate":
        a = float(params.get("shape", 10.0))
        th_p = np.maximum(th, 1e-300)
        y_p = np.maximum(y, 1e-300)
        return (a * _log(th_p))[None, :] - gammaln(a) + (a - 1.0) * _log(y_p)[:, None] - th_p[None, :] * y_p[:, None]

    if fam == "gamma shape":
        c = float(params.get("rate", 1.0))
        th_p = np.maximum(th, 1e-300)
        y_p = np.maximum(y, 1e-300)
        return (th_p * np.log(c))[None, :] + (th_p[None, :] - 1.0) * _log(y_p)[:, None] - c * y_p[:, None] - gammaln(th_p)[None, :]

    if fam == "binomial":
        n = int(params.get("n", 10))
        th_c = np.clip(th, 1e-12, 1 - 1e-12)
        return (gammaln(n + 1) - gammaln(y[:, None] + 1) - gammaln(n - y[:, None] + 1)
                + y[:, None] * _log(th_c)[None, :]
                + (n - y[:, None]) * _log(1.0 - th_c)[None, :])

    if fam == "weibull scale":
        k = float(params.get("k", 1.5))
        th_p = np.maximum(th, 1e-300)
        y_p = np.maximum(y, 1e-300)
        return (_log(k) - _log(th_p)[None, :]
                + (k - 1.0) * (_log(y_p)[:, None] - _log(th_p)[None, :])
                - (y_p[:, None] / th_p[None, :]) ** k)

    if fam == "exponential":
        th_p = np.maximum(th, 1e-300)
        return _log(th_p)[None, :] - th_p[None, :] * np.maximum(y, 0.0)[:, None]

    if fam == "negative binomial":
        r = float(params.get("r", 10.0))
        th_c = np.clip(th, 1e-12, 1 - 1e-12)
        return (gammaln(y[:, None] + r) - gammaln(r) - gammaln(y[:, None] + 1.0)
                + r * _log(th_c)[None, :]
                + y[:, None] * _log(1.0 - th_c)[None, :])

    if fam in ("negative binomial mean", "nb mean", "negbinom mean"):
        # theta = mean mu; success prob p = r/(r+mu) (numpy convention)
        r = float(params.get("r", 10.0))
        mu = np.maximum(th, 1e-12)
        p = r / (r + mu)
        return (gammaln(y[:, None] + r) - gammaln(r) - gammaln(y[:, None] + 1.0)
                + r * _log(p)[None, :]
                + y[:, None] * _log(1.0 - p)[None, :])

    raise ValueError(f"Unknown likelihood family: '{family}'")


# ── Discrete-likelihood helpers for marginal PMF matching ─────────────────────

# Discrete families for which the simulation-based IPM gradient is zero
# (integer rounding kills all finite-difference signal).
# These use marginal PMF matching instead of simulate-then-compare.
DISCRETE_FAMILIES = frozenset({"poisson", "binomial", "negative binomial",
                               "negative binomial mean", "nb mean", "negbinom mean"})


def discrete_support(family: str, y_obs: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Return the integer support {k_min, ..., k_max} for a discrete likelihood."""
    fam = family.lower().strip()
    if fam == "binomial":
        n = int(params.get("n", 10))
        return np.arange(0, n + 1, dtype=float)
    if fam in ("poisson", "negative binomial",
               "negative binomial mean", "nb mean", "negbinom mean"):
        k_max = int(np.max(y_obs)) + max(10, int(np.max(y_obs) * 0.2))
        return np.arange(0, k_max + 1, dtype=float)
    raise ValueError(f"discrete_support: unsupported family '{family}'")


def loglik_matrix_torch(
    family: str,
    support: np.ndarray,
    x_grid,           # (G,) theta grid tensor
    params: Dict[str, Any],
):
    """
    Compute the likelihood matrix L[j, k] = p(y=support[k] | theta=x_grid[j]).

    Returns a (G, K) tensor, differentiable w.r.t. x_grid where applicable.
    Used for marginal PMF matching: pmf[k] = Σⱼ L[j,k] · g(xⱼ) · dx.
    """
    import torch
    fam = family.lower().strip()
    dtype, device = x_grid.dtype, x_grid.device
    ks = torch.as_tensor(support, dtype=dtype, device=device)   # (K,)

    if fam == "binomial":
        n = int(params.get("n", 10))
        log_comb = (gammaln(n + 1)
                    - gammaln(support + 1)
                    - gammaln(n - support + 1))
        log_comb_t = torch.as_tensor(log_comb, dtype=dtype, device=device)
        p = torch.clamp(x_grid, 1e-10, 1 - 1e-10)[:, None]    # (G,1)
        log_L = log_comb_t[None, :] + ks[None, :] * torch.log(p) + (n - ks[None, :]) * torch.log(1 - p)
        return torch.exp(log_L)  # (G, K)

    if fam == "poisson":
        lam = torch.clamp(x_grid, 1e-12)[:, None]
        log_fact = torch.as_tensor(gammaln(support + 1), dtype=dtype, device=device)[None, :]
        log_L = ks[None, :] * torch.log(lam) - lam - log_fact
        return torch.exp(log_L)  # (G, K)

    if fam == "negative binomial":
        r = float(params.get("r", 10.0))
        p = torch.clamp(x_grid, 1e-10, 1 - 1e-10)[:, None]
        lg_yk_r = torch.as_tensor(
            gammaln(support + r) - gammaln(r) - gammaln(support + 1),
            dtype=dtype, device=device)[None, :]
        log_L = lg_yk_r + r * torch.log(p) + ks[None, :] * torch.log(1 - p)
        return torch.exp(log_L)  # (G, K)

    if fam in ("negative binomial mean", "nb mean", "negbinom mean"):
        # x_grid = mean mu; success prob p = r/(r+mu), 1-p = mu/(r+mu)
        r = float(params.get("r", 10.0))
        mu = torch.clamp(x_grid, 1e-10)[:, None]
        p = r / (r + mu)
        lg_yk_r = torch.as_tensor(
            gammaln(support + r) - gammaln(r) - gammaln(support + 1),
            dtype=dtype, device=device)[None, :]
        log_L = lg_yk_r + r * torch.log(p) + ks[None, :] * torch.log(1 - p)
        return torch.exp(log_L)  # (G, K)

    raise ValueError(f"loglik_matrix_torch: unsupported family '{family}'")
