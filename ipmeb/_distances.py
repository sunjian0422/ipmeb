"""
IPM distance functions for IPM-EB: MMD (RBF, scalar gamma) and Wasserstein-1.
NumPy versions return floats; Torch versions return Tensors differentiable w.r.t. y_sim.
"""
from __future__ import annotations
import numpy as np

__all__ = [
    "mmd_rbf", "wasserstein1", "mmd_rbf_torch", "wasserstein1_torch",
    "mmd_discrete_torch", "wasserstein1_discrete_torch",
]


# ── NumPy ─────────────────────────────────────────────────────────────────────

def mmd_rbf(x: np.ndarray, y: np.ndarray, gamma: float = 1.0) -> float:
    """RBF-MMD between two 1D samples with a single scalar bandwidth gamma."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    g = float(gamma)
    Dxx = (x[:, None] - x[None, :]) ** 2
    Dyy = (y[:, None] - y[None, :]) ** 2
    Dxy = (x[:, None] - y[None, :]) ** 2
    kXX = np.exp(-g * Dxx).mean()
    kYY = np.exp(-g * Dyy).mean()
    kXY = np.exp(-g * Dxy).mean()
    return float(kXX + kYY - 2.0 * kXY)


def wasserstein1(x: np.ndarray, y: np.ndarray) -> float:
    """1-Wasserstein distance between two 1D empirical distributions."""
    x = np.sort(np.asarray(x, float).ravel())
    y = np.sort(np.asarray(y, float).ravel())
    n, m = x.size, y.size
    if n == m:
        return float(np.mean(np.abs(x - y)))
    if n < m:
        q = (np.arange(1, n + 1) - 0.5) / n
        return float(np.mean(np.abs(x - np.quantile(y, q, method="linear"))))
    q = (np.arange(1, m + 1) - 0.5) / m
    return float(np.mean(np.abs(np.quantile(x, q, method="linear") - y)))


# ── PyTorch (differentiable w.r.t. y_sim / x_t) ───────────────────────────────

def mmd_rbf_torch(x_t, y_t, gamma: float = 1.0):
    """
    RBF-MMD, differentiable w.r.t. x_t (y_sim).
    y_t is detached (constant observed data). gamma is a scalar float.
    """
    import torch
    dtype, device = x_t.dtype, x_t.device
    xs = x_t.reshape(-1)
    ys = y_t.detach().reshape(-1)
    g = float(gamma)

    Dxx = (xs[:, None] - xs[None, :]) ** 2
    Dyy = (ys[:, None] - ys[None, :]) ** 2
    Dxy = (xs[:, None] - ys[None, :]) ** 2

    kXX = torch.exp(-g * Dxx).mean()
    with torch.no_grad():
        kYY = torch.exp(-g * Dyy).mean()
    kXY = torch.exp(-g * Dxy).mean()

    return kXX + kYY - 2.0 * kXY


def wasserstein1_torch(x_t, y_t):
    """
    1-Wasserstein distance, differentiable w.r.t. x_t (y_sim).
    Uses the CDF-difference integral formulation.
    """
    import torch
    n, m = x_t.shape[0], y_t.shape[0]
    ys = y_t.detach()

    all_vals = torch.cat([x_t, ys])
    sorted_vals, indices = torch.sort(all_vals)

    is_x = (indices < n).to(x_t.dtype)
    is_y = (indices >= n).to(x_t.dtype)
    cdf_x = torch.cumsum(is_x, dim=0) / n
    cdf_y = torch.cumsum(is_y, dim=0) / m

    deltas = sorted_vals[1:] - sorted_vals[:-1]
    return torch.sum(torch.abs(cdf_x[:-1] - cdf_y[:-1]) * deltas)


# ── Distances between two discrete PMF vectors (for marginal PMF matching) ────

def mmd_discrete_torch(pmf1, pmf2, gamma: float = 1.0):
    """
    Kernel MMD between two discrete PMF vectors on support {0,...,K-1}.
    pmf1, pmf2: (K,) probability vectors (should sum to 1).
    Differentiable w.r.t. pmf1.
    """
    import torch
    K = pmf1.shape[0]
    support = torch.arange(K, dtype=pmf1.dtype, device=pmf1.device)
    D2 = (support[:, None] - support[None, :]) ** 2   # (K,K)
    kern = torch.exp(-float(gamma) * D2)               # (K,K)
    p2 = pmf2.detach()
    kpp = pmf1 @ kern @ pmf1
    kqq = p2 @ kern @ p2
    kpq = pmf1 @ kern @ p2
    return kpp + kqq - 2.0 * kpq


def wasserstein1_discrete_torch(pmf1, pmf2):
    """
    1-Wasserstein between two discrete PMFs on {0,...,K-1}.
    = sum_k |CDF1(k) - CDF2(k)|
    Differentiable w.r.t. pmf1.
    """
    import torch
    cdf1 = torch.cumsum(pmf1, dim=0)
    cdf2 = torch.cumsum(pmf2.detach(), dim=0)
    return torch.sum(torch.abs(cdf1 - cdf2))
