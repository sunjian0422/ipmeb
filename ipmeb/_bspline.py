"""
B-spline utilities for IPM-EB.

Fixed-knot path: NumPy/SciPy (KnotSpec, make_knots, eval_density, eval_cdf,
                                sample_icdf, initial_coef, select_bandwidth).
Adaptive-knot path: PyTorch-differentiable basis + softmax knot parameterization
                    (bspline_basis_torch, knots_from_v, t_full_from_inner).
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import Bounds, LinearConstraint

__all__ = [
    "KnotSpec",
    "make_knots",
    "eval_density",
    "eval_cdf",
    "sample_icdf",
    "initial_coef",
    "select_bandwidth",
    "bspline_basis_torch",
    "knots_from_v",
    "t_full_from_inner",
]


@dataclass
class KnotSpec:
    t_open: np.ndarray           # (n_knots,) open knot vector, t[0]=a, t[-1]=b
    t_full: np.ndarray           # (n_knots + 2*(k+1),) clamped knot vector
    k: int                       # B-spline degree
    n_free: int                  # = n_knots - k - 1
    A: np.ndarray                # normalization weights: A[i] = t_open[i+k+1] - t_open[i]
    domain: Tuple[float, float]  # (a, b)
    lincon: LinearConstraint     # A @ c = k+1 (used by trust-constr if needed)
    bounds: Bounds               # c >= 0


# ── Fixed-knot NumPy helpers ───────────────────────────────────────────────────

def _is_discrete(y: np.ndarray, tol: float = 1e-8) -> bool:
    return bool(y.size > 0 and np.all(np.isclose(y, np.round(y), atol=tol)))


def make_knots(
    y: np.ndarray,
    n_knots: int,
    degree: int,
    domain: Optional[Tuple[float, float]] = None,
    method: str = "quantile",
    knot_data: Optional[np.ndarray] = None,
) -> KnotSpec:
    """
    Build B-spline knot spec.

    method='quantile': empirical-quantile interior knots (automatic fallback to
                       uniform when data is discrete or quantiles collapse).
    method='uniform' : equally spaced interior knots.
    domain: (a, b) for the support; defaults to [min(y)-3σ, max(y)+3σ].
    knot_data: optional θ-scale pseudodata used for quantile placement instead of y.
               Pass per-observation MLE estimates (e.g. (y+½)/(n+1) for Binomial,
               y+½ for Poisson) when y is on a different scale than θ — bypasses
               the discrete-→-uniform fallback and gives prior-informed knots.
    """
    y = np.asarray(y, float).ravel()
    k = int(degree)
    use_knot_data = knot_data is not None
    if use_knot_data:
        knot_data = np.asarray(knot_data, float).ravel()
    ref = knot_data if use_knot_data else y

    if domain is not None:
        a, b = float(domain[0]), float(domain[1])
    else:
        s = float(np.std(ref, ddof=1)) if ref.size > 1 else 1.0
        a = float(np.min(ref)) - 3.0 * s
        b = float(np.max(ref)) + 3.0 * s
    if not (np.isfinite(a) and np.isfinite(b) and a < b):
        raise ValueError(f"Invalid domain ({a}, {b}): must be finite with a < b.")

    # When knot_data is supplied we trust it as a θ-scale proxy and use quantile
    # placement; only the raw-y path defers to the discrete fallback.
    use_quantile = (method == "quantile") and (use_knot_data or (not _is_discrete(y)))

    if use_quantile:
        denom = n_knots - k
        if denom <= 0:
            raise ValueError("n_knots must be >= degree + 1 for quantile method.")
        t_open = np.empty(n_knots, float)
        t_open[0] = a
        t_open[-1] = b
        for j in range(1, n_knots - 1):
            t_open[j] = float(np.quantile(ref, (j - 1) / denom))
        t_open = np.clip(t_open, a, b)
        t_open = np.maximum.accumulate(t_open)
        t_open[0] = a
        t_open[-1] = b
        eps = 1e-8 * (b - a)
        n_collapsed = np.count_nonzero(np.diff(t_open) < eps)
        few_unique = np.unique(t_open).size < max(6, n_knots // 2)
        if n_collapsed > 0.25 * (n_knots - 1) or few_unique:
            warnings.warn(
                "Quantile knots collapsed; falling back to uniform.", RuntimeWarning
            )
            t_open = np.linspace(a, b, n_knots, dtype=float)
    else:
        t_open = np.linspace(a, b, n_knots, dtype=float)

    t_full = np.concatenate([
        np.full(k + 1, a, float),
        t_open,
        np.full(k + 1, b, float),
    ])
    if (np.diff(t_full) < 0).any():
        raise ValueError("Constructed knots are not non-decreasing.")

    n_free = n_knots - k - 1
    if n_free <= 0:
        raise ValueError("n_knots must be >= degree + 2.")

    A = np.array([t_open[i + k + 1] - t_open[i] for i in range(n_free)], float)
    target = float(k + 1)
    lincon = LinearConstraint(A[None, :], lb=np.array([target]), ub=np.array([target]))
    bounds = Bounds(lb=np.zeros(n_free), ub=np.full(n_free, np.inf))

    return KnotSpec(
        t_open=t_open, t_full=t_full, k=k, n_free=n_free,
        A=A, domain=(a, b), lincon=lincon, bounds=bounds,
    )


def eval_density(
    x: np.ndarray,
    t_full: np.ndarray,
    k: int,
    c_free: np.ndarray,
) -> np.ndarray:
    """Evaluate normalized B-spline density at grid points x."""
    c_full = np.concatenate([np.zeros(k + 1), np.maximum(c_free, 0.0), np.zeros(k + 1)])
    spl = BSpline(t_full, c_full, k, extrapolate=True)
    dens = np.maximum(spl(x), 0.0)
    area = float(np.trapz(dens, x))
    if area > 0:
        dens /= area
    else:
        dens[:] = 1.0 / max(float(x[-1] - x[0]), 1e-12)
    return dens


def eval_cdf(
    x: np.ndarray,
    t_full: np.ndarray,
    k: int,
    c_free: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (density, cdf) on grid x. cdf[-1] == 1."""
    dens = eval_density(x, t_full, k, c_free)
    dx = np.diff(x)
    cdf = np.zeros_like(dens)
    cdf[1:] = np.cumsum(0.5 * (dens[1:] + dens[:-1]) * dx)
    cdf = np.clip(cdf, 0.0, 1.0)
    cdf[-1] = 1.0
    return dens, cdf


def sample_icdf(x: np.ndarray, cdf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF sampling via linear interpolation."""
    idx = np.clip(np.searchsorted(cdf, u, side="right"), 1, len(cdf) - 1)
    x0, x1 = x[idx - 1], x[idx]
    c0, c1 = cdf[idx - 1], cdf[idx]
    w = np.where(c1 > c0, (u - c0) / (c1 - c0), 0.0)
    return x0 + w * (x1 - x0)


def initial_coef(spec: KnotSpec) -> np.ndarray:
    """Flat-density initialization for B-spline free coefficients."""
    t = spec.t_open
    k = spec.k
    n = spec.n_free
    c0 = np.array(
        [(k + 1) / (n * max(t[i + k + 1] - t[i], 1e-12)) for i in range(n)],
        dtype=float,
    )
    return c0


def select_bandwidth(
    y,
    trim: float = 0.01,
    positive: bool = False,
    max_samples: int = 2000,
    seed: int = 123,
) -> float:
    """
    Median-heuristic RBF bandwidth for MMD.
    Returns γ = 1 / (2 · median(||xᵢ-xⱼ||²)).
    Set positive=True for right-skewed / positive data (uses log1p transform).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float).ravel()
    if positive:
        y = np.log1p(np.maximum(y, 0.0))
    if y.size > max_samples:
        y = y[rng.choice(y.size, size=max_samples, replace=False)]
    lo, hi = np.quantile(y, [trim, 1 - trim])
    y = y[(y >= lo) & (y <= hi)]
    d2 = (y[:, None] - y[None, :]) ** 2
    base = max(float(np.median(d2)), 1e-12)
    return float(1.0 / (2.0 * base))


# ── Adaptive-knot PyTorch helpers ─────────────────────────────────────────────

def _safe_div(num, denom, eps: float = 1e-14):
    """0/0 = 0 for Cox-de Boor; avoids NaN autograd through zero-span knots."""
    import torch
    safe_d = torch.where(denom.abs() > eps, denom, torch.ones_like(denom))
    return torch.where(denom.abs() > eps, num / safe_d, torch.zeros_like(num))


def bspline_basis_torch(x_t, t_full_t, k: int):
    """
    Vectorized Cox-de Boor B-spline design matrix, differentiable w.r.t. t_full_t.

    x_t      : (G,) evaluation grid (constant; no gradient needed)
    t_full_t : (M,) full clamped knot vector; gradient flows through interior
               knots via the rational weights in the Cox-de Boor recursion.
               Degree-0 indicators use t_full_t.detach() (structural, piecewise-
               constant in knots — smooth gradient only from degree ≥ 1 weights).
    k        : B-spline degree

    Returns  : (G, M-k-1) design matrix
    """
    import torch
    G = x_t.shape[0]
    M = t_full_t.shape[0]
    dtype = t_full_t.dtype
    device = t_full_t.device

    # Degree-0 indicator matrix (no gradient w.r.t. knots here — structural)
    t_d = t_full_t.detach()
    B = torch.zeros(G, M - 1, dtype=dtype, device=device)
    for j in range(M - 2):
        B[:, j] = ((x_t >= t_d[j]) & (x_t < t_d[j + 1])).to(dtype)
    B[:, M - 2] = ((x_t >= t_d[M - 2]) & (x_t <= t_d[M - 1])).to(dtype)

    # Recursive elevation d = 1 .. k  (gradient flows through rational weights)
    for d in range(1, k + 1):
        n_j = M - d - 1
        # Left:  denom[j] = t[j+d] - t[j],  num[i,j] = x[i] - t[j]
        dL = t_full_t[d: d + n_j] - t_full_t[:n_j]                     # (n_j,)
        nL = x_t[:, None] - t_full_t[:n_j][None, :]                     # (G, n_j)
        # Right: denom[j] = t[j+d+1] - t[j+1], num[i,j] = t[j+d+1] - x[i]
        dR = t_full_t[d + 1: d + 1 + n_j] - t_full_t[1: 1 + n_j]      # (n_j,)
        nR = t_full_t[d + 1: d + 1 + n_j][None, :] - x_t[:, None]      # (G, n_j)
        wL = _safe_div(nL, dL[None, :])
        wR = _safe_div(nR, dR[None, :])
        B = wL * B[:, :n_j] + wR * B[:, 1: n_j + 1]  # (G, n_j)

    return B  # (G, M-k-1)


def knots_from_v(v, domain: Tuple[float, float], n_inner: int):
    """
    Map unconstrained v ∈ R^{n_inner+1} → n_inner sorted interior knots in (a, b).

    Uses softmax so all n_inner+1 gaps are positive and sum to (b-a).
    The n_inner interior knots are the first n_inner cumulative gap endpoints.
    Initialization: v = 0  →  uniform gaps  →  uniform interior knots.
    """
    import torch
    import torch.nn.functional as F
    a, b = domain
    gaps = F.softmax(v, dim=0) * (b - a)         # (n_inner+1,), sum = b-a
    t_inner = a + torch.cumsum(gaps, dim=0)[:-1]  # (n_inner,), in (a, b)
    return t_inner


def t_full_from_inner(
    t_inner,
    domain: Tuple[float, float],
    k: int,
    dtype,
    device,
):
    """Assemble the full clamped knot vector from adaptive interior knots."""
    import torch
    a, b = domain
    left = torch.full((k + 1,), a, dtype=dtype, device=device)
    right = torch.full((k + 1,), b, dtype=dtype, device=device)
    ta = torch.tensor([a], dtype=dtype, device=device)
    tb = torch.tensor([b], dtype=dtype, device=device)
    t_open = torch.cat([ta, t_inner, tb])         # gradient flows through t_inner
    return torch.cat([left, t_open, right])
