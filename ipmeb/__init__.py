"""
IPM-EB: Integral Probability Metric Empirical Bayes

Nonparametric empirical Bayes for a 1D latent θ.  The prior π(θ) is
represented as a B-spline density and estimated by minimizing an IPM
(MMD or Wasserstein-1) between observed data and data simulated from
the marginal model  y ~ ∫ p(y|θ) π(θ) dθ.

Main API
--------
estimate_prior(y, likelihood, ...)   → PriorEstimate
estimate_posterior(prior, y, ...)    → PosteriorEstimate
select_bandwidth(y, ...)             → ndarray   (MMD gamma array)

Key features vs. BMEB
---------------------
- Metrics restricted to MMD and Wasserstein-1 (both differentiable).
- Adaptive knots option: jointly optimise B-spline coefficients and
  interior knot positions; knots cluster near high-density regions,
  eliminating jitter for discrete likelihoods.
- Clean single optimization path: L-BFGS-B with exact autograd Jacobians
  (PyTorch path) or finite-difference Jacobians (NumPy path).
- 1D latent only; no 2D / loc-scale / panel variants.
"""

from ._estimation import (
    PosteriorEstimate,
    PriorEstimate,
    estimate_posterior,
    estimate_prior,
)
from ._bspline import select_bandwidth

__all__ = [
    "estimate_prior",
    "estimate_posterior",
    "PriorEstimate",
    "PosteriorEstimate",
    "select_bandwidth",
]
