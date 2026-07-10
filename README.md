# ipmeb: Integral Probability Metric Empirical Bayes

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

**`ipmeb`** is a Python implementation of the Integral Probability Metric Empirical Bayes (IPM-EB) framework for nonparametric prior estimation and posterior inference. The prior is represented as a non-negative B-spline density on a 1-D latent parameter and estimated by minimizing an Integral Probability Metric (MMD or 1-Wasserstein) between the empirical marginal distribution of the observed data and the model-implied marginal distribution.

The framework operates natively across **seven likelihood families**: Gaussian-location, Gaussian-scale, Gamma-rate, Gamma-shape, Weibull-scale, Poisson, and Binomial. Optional heavy-tailed (Laplace, Student-t) and overdispersed (negative-binomial) families are also supported.

## References

If you use `ipmeb` in your research, please cite the dissertation:

> Sun, J. (2026). *Distance-Based Empirical Bayes: A Nonparametric B-Spline Approach using Integral Probability Metrics.* Ph.D. Dissertation, Fox School of Business, Temple University.

For a self-contained methodological overview, see the companion paper:

> Sun, J. and Zhao, Z. (2026). Distance-Based Empirical Bayes: A Nonparametric B-Spline Approach using Integral Probability Metrics. *Manuscript submitted for publication.*

BibTeX:

```bibtex
@phdthesis{sun2026ipmeb,
  author = {Sun, Jian},
  title  = {Distance-Based Empirical Bayes: A Nonparametric B-Spline
            Approach using Integral Probability Metrics},
  school = {Temple University},
  year   = {2026},
  month  = aug,
}

@unpublished{sun2026ipmebpaper,
  author = {Sun, Jian and Zhao, Zhigen},
  title  = {Distance-Based Empirical Bayes: A Nonparametric B-Spline
            Approach using Integral Probability Metrics},
  note   = {Manuscript submitted for publication},
  year   = {2026},
}
```

## Installation

### CPU-only (NumPy/SciPy)

```bash
pip install ipmeb
```

or from source:

```bash
git clone https://github.com/sunjian0422/ipmeb.git
cd ipmeb
pip install -e .
```

### With PyTorch (GPU + autograd support)

```bash
pip install "ipmeb[torch]"
```

### With plotting utilities

```bash
pip install "ipmeb[torch,plots]"
```

## Quick start

```python
import numpy as np
from ipmeb import estimate_prior, estimate_posterior

# Synthetic data: bimodal Gaussian prior + Gaussian noise
rng = np.random.default_rng(0)
N = 1000
theta = np.concatenate([
    rng.normal(-2.0, 1.0, N // 2),
    rng.normal( 2.0, 1.0, N // 2),
])
y = rng.normal(theta, 1.0)

# Estimate the prior via MMD (default)
prior = estimate_prior(
    y,
    likelihood="gaussian",
    likelihood_params={"sigma": 1.0},
    objective="mmd",           # or "wass" for 1-Wasserstein
    n_knots=36,
    degree=3,
    device="cpu",              # or "cuda"
)
print(prior.grid.shape, prior.density.shape)   # (1000,) (1000,)

# Compute the induced empirical Bayes posterior for each y_i
posterior = estimate_posterior(prior, y,
                               likelihood="gaussian",
                               likelihood_params={"sigma": 1.0})
print(posterior.mean.shape)   # (N,)
```

## Two objectives, one estimator

| Objective    | Best for                                          | Kernel / cost      |
|--------------|---------------------------------------------------|--------------------|
| **MMD**      | Smooth, multimodal, light-tailed priors           | Gaussian RBF kernel|
| **W₁**       | Heavy-tailed, skewed, or bounded-support priors   | Absolute distance  |

Both objectives share the same constrained-optimization backend (`scipy.optimize.minimize` with `method="trust-constr"`), enforcing the non-negativity constraint on B-spline coefficients and the linear normalization constraint that guarantees a valid probability density at every iterate.

## Supported likelihoods

Native dispatch for:

- Gaussian-location  (`"gaussian"` / `"gaussian location"`)
- Gaussian-scale  (`"gaussian scale"`)
- Laplace-location  (`"laplace"`)
- Student-t location  (`"student t"`)
- Gamma-rate  (`"gamma rate"`)
- Gamma-shape  (`"gamma shape"`)
- Weibull-scale  (`"weibull scale"`)
- Exponential  (`"exponential"`)
- Poisson  (`"poisson"`)
- Binomial  (`"binomial"`)
- Negative Binomial (mean parameterization)  (`"negative binomial mean"`)

## Key implementation features

- **PyTorch autograd** for exact gradients through reparameterized samplers on every continuous likelihood family
- **GPU acceleration** — pass `device="cuda"` for orders-of-magnitude speedup over CPU
- **Adaptive knot placement** — MLE-pseudodata quantile knots for continuous likelihoods; discrete-likelihood knot cap (`p_eff = min(p, max(k_deg+3, ⌈3·√u⌉))`) for Poisson/Binomial to avoid marginal-PMF identifiability collapse
- **Multi-restart averaging** — 8 independent restarts averaged in coefficient space to control Monte-Carlo variance and mild non-convexity of the W₁ surface
- **Both variants of the estimator** share a single API — pass `objective="mmd"` or `objective="wass"`

## Theoretical guarantees

Weak consistency of the IPM-EB prior estimator and the induced empirical Bayes posterior is proved in the dissertation under expanding-sieve conditions with metric-specific regularity assumptions. See Chapter 4 and Appendices A–B of the reference for statements and proofs.

## Reproducibility

The main-text results of Sun & Zhao (2026) and the corresponding simulation study of the dissertation (seven likelihood families, 50 seeds, four evaluation metrics) plus the Efron–Morris (1970) baseball benchmark can be reproduced from the scripts in [`scripts/`](scripts/). See [`scripts/README.md`](scripts/README.md) for the exact commands, expected outputs, and runtimes for each result unit.

Quick reference:

| Result | Script | Runtime |
|-|-|-|
| Tables 1–2 (main sim sweep) | `scripts/sim_ipmeb_trend.py` + `scripts/run_baselines_native.R` | ~8–12 h GPU, ~2 d CPU (50 seeds) |
| Figure 1 (composite trends) | `scripts/plot_ipmeb_trends.py` | ~1 min |
| Table 3 (Efron–Morris 1970) | `scripts/run_baseball_em.py` | ~3 min CPU |

## Contact

Jian Sun · sunjian0422@gmail.com

## License

MIT © 2026 Jian Sun. See [LICENSE](LICENSE).
