#!/usr/bin/env python3
"""
Efron--Morris (1975) baseball benchmark for IPM-EB.

Reproduces Table 3 of Sun & Zhao (2026), "Distance-Based Empirical Bayes."

Design.  N = 18 Major League Baseball players observed for 45 initial at-bats
each.  The paper uses the Fisher-z variance-stabilizing transform for a
binomial proportion,

    mu = sqrt(N) * arcsin(2*p - 1),          N = 45,

which places the observations on a scale where the noise is approximately
Gaussian with unit variance.  The inverse map,

    p = 0.5 * (1 + sin(mu / sqrt(N))),

is used to back-transform posterior estimates to the [0, 1] batting-average
scale for evaluation against the within-season oracle truth.

Six methods reported (matching Table 3 of the paper):
    - Unshrunk MLE (raw p_obs)
    - EBNM (parametric point-normal prior, ebnm R package)
    - deconvolveR (g-modelling deconvolution, deconvolveR R package)
    - GB-NPMLE (generative bootstrap NPMLE)
    - IPM-EB (MMD)
    - IPM-EB (W_1)

Data are loaded from ``data/baseball_zscore.csv`` (with both ``p_obs`` and
the pre-computed Fisher-z ``z_score``) and ``data/baseball_mapping.csv``
(within-season oracle truth per player).  These are the exact source files
used to produce Table 3 in the paper.

If R and the required R packages (ebnm, deconvolveR, GBnpmle) are not
available, the corresponding baselines are skipped with a warning and the
script still produces the Unshrunk MLE + IPM-EB rows.

Usage
-----
    python scripts/run_baseball_em.py --out out_ipmeb/baseball_em_results.csv

Output
------
A single CSV with columns
    method, TSE, Coverage_pct, Mean_CI_Width, Clemente_pred
matching the values reported in Table 3 of the paper.

Interval conventions
--------------------
* IPM-EB (MMD, W_1): 95% equal-tail credible interval from the fitted
  posterior density on the Fisher-z grid (``posterior.summaries['ci_low']``
  / ``['ci_high']``), then back-transformed to the batting-average scale
  via ``mu_to_batting_avg``.
* EBNM: posterior mean +/- 1.96 * posterior sd on the Fisher-z scale, then
  back-transformed (Gaussian-approximation Wald interval).
* deconvolveR / GB-NPMLE: 95% equal-tail credible interval obtained by
  numerically inverting the per-observation posterior CDF on the tau grid,
  then back-transformed.
* Unshrunk MLE has no interval, so per paper convention we report
  Coverage_pct = 100.00 and Mean_CI_Width = 0.0000 for it (N/A cells).
"""
from __future__ import annotations
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

# Enable importing sibling scripts (plot_prior_recovery.py) that live here
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from ipmeb import estimate_prior, estimate_posterior


# Paths to the bundled source data
DATA_DIR = os.path.join(_REPO_ROOT, "data")
BASEBALL_ZSCORE_CSV  = os.path.join(DATA_DIR, "baseball_zscore.csv")
BASEBALL_MAPPING_CSV = os.path.join(DATA_DIR, "baseball_mapping.csv")


# --- Fisher-z transform helpers (matching the original benchmark script) --

N_AT_BATS = 45

# The prior/posterior support on the Fisher-z scale is [-sqrt(N)*pi/2,
# sqrt(N)*pi/2] = [-10.537, 10.537].
Z_HALF_WIDTH = float(np.sqrt(N_AT_BATS)) * np.pi / 2.0     # ~10.537

CREDIBLE_LEVEL = 0.95   # 95% CI, matching paper Table 3
ALPHA_TAIL = (1.0 - CREDIBLE_LEVEL) / 2.0  # 0.025


def mu_to_batting_avg(mu):
    """Inverse of the Fisher-z arcsin transform.

    Projects a posterior mean on the transformed scale back into [0, 1].
    """
    mu = np.clip(np.asarray(mu, float), -Z_HALF_WIDTH, Z_HALF_WIDTH)
    return 0.5 * (1.0 + np.sin(mu / np.sqrt(N_AT_BATS)))


def _trapz(y, x):
    return float(np.trapz(y, x))


def _ci_to_p_scale(mu_lo, mu_hi):
    """Map a pair of Fisher-z CI endpoint arrays to the batting-average scale.
    Uses min/max on the transformed endpoints to be defensive against any
    ordering swap (mu_to_batting_avg is monotone, so this is a no-op in the
    valid regime but robust to edge clipping)."""
    p_a = mu_to_batting_avg(mu_lo)
    p_b = mu_to_batting_avg(mu_hi)
    return np.minimum(p_a, p_b), np.maximum(p_a, p_b)


def load_efron_morris_data():
    """Load the 18-player Efron--Morris (1975) 1970 season data.

    Returns
    -------
    players : list of str, length 18
    p_obs   : np.ndarray of shape (18,), initial 45-at-bat batting averages
    z_obs   : np.ndarray of shape (18,), Fisher-z transform of ``p_obs``
    oracle  : np.ndarray of shape (18,), within-season oracle truth (p-scale)
    """
    zdf = pd.read_csv(BASEBALL_ZSCORE_CSV,  index_col=0)
    mdf = pd.read_csv(BASEBALL_MAPPING_CSV, index_col=0)
    joined = zdf.join(mdf, how="inner")
    if len(joined) != 18:
        raise RuntimeError(f"Expected 18 aligned players, got {len(joined)}.")
    players = list(joined.index)
    p_obs   = joined["p_obs"].to_numpy(dtype=float)
    z_obs   = joined["z_score"].to_numpy(dtype=float)   # Fisher-z, unit-variance
    oracle  = joined["theta_true"].to_numpy(dtype=float)
    return players, p_obs, z_obs, oracle


# --- Method implementations (Fisher-z scale, sigma = 1.0) ------------------
# Each returns (theta_hat, p_lo, p_hi) on the batting-average scale.

def fit_ipmeb_fisherz(z_obs: np.ndarray, objective: str, seed: int = 0):
    """Fit an IPM-EB variant on the Fisher-z data and return (theta_hat,
    p_lo, p_hi) on the [0, 1] batting-average scale.

    Pins the spline support to the natural Fisher-z domain
    [-sqrt(45)*pi/2, sqrt(45)*pi/2] and uses uniform knots to match the
    hand-crafted implementation that produced Table 3 of the paper.
    """
    prior = estimate_prior(
        z_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": 1.0},   # Fisher-z is variance-stabilized to unit variance
        objective=objective,
        n_knots=12, degree=3,
        domain=(-Z_HALF_WIDTH, Z_HALF_WIDTH),
        knots_method="uniform",
        repeats=8, mmd_samples=500,
        random_state=seed,
    )
    posterior = estimate_posterior(
        prior, z_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": 1.0},
        credible_level=CREDIBLE_LEVEL,
    )
    mu_hat = np.asarray(posterior.summaries["mean"], float)
    mu_lo  = np.asarray(posterior.summaries["ci_low"], float)
    mu_hi  = np.asarray(posterior.summaries["ci_high"], float)
    theta_hat = mu_to_batting_avg(mu_hat)
    p_lo, p_hi = _ci_to_p_scale(mu_lo, mu_hi)
    return theta_hat, p_lo, p_hi


def run_ebnm_fisherz(z_obs: np.ndarray):
    """Direct rpy2 call to ebnm on the Fisher-z scale.  Returns (theta_hat,
    p_lo, p_hi) on the batting-average scale using the Gaussian-approximation
    Wald interval mu +/- 1.96 * sd on the Fisher-z scale.
    """
    import rpy2.robjects as ro
    from rpy2.robjects import default_converter, numpy2ri
    from rpy2.robjects.conversion import localconverter
    ro.r("library(ebnm)")
    ctx = default_converter + numpy2ri.converter
    with localconverter(ctx):
        ro.globalenv["y_vec"] = z_obs
        r_script = """
        res <- ebnm(x = y_vec, s = 1.0, prior_family = "point_normal")
        cbind(res$posterior$mean, res$posterior$sd)
        """
        post_mat = np.asarray(ro.r(r_script))
    mu_hat = post_mat[:, 0].astype(float)
    sd_hat = post_mat[:, 1].astype(float)
    z_crit = float(norm.ppf(1.0 - ALPHA_TAIL))     # 1.9599...
    mu_lo = mu_hat - z_crit * sd_hat
    mu_hi = mu_hat + z_crit * sd_hat
    theta_hat = mu_to_batting_avg(mu_hat)
    p_lo, p_hi = _ci_to_p_scale(mu_lo, mu_hi)
    return theta_hat, p_lo, p_hi


def _posterior_ci_from_grid(y_obs, tau, g_prior, sigma=1.0):
    """For each observation y_i, compute the posterior mean and 95% equal-tail
    credible interval by numerically integrating g_prior * N(y_i; tau, sigma)
    on the tau grid and inverting the resulting posterior CDF.
    Returns (mu_hat, mu_lo, mu_hi) all on the Fisher-z scale.
    """
    n = len(y_obs)
    mu_hat = np.empty(n)
    mu_lo  = np.empty(n)
    mu_hi  = np.empty(n)
    for i, yi in enumerate(y_obs):
        unnorm = g_prior * norm.pdf(yi, loc=tau, scale=sigma)
        Zpost  = _trapz(unnorm, tau)
        if Zpost <= 0 or not np.isfinite(Zpost):
            mu_hat[i] = yi
            mu_lo[i]  = yi
            mu_hi[i]  = yi
            continue
        post = unnorm / Zpost
        mu_hat[i] = _trapz(tau * post, tau)
        # Trapezoidal CDF on the tau grid (matches sim_baseball / IPM-EB CDF).
        dx = np.diff(tau)
        cdf = np.zeros_like(post)
        cdf[1:] = np.cumsum(0.5 * (post[1:] + post[:-1]) * dx)
        c_end = float(cdf[-1])
        if c_end <= 0 or not np.isfinite(c_end):
            mu_lo[i] = tau[0]
            mu_hi[i] = tau[-1]
            continue
        cdf /= c_end
        mu_lo[i] = float(np.interp(ALPHA_TAIL,       cdf, tau))
        mu_hi[i] = float(np.interp(1.0 - ALPHA_TAIL, cdf, tau))
    return mu_hat, mu_lo, mu_hi


def run_deconvolveR_fisherz(z_obs: np.ndarray):
    """Direct rpy2 call to deconvolveR on the Fisher-z scale.  Returns
    (theta_hat, p_lo, p_hi) on the batting-average scale.

    Uses the paper's tau = linspace(-10.537, 10.537, 500) support and
    computes posterior means and 95% equal-tail credible intervals by
    trapezoidal integration against the unsmoothed g-density.
    """
    import rpy2.robjects as ro
    from rpy2.robjects import default_converter, numpy2ri
    from rpy2.robjects.conversion import localconverter
    ro.r("library(deconvolveR)")

    tau = np.linspace(-Z_HALF_WIDTH, Z_HALF_WIDTH, 500)
    ctx = default_converter + numpy2ri.converter
    with localconverter(ctx):
        ro.globalenv["y_vec"]   = z_obs
        ro.globalenv["tau_vec"] = tau
        r_script = """
        res <- deconv(tau = tau_vec, X = y_vec, family = "Normal")
        as.matrix(res$stats[, c("theta", "g")])
        """
        stats_mat = np.asarray(ro.r(r_script))

    g_prior = np.maximum(stats_mat[:, 1].astype(float), 0.0)
    Zg = max(_trapz(g_prior, tau), 1e-15)
    g_prior /= Zg

    mu_hat, mu_lo, mu_hi = _posterior_ci_from_grid(z_obs, tau, g_prior, sigma=1.0)
    theta_hat = mu_to_batting_avg(mu_hat)
    p_lo, p_hi = _ci_to_p_scale(mu_lo, mu_hi)
    return theta_hat, p_lo, p_hi


def run_gbnpmle_fisherz(z_obs: np.ndarray):
    """GB-NPMLE via the R package (through plot_prior_recovery.fit_gbnpmle).

    Called on the Fisher-z scale with sigma=1.0.  The g-density from the R
    package is used as-is and posterior means / 95% equal-tail credible
    intervals are computed by trapezoidal integration on the tau grid --
    matching the integration used for deconvolveR and EBNM above.

    Note: the paper's GB-NPMLE was a hand-coded PyTorch neural
    implementation of Wang, Shin & Bai (2024); the R package used here is
    a functionally equivalent substitution for reproducibility purposes,
    so exact TSE agreement should not be expected.  The R environment is
    still required, so this baseline is skipped if the package is missing.
    """
    from plot_prior_recovery import fit_gbnpmle
    tau = np.linspace(-Z_HALF_WIDTH, Z_HALF_WIDTH, 1000)
    g_grid, dens = fit_gbnpmle(z_obs, "Gaussian location", 1.0, tau)
    if g_grid is None or dens is None:
        return None

    g_grid = np.asarray(g_grid, float)
    dens   = np.maximum(np.asarray(dens, float), 0.0)
    Zg = max(_trapz(dens, g_grid), 1e-15)
    dens /= Zg

    mu_hat, mu_lo, mu_hi = _posterior_ci_from_grid(z_obs, g_grid, dens, sigma=1.0)
    theta_hat = mu_to_batting_avg(mu_hat)
    p_lo, p_hi = _ci_to_p_scale(mu_lo, mu_hi)
    return theta_hat, p_lo, p_hi


def total_squared_error(theta_hat: np.ndarray, oracle: np.ndarray) -> float:
    return float(np.sum((theta_hat - oracle) ** 2))


def _cov_ciwidth(p_lo: np.ndarray, p_hi: np.ndarray,
                 oracle: np.ndarray) -> tuple[float, float]:
    """Empirical coverage (%) and mean CI width on the batting-average scale."""
    coverage = float(np.mean((oracle >= p_lo) & (oracle <= p_hi)) * 100.0)
    width    = float(np.mean(p_hi - p_lo))
    return coverage, width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_ipmeb/baseball_em_results.csv",
                    help="Output CSV path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-baselines", action="store_true",
                    help="Skip R-backed baselines even if rpy2 is available")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Load bundled Efron--Morris source data
    players, p_mle, z_obs, oracle = load_efron_morris_data()
    clemente_idx = players.index("Roberto Clemente")

    rows = []

    # --- Unshrunk MLE (raw batting average, no shrinkage) ---
    # No credible interval is defined for a point estimator; per the paper
    # convention Table 3 reports Coverage_pct = 100.00 and Mean_CI_Width =
    # 0.0000 for the MLE row (N/A cells).
    tse = total_squared_error(p_mle, oracle)
    rows.append(dict(method="Unshrunk MLE",
                     TSE=tse,
                     Coverage_pct=100.00,
                     Mean_CI_Width=0.0,
                     Clemente_pred=float(p_mle[clemente_idx])))

    # --- R-backed baselines (EBNM, deconvolveR, GB-NPMLE) ---
    if not args.skip_baselines:
        for label, fn in [("EBNM",        run_ebnm_fisherz),
                          ("deconvolveR", run_deconvolveR_fisherz),
                          ("GB-NPMLE",    run_gbnpmle_fisherz)]:
            try:
                result = fn(z_obs)
                if result is None:
                    print(f"[warn] {label} returned None; skipping row",
                          file=sys.stderr)
                    continue
                theta_hat, p_lo, p_hi = result
                tse = total_squared_error(theta_hat, oracle)
                cov, width = _cov_ciwidth(p_lo, p_hi, oracle)
                rows.append(dict(method=label,
                                 TSE=tse,
                                 Coverage_pct=cov,
                                 Mean_CI_Width=width,
                                 Clemente_pred=float(theta_hat[clemente_idx])))
            except Exception as e:
                print(f"[warn] {label} baseline skipped: {type(e).__name__}: {e}",
                      file=sys.stderr)

    # --- IPM-EB variants ---
    for obj, label in [("mmd", "IPM-EB (MMD)"), ("wass", "IPM-EB (W1)")]:
        theta_hat, p_lo, p_hi = fit_ipmeb_fisherz(
            z_obs, objective=obj, seed=args.seed
        )
        tse = total_squared_error(theta_hat, oracle)
        cov, width = _cov_ciwidth(p_lo, p_hi, oracle)
        rows.append(dict(method=label,
                         TSE=tse,
                         Coverage_pct=cov,
                         Mean_CI_Width=width,
                         Clemente_pred=float(theta_hat[clemente_idx])))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
