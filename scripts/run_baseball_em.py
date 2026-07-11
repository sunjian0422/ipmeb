#!/usr/bin/env python3
"""
Efron--Morris (1975) baseball benchmark for IPM-EB.

Reproduces Table 3 of Sun & Zhao (2026), "Distance-Based Empirical Bayes."

Design.  N = 18 Major League Baseball players observed for 45 initial at-bats
each; we form the arcsine-square-root VST y_i = arcsin(sqrt(H_i / 45)) as an
approximately Gaussian-location observation on the transformed batting-average
scale.  We fit each empirical-Bayes method, back-transform the posterior mean
to the [0, 1] batting-average scale, and evaluate against the within-season
oracle truth (final full-season batting average).

Six methods reported (matching Table 3 of the paper):
    - Unshrunk MLE (raw p_obs)
    - EBNM (adaptive shrinkage NPMLE, R package)
    - deconvolveR (g-modelling deconvolution, R package)
    - GB-NPMLE (generative bootstrap NPMLE, R package)
    - IPM-EB (MMD)
    - IPM-EB (W_1)

If R and the required R packages (REBayes, ebnm, deconvolveR, GBnpmle) are not
available, the three R-backed baselines are skipped with a warning and the
script still produces the Unshrunk MLE + IPM-EB rows.

Data are loaded from ``data/baseball_zscore.csv`` (initial 45-at-bat batting
average per player, ``p_obs``) and ``data/baseball_mapping.csv`` (within-season
oracle truth per player, ``theta_true``).  These are the exact source files
used to produce Table 3 in the paper.

Usage
-----
    python scripts/run_baseball_em.py --out out_ipmeb/baseball_em_results.csv

Output
------
A single CSV with columns
    method, TSE, Clemente_pred
matching the values reported in Table 3 of the paper.
"""
from __future__ import annotations
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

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


def load_efron_morris_data():
    """Load the 18-player Efron--Morris (1975) 1970 season data.

    Returns
    -------
    players : list of str, length 18
    p_obs   : np.ndarray of shape (18,), initial 45-at-bat batting averages
    oracle  : np.ndarray of shape (18,), within-season oracle truth
    """
    zdf = pd.read_csv(BASEBALL_ZSCORE_CSV,  index_col=0)
    mdf = pd.read_csv(BASEBALL_MAPPING_CSV, index_col=0)
    joined = zdf.join(mdf, how="inner")
    if len(joined) != 18:
        raise RuntimeError(f"Expected 18 aligned players, got {len(joined)}.")
    players = list(joined.index)
    p_obs   = joined["p_obs"].to_numpy(dtype=float)
    oracle  = joined["theta_true"].to_numpy(dtype=float)
    return players, p_obs, oracle


def arcsin_sqrt(p: np.ndarray) -> np.ndarray:
    """Angular / VST transform for a binomial proportion."""
    return np.arcsin(np.sqrt(np.clip(p, 1e-9, 1 - 1e-9)))


def inv_arcsin_sqrt(y: np.ndarray) -> np.ndarray:
    """Inverse of the arcsin(sqrt(.)) VST."""
    return np.sin(y) ** 2


def fit_ipmeb(y_obs: np.ndarray, sigma: float, objective: str, seed: int = 0):
    """Fit an IPM-EB variant on the VST-transformed data and return the
    back-transformed posterior mean on the [0, 1] scale.

    Note: for the small Efron--Morris data (N=18), we use a small B-spline
    sieve (``n_knots=6``, ``degree=3``) --- an appropriate sieve dimension for
    18 observations, matching the settings that produced Table 3 of the paper.
    """
    prior = estimate_prior(
        y_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": sigma},
        objective=objective,
        n_knots=6, degree=3,
        repeats=8, mmd_samples=500,
        random_state=seed,
    )
    posterior = estimate_posterior(
        prior, y_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": sigma},
    )
    return inv_arcsin_sqrt(np.asarray(posterior.summaries["mean"]))


def posterior_mean_from_prior(grid, prior_density, y_obs, sigma):
    """Given a prior density on ``grid``, compute the Gaussian-likelihood
    posterior mean for each observation in ``y_obs``.

    posterior(theta | y_i) proportional to N(y_i; theta, sigma^2) * g(theta).
    Uses trapezoidal integration on the supplied grid.
    """
    grid = np.asarray(grid, float)
    g = np.asarray(prior_density, float)
    # Normalize the prior density on the given grid
    Z = float(np.trapz(g, grid))
    if Z <= 0 or not np.isfinite(Z):
        raise ValueError("Prior density integrates to zero on grid")
    g = g / Z
    means = np.empty(len(y_obs))
    for i, yi in enumerate(y_obs):
        loglik = -0.5 * ((yi - grid) / sigma) ** 2
        loglik -= loglik.max()  # for numerical stability
        w = np.exp(loglik) * g
        Zw = float(np.trapz(w, grid))
        if Zw <= 0 or not np.isfinite(Zw):
            means[i] = float("nan")
        else:
            means[i] = float(np.trapz(grid * w, grid) / Zw)
    return means


def try_run_baselines(y, sigma):
    """Run the three R-backed Table 3 baselines (EBNM, deconvolveR, GB-NPMLE)
    on the VST-transformed data and return a list of (label, posterior_mean_vst).

    Missing R packages, R environment errors, or per-baseline numerical
    failures cause the corresponding row to be omitted with a warning
    printed to stderr.  This is the same graceful-degradation behavior
    reviewers should expect on machines where any of the four R packages
    (REBayes, ebnm, deconvolveR, GBnpmle) is not installed.
    """
    results = []

    # Common integration grid for baselines that return (grid, density)
    lo = y.min() - 6 * sigma
    hi = y.max() + 6 * sigma
    grid = np.linspace(lo, hi, 400)

    # --- EBNM (parametric prior_family="normal", matching paper's usage) ---
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        ebnm_pkg = importr("ebnm")
        s_vec = ro.FloatVector([float(sigma)] * len(y))
        res = ebnm_pkg.ebnm(x=ro.FloatVector(np.asarray(y, float)),
                            s=s_vec, prior_family="normal")
        post_means = np.asarray(res.rx2("posterior").rx2("mean"), float)
        results.append(("EBNM", post_means))
    except Exception as e:
        print(f"[warn] EBNM baseline skipped: {type(e).__name__}: {e}",
              file=sys.stderr)

    # --- deconvolveR (g-modelling deconvolution, Gaussian location) ---
    try:
        from plot_prior_recovery import fit_deconvolver
        g_grid, dens = fit_deconvolver(y, "Normal", grid, sigma=sigma)
        if g_grid is not None and dens is not None:
            pm = posterior_mean_from_prior(g_grid, dens, y, sigma)
            results.append(("deconvolveR", pm))
        else:
            print("[warn] deconvolveR returned None; skipping row",
                  file=sys.stderr)
    except Exception as e:
        print(f"[warn] deconvolveR baseline skipped: {type(e).__name__}: {e}",
              file=sys.stderr)

    # --- GB-NPMLE (generative-bootstrap NPMLE) ---
    try:
        from plot_prior_recovery import fit_gbnpmle
        g_grid, dens = fit_gbnpmle(y, "Gaussian location", sigma, grid)
        if g_grid is not None and dens is not None:
            pm = posterior_mean_from_prior(g_grid, dens, y, sigma)
            results.append(("GB-NPMLE", pm))
        else:
            print("[warn] GB-NPMLE returned None; skipping row",
                  file=sys.stderr)
    except Exception as e:
        print(f"[warn] GB-NPMLE baseline skipped: {type(e).__name__}: {e}",
              file=sys.stderr)

    return results


def total_squared_error(theta_hat: np.ndarray, oracle: np.ndarray) -> float:
    return float(np.sum((theta_hat - oracle) ** 2))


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
    players, p_mle, oracle = load_efron_morris_data()
    y_obs = arcsin_sqrt(p_mle)
    sigma = 1.0 / (2 * np.sqrt(45))
    clemente_idx = players.index("Roberto Clemente")

    rows = []

    # --- Unshrunk MLE ---
    tse = total_squared_error(p_mle, oracle)
    rows.append(dict(method="Unshrunk MLE", TSE=tse,
                     Clemente_pred=float(p_mle[clemente_idx])))

    # --- R-backed baselines (EBNM, deconvolveR, GB-NPMLE) ---
    if not args.skip_baselines:
        for label, post_mean_vst in try_run_baselines(y_obs, sigma):
            theta_hat = inv_arcsin_sqrt(post_mean_vst)
            tse = total_squared_error(theta_hat, oracle)
            rows.append(dict(method=label, TSE=tse,
                             Clemente_pred=float(theta_hat[clemente_idx])))

    # --- IPM-EB variants ---
    for obj, label in [("mmd", "IPM-EB (MMD)"), ("wass", "IPM-EB (W1)")]:
        theta_hat = fit_ipmeb(y_obs, sigma, objective=obj, seed=args.seed)
        tse = total_squared_error(theta_hat, oracle)
        rows.append(dict(method=label, TSE=tse,
                         Clemente_pred=float(theta_hat[clemente_idx])))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
