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


def mu_to_batting_avg(mu):
    """Inverse of the Fisher-z arcsin transform.

    Projects a posterior mean on the transformed scale back into [0, 1].
    """
    mu = np.clip(np.asarray(mu, float), -Z_HALF_WIDTH, Z_HALF_WIDTH)
    return 0.5 * (1.0 + np.sin(mu / np.sqrt(N_AT_BATS)))


def _trapz(y, x):
    return float(np.trapz(y, x))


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

def fit_ipmeb_fisherz(z_obs: np.ndarray, objective: str, seed: int = 0):
    """Fit an IPM-EB variant on the Fisher-z data and return the posterior
    mean on the [0, 1] batting-average scale.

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
    )
    mu_hat = np.asarray(posterior.summaries["mean"])
    return mu_to_batting_avg(mu_hat)


def run_ebnm_fisherz(z_obs: np.ndarray):
    """Direct rpy2 call to ebnm on the Fisher-z scale, matching the
    original benchmark script.  Returns posterior means on the batting-avg
    scale.
    """
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    numpy2ri.activate()
    ro.r("library(ebnm)")
    ro.globalenv["y_vec"] = z_obs
    r_script = """
    res <- ebnm(x = y_vec, s = 1.0, prior_family = "point_normal")
    cbind(res$posterior$mean, res$posterior$sd)
    """
    post_mat = np.asarray(ro.r(r_script))
    numpy2ri.deactivate()
    mu_hat = post_mat[:, 0].astype(float)
    return mu_to_batting_avg(mu_hat)


def run_deconvolveR_fisherz(z_obs: np.ndarray):
    """Direct rpy2 call to deconvolveR on the Fisher-z scale, matching the
    original benchmark script exactly.

    Uses the paper's tau = linspace(-10.537, 10.537, 500) support and
    computes posterior means by direct trapezoidal integration against the
    unsmoothed g-density (no additional Gaussian kernel smoothing).
    """
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    numpy2ri.activate()
    ro.r("library(deconvolveR)")

    tau = np.linspace(-Z_HALF_WIDTH, Z_HALF_WIDTH, 500)
    ro.globalenv["y_vec"]   = z_obs
    ro.globalenv["tau_vec"] = tau
    r_script = """
    res <- deconv(tau = tau_vec, X = y_vec, family = "Normal")
    as.matrix(res$stats[, c("theta", "g")])
    """
    stats_mat = np.asarray(ro.r(r_script))
    numpy2ri.deactivate()

    g_prior = np.maximum(stats_mat[:, 1].astype(float), 0.0)
    Zg = max(_trapz(g_prior, tau), 1e-15)
    g_prior /= Zg

    mu_hat = np.empty(len(z_obs))
    for i, yi in enumerate(z_obs):
        unnorm = g_prior * norm.pdf(yi, loc=tau, scale=1.0)
        Zpost  = _trapz(unnorm, tau)
        if Zpost <= 0 or not np.isfinite(Zpost):
            mu_hat[i] = yi
        else:
            mu_hat[i] = _trapz(tau * unnorm, tau) / Zpost
    return mu_to_batting_avg(mu_hat)


def run_gbnpmle_fisherz(z_obs: np.ndarray):
    """GB-NPMLE via the R package (through plot_prior_recovery.fit_gbnpmle).

    Called on the Fisher-z scale with sigma=1.0.  The g-density from the R
    package is used as-is (no additional smoothing) and posterior means
    are computed by direct trapezoidal integration -- matching the
    integration used for deconvolveR and EBNM above.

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

    mu_hat = np.empty(len(z_obs))
    for i, yi in enumerate(z_obs):
        unnorm = dens * norm.pdf(yi, loc=g_grid, scale=1.0)
        Zpost  = _trapz(unnorm, g_grid)
        if Zpost <= 0 or not np.isfinite(Zpost):
            mu_hat[i] = yi
        else:
            mu_hat[i] = _trapz(g_grid * unnorm, g_grid) / Zpost
    return mu_to_batting_avg(mu_hat)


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
    players, p_mle, z_obs, oracle = load_efron_morris_data()
    clemente_idx = players.index("Roberto Clemente")

    rows = []

    # --- Unshrunk MLE (raw batting average, no shrinkage) ---
    tse = total_squared_error(p_mle, oracle)
    rows.append(dict(method="Unshrunk MLE", TSE=tse,
                     Clemente_pred=float(p_mle[clemente_idx])))

    # --- R-backed baselines (EBNM, deconvolveR, GB-NPMLE) ---
    if not args.skip_baselines:
        for label, fn in [("EBNM",        run_ebnm_fisherz),
                          ("deconvolveR", run_deconvolveR_fisherz),
                          ("GB-NPMLE",    run_gbnpmle_fisherz)]:
            try:
                theta_hat = fn(z_obs)
                if theta_hat is None:
                    print(f"[warn] {label} returned None; skipping row",
                          file=sys.stderr)
                    continue
                tse = total_squared_error(theta_hat, oracle)
                rows.append(dict(method=label, TSE=tse,
                                 Clemente_pred=float(theta_hat[clemente_idx])))
            except Exception as e:
                print(f"[warn] {label} baseline skipped: {type(e).__name__}: {e}",
                      file=sys.stderr)

    # --- IPM-EB variants ---
    for obj, label in [("mmd", "IPM-EB (MMD)"), ("wass", "IPM-EB (W1)")]:
        theta_hat = fit_ipmeb_fisherz(z_obs, objective=obj, seed=args.seed)
        tse = total_squared_error(theta_hat, oracle)
        rows.append(dict(method=label, TSE=tse,
                         Clemente_pred=float(theta_hat[clemente_idx])))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
