#!/usr/bin/env python3
"""
Efron--Morris (1970) baseball benchmark for IPM-EB.

Reproduces Table 3 of Sun & Zhao (2026), "Distance-Based Empirical Bayes".

Design.  N = 18 Major League Baseball players observed for 45 initial at-bats
each; we form the arcsine-square-root VST y_i = arcsin(sqrt(H_i/45)) as an
approximately Gaussian-location observation on the transformed batting-average
scale.  We fit each empirical-Bayes method, back-transform the posterior mean
to the [0, 1] batting-average scale, and evaluate against the within-season
oracle truth (final full-season batting average).

Baseline methods --- Unshrunk MLE, EBNM (ash), deconvolveR, and GB-NPMLE ---
are called via rpy2 through helpers in ``plot_prior_recovery.py``.  IPM-EB
(MMD and W_1 variants) is fit natively.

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

import numpy as np
import pandas as pd

# Enable importing sibling scripts that live in this directory
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from ipmeb import estimate_prior, estimate_posterior


# =========================================================================
# Efron--Morris (1970) data: 18 players, H_i out of 45 initial at-bats,
# with the eventual within-season batting average as the oracle truth.
# =========================================================================
EM_PLAYERS = [
    #  name,                     H_45,   season_avg
    ("Roberto Clemente",         18,     0.3460),
    ("Frank Robinson",           17,     0.2981),
    ("Frank Howard",             16,     0.2764),
    ("Jay Johnstone",             15,    0.2218),
    ("Ken Berry",                14,     0.2727),
    ("Jim Spencer",              14,     0.2703),
    ("Don Kessinger",             14,    0.2600),
    ("Luis Alvarado",             13,    0.2101),
    ("Ron Santo",                12,     0.2604),
    ("Ron Swoboda",              11,     0.2734),
    ("Del Unser",                11,     0.2637),
    ("Billy Williams",           10,     0.3299),
    ("George Scott",              10,    0.2622),
    ("Rico Petrocelli",           10,    0.2618),
    ("Ellie Rodriguez",           10,    0.2828),
    ("Bert Campaneris",          9,      0.2688),
    ("Thurman Munson",            8,     0.3161),
    ("Max Alvis",                 7,     0.2000),
]


def arcsin_sqrt(p: np.ndarray) -> np.ndarray:
    """Angular / VST transform for a binomial proportion."""
    return np.arcsin(np.sqrt(np.clip(p, 1e-9, 1 - 1e-9)))


def inv_arcsin_sqrt(y: np.ndarray) -> np.ndarray:
    """Inverse of the arcsin(sqrt(.)) VST."""
    return np.sin(y) ** 2


def fit_ipmeb(y_obs: np.ndarray, sigma: float, objective: str, seed: int = 0):
    """Fit an IPM-EB variant on the VST-transformed data and return the
    back-transformed posterior mean on the [0, 1] scale."""
    prior = estimate_prior(
        y_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": sigma},
        objective=objective,
        n_knots=36, degree=3,
        repeats=8, mmd_samples=500,
        random_state=seed,
    )
    posterior = estimate_posterior(
        prior, y_obs,
        likelihood="gaussian",
        likelihood_params={"sigma": sigma},
    )
    return inv_arcsin_sqrt(np.asarray(posterior.summaries["mean"]))


def try_import_baselines():
    """Attempt to import baseline dispatchers from plot_prior_recovery.
    Returns a dict of {method_label: callable(y_obs, sigma) -> theta_hat}
    for each baseline whose R backend is available."""
    fits = {}
    try:
        from plot_prior_recovery import (
            fit_ebnm_npmle,
            fit_deconvolveR_normal,
            fit_gbnpmle_normal,
        )
        fits["EBNM"] = lambda y, s: fit_ebnm_npmle(y, s)
        fits["deconvolveR"] = lambda y, s: fit_deconvolveR_normal(y, s)
        fits["GB-NPMLE"] = lambda y, s: fit_gbnpmle_normal(y, s)
    except Exception as e:
        print(f"[warn] baseline imports failed: {e}", file=sys.stderr)
        print("       Table 3 will be IPM-EB variants + MLE only.", file=sys.stderr)
    return fits


def total_squared_error(theta_hat: np.ndarray, oracle: np.ndarray) -> float:
    return float(np.sum((theta_hat - oracle) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_ipmeb/baseball_em_results.csv",
                    help="Output CSV path")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Data
    H = np.array([r[1] for r in EM_PLAYERS], dtype=float)
    oracle = np.array([r[2] for r in EM_PLAYERS], dtype=float)
    p_mle = H / 45.0
    y_obs = arcsin_sqrt(p_mle)
    sigma = 1.0 / (2 * np.sqrt(45))  # arcsin-sqrt VST noise SD

    # Clemente is player index 0
    clemente_idx = 0

    rows = []

    # --- Unshrunk MLE ---
    tse = total_squared_error(p_mle, oracle)
    rows.append(dict(method="Unshrunk MLE", TSE=tse,
                     Clemente_pred=p_mle[clemente_idx]))

    # --- IPM-EB variants ---
    for obj, label in [("mmd", "IPM-EB (MMD)"), ("wass", "IPM-EB (W1)")]:
        theta_hat = fit_ipmeb(y_obs, sigma, objective=obj, seed=args.seed)
        tse = total_squared_error(theta_hat, oracle)
        rows.append(dict(method=label, TSE=tse,
                         Clemente_pred=theta_hat[clemente_idx]))

    # --- R-backed baselines (optional; skipped if rpy2/R not available) ---
    for label, fit in try_import_baselines().items():
        try:
            g, d = fit(y_obs, sigma)
            # Posterior mean given the fitted density g on grid d
            posterior_mean = np.array([
                np.trapz(d * g * f_yi(y_obs[i], d, sigma),
                         d) / np.trapz(g * f_yi(y_obs[i], d, sigma), d)
                for i in range(len(y_obs))
            ])
            theta_hat = inv_arcsin_sqrt(posterior_mean)
            tse = total_squared_error(theta_hat, oracle)
            rows.append(dict(method=label, TSE=tse,
                             Clemente_pred=theta_hat[clemente_idx]))
        except Exception as e:
            print(f"[warn] {label} failed: {e}", file=sys.stderr)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(f"\nWrote {args.out}")


def f_yi(yi, grid, sigma):
    """Gaussian likelihood N(yi; theta, sigma^2) evaluated at theta = grid."""
    return np.exp(-0.5 * ((yi - grid) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


if __name__ == "__main__":
    main()
