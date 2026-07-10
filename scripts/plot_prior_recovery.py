#!/usr/bin/env python3
"""
Prior-density recovery overlay plot — shows each method's estimated prior π̂(θ)
against the true prior, for a single scenario + sweep_val + seed where IPM-EB
has the largest Prior-ISE advantage.

Default: GammaRate_Skew alpha=2 seed=0 (IPM-EB beats best baseline 22,000×).

Output: out_ipmeb/plot_prior_recovery_{scenario}_{sweep_val}.{pdf,png}
"""
import os, sys, warnings, argparse
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta as scipy_beta, lognorm, gamma as scipy_gamma, norm as scipy_norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ipmeb import estimate_prior, select_bandwidth
from ipmeb._samplers import sample_numpy

import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import default_converter, numpy2ri
REBayes    = importr("REBayes")
ebnm_pkg   = importr("ebnm")
deconv_pkg = importr("deconvolveR")


# ── Scenario presets (replicate sim_ipmeb_trend.py) ────────────────────────────
def build_scenario(name, sweep_val, seed, N=1000):
    rng = np.random.default_rng(seed)
    if name == "GaussLoc_Separation":
        m = sweep_val
        comp = rng.binomial(1, 0.5, N)
        theta = rng.normal(np.where(comp == 0, -m, m), 1.0)
        y = rng.normal(theta, 1.0)
        return dict(
            theta_true=theta, y_obs=y,
            lik="gaussian location", lik_params={"sigma": 1.0},
            true_pdf=lambda x, m=m: 0.5*scipy_norm.pdf(x, -m, 1) + 0.5*scipy_norm.pdf(x, m, 1),
            domain=None,
            param_label="mu0",
        )
    if name == "Contamination_Moderate":
        # eps-fraction of y replaced by N(0, 2^2) contamination (inside the
        # likelihood-plausible range); fitted likelihood stays N(0,1).
        # True (uncontaminated) prior is 0.5 N(-2,1)+0.5 N(2,1).
        eps = sweep_val
        MU0, SIGMA_C = 2.0, 2.0
        comp = rng.binomial(1, 0.5, N)
        theta = rng.normal(np.where(comp == 0, -MU0, MU0), 1.0)
        y_clean = theta + rng.normal(size=N)
        contaminate = rng.random(N) < eps
        y = np.where(contaminate, rng.normal(0.0, SIGMA_C, size=N), y_clean)
        return dict(
            theta_true=theta, y_obs=y,
            lik="gaussian location", lik_params={"sigma": 1.0},
            true_pdf=lambda x: 0.5*scipy_norm.pdf(x, -2.0, 1) + 0.5*scipy_norm.pdf(x, 2.0, 1),
            domain=None,
            param_label="eps",
        )
    if name == "Laplace_Location":
        m = sweep_val
        comp = rng.binomial(1, 0.5, N)
        theta = rng.normal(np.where(comp == 0, -m, m), 1.0)
        y = theta + rng.laplace(0.0, 1.0, size=N)
        return dict(
            theta_true=theta, y_obs=y,
            lik="laplace location", lik_params={"b": 1.0},
            true_pdf=lambda x, m=m: 0.5*scipy_norm.pdf(x, -m, 1) + 0.5*scipy_norm.pdf(x, m, 1),
            domain=None, param_label="mu0",
        )
    if name == "NegBinom_Overdisp":
        m = sweep_val; r = 3.0
        comp = rng.binomial(1, 0.4, N)
        mu = np.exp(rng.normal(np.where(comp == 0, 0.0, m), 0.4))
        y = sample_numpy("negative binomial mean", mu, rng, {"r": r})
        return dict(
            theta_true=mu, y_obs=y,
            lik="negative binomial mean", lik_params={"r": r},
            true_pdf=lambda x, m=m: (0.6*lognorm.pdf(x, s=0.4, scale=np.exp(0.0)) +
                                     0.4*lognorm.pdf(x, s=0.4, scale=np.exp(m))),
            domain=None, param_label="mu2",
        )
    if name == "Contamination_Spike":
        # eps-fraction drawn from a tight one-sided cluster N(3.5, 0.5^2) — a
        # likelihood-plausible competing mode. Fitted likelihood stays N(0,1).
        eps = sweep_val
        MU0, SPIKE_LOC, SPIKE_SD = 2.0, 3.5, 0.5
        comp = rng.binomial(1, 0.5, N)
        theta = rng.normal(np.where(comp == 0, -MU0, MU0), 1.0)
        y_clean = theta + rng.normal(size=N)
        contaminate = rng.random(N) < eps
        y = np.where(contaminate, rng.normal(SPIKE_LOC, SPIKE_SD, size=N), y_clean)
        return dict(
            theta_true=theta, y_obs=y,
            lik="gaussian location", lik_params={"sigma": 1.0},
            true_pdf=lambda x: 0.5*scipy_norm.pdf(x, -2.0, 1) + 0.5*scipy_norm.pdf(x, 2.0, 1),
            domain=None,
            param_label="eps",
        )
    if name == "TLoc_Separation":
        m = sweep_val
        comp = rng.binomial(1, 0.5, N)
        theta = rng.normal(np.where(comp == 0, -m, m), 1.0)
        y = theta + 1.0 * rng.standard_t(5.0, size=N)   # df=5, scale=1
        return dict(
            theta_true=theta, y_obs=y,
            lik="student t location", lik_params={"df": 5.0, "sigma": 1.0},
            true_pdf=lambda x, m=m: 0.5*scipy_norm.pdf(x, -m, 1) + 0.5*scipy_norm.pdf(x, m, 1),
            domain=None,
            param_label="mu0",
        )
    if name == "GaussScale_Separation":
        m = sweep_val
        comp = rng.binomial(1, 0.3, N)
        theta = np.exp(rng.normal(np.where(comp == 0, 0.0, m), 0.3))
        y = rng.normal(0, theta)
        return dict(
            theta_true=theta, y_obs=y,
            lik="gaussian scale", lik_params={"mu": 0.0},
            true_pdf=lambda x, m=m: (0.7*lognorm.pdf(x, s=0.3, scale=np.exp(0.0)) +
                                     0.3*lognorm.pdf(x, s=0.3, scale=np.exp(m))),
            domain=None,
            param_label="mu2",
        )
    if name == "GammaShape_Separation":
        m = sweep_val
        comp = rng.binomial(1, 0.5, N)
        theta = np.exp(rng.normal(np.where(comp == 0, -0.5, m), 0.3))
        y = rng.gamma(shape=theta, scale=1.0)
        return dict(
            theta_true=theta, y_obs=y,
            lik="gamma shape", lik_params={"rate": 1.0},
            true_pdf=lambda x, m=m: (0.5*lognorm.pdf(x, s=0.3, scale=np.exp(-0.5)) +
                                     0.5*lognorm.pdf(x, s=0.3, scale=np.exp(m))),
            domain=None,
            param_label="mu2",
        )
    if name == "GammaRate_Skew":
        a = sweep_val
        theta = rng.beta(a, 20-a, N)
        y = rng.gamma(shape=10.0, scale=1.0/np.clip(theta, 1e-8, None))
        return dict(
            theta_true=theta, y_obs=y,
            lik="gamma rate", lik_params={"shape": 10.0},
            true_pdf=lambda x, a=a: scipy_beta.pdf(x, a, 20-a),
            domain=(1e-4, 1-1e-4),
            param_label="alpha",
        )
    if name == "BinomialVST_Skew":
        a = sweep_val
        p = rng.beta(a, 20-a, N)
        y = rng.binomial(20, p)
        return dict(
            theta_true=p, y_obs=y.astype(float),
            lik="binomial", lik_params={"n": 20},
            true_pdf=lambda x, a=a: scipy_beta.pdf(x, a, 20-a),
            domain=(1e-4, 1-1e-4),
            param_label="alpha",
        )
    if name == "WeibullScale_Skew":
        a = sweep_val
        theta = rng.gamma(shape=a, scale=0.5, size=N)
        y = theta * rng.weibull(1.5, size=N)
        return dict(
            theta_true=theta, y_obs=y,
            lik="weibull scale", lik_params={"k": 1.5},
            true_pdf=lambda x, a=a: scipy_gamma.pdf(x, a=a, scale=0.5),
            domain=None,
            param_label="alpha",
        )
    if name == "PoissonVST_Separation":
        m = sweep_val
        comp = rng.binomial(1, 0.4, N)
        lam = np.exp(rng.normal(np.where(comp==0, 0.0, m), 0.4))
        y = rng.poisson(lam)
        return dict(
            theta_true=lam, y_obs=y.astype(float),
            lik="poisson", lik_params={},
            true_pdf=lambda x, m=m: (0.6*lognorm.pdf(x, s=0.4, scale=np.exp(0.0)) +
                                     0.4*lognorm.pdf(x, s=0.4, scale=np.exp(m))),
            domain=None,
            param_label="mu2",
        )
    raise ValueError(f"Unknown scenario: {name}")


# ── Method fitters: return (grid, density) on θ-scale ──────────────────────────
def fit_ipmeb(y, lik, lik_params, domain, objective, device="cuda"):
    gamma_v = select_bandwidth(y) if objective == "mmd" else None
    pe = estimate_prior(
        y, likelihood=lik, likelihood_params=lik_params,
        n_knots=36, degree=3, objective=objective, gamma=gamma_v,
        repeats=8, mmd_samples=500, device=device,
        domain=domain, random_state=0,
    )
    return pe.grid, pe.density


# Atomic-NPMLE smoothing mode: "fixed" = legacy Gaussian kernel at h=range/100;
# "kw" = REBayes KWsmooth with the bwKW plug-in bandwidth (Koenker & Gu 2017).
# Set via --bw-mode or the BMEB_BW_MODE env var. GB-NPMLE (MC samples) always uses
# a Gaussian KDE (Silverman in kw mode, legacy range/100 otherwise) — never bwKW.
BW_MODE = os.environ.get("BMEB_BW_MODE", "fixed")

def _gauss_smooth(grid, atoms, weights, h):
    weights = np.maximum(weights, 0); weights = weights / max(weights.sum(), 1e-300)
    dens = np.sum(weights[:, None] * np.exp(-0.5*((grid[None, :]-atoms[:, None])/h)**2) /
                  (np.sqrt(2*np.pi)*h), axis=0)
    z = np.trapz(dens, grid)
    return dens / z if z > 0 else dens

def _wmedian(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    o = np.argsort(x); xs = x[o]; ws = w[o] / w[o].sum()
    return float(xs[np.searchsorted(np.cumsum(ws), 0.5)])

# REBayes bwKW: k * sum(|x - weighted-median| * w), floored at minbw.
def _bw_kw(atoms, weights, k=1.0, minbw=0.1):
    w = np.maximum(weights, 0.0); s = w.sum()
    if s <= 0: return minbw
    w = w / s
    return max(k * float(np.sum(np.abs(np.asarray(atoms, float) - _wmedian(atoms, w)) * w)), minbw)

# KWsmooth biweight (k=2) / triweight (k=3) kernel.
def _kern_bi(d, bw, k=2):
    t = d / bw; ind = ((t > -1) & (t < 1)).astype(float)
    return ((1 - t**2)**3) * ind * 35/32 if k == 3 else ((1 - t**2)**2) * ind * 15/16

def _smooth_kw(grid, atoms, weights):
    w = np.maximum(weights, 0.0); s = w.sum()
    if s <= 0: return np.zeros_like(grid)
    w = w / s; atoms = np.asarray(atoms, float)
    bw = _bw_kw(atoms, w)
    dens = np.sum(w[:, None] * _kern_bi(grid[None, :] - atoms[:, None], bw) / bw, axis=0)
    z = np.trapz(dens, grid)
    return dens / z if z > 0 else dens

def _smooth_atoms(grid, atoms, weights, h):
    if BW_MODE == "kw":
        return _smooth_kw(grid, atoms, weights)
    return _gauss_smooth(grid, atoms, weights, h)

def _smooth_samples(grid, samples, h_fixed):
    samples = np.asarray(samples, float)
    if BW_MODE == "kw":
        n = len(samples); sd = float(np.std(samples, ddof=1))
        iqr = float(np.subtract(*np.percentile(samples, [75, 25])))
        spread = min(sd, iqr / 1.349) if iqr > 0 else sd
        h = max(0.9 * max(spread, 1e-12) * n ** (-0.2), 1e-4)   # Silverman's rule (nrd0)
    else:
        h = h_fixed
    w = np.full(len(samples), 1.0 / len(samples))
    return _gauss_smooth(grid, samples, w, h)


def _rfit_to_atoms_weights(fit):
    # Robust extraction: try .rx2; fall back to dict-like indexing
    try:
        atoms = np.asarray(fit.rx2("x"), float)
        wts   = np.asarray(fit.rx2("y"), float)
    except (AttributeError, TypeError):
        names = list(fit.names)
        atoms = np.asarray(fit[names.index("x")], float)
        wts   = np.asarray(fit[names.index("y")], float)
    return atoms, wts


def fit_rebayes_gammamix(y, shape, grid):
    fit = REBayes.Gammamix(ro.FloatVector(y), shape=float(shape), v=300)
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_rebayes_bmix(y, n_trials, grid):
    fit = REBayes.Bmix(ro.FloatVector(y),
                       k=ro.FloatVector(np.full(len(y), float(n_trials))),
                       v=300)
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_rebayes_pmix(y, grid):
    fit = REBayes.Pmix(ro.FloatVector(y), v=300)
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_deconvolver(y, family, grid, sigma=None, n_trials=None):
    """deconvolveR for Normal / Poisson / Binomial families.
    Returns (grid, density) on the natural θ-scale.
    """
    y = np.asarray(y, float)
    if family == "Normal":
        z = y / float(sigma)
        tau = np.linspace(z.min() - 5.0, z.max() + 5.0, 300)
        fit = deconv_pkg.deconv(tau=ro.FloatVector(tau), X=ro.FloatVector(z),
                                family="Normal")
        stats = np.asarray(fit.rx2("stats"))
        sup = stats[:, 0]; den = np.clip(stats[:, 1], 0, None)
        # sup is on z-scale; convert to θ by multiplying by σ
        atoms_theta = sup * float(sigma)
    elif family == "Poisson":
        tau = np.linspace(max(0.0, y.min()) + 1e-3, max(y.max() * 1.5, 5.0), 300)
        fit = deconv_pkg.deconv(tau=ro.FloatVector(tau), X=ro.FloatVector(y),
                                family="Poisson", ignoreZero=False)
        stats = np.asarray(fit.rx2("stats"))
        atoms_theta = stats[:, 0]; den = np.clip(stats[:, 1], 0, None)
    elif family == "Binomial":
        tau = np.linspace(1e-4, 1 - 1e-4, 300)
        # deconvolveR Binomial wants X as a 2-col matrix (n_i, X_i)
        X_mat = np.column_stack([np.full(len(y), float(n_trials)), y])
        r_X = ro.r["matrix"](ro.FloatVector(X_mat.flatten()), nrow=len(y), ncol=2)
        fit = deconv_pkg.deconv(tau=ro.FloatVector(tau), X=r_X, family="Binomial")
        stats = np.asarray(fit.rx2("stats"))
        atoms_theta = stats[:, 0]; den = np.clip(stats[:, 1], 0, None)
    else:
        return None, None
    # deconvolveR returns a continuous g-density on the tau grid (not an atomic
    # NPMLE), so it is excluded from the bwKW switch: always use the legacy
    # fixed-h Gaussian smoothing, leaving deconvolveR unchanged in kw mode.
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _gauss_smooth(grid, atoms_theta, den, h)


def fit_ebnm_npmle(y, sigma, grid):
    """ebnm with prior_family='npmle' returns normalmix with all sd=0
    (degenerate point masses at $mean); KDE-smooth to a density."""
    s_vec = ro.FloatVector(np.full(len(y), float(sigma)))
    res = ebnm_pkg.ebnm(x=ro.FloatVector(np.asarray(y, float)),
                        s=s_vec, prior_family="npmle")
    g = res.rx2("fitted_g")
    pi_vec   = np.asarray(g.rx2("pi"),   float)
    mean_vec = np.asarray(g.rx2("mean"), float)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, mean_vec, pi_vec, h)


def fit_ebnm_vst_binomial(y, n_trials, grid):
    """Run ebnm-NPMLE on the arcsine--square-root VST of Binomial counts and map
    the recovered prior on z back to the p-scale via the analytic Jacobian
    p = sin^2(z),  dz/dp = 1/(2*sqrt(p(1-p)))."""
    y_arr = np.asarray(y, float)
    z = np.arcsin(np.sqrt((y_arr + 3.0/8.0) / (n_trials + 3.0/4.0)))
    sigma = 1.0 / (2.0 * np.sqrt(n_trials + 0.5))
    s_vec = ro.FloatVector(np.full(len(z), sigma))
    res = ebnm_pkg.ebnm(x=ro.FloatVector(z), s=s_vec, prior_family="npmle")
    g = res.rx2("fitted_g")
    pi_vec   = np.asarray(g.rx2("pi"),   float)
    mean_vec = np.asarray(g.rx2("mean"), float)
    z_grid = np.linspace(0.0, np.pi/2.0, 1500)
    h_z = max((z_grid[-1] - z_grid[0]) / 100.0, 1e-4)
    density_z = _smooth_atoms(z_grid, mean_vec, pi_vec, h_z)
    p_grid = np.clip(grid, 1e-6, 1.0 - 1e-6)
    z_at_p = np.arcsin(np.sqrt(p_grid))
    density_z_at_p = np.interp(z_at_p, z_grid, density_z, left=0, right=0)
    jacobian = 1.0 / (2.0 * np.sqrt(p_grid * (1.0 - p_grid)))
    return grid, density_z_at_p * jacobian


def fit_ebnm_vst_poisson(y, grid):
    """Run ebnm-NPMLE on the Anscombe VST of Poisson counts and map the recovered
    prior on z back to the lambda-scale via the analytic Jacobian
    lambda = z^2/4 - 3/8,  dz/dlambda = 1/sqrt(lambda + 3/8)."""
    y_arr = np.asarray(y, float)
    z = 2.0 * np.sqrt(y_arr + 3.0/8.0)
    s_vec = ro.FloatVector(np.full(len(z), 1.0))
    res = ebnm_pkg.ebnm(x=ro.FloatVector(z), s=s_vec, prior_family="npmle")
    g = res.rx2("fitted_g")
    pi_vec   = np.asarray(g.rx2("pi"),   float)
    mean_vec = np.asarray(g.rx2("mean"), float)
    z_max = float(max(z.max() + 4.0, 30.0))
    z_grid = np.linspace(0.0, z_max, 1500)
    h_z = max((z_grid[-1] - z_grid[0]) / 100.0, 1e-4)
    density_z = _smooth_atoms(z_grid, mean_vec, pi_vec, h_z)
    lam_grid = np.maximum(grid, 1e-8)
    z_at_lam = 2.0 * np.sqrt(lam_grid + 3.0/8.0)
    density_z_at_lam = np.interp(z_at_lam, z_grid, density_z, left=0, right=0)
    jacobian = 1.0 / np.sqrt(lam_grid + 3.0/8.0)
    return grid, density_z_at_lam * jacobian


def fit_rebayes_glmix(y, sigma, grid):
    fit = REBayes.GLmix(ro.FloatVector(y), sigma=float(sigma), v=300)
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_rebayes_tlmix(y, nu, grid):
    """Native Student-t location NPMLE (REBayes::TLmix). v = location support grid."""
    v = np.linspace(grid[0], grid[-1], 300)
    fit = REBayes.TLmix(ro.FloatVector(np.asarray(y, float)),
                        v=ro.FloatVector(v), nu=float(nu))
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_rebayes_hlmix(y, grid):
    """Huber location NPMLE (REBayes::HLmix) — robust, heavy-tail-aware (Gaussian
    core + Laplace tails). The closest native competitor for Laplace-noise data."""
    fit = REBayes.HLmix(ro.FloatVector(np.asarray(y, float)), v=300)
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


# Note: GVmix is intentionally not supported here. GVmix(y^2, m=rep(1,N))
# returns status=DUAL_ILLPOSED_CER (all weights zero) on single-y-per-θ data,
# making it unusable as a native baseline for GaussScale.


def fit_rebayes_weibullmix(y, alpha, grid):
    fit = REBayes.Weibullmix(ro.FloatVector(y), alpha=float(alpha),
                             u=300, v=300, **{"lambda": 1.0})
    atoms, wts = _rfit_to_atoms_weights(fit)
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_atoms(grid, atoms, wts, h)


def fit_gbnpmle(y, dist, param, grid, l_val=100):
    """Run GB-NPMLE end-to-end via rpy2: training + sampling + KDE on grid.
    Returns (grid, density) or (None, None) if NaN/Inf encountered."""
    ro.globalenv['y_'] = ro.FloatVector(np.asarray(y, float))
    ro.globalenv['dist_'] = dist
    ro.globalenv['param_'] = float(param)
    ro.globalenv['l_val_'] = int(l_val)
    r_code = '''
    suppressPackageStartupMessages({library(GBnpmle); library(reticulate)})
    fit <- tryCatch(
      GB_NPMLE(Y=y_, distribution=dist_, param=param_, n=length(y_),
               S=100, hidden_size=300, num_it=500, l=l_val_,
               M=50, q=100, N=50, lr0=5e-4, verb=0, tol=0.005, gpu_ind=0),
      error=function(e) NULL)
    if (is.null(fit)) { numeric(0) } else {
      Code_samp <- paste(system.file(package="GBnpmle"), "GB_NPMLE_Sampling.py", sep="/")
      source_python(Code_samp)
      samp_out <- tryCatch(GB_NPMLE_Sampling(fit$GBnpmle_obj, Boot_size=5000L),
                           error=function(e) NULL)
      if (is.null(samp_out)) numeric(0) else as.numeric(samp_out[[1]][[1]])
    }
    '''
    samples = np.asarray(ro.r(r_code), float)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        return None, None
    h = max((grid[-1] - grid[0]) / 100.0, 1e-4)
    return grid, _smooth_samples(grid, samples, h)


GB_DIST_MAP = {
    "gaussian location": ("Gaussian location", lambda sc: sc["lik_params"]["sigma"], 100),
    "gaussian scale":    ("Gaussian scale",    lambda sc: sc["lik_params"]["mu"],    2),
    "gamma rate":        ("Gamma rate",        lambda sc: sc["lik_params"]["shape"], 100),
    "gamma shape":       ("Gamma shape",       lambda sc: sc["lik_params"]["rate"],  100),
    "binomial":          ("Binomial",          lambda sc: sc["lik_params"]["n"],     100),
    "poisson":           ("Poisson",           lambda sc: 1.0,                       100),
    "weibull scale":     ("Weibull scale",     lambda sc: sc["lik_params"]["k"],     2),
}


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="GammaRate_Skew")
    ap.add_argument("--sweep-val", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--device", default="cuda",
                    help="IPM-EB device; use 'cpu' to avoid contending with a GPU sweep")
    ap.add_argument("--bw-mode", default=os.environ.get("BMEB_BW_MODE", "fixed"),
                    choices=["fixed", "kw"],
                    help="atomic-NPMLE smoothing: 'fixed' (legacy h=range/100) or "
                         "'kw' (KWsmooth bwKW plug-in). kw output gets a _kw filename suffix.")
    args = ap.parse_args()
    global BW_MODE
    BW_MODE = args.bw_mode
    print(f"Bandwidth mode: {BW_MODE}")

    sc = build_scenario(args.scenario, args.sweep_val, args.seed, args.N)
    print(f"Scenario: {args.scenario} | {sc['param_label']}={args.sweep_val} | seed={args.seed}")
    print(f"  y range: {sc['y_obs'].min():.3f} .. {sc['y_obs'].max():.3f}")

    # Build a common θ-grid: prefer scenario domain, otherwise derive from data.
    # Gaussian-location is on ℝ → grid spans negative; everything else has θ>0.
    if sc["domain"] is not None:
        grid = np.linspace(sc["domain"][0], sc["domain"][1], 1500)
    elif sc["lik"] in ("gaussian location", "student t location", "laplace location"):
        th = sc["theta_true"]
        pad = float(sc["lik_params"].get("sigma", 1.0)) * 2.0
        grid = np.linspace(th.min() - pad, th.max() + pad, 1500)
    else:
        th = sc["theta_true"]
        grid = np.linspace(max(th.min() * 0.5, 1e-4), th.max() * 1.5, 1500)

    fits = {}
    print("Fitting methods …")

    print("  IPM-EB MMD …", end=" ", flush=True)
    g, d = fit_ipmeb(sc["y_obs"], sc["lik"], sc["lik_params"], sc["domain"], "mmd", args.device)
    fits["IPM-EB (MMD)"] = (g, d)
    print("done")

    print("  IPM-EB W1 …", end=" ", flush=True)
    g, d = fit_ipmeb(sc["y_obs"], sc["lik"], sc["lik_params"], sc["domain"], "wass", args.device)
    fits["IPM-EB (W$_1$)"] = (g, d)
    print("done")

    try:
        if sc["lik"] == "gaussian location":
            print("  REBayes GLmix …", end=" ", flush=True)
            g, d = fit_rebayes_glmix(sc["y_obs"], sc["lik_params"]["sigma"], grid)
            fits["REBayes (GLmix)"] = (g, d); print("done")
            print("  ebnm (NPMLE) …", end=" ", flush=True)
            try:
                g, d = fit_ebnm_npmle(sc["y_obs"], sc["lik_params"]["sigma"], grid)
                fits["ebnm (NPMLE)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
            print("  deconvolveR (Normal) …", end=" ", flush=True)
            try:
                g, d = fit_deconvolver(sc["y_obs"], "Normal", grid,
                                       sigma=sc["lik_params"]["sigma"])
                fits["deconvolveR (Normal)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
        elif sc["lik"] == "student t location":
            print("  REBayes TLmix …", end=" ", flush=True)
            g, d = fit_rebayes_tlmix(sc["y_obs"], sc["lik_params"].get("df", 5.0), grid)
            fits["REBayes (TLmix)"] = (g, d); print("done")
        elif sc["lik"] == "laplace location":
            # Forced-Gaussian baselines (MAD sigma) + HLmix (Huber, native robust).
            y = sc["y_obs"]
            sigma = float(max(1.4826 * np.median(np.abs(y - np.median(y))), 1e-4))
            print("  REBayes GLmix (Gaussian) …", end=" ", flush=True)
            g, d = fit_rebayes_glmix(y, sigma, grid)
            fits["REBayes GLmix (Gaussian)"] = (g, d); print("done")
            for lab, fn in [("ebnm (Gaussian)", lambda: fit_ebnm_npmle(y, sigma, grid)),
                            ("deconvolveR (Normal)", lambda: fit_deconvolver(y, "Normal", grid, sigma=sigma)),
                            ("REBayes HLmix (Huber)", lambda: fit_rebayes_hlmix(y, grid))]:
                print(f"  {lab} …", end=" ", flush=True)
                try:
                    g, d = fn(); fits[lab] = (g, d); print("done")
                except Exception as e:
                    print(f"failed: {e}")
        elif sc["lik"] in ("negative binomial mean", "nb mean", "negbinom mean"):
            # No native NB-NPMLE: baselines forced to Poisson.
            y = sc["y_obs"]
            print("  REBayes Pmix (Poisson) …", end=" ", flush=True)
            g, d = fit_rebayes_pmix(y, grid)
            fits["REBayes Pmix (Poisson)"] = (g, d); print("done")
            for lab, fn in [("ebnm (Poisson VST)", lambda: fit_ebnm_vst_poisson(y, grid)),
                            ("deconvolveR (Poisson)", lambda: fit_deconvolver(y, "Poisson", grid))]:
                print(f"  {lab} …", end=" ", flush=True)
                try:
                    g, d = fn(); fits[lab] = (g, d); print("done")
                except Exception as e:
                    print(f"failed: {e}")
        elif sc["lik"] == "gamma rate":
            print("  REBayes Gammamix …", end=" ", flush=True)
            g, d = fit_rebayes_gammamix(sc["y_obs"], sc["lik_params"]["shape"], grid)
            fits["REBayes (Gammamix)"] = (g, d); print("done")
        elif sc["lik"] == "binomial":
            print("  REBayes Bmix …", end=" ", flush=True)
            g, d = fit_rebayes_bmix(sc["y_obs"], sc["lik_params"]["n"], grid)
            fits["REBayes (Bmix)"] = (g, d); print("done")
            print("  deconvolveR (Binomial) …", end=" ", flush=True)
            try:
                g, d = fit_deconvolver(sc["y_obs"], "Binomial", grid,
                                       n_trials=sc["lik_params"]["n"])
                fits["deconvolveR (Binomial)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
            print("  ebnm (VST) …", end=" ", flush=True)
            try:
                g, d = fit_ebnm_vst_binomial(sc["y_obs"], sc["lik_params"]["n"], grid)
                fits["ebnm (VST)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
        elif sc["lik"] == "poisson":
            print("  REBayes Pmix …", end=" ", flush=True)
            g, d = fit_rebayes_pmix(sc["y_obs"], grid)
            fits["REBayes (Pmix)"] = (g, d); print("done")
            print("  deconvolveR (Poisson) …", end=" ", flush=True)
            try:
                g, d = fit_deconvolver(sc["y_obs"], "Poisson", grid)
                fits["deconvolveR (Poisson)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
            print("  ebnm (VST) …", end=" ", flush=True)
            try:
                g, d = fit_ebnm_vst_poisson(sc["y_obs"], grid)
                fits["ebnm (VST)"] = (g, d); print("done")
            except Exception as e:
                print(f"failed: {e}")
        elif sc["lik"] == "weibull scale":
            print("  REBayes Weibullmix …", end=" ", flush=True)
            g, d = fit_rebayes_weibullmix(sc["y_obs"], sc["lik_params"]["k"], grid)
            fits["REBayes (Weibullmix)"] = (g, d); print("done")
        else:
            print(f"  no native REBayes for '{sc['lik']}' — skipping baseline")
    except Exception as e:
        print(f"failed: {e}")

    # GB-NPMLE
    if sc["lik"] in GB_DIST_MAP:
        dist, param_fn, l_val = GB_DIST_MAP[sc["lik"]]
        print(f"  GB-NPMLE ({dist}) …", end=" ", flush=True)
        try:
            g, d = fit_gbnpmle(sc["y_obs"], dist, param_fn(sc), grid, l_val=l_val)
            if g is not None:
                fits[f"GB-NPMLE ({dist})"] = (g, d); print("done")
            else:
                print("NaN/Inf samples — skipped (diverged)")
        except Exception as e:
            print(f"failed: {e}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    plt.rcParams.update({"font.family": "serif"})

    fig, ax = plt.subplots(figsize=(9, 6))
    # True prior
    ax.plot(grid, sc["true_pdf"](grid), color="black", linewidth=2.5,
            label="True prior", zorder=10)
    # Method estimates
    colors = sns.color_palette("Set1", len(fits))
    for (name, (gx, gy)), col in zip(fits.items(), colors):
        gy_on_grid = np.interp(grid, gx, gy, left=0, right=0)
        ax.plot(grid, gy_on_grid, color=col, linewidth=1.8, label=name)

    sc_label = {"GammaRate_Skew": "Gamma Rate",
                "BinomialVST_Skew": "Binomial Skew",
                "PoissonVST_Separation": "Poisson Separation",
                "WeibullScale_Skew": "Weibull Scale",
                "GaussLoc_Separation": "Gaussian Location",
                "TLoc_Separation": "Student-t Location",
                "Laplace_Location": "Laplace-Noise Location",
                "NegBinom_Overdisp": "Negative-Binomial Overdispersion",
                "Contamination_Moderate": "Moderate Contamination N(0,2$^2$)",
                "Contamination_Spike": "One-Sided Spike Contamination (+3.5)",
                "GaussScale_Separation": "Gaussian Scale",
                "GammaShape_Separation": "Gamma Shape"}.get(args.scenario, args.scenario)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("Prior density")
    ax.set_title(f"Prior recovery — {sc_label}, {sc['param_label']}={args.sweep_val:g} (seed={args.seed})")
    ax.legend(loc="best", frameon=True)

    # Cap y-axis to keep the meaningful comparison readable when one method has
    # a near-delta boundary spike (e.g. REBayes Gammamix at α=2 on Beta(2,18)).
    # Reference for the cap = max(true prior, median-method peak density) × 1.5.
    true_peak = float(sc["true_pdf"](grid).max())
    method_peaks = [float(np.interp(grid, gx, gy, left=0, right=0).max())
                    for gx, gy in fits.values()]
    method_peaks_sorted = sorted(method_peaks)
    typical_method_peak = method_peaks_sorted[len(method_peaks_sorted) // 2]  # median
    y_cap = max(true_peak, typical_method_peak) * 1.5
    cur_ylim = ax.get_ylim()
    if cur_ylim[1] > y_cap * 2:  # only cap if at least one method blows past 2× cap
        ax.set_ylim(0, y_cap)

    # ISE annotation
    true_g = sc["true_pdf"](grid)
    ise_strs = []
    for name, (gx, gy) in fits.items():
        gy_on_grid = np.interp(grid, gx, gy, left=0, right=0)
        ise = float(np.trapz((gy_on_grid - true_g)**2, grid))
        ise_strs.append(f"{name}: ISE={ise:.3f}")
    ax.text(0.98, 0.98, "\n".join(ise_strs), transform=ax.transAxes,
            ha="right", va="top", fontsize=10, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#bbb", alpha=0.85))

    plt.tight_layout()
    tag = f"{args.scenario}_sv{args.sweep_val:g}_seed{args.seed}"
    if BW_MODE == "kw":
        tag += "_kw"
    out_pdf = os.path.join("out_ipmeb", f"plot_prior_recovery_{tag}.pdf")
    out_png = os.path.join("out_ipmeb", f"plot_prior_recovery_{tag}.png")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nWrote {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
