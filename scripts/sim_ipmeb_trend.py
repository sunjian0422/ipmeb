#!/usr/bin/env python3
"""
IPM-EB trend simulation — replaces sim_trend_analysis.py using the ipmeb package.

Fixes vs original BMEB simulation:
  1. WeibullScale_Skew: scale=0.5 everywhere (baselines had scale=2.0 — bug)
  2. GammaRate_Skew: explicit domain=(1e-4, 1-1e-4) so knots live on theta-space not y-space
  3. GBNPMLE baseline: uses actual REBayes::GLmix (original was fake KDE)
  4. BinomialVST_Skew MMD: single auto-selected gamma via select_bandwidth (replaces multi-scale)

Output: out_ipmeb/trend_metrics_ipmeb.csv   (IPM-EB MMD and WASS)
        out_ipmeb/trend_baselines_fixed.csv  (baselines with WeibullScale + GBNPMLE fixed)

Usage:
    python sim_ipmeb_trend.py [--seeds 20] [--device cuda] [--skip-baselines]
"""

import os, sys, time, tempfile, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy.stats import norm, lognorm, beta as scipy_beta, gamma as scipy_gamma
from scipy.special import gammaln

from ipmeb import estimate_prior, estimate_posterior, select_bandwidth
from ipmeb._samplers import loglik_on_grid

OUT_DIR = "out_ipmeb"
os.makedirs(OUT_DIR, exist_ok=True)

# ── atomic CSV write (resumability) ───────────────────────────────────────────
def _atomic_write(df, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".csv")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        try: os.remove(tmp)
        except OSError: pass

# ── metric helpers ─────────────────────────────────────────────────────────────
def _normalize(x, y):
    y = np.clip(y, 0, None)
    z = float(np.trapz(y, x))
    return y / z if z > 0 else y

def _posterior_metrics(y_obs, theta_true, lik_name, lik_params, grid, dens, true_pdf_fn,
                       sigma_override=None):
    """Compute PostMSE, AvgCIlen, Coverage%, ISE for one estimated prior."""
    grid = np.asarray(grid); dens = _normalize(grid, dens)
    dx = grid[1] - grid[0]
    means, lo, hi = [], [], []
    for y in y_obs:
        if sigma_override is not None:
            ll = np.exp(-0.5*((y - grid)/sigma_override)**2)
        else:
            ll = np.exp(loglik_on_grid(lik_name, np.array([y]), grid, lik_params).ravel())
        post = dens * ll
        Z = float(np.trapz(post, grid))
        if Z > 0:
            post /= Z
            pm  = float(np.trapz(post * grid, grid))
            cdf = np.cumsum(post) * dx
            clo = float(np.interp(0.025, cdf, grid))
            chi = float(np.interp(0.975, cdf, grid))
        else:
            pm, clo, chi = float(np.nanmean(grid)), grid[0], grid[-1]
        means.append(pm); lo.append(clo); hi.append(chi)
    means, lo, hi = np.array(means), np.array(lo), np.array(hi)
    pmse = float(np.nanmean((means - theta_true)**2))
    aci  = float(np.nanmean(hi - lo))
    cov  = float(np.nanmean((theta_true >= lo) & (theta_true <= hi)) * 100)
    f_true = true_pdf_fn(grid)
    ise  = float(np.trapz((_normalize(grid, dens) - _normalize(grid, f_true))**2, grid))
    return pmse, aci, cov, ise

def _posterior_metrics_binom_vst(z_obs, p_true, n_trials, z_grid, g_z, true_pdf_fn):
    """Binomial VST: prior on z-scale, metrics on p-scale."""
    sigma = np.sqrt(1.0 / (4.0 * n_trials))
    p_grid = np.sin(z_grid)**2
    g_z = _normalize(z_grid, g_z)
    means, lo, hi = [], [], []
    for zi in z_obs:
        ll = np.exp(-0.5 * ((zi - z_grid)/sigma)**2)
        post = g_z * ll; Z = float(np.trapz(post, z_grid))
        if Z > 0:
            post /= Z
            pm  = float(np.trapz(post * p_grid, z_grid))
            cdf = np.cumsum(post) * (z_grid[1] - z_grid[0])
            clo = float(np.interp(0.025, cdf, p_grid))
            chi = float(np.interp(0.975, cdf, p_grid))
        else:
            pm, clo, chi = np.nanmean(p_grid), p_grid[0], p_grid[-1]
        means.append(pm); lo.append(clo); hi.append(chi)
    means, lo, hi = np.array(means), np.array(lo), np.array(hi)
    pmse = float(np.nanmean((means - p_true)**2))
    aci  = float(np.nanmean(hi - lo))
    cov  = float(np.nanmean((p_true >= lo) & (p_true <= hi)) * 100)
    p_fine = np.linspace(1e-4, 1-1e-4, 1500)
    z_fine = np.arcsin(np.sqrt(p_fine))
    g_z_i  = np.interp(z_fine, z_grid, g_z, left=0, right=0)
    jac    = 1.0 / (2.0 * np.sqrt(np.clip(p_fine*(1-p_fine), 1e-12, None)))
    g_p    = _normalize(p_fine, g_z_i * jac)
    ise    = float(np.trapz((g_p - _normalize(p_fine, true_pdf_fn(p_fine)))**2, p_fine))
    return pmse, aci, cov, ise

def _posterior_metrics_poisson_vst(z_obs, lam_true, z_grid, g_z, true_pdf_fn):
    """Poisson VST: prior on z-scale, metrics on lambda-scale."""
    sigma = 1.0
    lam_grid = np.maximum((z_grid**2)/4.0 - 3.0/8.0, 0.0)
    g_z = _normalize(z_grid, g_z)
    means, lo, hi = [], [], []
    for zi in z_obs:
        ll = np.exp(-0.5*((zi - z_grid)/sigma)**2)
        post = g_z * ll; Z = float(np.trapz(post, z_grid))
        if Z > 0:
            post /= Z
            pm  = float(np.trapz(post * lam_grid, z_grid))
            cdf = np.cumsum(post) * (z_grid[1] - z_grid[0])
            clo = float(np.interp(0.025, cdf, lam_grid))
            chi = float(np.interp(0.975, cdf, lam_grid))
        else:
            pm, clo, chi = np.nanmean(lam_grid), 0, lam_grid[-1]
        means.append(pm); lo.append(clo); hi.append(chi)
    means, lo, hi = np.array(means), np.array(lo), np.array(hi)
    pmse = float(np.nanmean((means - lam_true)**2))
    aci  = float(np.nanmean(hi - lo))
    cov  = float(np.nanmean((lam_true >= lo) & (lam_true <= hi)) * 100)
    lam_fine = np.linspace(0, max(np.max(lam_grid), np.max(lam_true)*1.2, 20), 1500)
    z_fine   = 2.0 * np.sqrt(lam_fine + 3.0/8.0)
    g_z_i    = np.interp(z_fine, z_grid, g_z, left=0, right=0)
    jac      = 1.0 / np.sqrt(np.clip(lam_fine + 3.0/8.0, 1e-12, None))
    g_lam    = _normalize(lam_fine, g_z_i * jac)
    ise      = float(np.trapz((g_lam - _normalize(lam_fine, true_pdf_fn(lam_fine)))**2, lam_fine))
    return pmse, aci, cov, ise


# ── Scenario definitions ───────────────────────────────────────────────────────
def build_scenarios(N):
    """
    Returns list of dicts with all scenario metadata.
    'domain' is passed to estimate_prior; None = auto-detect from data.
    'is_vst' flags scenarios where y is the VST-transformed variable.
    'metric_fn' selects the appropriate metric calculator.
    """
    scenarios = []

    # 1. Gaussian Location Separation
    for mu0 in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        def gen(rng, mu0=mu0):
            comp = rng.binomial(1, 0.5, N)
            theta = rng.normal(np.where(comp==0, -mu0, mu0), 1.0)
            y = rng.normal(theta, 1.0)
            return theta, y, y
        scenarios.append(dict(
            name="GaussLoc_Separation", param="mu0", val=mu0, gen=gen,
            lik="gaussian location", lik_params={"sigma": 1.0},
            true_pdf=lambda x, m=mu0: 0.5*norm.pdf(x,-m,1)+0.5*norm.pdf(x,m,1),
            domain=None, is_vst=False, metric="standard", bw_positive=False,
        ))

    # 2. Gaussian Scale Separation
    for mu2 in [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]:
        def gen(rng, mu2=mu2):
            comp = rng.binomial(1, 0.3, N)
            theta = np.exp(rng.normal(np.where(comp==0, 0.0, mu2), 0.3))
            y = rng.normal(0, theta)
            return theta, y, y
        scenarios.append(dict(
            name="GaussScale_Separation", param="mu2", val=mu2, gen=gen,
            lik="gaussian scale", lik_params={"mu": 0.0},
            true_pdf=lambda x, m=mu2: (0.7*lognorm.pdf(x,s=0.3,scale=np.exp(0.0))
                                      +0.3*lognorm.pdf(x,s=0.3,scale=np.exp(m))),
            domain=None, is_vst=False, metric="standard", bw_positive=False,
        ))

    # 3. Binomial Skewness (VST)  — fit on z, metrics on p
    for alpha in [2, 5, 8, 10, 12, 15, 18]:
        def gen(rng, a=alpha):
            p = rng.beta(a, 20-a, N)
            y = rng.binomial(20, p)
            z = np.arcsin(np.sqrt((y + 3/8) / (20 + 3/4)))
            return p, y, z
        sigma_vst = float(np.sqrt(1.0/(4.0*20)))
        scenarios.append(dict(
            name="BinomialVST_Skew", param="alpha", val=alpha, gen=gen,
            lik="gaussian location", lik_params={"sigma": sigma_vst},
            native_lik="binomial", native_lik_params={"n": 20},
            native_domain=(1e-4, 1 - 1e-4),
            true_pdf=lambda x, a=alpha: scipy_beta.pdf(x, a, 20-a),
            domain=None, is_vst=True, metric="binom_vst", bw_positive=False,
        ))

    # 4. Poisson Separation (VST)  — fit on z, metrics on lambda
    for mu2 in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        def gen(rng, mu2=mu2):
            comp = rng.binomial(1, 0.4, N)
            lam = np.exp(rng.normal(np.where(comp==0, 0.0, mu2), 0.4))
            y = rng.poisson(lam)
            z = 2*np.sqrt(y + 3/8)
            return lam, y, z
        scenarios.append(dict(
            name="PoissonVST_Separation", param="mu2", val=mu2, gen=gen,
            lik="gaussian location", lik_params={"sigma": 1.0},
            native_lik="poisson", native_lik_params={},
            native_domain=None,
            true_pdf=lambda x, m=mu2: (0.6*lognorm.pdf(x,s=0.4,scale=np.exp(0.0))
                                      +0.4*lognorm.pdf(x,s=0.4,scale=np.exp(m))),
            domain=None, is_vst=True, metric="pois_vst", bw_positive=False,
        ))

    # 5. Gamma Rate Skewness  — FIX: explicit domain=(1e-4, 1-1e-4)
    for alpha in [2, 5, 8, 10, 12, 15, 18]:
        def gen(rng, a=alpha):
            theta = rng.beta(a, 20-a, N)
            y = rng.gamma(shape=10.0, scale=1.0/np.clip(theta, 1e-8, None))
            return theta, y, y
        scenarios.append(dict(
            name="GammaRate_Skew", param="alpha", val=alpha, gen=gen,
            lik="gamma rate", lik_params={"shape": 10.0},
            true_pdf=lambda x, a=alpha: scipy_beta.pdf(x, a, 20-a),
            domain=(1e-4, 1-1e-4),   # theta lives in (0,1), not y-space
            is_vst=False, metric="standard",
            bw_positive=True,        # y > 0 (Gamma obs): log1p bandwidth is better
        ))

    # 6. Gamma Shape Separation
    for mu2 in [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
        def gen(rng, mu2=mu2):
            comp = rng.binomial(1, 0.5, N)
            theta = np.exp(rng.normal(np.where(comp==0, -0.5, mu2), 0.3))
            y = rng.gamma(shape=theta, scale=1.0)
            return theta, y, y
        scenarios.append(dict(
            name="GammaShape_Separation", param="mu2", val=mu2, gen=gen,
            lik="gamma shape", lik_params={"rate": 1.0},
            true_pdf=lambda x, m=mu2: (0.5*lognorm.pdf(x,s=0.3,scale=np.exp(-0.5))
                                      +0.5*lognorm.pdf(x,s=0.3,scale=np.exp(m))),
            domain=None, is_vst=False, metric="standard", bw_positive=True,
        ))

    # 7. Weibull Scale Skewness  — FIX: scale=0.5 (baselines had 2.0)
    for alpha in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        def gen(rng, a=alpha):
            theta = rng.gamma(shape=a, scale=0.5, size=N)   # scale=0.5 (was 1/0.5=2.0 in baselines BUG)
            y = theta * rng.weibull(1.5, size=N)
            return theta, y, y
        scenarios.append(dict(
            name="WeibullScale_Skew", param="alpha", val=alpha, gen=gen,
            lik="weibull scale", lik_params={"k": 1.5},
            true_pdf=lambda x, a=alpha: scipy_gamma.pdf(x, a=a, scale=0.5),  # fixed scale
            domain=None, is_vst=False, metric="standard",
            bw_positive=True,        # y > 0 (Weibull obs): log1p bandwidth avoids tiny gamma
        ))

    return scenarios


# ── R-based baselines ──────────────────────────────────────────────────────────
def _init_r():
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        from rpy2.robjects.conversion import localconverter
        from rpy2.robjects import default_converter, numpy2ri
        REBayes    = importr("REBayes")
        deconvolveR = importr("deconvolveR")
        ebnm_pkg   = importr("ebnm")
        return ro, REBayes, deconvolveR, ebnm_pkg, localconverter, default_converter, numpy2ri
    except Exception as e:
        print(f"R unavailable: {e}")
        return None

def _forced_sigma(y):
    mad = np.median(np.abs(y - np.median(y)))
    return float(max(1.4826 * mad, 1e-4))

def _run_rebayes(y, sigma, ro, REBayes, lc, dc, n2r):
    vmin = float(np.min(y) - 6*sigma)
    vmax = float(np.max(y) + 6*sigma)
    v = np.linspace(vmin, vmax, 300)
    with lc(dc + n2r.converter):
        fit = REBayes.GLmix(ro.FloatVector(y.astype(float)),
                            sigma=float(sigma), v=ro.FloatVector(v))
        gx = np.asarray(fit.rx2("x"), float)
        gw = np.asarray(fit.rx2("y"), float)
    gw = np.maximum(gw, 0); gw /= max(gw.sum(), 1e-300)
    grid = np.linspace(vmin, vmax, 1400)
    h = max((vmax-vmin)/100, 1e-4)
    dens = np.sum(gw[:,None]*(1/(np.sqrt(2*np.pi)*h))*np.exp(-0.5*((grid[None,:]-gx[:,None])/h)**2), axis=0)
    return grid, _normalize(grid, dens)

def _run_ebnm(y, sigma, ro, ebnm_pkg, lc, dc, n2r):
    with lc(dc + n2r.converter):
        res = ebnm_pkg.ebnm(x=ro.FloatVector(y.astype(float)),
                            s=ro.FloatVector(np.full(len(y), sigma)),
                            prior_family="normal")
    grid = np.linspace(float(np.min(y))-6*sigma, float(np.max(y))+6*sigma, 1400)
    try:
        g = ro.r['attr'](res, "g")
        with lc(dc + n2r.converter):
            gx = np.asarray(g.rx2("x"), float)
            gw = np.asarray(g.rx2("w"), float)
        gw = np.maximum(gw, 0); gw /= max(gw.sum(), 1e-300)
        h = max(sigma * 0.3, 1e-4)
        dens = np.sum(gw[:,None]*(1/(np.sqrt(2*np.pi)*h))*np.exp(-0.5*((grid[None,:]-gx[:,None])/h)**2), axis=0)
    except Exception:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(y, bw_method="silverman")
        dens = kde(grid)
    return grid, _normalize(grid, dens)

def _run_deconvolver(y, sigma, ro, deconvolveR, lc, dc, n2r):
    z = y / float(sigma)
    z_lo, z_hi = float(np.min(z))-5, float(np.max(z))+5
    tau = np.linspace(z_lo, z_hi, 300)
    with lc(dc + n2r.converter):
        fit = deconvolveR.deconv(tau=ro.FloatVector(tau), X=ro.FloatVector(z), family="Normal")
        stats_np = np.asarray(fit.rx2("stats"), float)
    sup = stats_np[:,0]; den = np.clip(stats_np[:,1], 0, None)
    grid_z = np.linspace(min(sup.min(), z_lo), max(sup.max(), z_hi), 1400)
    prior_z = np.interp(grid_z, sup, den, left=0, right=0)
    grid_th = grid_z * float(sigma)
    return grid_th, _normalize(grid_th, prior_z / float(sigma))

def _run_gbnpmle(y, sigma, ro, REBayes, lc, dc, n2r):
    """Actual GBNPMLE via REBayes::GLmix (fixed — original was fake KDE)."""
    return _run_rebayes(y, sigma, ro, REBayes, lc, dc, n2r)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N",    type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=20,
                        help="Number of seeds (100 to match original)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--ipmeb-out", type=str, default="trend_metrics_ipmeb.csv",
                        help="Filename (in out_ipmeb/) for the IPM-EB output CSV.")
    args = parser.parse_args()

    N = args.N
    seeds = list(range(args.seeds))
    DEVICE = args.device
    try:
        import torch
        if DEVICE == "cuda" and not torch.cuda.is_available():
            DEVICE = "cpu"
    except ImportError:
        DEVICE = None
    print(f"Device: {DEVICE}, N={N}, seeds={args.seeds}, repeats={args.repeats}")

    scenarios = build_scenarios(N)

    # ── IPM-EB simulation ─────────────────────────────────────────────────────
    ipmeb_csv = os.path.join(OUT_DIR, args.ipmeb_out)
    print(f"IPM-EB output → {ipmeb_csv}")
    if os.path.exists(ipmeb_csv):
        df_ipmeb = pd.read_csv(ipmeb_csv)
        done_ipmeb = set(zip(df_ipmeb.scenario, df_ipmeb.sweep_val,
                             df_ipmeb.seed, df_ipmeb.method))
        print(f"Loaded {len(done_ipmeb)} completed IPM-EB runs.")
    else:
        df_ipmeb = pd.DataFrame()
        done_ipmeb = set()

    for sc in scenarios:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            theta_true, y_obs, z_train = sc["gen"](rng)

            for obj in ["mmd", "wass"]:
                key = (sc["name"], sc["val"], seed, obj)
                if key in done_ipmeb:
                    continue

                tag = f"{sc['name']} | {sc['param']}={sc['val']} | seed={seed} | {obj}"
                print(f"[IPM-EB] {tag} ...", end=" ", flush=True)
                t0 = time.perf_counter()
                try:
                    gamma_val = None
                    if obj == "mmd":
                        gamma_val = select_bandwidth(
                            z_train, positive=sc.get("bw_positive", False)
                        )

                    prior = estimate_prior(
                        z_train,
                        likelihood=sc["lik"],
                        likelihood_params=sc["lik_params"],
                        n_knots=36, degree=3,
                        objective=obj,
                        gamma=gamma_val,
                        repeats=args.repeats,
                        mmd_samples=500,
                        device=DEVICE,
                        domain=sc["domain"],
                        random_state=seed,
                    )
                    fit_sec = time.perf_counter() - t0
                    print(f"{fit_sec:.1f}s", flush=True)

                    gx, gy = prior.grid, prior.density

                    if sc["metric"] == "binom_vst":
                        pmse, aci, cov, ise = _posterior_metrics_binom_vst(
                            z_train, theta_true, 20, gx, gy, sc["true_pdf"])
                    elif sc["metric"] == "pois_vst":
                        pmse, aci, cov, ise = _posterior_metrics_poisson_vst(
                            z_train, theta_true, gx, gy, sc["true_pdf"])
                    else:
                        pmse, aci, cov, ise = _posterior_metrics(
                            y_obs, theta_true, sc["lik"], sc["lik_params"],
                            gx, gy, sc["true_pdf"])

                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=obj,
                               PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov,
                               ISE_prior=ise, fit_seconds=fit_sec)
                except Exception as e:
                    print(f"FAILED: {e}", flush=True)
                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=obj,
                               PostMSE=np.nan, AvgCIlen=np.nan,
                               Coverage_pct=np.nan, ISE_prior=np.nan,
                               fit_seconds=np.nan)

                df_new = pd.DataFrame([row])
                df_ipmeb = pd.concat([df_ipmeb, df_new], ignore_index=True) if not df_ipmeb.empty else df_new
                _atomic_write(df_ipmeb, ipmeb_csv)
                done_ipmeb.add(key)

    print(f"\nIPM-EB done → {ipmeb_csv}")

    # ── IPM-EB native-likelihood pass for Binomial/Poisson scenarios ──────────
    # Methods 'mmd_native' / 'wass_native' fit IPM-EB on raw counts using the
    # *native* count likelihood (Binomial / Poisson) instead of VST+Gauss-loc.
    # Lets us compare VST vs native head-to-head now that the knot placement
    # uses MLE pseudodata.
    for sc in scenarios:
        if not sc.get("native_lik"):
            continue
        for seed in seeds:
            rng = np.random.default_rng(seed)
            theta_true, y_obs, _ = sc["gen"](rng)
            y_native = y_obs.astype(float)
            for obj_native in ["mmd_native", "wass_native"]:
                key = (sc["name"], sc["val"], seed, obj_native)
                if key in done_ipmeb:
                    continue
                obj_base = obj_native.replace("_native", "")
                tag = f"{sc['name']} | {sc['param']}={sc['val']} | seed={seed} | {obj_native}"
                print(f"[IPM-EB] {tag} ...", end=" ", flush=True)
                t0 = time.perf_counter()
                try:
                    gamma_val = None
                    if obj_base == "mmd":
                        gamma_val = select_bandwidth(y_native, positive=False)
                    prior = estimate_prior(
                        y_native,
                        likelihood=sc["native_lik"],
                        likelihood_params=sc["native_lik_params"],
                        n_knots=36, degree=3,
                        objective=obj_base,
                        gamma=gamma_val,
                        repeats=args.repeats,
                        mmd_samples=500,
                        device=DEVICE,
                        domain=sc.get("native_domain"),
                        random_state=seed,
                    )
                    fit_sec = time.perf_counter() - t0
                    print(f"{fit_sec:.1f}s", flush=True)
                    gx, gy = prior.grid, prior.density
                    pmse, aci, cov, ise = _posterior_metrics(
                        y_obs, theta_true, sc["native_lik"],
                        sc["native_lik_params"], gx, gy, sc["true_pdf"])
                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=obj_native,
                               PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov,
                               ISE_prior=ise, fit_seconds=fit_sec)
                except Exception as e:
                    print(f"FAILED: {e}", flush=True)
                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=obj_native,
                               PostMSE=np.nan, AvgCIlen=np.nan,
                               Coverage_pct=np.nan, ISE_prior=np.nan,
                               fit_seconds=np.nan)
                df_new = pd.DataFrame([row])
                df_ipmeb = pd.concat([df_ipmeb, df_new], ignore_index=True) if not df_ipmeb.empty else df_new
                _atomic_write(df_ipmeb, ipmeb_csv)
                done_ipmeb.add(key)
    print(f"\nIPM-EB native-count pass done → {ipmeb_csv}")

    # ── Baselines (fixed) ─────────────────────────────────────────────────────
    if args.skip_baselines:
        print("Skipping baselines (--skip-baselines set).")
        return

    r_env = _init_r()
    if r_env is None:
        print("R not available — skipping baselines.")
        return
    ro, REBayes, deconvolveR_pkg, ebnm_pkg, lc, dc, n2r = r_env

    base_csv = os.path.join(OUT_DIR, "trend_baselines_fixed.csv")
    if os.path.exists(base_csv):
        df_base = pd.read_csv(base_csv)
        done_base = set(zip(df_base.scenario, df_base.sweep_val,
                            df_base.seed, df_base.method))
        print(f"Loaded {len(done_base)} completed baseline runs.")
    else:
        # Seed from existing baselines CSV but exclude WeibullScale (buggy)
        # and keep only matching seeds
        old_base = os.path.join("out", "trend_metrics_baselines.csv")
        if os.path.exists(old_base):
            df_old = pd.read_csv(old_base)
            df_old = df_old[
                (df_old["scenario"] != "WeibullScale_Skew") &
                (df_old["seed"].isin(seeds))
            ].copy()
            # Rename gbnpmle to rebayes since old gbnpmle was fake
            df_old = df_old[df_old["method"] != "gbnpmle"].copy()
            df_base = df_old
            print(f"Seeded from existing baselines: {len(df_base)} rows (WeibullScale excluded, gbnpmle excluded)")
        else:
            df_base = pd.DataFrame()
        _atomic_write(df_base, base_csv)
        done_base = set(zip(df_base.scenario, df_base.sweep_val,
                            df_base.seed, df_base.method)) if not df_base.empty else set()

    # Only need to run: WeibullScale (all methods, fixed scale) + gbnpmle (all scenarios)
    base_methods = {
        "rebayes":     lambda y, s: _run_rebayes(y, s, ro, REBayes, lc, dc, n2r),
        "ebnm":        lambda y, s: _run_ebnm(y, s, ro, ebnm_pkg, lc, dc, n2r),
        "deconvolver": lambda y, s: _run_deconvolver(y, s, ro, deconvolveR_pkg, lc, dc, n2r),
        "gbnpmle":     lambda y, s: _run_gbnpmle(y, s, ro, REBayes, lc, dc, n2r),
    }

    for sc in scenarios:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            theta_true, y_obs, z_train = sc["gen"](rng)
            forced_sigma = _forced_sigma(y_obs if not sc["is_vst"] else z_train)
            data_for_baseline = z_train  # always apply baselines to same data as IPM-EB

            for mname, mfn in base_methods.items():
                key = (sc["name"], sc["val"], seed, mname)
                if key in done_base:
                    continue

                print(f"[BASELINE] {sc['name']} | {sc['param']}={sc['val']} | seed={seed} | {mname} ...",
                      end=" ", flush=True)
                t0 = time.perf_counter()
                try:
                    gx, gy = mfn(data_for_baseline, forced_sigma)
                    fit_sec = time.perf_counter() - t0

                    if sc["metric"] == "binom_vst":
                        pmse, aci, cov, ise = _posterior_metrics_binom_vst(
                            z_train, theta_true, 20, gx, gy, sc["true_pdf"])
                    elif sc["metric"] == "pois_vst":
                        pmse, aci, cov, ise = _posterior_metrics_poisson_vst(
                            z_train, theta_true, gx, gy, sc["true_pdf"])
                    else:
                        pmse, aci, cov, ise = _posterior_metrics(
                            y_obs, theta_true, sc["lik"], sc["lik_params"],
                            gx, gy, sc["true_pdf"],
                            sigma_override=forced_sigma)   # baselines use forced Gaussian

                    print(f"{fit_sec:.1f}s")
                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=mname,
                               PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov,
                               ISE_prior=ise, fit_seconds=fit_sec)
                except Exception as e:
                    print(f"FAILED: {e}")
                    row = dict(scenario=sc["name"], sweep_param=sc["param"],
                               sweep_val=sc["val"], seed=seed, method=mname,
                               PostMSE=np.nan, AvgCIlen=np.nan,
                               Coverage_pct=np.nan, ISE_prior=np.nan,
                               fit_seconds=np.nan)

                df_new = pd.DataFrame([row])
                df_base = pd.concat([df_base, df_new], ignore_index=True) if not df_base.empty else df_new
                _atomic_write(df_base, base_csv)
                done_base.add(key)

    print(f"\nBaselines done → {base_csv}")


if __name__ == "__main__":
    main()
