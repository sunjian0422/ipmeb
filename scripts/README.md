# Reproducibility scripts

These scripts reproduce the main-text figures and tables of

> Sun, J. and Zhao, Z. (2026). *Distance-Based Empirical Bayes: A Nonparametric B-Spline Approach using Integral Probability Metrics.*

## Quick reference

| Paper result unit | What it shows | Script(s) | Output CSV / images |
|-|-|-|-|
| **Table 1** | EB methods on Gaussian mixtures (location, scale) | `sim_ipmeb_trend.py` + `run_baselines_native.R` | `out_ipmeb/trend_combined_kw.csv` |
| **Table 2** | EB methods on non-Gaussian mixtures (Binomial-Beta, Poisson-LogN, Gamma-Rate, Gamma-Shape) | `sim_ipmeb_trend.py` + `run_baselines_native.R` | `out_ipmeb/trend_combined_kw.csv` |
| **Figure 1** | 6-panel composite performance trends | `plot_ipmeb_trends.py` | `out_ipmeb/plot_*_kw.{png,pdf}` |
| **Table 3** | Efron–Morris 1970 baseball benchmark | `run_baseball_em.py` | `out_ipmeb/baseball_em_results.csv` |

## Prerequisites

**Python (required):**
```bash
pip install -e ..              # install the ipmeb package from repo root
pip install -r ../requirements.txt
```

**R (required for full baseline reproduction of Tables 1–2 and Table 3):**
```r
install.packages(c("REBayes", "ebnm", "deconvolveR", "ashr", "Rmosek"))
# GB-NPMLE has its own installation instructions; see
# https://github.com/xdshang/GB-NPMLE
```

If R is not available, `sim_ipmeb_trend.py` still runs the IPM-EB variants; the
baseline columns in Tables 1–2 will simply be omitted.

## Reproduce Tables 1–2 and Figure 1 (main sim sweep)

```bash
# Full 50-seed sweep across all seven likelihood families
python sim_ipmeb_trend.py --seeds 50 --device cuda

# Or faster smoke test (5 seeds, CPU):
python sim_ipmeb_trend.py --seeds 5

# Run the R-native baselines
Rscript run_baselines_native.R

# Plot the composite figure
python plot_ipmeb_trends.py
```

Expected runtime:
- Full sweep (50 seeds): ~8–12 hours single GPU (CUDA), ~2 days CPU-only
- Smoke test (5 seeds): ~30 minutes CPU

## Reproduce Table 3 (Efron–Morris 1970)

```bash
python run_baseball_em.py --out out_ipmeb/baseball_em_results.csv
```

Small dataset (N = 18); runs in ~3 minutes on CPU. R backend is used for
baseline methods if available; otherwise the script still produces IPM-EB
variants + Unshrunk MLE rows.

## Reproducibility notes

- All random number generators are seeded; the Python `np.random.default_rng`
  and PyTorch `torch.manual_seed` calls are set from the `--seed` argument
  (default 0) plus a per-scenario offset.
- MMD/Wasserstein objectives use common random numbers (CRN) within each
  restart to eliminate Monte Carlo drift in the loss surface.
- Baseline R packages are called via `rpy2`; version pins are documented in
  `run_baselines_native.R`.
- Reported cross-restart CVs of ~10–20% on continuous likelihoods and 0% on
  discrete cases (see §4 of the paper) are expected from these scripts.

## Contact

Jian Sun · sunjian0422@gmail.com
