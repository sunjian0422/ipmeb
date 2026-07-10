#!/usr/bin/env Rscript
# ============================================================
# Native-likelihood baseline simulation.
#
# Differences from run_baselines.R (which forced everything through GLmix):
#   * REBayes dispatches to the matching likelihood:
#       Gaussian loc   -> GLmix(sigma)
#       Gaussian scale -> GVmix(y^2, m=1)
#       Poisson        -> Pmix(y_raw)          (no VST)
#       Binomial       -> Bmix(y_raw, k=n)     (no VST)
#       Gamma rate     -> Gammamix(y, shape)
#       Weibull scale  -> Weibullmix(y, alpha)
#       Gamma shape    -> (no native solver -> gaussian_forced fallback)
#   * GBnpmle uses the true likelihood for Binomial/Poisson VST cases too
#     (was forced to "Gaussian location" before).
#   * ebnm / deconvolveR remain Gaussian-only and are marked
#     `data_mode="gaussian_forced"` for non-Gaussian-location scenarios.
#
# Output: out_ipmeb/trend_baselines_native.csv (resumable)
# ============================================================
suppressPackageStartupMessages({
  library(REBayes)
  library(deconvolveR)
  library(ebnm)
  library(GBnpmle)
  library(reticulate)
})

# ── GPU fix (same as run_baselines.R) ─────────────────────────────────────────
use_python("/home/sunji/myenv/bin/python3", required=TRUE)
tryCatch(
  py_run_string("import ctypes; ctypes.CDLL('/usr/lib/wsl/lib/libcuda.so.1')"),
  error = function(e) message("libcuda preload failed (non-WSL?): ", e$message)
)
cuda_ok <- tryCatch(
  as.logical(py_eval("__import__('torch').cuda.is_available()")),
  error = function(e) FALSE
)
cat(sprintf("CUDA available to reticulate: %s\n", cuda_ok))
GPU_IND <- if (cuda_ok) 0L else -1L

args     <- commandArgs(trailingOnly=TRUE)
N_SEEDS  <- as.integer(ifelse(length(args)>=1, args[1], 20))
OUT_CSV  <- ifelse(length(args)>=2, args[2], "out_ipmeb/trend_baselines_native.csv")
dir.create(dirname(OUT_CSV), showWarnings=FALSE, recursive=TRUE)
# Smoothing of the *atomic* NPMLE estimators (GLmix, Pmix/Bmix/Gammamix/Weibullmix,
# ebnm npmle atoms): "fixed" = legacy Gaussian kernel at h=range/100 (reproduces the
# original CSVs); "kw" = REBayes KWsmooth with the bwKW plug-in bandwidth
# (Koenker & Gu 2017). GB-NPMLE (samples -> Silverman KDE) and deconvolveR
# (continuous g-modeling density) are unaffected by this switch.
BW_MODE <- Sys.getenv("BW_MODE", "fixed")
cat(sprintf("Running %d seeds -> %s  (BW_MODE=%s)\n", N_SEEDS, OUT_CSV, BW_MODE))

set.seed(0)

# ── helpers ──────────────────────────────────────────────────────────────────
trapz <- function(x, y) sum(diff(x) * (head(y,-1)+tail(y,-1))/2)

normalize <- function(x, y) {
  y <- pmax(y, 0); z <- trapz(x, y)
  if (z > 0) y/z else y
}

forced_sigma <- function(y) max(1.4826 * median(abs(y - median(y))), 1e-4)

smooth_atoms <- function(grid, atoms, weights, h=NULL) {
  weights <- pmax(weights, 0)
  if (sum(weights) <= 0) return(rep(0, length(grid)))
  weights <- weights / sum(weights)
  if (is.null(h)) h <- max(diff(range(grid))/100, 1e-4)
  rowSums(sapply(seq_along(atoms), function(k) weights[k] * dnorm(grid, atoms[k], h)))
}

# ── KWsmooth + bwKW plug-in bandwidth (Koenker & Gu 2017) ─────────────────────
wmedian <- function(x, w) { o<-order(x); xs<-x[o]; ws<-w[o]/sum(w); xs[which(cumsum(ws)>=0.5)[1]] }
# REBayes bwKW: k * sum(|x - weighted-median| * w), floored at minbw (matches REBayes::bwKW).
bw_kw <- function(atoms, weights, k=1, minbw=0.1) {
  w <- pmax(weights, 0); s <- sum(w); if (s <= 0) return(minbw); w <- w/s
  max(k * sum(abs(atoms - wmedian(atoms, w)) * w), minbw)
}
# KWsmooth biweight (k=2) / triweight (k=3) kernel.
kern_bi <- function(d, bw, k=2) { t <- d/bw; ind <- as.numeric(t > -1 & t < 1)
  if (k==3) (1-t^2)^3*ind*35/32 else (1-t^2)^2*ind*15/16 }
# Weighted kernel sum at bandwidth bw; preserves the total input weight (no renorm).
kw_kernel_sum <- function(grid, atoms, weights, bw) {
  w <- pmax(weights, 0)
  rowSums(sapply(seq_along(atoms), function(j) w[j] * kern_bi(grid - atoms[j], bw) / bw))
}
# KWsmooth-style density: bwKW bandwidth, weights normalized to one.
smooth_kw <- function(grid, atoms, weights) {
  w <- pmax(weights, 0); s <- sum(w); if (s <= 0) return(rep(0, length(grid))); w <- w/s
  kw_kernel_sum(grid, atoms, w, bw_kw(atoms, w))
}
# Dispatcher for the atomic-NPMLE fitters: legacy fixed-h vs KWsmooth bwKW.
smooth_prior <- function(grid, atoms, weights, h=NULL) {
  if (BW_MODE == "kw") smooth_kw(grid, atoms, weights)
  else smooth_atoms(grid, atoms, weights, h)
}

# ── Likelihood functions for native posterior computation ─────────────────────
make_lik_fn <- function(lik_name, lik_param, n_trials=NULL) {
  switch(lik_name,
    "Gaussian location" = function(y, th) dnorm(y, th, lik_param),
    "Gaussian scale"    = function(y, th) dnorm(y, lik_param, pmax(th,1e-12)),
    "Gamma rate"        = function(y, th) dgamma(y, shape=lik_param, rate=pmax(th,1e-12)),
    "Gamma shape"       = function(y, th) dgamma(y, shape=pmax(th,1e-12), rate=lik_param),
    "Weibull scale"     = function(y, th) dweibull(y, shape=lik_param, scale=pmax(th,1e-12)),
    "Poisson"           = function(y, th) dpois(y, lambda=pmax(th,1e-12)),
    "Binomial"          = function(y, th) dbinom(y, size=n_trials,
                                                 prob=pmin(pmax(th,1e-12),1-1e-12)),
    stop(paste("Unknown likelihood:", lik_name))
  )
}

# ── Metrics ───────────────────────────────────────────────────────────────────
post_metrics_native_grid <- function(y_obs, theta_true, lik_fn, grid, dens, true_pdf_fn) {
  dens <- normalize(grid, dens)
  dx   <- diff(grid[1:2])
  means <- lo <- hi <- numeric(length(y_obs))
  for (i in seq_along(y_obs)) {
    ll <- lik_fn(y_obs[i], grid); post <- dens * ll; Z <- trapz(grid, post)
    if (Z > 0) {
      post <- post/Z
      means[i] <- trapz(grid, post * grid)
      cdf <- cumsum(post) * dx
      lo[i] <- approx(cdf, grid, 0.025, rule=2)$y
      hi[i] <- approx(cdf, grid, 0.975, rule=2)$y
    } else { means[i] <- NA; lo[i] <- NA; hi[i] <- NA }
  }
  pmse <- mean((means - theta_true)^2, na.rm=TRUE)
  aci  <- mean(hi - lo, na.rm=TRUE)
  cov  <- mean(theta_true >= lo & theta_true <= hi, na.rm=TRUE) * 100
  true_f <- normalize(grid, true_pdf_fn(grid))
  ise    <- trapz(grid, (dens - true_f)^2)
  c(PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov, ISE_prior=ise)
}

post_metrics_gauss <- function(y_obs, theta_true, sigma, grid, dens, true_pdf_fn) {
  post_metrics_native_grid(y_obs, theta_true,
                           function(y, th) dnorm(y, th, sigma),
                           grid, dens, true_pdf_fn)
}

post_metrics_binom_vst <- function(z_obs, p_true, n_trials, z_grid, g_z, true_pdf_fn) {
  sigma <- sqrt(1/(4*n_trials)); p_grid <- sin(z_grid)^2
  g_z   <- normalize(z_grid, g_z); dx <- diff(z_grid[1:2])
  means <- lo <- hi <- numeric(length(z_obs))
  for (i in seq_along(z_obs)) {
    ll <- dnorm(z_obs[i], z_grid, sigma); post <- g_z * ll; Z <- trapz(z_grid, post)
    if (Z > 0) {
      post <- post/Z
      means[i] <- trapz(z_grid, post * p_grid); cdf <- cumsum(post)*dx
      lo[i] <- approx(cdf, p_grid, 0.025, rule=2)$y
      hi[i] <- approx(cdf, p_grid, 0.975, rule=2)$y
    } else { means[i] <- NA; lo[i] <- NA; hi[i] <- NA }
  }
  pmse <- mean((means - p_true)^2, na.rm=TRUE)
  aci  <- mean(hi - lo, na.rm=TRUE)
  cov  <- mean(p_true >= lo & p_true <= hi, na.rm=TRUE) * 100
  p_fine <- seq(1e-4, 1-1e-4, length.out=1500); z_fine <- asin(sqrt(p_fine))
  g_z_i <- approx(z_grid, g_z, z_fine, rule=2)$y
  jac   <- 1/(2*sqrt(p_fine*(1-p_fine)))
  g_p   <- normalize(p_fine, g_z_i * jac)
  ise   <- trapz(p_fine, (g_p - normalize(p_fine, true_pdf_fn(p_fine)))^2)
  c(PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov, ISE_prior=ise)
}

post_metrics_pois_vst <- function(z_obs, lam_true, z_grid, g_z, true_pdf_fn) {
  g_z <- normalize(z_grid, g_z); lam_grid <- pmax((z_grid^2)/4 - 3/8, 0)
  dx <- diff(z_grid[1:2])
  means <- lo <- hi <- numeric(length(z_obs))
  for (i in seq_along(z_obs)) {
    ll <- dnorm(z_obs[i], z_grid, 1); post <- g_z * ll; Z <- trapz(z_grid, post)
    if (Z > 0) {
      post <- post/Z
      means[i] <- trapz(z_grid, post * lam_grid); cdf <- cumsum(post)*dx
      lo[i] <- approx(cdf, lam_grid, 0.025, rule=2)$y
      hi[i] <- approx(cdf, lam_grid, 0.975, rule=2)$y
    } else { means[i] <- NA; lo[i] <- NA; hi[i] <- NA }
  }
  pmse <- mean((means - lam_true)^2, na.rm=TRUE)
  aci  <- mean(hi - lo, na.rm=TRUE)
  cov  <- mean(lam_true >= lo & lam_true <= hi, na.rm=TRUE) * 100
  lam_fine <- seq(0, max(max(lam_grid), max(lam_true)*1.2, 20), length.out=1500)
  z_fine   <- 2*sqrt(lam_fine + 3/8)
  g_z_i    <- approx(z_grid, g_z, z_fine, rule=2)$y
  jac      <- 1/sqrt(pmax(lam_fine + 3/8, 1e-12))
  g_lam    <- normalize(lam_fine, g_z_i * jac)
  ise      <- trapz(lam_fine, (g_lam - normalize(lam_fine, true_pdf_fn(lam_fine)))^2)
  c(PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov, ISE_prior=ise)
}

post_metrics_ebnm <- function(post_mean, post_sd, theta_true, grid, dens, true_pdf_fn,
                              transform_fn=NULL) {
  if (!is.null(transform_fn)) {
    means <- transform_fn(post_mean)
    lo <- pmin(transform_fn(post_mean - 1.96*post_sd),
               transform_fn(post_mean + 1.96*post_sd))
    hi <- pmax(transform_fn(post_mean - 1.96*post_sd),
               transform_fn(post_mean + 1.96*post_sd))
  } else {
    means <- post_mean; lo <- post_mean - 1.96*post_sd; hi <- post_mean + 1.96*post_sd
  }
  pmse <- mean((means - theta_true)^2, na.rm=TRUE)
  aci  <- mean(hi - lo, na.rm=TRUE)
  cov  <- mean(theta_true >= lo & theta_true <= hi, na.rm=TRUE) * 100
  true_f <- normalize(grid, true_pdf_fn(grid))
  ise    <- trapz(grid, (normalize(grid, dens) - true_f)^2)
  c(PostMSE=pmse, AvgCIlen=aci, Coverage_pct=cov, ISE_prior=ise)
}

# ── REBayes wrappers ──────────────────────────────────────────────────────────
run_glmix <- function(y, sigma) {
  v    <- seq(min(y)-6*sigma, max(y)+6*sigma, length.out=300)
  fit  <- GLmix(y, sigma=sigma, v=v)
  grid <- seq(min(v), max(v), length.out=1400)
  h    <- max((max(v)-min(v))/100, 1e-4)
  dens <- smooth_prior(grid, fit$x, fit$y, h)
  list(grid=grid, dens=normalize(grid, dens))
}

run_rebayes_native <- function(y_obs, sc) {
  lik <- sc$true_lik_name; param <- sc$true_lik_param
  tryCatch({
    if (lik == "Gaussian location") {
      return(run_glmix(y_obs, param))
    } else if (lik == "Gaussian scale") {
      # GVmix(y^2, m=1) is dual-ill-posed for single observations per θ — returns
      # status=DUAL_ILLPOSED_CER with all-zero weights. No usable REBayes native
      # dispatch for this scenario; fall back via NULL → GLmix-forced path.
      return(NULL)
    } else if (lik == "Poisson") {
      fit  <- Pmix(y_obs, v=300)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-3, max(max(y_obs)*1.5, 5), length.out=1400)
      list(grid=grid, dens=normalize(grid, smooth_prior(grid, fit$x, fit$y)))
    } else if (lik == "Binomial") {
      fit  <- Bmix(y_obs, k=rep(sc$n_trials, length(y_obs)), v=300)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-4, 1-1e-4, length.out=1400)
      list(grid=grid, dens=normalize(grid, smooth_prior(grid, fit$x, fit$y)))
    } else if (lik == "Gamma rate") {
      fit  <- Gammamix(y_obs, shape=param, v=300)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-4, max(fit$x)*1.5+0.1, length.out=1400)
      list(grid=grid, dens=normalize(grid, smooth_prior(grid, fit$x, fit$y)))
    } else if (lik == "Weibull scale") {
      fit  <- Weibullmix(y_obs, alpha=param, u=300, v=300, lambda=1)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-3, max(fit$x)*1.5+0.1, length.out=1400)
      list(grid=grid, dens=normalize(grid, smooth_prior(grid, fit$x, fit$y)))
    } else {
      NULL  # Gamma shape -> no native solver
    }
  }, error=function(e) { message(sprintf("REBayes native (%s) failed: %s", lik, conditionMessage(e))); NULL })
}

# ── EBNM / deconvolveR (Gaussian-only, unchanged) ────────────────────────────
run_ebnm <- function(y, sigma) {
  res  <- ebnm(x=y, s=rep(sigma, length(y)), prior_family="npmle")
  grid <- seq(min(y)-6*sigma, max(y)+6*sigma, length.out=1400)
  g <- res$fitted_g
  if (!is.null(g) && length(g$pi) > 0) {
    pos    <- which(g$pi > 1e-12)
    active <- intersect(pos, which(g$sd > 1e-8))
    atoms  <- intersect(pos, which(g$sd <= 1e-8))
    # Continuous (non-degenerate) components
    cont_dens <- if (length(active) > 0)
      rowSums(sapply(active, function(k) g$pi[k] * dnorm(grid, g$mean[k], g$sd[k])))
    else numeric(length(grid))
    # NPMLE point-mass components: KDE-smooth (legacy fixed-h, or bwKW in kw mode).
    atom_dens <- if (length(atoms) > 0) {
      if (BW_MODE == "kw") {
        kw_kernel_sum(grid, g$mean[atoms], g$pi[atoms], bw_kw(g$mean[atoms], g$pi[atoms]))
      } else {
        h <- max((max(grid)-min(grid))/100, sigma*0.1, 1e-4)
        rowSums(sapply(atoms, function(k) g$pi[k] * dnorm(grid, g$mean[k], h)))
      }
    } else numeric(length(grid))
    dens <- cont_dens + atom_dens
    if (sum(dens) <= 0) dens <- dnorm(grid, 0, sigma*0.01)
  } else {
    pm <- res$posterior$mean; bw <- max(bw.nrd0(pm), 1e-4)
    dens <- rowMeans(sapply(pm, dnorm, x=grid, sd=bw))
  }
  list(grid=grid, dens=normalize(grid, dens),
       post_mean=res$posterior$mean, post_sd=res$posterior$sd)
}

run_deconvolver <- function(y, sigma) {
  # Gaussian-location (forced) path — z-scores, family="Normal"
  z   <- y/sigma
  tau <- seq(min(z)-5, max(z)+5, length.out=300)
  fit <- deconv(tau=tau, X=z, family="Normal")
  sup <- fit$stats[,"theta"]; den <- pmax(fit$stats[,"g"], 0)
  grid_z  <- seq(min(tau), max(tau), length.out=1400)
  pz      <- approx(sup, den, grid_z, rule=2)$y
  grid_th <- grid_z * sigma
  list(grid=grid_th, dens=normalize(grid_th, pz/sigma))
}

# Native deconvolveR dispatch for the three families it ships:
#   Normal   -> z-scores                   (theta = mean)
#   Poisson  -> raw counts                 (theta = lambda)
#   Binomial -> cbind(n_i, X_i) per row    (theta = p in (0,1))
# Returns NULL if no native family applies (GaussScale, Gamma*, Weibull).
run_deconvolver_native <- function(y_obs, sc) {
  lik <- sc$true_lik_name
  tryCatch({
    if (lik == "Gaussian location") {
      return(run_deconvolver(y_obs, sc$true_lik_param))
    } else if (lik == "Poisson") {
      tau  <- seq(max(min(y_obs), 0) + 1e-3,
                  max(max(y_obs)*1.5, 5), length.out=300)
      fit  <- deconv(tau=tau, X=y_obs, family="Poisson", ignoreZero=FALSE)
      sup  <- fit$stats[,"theta"]; den <- pmax(fit$stats[,"g"], 0)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-3, max(tau), length.out=1400)
      dens <- approx(sup, den, grid, rule=2)$y
      list(grid=grid, dens=normalize(grid, dens))
    } else if (lik == "Binomial") {
      tau  <- seq(1e-4, 1-1e-4, length.out=300)
      X    <- cbind(rep(sc$n_trials, length(y_obs)), y_obs)
      fit  <- deconv(tau=tau, X=X, family="Binomial")
      sup  <- fit$stats[,"theta"]; den <- pmax(fit$stats[,"g"], 0)
      grid <- if (!is.null(sc$theta_grid)) sc$theta_grid
              else seq(1e-4, 1-1e-4, length.out=1400)
      dens <- approx(sup, den, grid, rule=2)$y
      list(grid=grid, dens=normalize(grid, dens))
    } else {
      NULL  # GaussScale, Gamma rate/shape, Weibull scale: not in deconvolveR
    }
  }, error=function(e) {
    message(sprintf("deconvolveR native (%s) failed: %s", lik, conditionMessage(e))); NULL
  })
}

# ── GBnpmle wrapper: dispatches on true likelihood ───────────────────────────
# Retries with progressively smaller learning rate / longer training on NaN/Inf,
# which is the typical divergence mode at extreme parameter regions
# (e.g. GaussScale mu2≥1.6, GammaRate alpha≤5).
run_gbnpmle <- function(y, sc, forced_sigma) {
  dist  <- sc$gb_dist_native; param <- sc$gb_param_native
  l_val <- if (dist %in% c("Gaussian scale", "Weibull scale")) 2L else 100L

  attempts <- list(
    list(lr0=5e-4, num_it=500L),    # default
    list(lr0=5e-5, num_it=1000L),   # 10x smaller lr, 2x iters
    list(lr0=5e-6, num_it=2000L)    # 100x smaller lr, 4x iters
  )
  fit <- NULL
  for (i in seq_along(attempts)) {
    a <- attempts[[i]]
    fit <- tryCatch(
      GB_NPMLE(Y=y, distribution=dist, param=param, n=length(y),
               S=100, hidden_size=300, num_it=a$num_it, l=l_val,
               M=50, q=100, N=50, lr0=a$lr0, verb=0,
               tol=0.005, gpu_ind=GPU_IND),
      error=function(e) {
        if (i == length(attempts))
          message(sprintf("GBnpmle (%s) failed after %d retries: %s",
                          dist, length(attempts), conditionMessage(e)))
        NULL
      }
    )
    if (!is.null(fit)) {
      if (i > 1) message(sprintf("  GBnpmle (%s) succeeded on retry %d (lr0=%g)",
                                  dist, i-1, a$lr0))
      break
    }
  }

  if (!is.null(fit)) {
    Code_samp <- paste(system.file(package="GBnpmle"), "GB_NPMLE_Sampling.py", sep="/")
    reticulate::source_python(Code_samp)
    samp_out <- tryCatch(GB_NPMLE_Sampling(fit$GBnpmle_obj, Boot_size=5000L), error=function(e) NULL)
    if (!is.null(samp_out)) {
      theta_samp <- as.numeric(samp_out[[1]][[1]])
      if (!any(is.nan(theta_samp)) && !any(is.infinite(theta_samp)))
        return(list(type="samples", theta_samples=theta_samp))
    }
  }
  # Fallback: GLmix on whatever data they pass in
  glmix <- tryCatch(run_glmix(y, forced_sigma), error=function(e) NULL)
  if (!is.null(glmix)) return(list(type="glmix", grid=glmix$grid, dens=glmix$dens))
  NULL
}

# ── Scenarios (mirrors run_baselines.R; adds true_lik_* and gb_dist_native) ──
make_scenarios <- function(N) {
  scenarios <- list()
  push <- function(s) { scenarios[[length(scenarios)+1]] <<- s; invisible() }

  for (mu0 in c(0.0,0.5,1.0,1.5,2.0,2.5,3.0,4.0)) {
    local({ m <- mu0; push(list(
      name="GaussLoc_Separation", param="mu0", val=m,
      gen=function(rng){ set.seed(rng); comp<-rbinom(N,1,0.5)
        theta<-rnorm(N,ifelse(comp==0,-m,m),1); y<-rnorm(N,theta,1)
        list(theta=theta,y=y,z=y) },
      true_lik_name="Gaussian location", true_lik_param=1.0, n_trials=NULL,
      true_pdf=function(x) 0.5*dnorm(x,-m,1)+0.5*dnorm(x,m,1),
      metric="standard", is_vst=FALSE,
      gb_dist_native="Gaussian location", gb_param_native=1.0))
    })
  }
  for (mu2 in c(0.0,0.4,0.8,1.2,1.6,2.0)) {
    local({ m <- mu2; push(list(
      name="GaussScale_Separation", param="mu2", val=m,
      gen=function(rng){ set.seed(rng); comp<-rbinom(N,1,0.3)
        theta<-exp(rnorm(N,ifelse(comp==0,0,m),0.3)); y<-rnorm(N,0,theta)
        list(theta=theta,y=y,z=y) },
      true_lik_name="Gaussian scale", true_lik_param=0.0, n_trials=NULL,
      true_pdf=function(x) 0.7*dlnorm(x,0,0.3)+0.3*dlnorm(x,m,0.3),
      metric="standard", is_vst=FALSE,
      gb_dist_native="Gaussian scale", gb_param_native=0.0))
    })
  }
  sigma_binom <- sqrt(1/(4*20))
  for (alpha in c(2,5,8,10,12,15,18)) {
    local({ a <- alpha; sv <- sigma_binom; push(list(
      name="BinomialVST_Skew", param="alpha", val=a,
      gen=function(rng){ set.seed(rng); p<-rbeta(N,a,20-a); y<-rbinom(N,20,p)
        z<-asin(sqrt((y+3/8)/(20+3/4))); list(theta=p,y=y,z=z) },
      true_lik_name="Binomial", true_lik_param=20, n_trials=20,
      vst_sigma=sv,
      true_pdf=function(x) dbeta(x,a,20-a),
      metric="binom",  # native binomial metric; VST only for forced-Gaussian baselines
      is_vst=TRUE,
      gb_dist_native="Binomial", gb_param_native=20.0,
      theta_grid=seq(1e-4, 1-1e-4, length.out=1400)))
    })
  }
  for (mu2 in c(0.0,0.5,1.0,1.5,2.0,2.5)) {
    local({ m <- mu2; push(list(
      name="PoissonVST_Separation", param="mu2", val=m,
      gen=function(rng){ set.seed(rng); comp<-rbinom(N,1,0.4)
        lam<-exp(rnorm(N,ifelse(comp==0,0,m),0.4)); y<-rpois(N,lam)
        z<-2*sqrt(y+3/8); list(theta=lam,y=y,z=z) },
      true_lik_name="Poisson", true_lik_param=NULL, n_trials=NULL,
      vst_sigma=1.0,
      true_pdf=function(x) 0.6*dlnorm(x,0,0.4)+0.4*dlnorm(x,m,0.4),
      metric="poisson", is_vst=TRUE,
      gb_dist_native="Poisson", gb_param_native=1.0))
    })
  }
  for (alpha in c(2,5,8,10,12,15,18)) {
    local({ a <- alpha; push(list(
      name="GammaRate_Skew", param="alpha", val=a,
      gen=function(rng){ set.seed(rng); theta<-rbeta(N,a,20-a)
        y<-rgamma(N,shape=10,rate=theta); list(theta=theta,y=y,z=y) },
      true_lik_name="Gamma rate", true_lik_param=10.0, n_trials=NULL,
      true_pdf=function(x) dbeta(x,a,20-a),
      metric="standard", is_vst=FALSE,
      gb_dist_native="Gamma rate", gb_param_native=10.0,
      theta_grid=seq(1e-4, 1-1e-4, length.out=1400)))
    })
  }
  for (mu2 in c(-0.5,0.0,0.5,1.0,1.5,2.0)) {
    local({ m <- mu2; push(list(
      name="GammaShape_Separation", param="mu2", val=m,
      gen=function(rng){ set.seed(rng); comp<-rbinom(N,1,0.5)
        theta<-exp(rnorm(N,ifelse(comp==0,-0.5,m),0.3)); y<-rgamma(N,shape=theta,rate=1)
        list(theta=theta,y=y,z=y) },
      true_lik_name="Gamma shape", true_lik_param=1.0, n_trials=NULL,
      true_pdf=function(x) 0.5*dlnorm(x,-0.5,0.3)+0.5*dlnorm(x,m,0.3),
      metric="standard", is_vst=FALSE,
      gb_dist_native="Gamma shape", gb_param_native=1.0))
    })
  }
  for (alpha in c(1.5,2.0,2.5,3.0,4.0,5.0)) {
    local({ a <- alpha; push(list(
      name="WeibullScale_Skew", param="alpha", val=a,
      gen=function(rng){ set.seed(rng); theta<-rgamma(N,shape=a,scale=0.5)
        y<-theta*rweibull(N,shape=1.5,scale=1); list(theta=theta,y=y,z=y) },
      true_lik_name="Weibull scale", true_lik_param=1.5, n_trials=NULL,
      true_pdf=function(x) dgamma(x,shape=a,scale=0.5),
      metric="standard", is_vst=FALSE,
      gb_dist_native="Weibull scale", gb_param_native=1.5))
    })
  }
  scenarios
}

# ── Load/init results ────────────────────────────────────────────────────────
if (file.exists(OUT_CSV)) {
  res_df <- read.csv(OUT_CSV, stringsAsFactors=FALSE)
  done   <- with(res_df, paste(scenario, sweep_val, seed, method, sep="|"))
  cat(sprintf("Loaded %d completed rows.\n", nrow(res_df)))
} else {
  res_df <- data.frame(); done <- character(0)
}

write_csv <- function(df, path) {
  tmp <- paste0(path, ".tmp"); write.csv(df, tmp, row.names=FALSE, quote=TRUE)
  file.rename(tmp, path)
}

# ── Main loop ────────────────────────────────────────────────────────────────
N <- 1000
scenarios <- make_scenarios(N)
# METHODS env lets a kw-mode re-run target only the bwKW-affected methods
# (rebayes, ebnm); deconvolveR / gbnpmle are unaffected, so their old rows stand.
methods   <- strsplit(Sys.getenv("METHODS", "rebayes,ebnm,deconvolver,gbnpmle"), ",")[[1]]
methods   <- trimws(methods)

# Metric dispatcher for native rebayes / native gbnpmle: theta-scale grid
metric_native <- function(sc, y_obs, theta_true, grid, dens) {
  lik_fn <- make_lik_fn(sc$true_lik_name, sc$true_lik_param, sc$n_trials)
  post_metrics_native_grid(y_obs, theta_true, lik_fn, grid, dens, sc$true_pdf)
}

# Metric dispatcher for forced-Gaussian methods on VST data
metric_gauss_forced <- function(sc, y_obs, z_train, theta_true, fsig, grid, dens) {
  if (sc$metric == "binom" || sc$metric == "binom_vst") {
    post_metrics_binom_vst(z_train, theta_true, sc$n_trials, grid, dens, sc$true_pdf)
  } else if (sc$metric == "poisson" || sc$metric == "pois_vst") {
    post_metrics_pois_vst(z_train, theta_true, grid, dens, sc$true_pdf)
  } else {
    post_metrics_gauss(y_obs, theta_true, fsig, grid, dens, sc$true_pdf)
  }
}

for (sc in scenarios) {
  for (seed in 0:(N_SEEDS-1)) {
    dat <- sc$gen(seed); y_obs <- dat$y; z_train <- dat$z; theta_true <- dat$theta
    obs_for_gauss <- if (sc$is_vst) z_train else y_obs
    fsig <- forced_sigma(obs_for_gauss)

    for (meth in methods) {
      key <- paste(sc$name, sc$val, seed, meth, sep="|")
      if (key %in% done) next

      cat(sprintf("[%s | %s=%s | seed=%d | %s] ... ",
                  sc$name, sc$param, sc$val, seed, meth))
      t0 <- proc.time()["elapsed"]
      data_mode <- NA_character_

      result <- tryCatch({
        if (meth == "rebayes") {
          fit <- run_rebayes_native(y_obs, sc)
          if (!is.null(fit)) {
            data_mode <<- "native"
            metric_native(sc, y_obs, theta_true, fit$grid, fit$dens)
          } else {
            data_mode <<- "gaussian_forced"
            g <- run_glmix(obs_for_gauss, fsig)
            metric_gauss_forced(sc, y_obs, z_train, theta_true, fsig, g$grid, g$dens)
          }

        } else if (meth == "ebnm") {
          data_mode <<- if (sc$true_lik_name == "Gaussian location") "native" else "gaussian_forced"
          # Use the *known* noise sigma when available; MAD only as last resort.
          # MAD(y) is the marginal spread (signal + noise) and over-estimates σ
          # whenever the prior has non-trivial spread — that destroys ebnm.
          ebnm_sigma <- if (sc$true_lik_name == "Gaussian location") sc$true_lik_param
                        else if (isTRUE(sc$is_vst))                    sc$vst_sigma
                        else                                            fsig
          fit <- run_ebnm(obs_for_gauss, ebnm_sigma)
          if (sc$metric == "binom" || sc$metric == "binom_vst") {
            post_metrics_ebnm(fit$post_mean, fit$post_sd, theta_true,
                              fit$grid, fit$dens, sc$true_pdf,
                              transform_fn=function(z) sin(pmax(pmin(z, pi/2), 0))^2)
          } else if (sc$metric == "poisson" || sc$metric == "pois_vst") {
            post_metrics_ebnm(fit$post_mean, fit$post_sd, theta_true,
                              fit$grid, fit$dens, sc$true_pdf,
                              transform_fn=function(z) pmax((z^2)/4 - 3/8, 0))
          } else {
            post_metrics_ebnm(fit$post_mean, fit$post_sd, theta_true,
                              fit$grid, fit$dens, sc$true_pdf)
          }

        } else if (meth == "deconvolver") {
          fit <- run_deconvolver_native(y_obs, sc)
          if (!is.null(fit)) {
            data_mode <<- "native"
            metric_native(sc, y_obs, theta_true, fit$grid, fit$dens)
          } else {
            data_mode <<- "gaussian_forced"
            fit <- run_deconvolver(obs_for_gauss, fsig)
            metric_gauss_forced(sc, y_obs, z_train, theta_true, fsig, fit$grid, fit$dens)
          }

        } else if (meth == "gbnpmle") {
          fit <- run_gbnpmle(y_obs, sc, fsig)
          if (is.null(fit)) stop("GBnpmle failed (both native + fallback)")

          if (fit$type == "samples") {
            data_mode <<- "native"
            samps <- fit$theta_samples
            grid  <- if (!is.null(sc$theta_grid)) sc$theta_grid
                     else {
                       r <- range(samps)
                       seq(max(r[1]-0.1*diff(r), 1e-8), r[2]+0.1*diff(r), length.out=1400)
                     }
            bw   <- max(bw.nrd0(samps), 1e-4)
            dens <- normalize(grid, rowMeans(sapply(samps, dnorm, x=grid, sd=bw)))
            metric_native(sc, y_obs, theta_true, grid, dens)
          } else {
            # GLmix fallback: GBnpmle native failed
            data_mode <<- "gaussian_forced"
            metric_gauss_forced(sc, y_obs, z_train, theta_true, fsig, fit$grid, fit$dens)
          }
        }

      }, error=function(e) {
        message(sprintf(" FAILED: %s", conditionMessage(e)))
        data_mode <<- "failed"
        c(PostMSE=NA, AvgCIlen=NA, Coverage_pct=NA, ISE_prior=NA)
      })

      elapsed <- proc.time()["elapsed"] - t0
      cat(sprintf("%.1fs [%s]\n", elapsed, data_mode))

      row <- data.frame(
        scenario=sc$name, sweep_param=sc$param, sweep_val=sc$val,
        seed=seed, method=meth, data_mode=data_mode,
        PostMSE=result["PostMSE"], AvgCIlen=result["AvgCIlen"],
        Coverage_pct=result["Coverage_pct"], ISE_prior=result["ISE_prior"],
        fit_seconds=elapsed, stringsAsFactors=FALSE)
      res_df <- if (nrow(res_df)==0) row else rbind(res_df, row)
      write_csv(res_df, OUT_CSV)
      done <- c(done, key)
    }
  }
}

cat(sprintf("\nDone. %d rows saved to %s\n", nrow(res_df), OUT_CSV))
