"""
IPM-EB core estimation: prior density and posterior inference for 1D latent θ.

Two execution paths:
  PyTorch (device='cpu'/'cuda'): exact autograd Jacobian via scipy L-BFGS-B.
  NumPy  (device=None)         : scipy L-BFGS-B with finite-difference Jacobian.

Adaptive knots: jointly optimize B-spline coefficients and interior knot
positions; knots cluster near high-density regions, eliminating the need for
jitter in discrete likelihoods.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pool, get_context
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize, Bounds, LinearConstraint

from ._bspline import (
    KnotSpec,
    bspline_basis_torch,
    eval_cdf,
    eval_density,
    initial_coef,
    knots_from_v,
    make_knots,
    sample_icdf,
    select_bandwidth,
    t_full_from_inner,
)
from ._distances import (mmd_rbf, mmd_rbf_torch, wasserstein1, wasserstein1_torch,
                         mmd_discrete_torch, wasserstein1_discrete_torch)
from ._samplers import (REPARAMETERIZABLE, DISCRETE_FAMILIES,
                        discrete_support, loglik_matrix_torch,
                        loglik_on_grid, sample_numpy, sample_torch)

__all__ = [
    "PriorEstimate",
    "PosteriorEstimate",
    "estimate_prior",
    "estimate_posterior",
]

_DTYPE = np.float64


# ── Shared density helpers ─────────────────────────────────────────────────────

def _normalize(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    area = np.trapz(f, x, axis=-1)
    area = np.where(area > 0, area, 1e-16)
    return f / area[..., None] if f.ndim > 1 else f / float(area)


def _summaries(x: np.ndarray, f: np.ndarray, cl: float) -> Dict[str, Any]:
    """Compute mean, median, MAP, credible interval for density f on grid x.
    f may be 1D (single posterior) or 2D (n_obs, grid)."""
    if f.ndim == 1:
        dx = np.diff(x)
        cdf = np.zeros_like(f)
        cdf[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * dx)
        cdf /= max(float(cdf[-1]), 1e-16)
        mean = float(np.trapz(x * f, x))
        alpha = (1 - cl) / 2
        return dict(
            mean=mean,
            median=float(x[np.searchsorted(cdf, 0.5)]),
            map=float(x[np.argmax(f)]),
            ci_low=float(x[np.searchsorted(cdf, alpha)]),
            ci_high=float(x[np.searchsorted(cdf, 1 - alpha)]),
        )
    # batched
    n = f.shape[0]
    dx = np.diff(x)
    cdf = np.zeros_like(f)
    cdf[:, 1:] = np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * dx[None, :], axis=1)
    cdf /= np.where(cdf[:, -1:] > 0, cdf[:, -1:], 1.0)
    mean = np.trapz(x[None, :] * f, x, axis=1)
    alpha = (1 - cl) / 2
    def _q(i, q):
        return float(x[np.searchsorted(cdf[i], q)])
    return dict(
        mean=mean,
        median=np.array([_q(i, 0.5) for i in range(n)]),
        map=x[np.argmax(f, axis=1)],
        ci_low=np.array([_q(i, alpha) for i in range(n)]),
        ci_high=np.array([_q(i, 1 - alpha) for i in range(n)]),
    )


# ── Result containers ──────────────────────────────────────────────────────────

class PriorEstimate:
    """
    Estimated nonparametric prior π̂(θ) represented as a B-spline density.

    For fixed knots, coef_per_repeat stores all repeat coefficients (used to
    diagnose convergence). For adaptive knots, _repeats_data stores
    (c_free, t_full, obj_val) triples from all repeats.
    """

    def __init__(
        self,
        spec: KnotSpec,
        t_full: np.ndarray,
        c_free: np.ndarray,
        grid: np.ndarray,
        density: np.ndarray,
        degree: int,
        latent_name: str,
        adaptive_knots: bool,
        objective_value: float,
        _repeats_data: list,
    ):
        self.spec = spec
        self.t_full = t_full
        self.c_free = c_free
        self.grid = grid
        self.density = density
        self.degree = degree
        self.latent_name = latent_name
        self.adaptive_knots = adaptive_knots
        self.objective_value = objective_value
        self._repeats_data = _repeats_data

    def evaluate(self, x: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Re-evaluate the density at new grid points."""
        if x is None:
            return self.grid, self.density
        x = np.asarray(x, float)
        dens = eval_density(x, self.t_full, self.degree, self.c_free)
        return x, dens

    def save(self, path: str) -> None:
        """Persist the fitted B-spline (knots + coefficients + grid) to a .npz file.
        Re-evaluating from this is instant vs the multi-minute optimization."""
        np.savez(
            path,
            t_full=self.t_full,
            c_free=self.c_free,
            grid=self.grid,
            density=self.density,
            t_open=self.spec.t_open,
            domain=np.asarray(self.spec.domain, float),
            degree=np.int32(self.degree),
            adaptive_knots=np.bool_(self.adaptive_knots),
            objective_value=np.float64(self.objective_value),
            latent_name=str(self.latent_name),
        )

    @classmethod
    def load(cls, path: str) -> "PriorEstimate":
        """Reconstruct a PriorEstimate from a file written via .save().
        The loaded object can immediately call .evaluate(x) on any new grid."""
        d = np.load(path, allow_pickle=False)
        t_open = d["t_open"]; t_full = d["t_full"]
        degree = int(d["degree"])
        domain = tuple(d["domain"].tolist())
        n_free = len(t_open) - degree - 1
        A = np.array([t_open[i + degree + 1] - t_open[i] for i in range(n_free)], float)
        lincon = LinearConstraint(A[None, :], lb=np.array([float(degree + 1)]),
                                  ub=np.array([float(degree + 1)]))
        bounds = Bounds(lb=np.zeros(n_free), ub=np.full(n_free, np.inf))
        spec = KnotSpec(t_open=t_open, t_full=t_full, k=degree, n_free=n_free,
                        A=A, domain=domain, lincon=lincon, bounds=bounds)
        return cls(
            spec=spec, t_full=t_full, c_free=d["c_free"],
            grid=d["grid"], density=d["density"], degree=degree,
            latent_name=str(d["latent_name"]),
            adaptive_knots=bool(d["adaptive_knots"]),
            objective_value=float(d["objective_value"]),
            _repeats_data=[],
        )

    def plot(
        self,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        save_path: Optional[str] = None,
        label: Optional[str] = None,
        linewidth: float = 2.0,
        **kwargs,
    ) -> plt.Axes:
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(self.grid, self.density, lw=linewidth,
                label=label or "Estimated prior", **kwargs)
        ax.set_xlabel(self.latent_name)
        ax.set_ylabel("density")
        tag = "adaptive knots" if self.adaptive_knots else f"n_knots={len(self.spec.t_open)}"
        ax.set_title(f"IPM-EB prior (degree={self.degree}, {tag})")
        if label:
            ax.legend()
        if save_path:
            plt.tight_layout(); plt.savefig(save_path, dpi=150)
        if show:
            plt.tight_layout(); plt.show()
        return ax

    def posterior_for(
        self,
        y: float,
        likelihood: str,
        likelihood_params: Optional[Dict[str, Any]] = None,
        credible_level: float = 0.95,
    ) -> "PosteriorEstimate":
        """Convenience: compute posterior for a single observation."""
        return estimate_posterior(
            self,
            np.array([y]),
            likelihood,
            likelihood_params,
            mode="per_observation",
            credible_level=credible_level,
        )


class PosteriorEstimate:
    """
    Posterior distribution(s) p(θ | y) under the empirical Bayes prior.

    mode='per_observation': post_density has shape (n_obs, grid_size).
    mode='pooled'         : post_density has shape (grid_size,).
    """

    def __init__(
        self,
        prior: PriorEstimate,
        y: np.ndarray,
        mode: str,
        grid: np.ndarray,
        prior_density: np.ndarray,
        post_density: np.ndarray,
        credible_level: float,
        summaries: Dict[str, Any],
    ):
        self.prior = prior
        self.y = np.asarray(y, float).ravel()
        self.mode = mode
        self.grid = grid
        self.prior_density = prior_density
        self.post_density = post_density
        self.credible_level = credible_level
        self.summaries = summaries

    def plot(
        self,
        i: Optional[int] = None,
        show: bool = True,
        save_path: Optional[str] = None,
        linewidth: float = 2.0,
    ) -> plt.Axes:
        _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(self.grid, self.prior_density, lw=1.5, alpha=0.7, label="Prior")
        if self.mode == "pooled":
            ax.plot(self.grid, self.post_density, lw=linewidth, label="Posterior (pooled)")
        else:
            if i is None:
                raise ValueError("Provide i=<index> for per_observation mode.")
            ax.plot(self.grid, self.post_density[i], lw=linewidth,
                    label=f"Posterior (y[{i}]={self.y[i]:.3g})")
        ax.set_xlabel(self.prior.latent_name)
        ax.set_ylabel("density")
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()
        return ax

    def plot_many(
        self,
        idx: Optional[List[int]] = None,
        max_plots: int = 12,
        cols: int = 3,
        credible: bool = True,
        show_prior: bool = True,
        markers: Tuple[str, ...] = (),
        ci_alpha: float = 0.20,
        figsize: Tuple[int, int] = (12, 8),
        linewidth: float = 2.0,
        show: bool = True,
        save_path: Optional[str] = None,
    ) -> Tuple[plt.Figure, np.ndarray]:
        if self.mode != "per_observation":
            raise ValueError("plot_many requires mode='per_observation'.")
        n_obs = self.post_density.shape[0]
        idx = list(range(min(max_plots, n_obs))) if idx is None else list(idx)[:max_plots]
        rows = int(np.ceil(len(idx) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = np.asarray(axes).ravel()
        sums = {k: np.asarray(v) for k, v in self.summaries.items()}
        x = self.grid
        cl = self.credible_level

        for ax, i in zip(axes, idx):
            f = self.post_density[i]
            ax.plot(x, f, lw=linewidth, label=f"y[{i}]={self.y[i]:.3g}")
            if show_prior:
                ax.plot(x, self.prior_density, lw=1.0, alpha=0.55, label="Prior")
            if credible and "ci_low" in sums and "ci_high" in sums:
                lo, hi = float(sums["ci_low"][i]), float(sums["ci_high"][i])
                mask = (x >= lo) & (x <= hi)
                if mask.any():
                    ax.fill_between(x, 0, f, where=mask, alpha=ci_alpha,
                                    label=f"{int(cl*100)}% CI")
            for name in markers:
                if name in sums:
                    ax.axvline(float(sums[name][i]), lw=1.2, ls="--", label=name)
            ax.set_xlabel(self.prior.latent_name)
            ax.legend(fontsize=7)
            ax.set_title(f"Posterior y[{i}]")

        for j in range(len(idx), rows * cols):
            axes[j].axis("off")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()
        return fig, axes

    def summaries_dataframe(self):
        """Return a pandas DataFrame of per-observation posterior summaries."""
        import pandas as pd
        d = {"y": self.y}
        for k, v in self.summaries.items():
            d[k] = np.asarray(v).ravel()
        d["credible_level"] = np.full(len(self.y), self.credible_level)
        return pd.DataFrame(d)


# ── Optimization internals ─────────────────────────────────────────────────────

def _limit_threads():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")


def _softplus_np(u: np.ndarray) -> np.ndarray:
    """Numerically stable softplus: log(1 + exp(u))."""
    return np.where(u > 20, u, np.log1p(np.exp(np.minimum(u, 20))))


def _softplus_inv_np(c: np.ndarray) -> np.ndarray:
    """Inverse softplus: log(exp(c) - 1), safe for c > 0."""
    c = np.maximum(c, 1e-6)
    return np.where(c > 20, c, np.log(np.expm1(np.minimum(c, 20))))


def _density_cdf_torch(params_t, x_t, spec, n_free, k, adaptive_knots, domain, n_inner, B_free_fixed):
    """Build density and CDF tensors from parameter vector, differentiable throughout."""
    import torch
    import torch.nn.functional as F

    if adaptive_knots:
        u_t = params_t[:n_free]
        v_t = params_t[n_free:]
        t_inner = knots_from_v(v_t, domain, n_inner)
        t_full_t = t_full_from_inner(t_inner, domain, k, params_t.dtype, params_t.device)
        B_t = bspline_basis_torch(x_t, t_full_t, k)
        B_free = B_t[:, k + 1: k + 1 + n_free]
    else:
        u_t = params_t
        B_free = B_free_fixed  # precomputed constant

    c_t = F.softplus(u_t)                                         # (n_free,), non-negative
    dens_t = torch.clamp(B_free @ c_t, min=0.0)                   # (G,)
    dx = x_t[1:] - x_t[:-1]
    area = torch.clamp((0.5 * (dens_t[1:] + dens_t[:-1]) * dx).sum(), min=1e-16)
    dens_norm = dens_t / area

    cdf_t = torch.zeros_like(dens_norm)
    cdf_t[1:] = torch.cumsum(0.5 * (dens_norm[1:] + dens_norm[:-1]) * dx, dim=0)
    cdf_t = cdf_t / torch.clamp(cdf_t[-1], min=1e-16)
    return dens_norm, cdf_t


def _sample_theta_torch(x_t, cdf_t, u_crn_t):
    """Differentiable inverse-CDF sampling. Gradient flows through cdf values."""
    import torch
    G = x_t.shape[0]
    idx = torch.clamp(
        torch.searchsorted(cdf_t.detach(), u_crn_t, right=True), 1, G - 1
    )
    x0, x1 = x_t[idx - 1], x_t[idx]
    c0, c1 = cdf_t[idx - 1], cdf_t[idx]
    denom = c1 - c0
    safe_d = torch.where(denom > 0, denom, torch.ones_like(denom))
    w = torch.where(denom > 0, (u_crn_t - c0) / safe_d, torch.zeros_like(u_crn_t))
    return x0 + w * (x1 - x0)


def _run_repeat(
    r: int,
    y_obs: np.ndarray,
    spec: KnotSpec,
    *,
    objective: str,
    mmd_samples: int,
    gamma: Optional[float],
    adaptive_knots: bool,
    base_seed: Optional[int],
    device: Optional[str],
    likelihood: str,
    like_params: Dict[str, Any],
    n_batches: int,
    use_autograd: bool,
) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
    """
    One optimization repeat. Returns (obj_val, c_free, t_inner_or_None).

    Two backends:
      PyTorch (use_autograd=True, device!= None): exact Jacobian via autograd.
      NumPy   (use_autograd=False or device=None): scipy FD Jacobian.
    """
    _limit_threads()

    seed = (0 if base_seed is None else int(base_seed)) + 7919 * int(r)
    rng = np.random.default_rng(seed)

    k = spec.k
    n_free = spec.n_free
    domain = spec.domain
    n_inner = len(spec.t_open) - 2  # interior knots

    # Fixed uniforms for inverse-CDF (CRN: same theta across obj calls)
    u_crn = rng.uniform(size=mmd_samples)

    # For discrete likelihoods, use marginal PMF matching instead of simulation.
    # Tiny prior perturbations don't change integer-rounded y_sim → FD gradient = 0.
    # Marginal PMF matching computes P(y=k|g) = ∫ p(y=k|θ) g(θ) dθ analytically,
    # giving exact autograd gradients and eliminating the need for simulation entirely.
    fam_lower = likelihood.lower().strip()
    is_discrete = fam_lower in DISCRETE_FAMILIES
    if is_discrete:
        use_autograd = True   # marginal PMF is fully differentiable even for discrete

    # ── PyTorch backend ────────────────────────────────────────────────────────
    if use_autograd and device is not None:
        try:
            import torch
        except ImportError:
            use_autograd = False

    if use_autograd and device is not None:
        import torch
        import torch.nn.functional as F

        torch_dev = device if device != "cpu" else "cpu"
        dtype = torch.float64

        try:
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        except Exception:
            pass

        x_t = torch.tensor(
            np.linspace(domain[0], domain[1], 1000), dtype=dtype, device=torch_dev
        )
        y_obs_t = torch.as_tensor(y_obs, dtype=dtype, device=torch_dev)
        u_crn_t = torch.as_tensor(u_crn, dtype=dtype, device=torch_dev)

        # Precompute fixed-knot basis once (ignored for adaptive knots)
        B_free_fixed = None
        if not adaptive_knots:
            t_full_np = spec.t_full
            t_full_t = torch.as_tensor(t_full_np, dtype=dtype, device=torch_dev)
            B_full = bspline_basis_torch(x_t, t_full_t, k)
            B_free_fixed = B_full[:, k + 1: k + 1 + n_free].detach()

        # ── Marginal PMF matching (discrete likelihoods only) ──────────────────
        # Replaces the simulate-then-compare objective entirely.
        # pmf_obs: observed empirical frequency vector (K,)
        # L_fixed:  likelihood matrix (G, K), precomputed for fixed knots
        if is_discrete:
            support_np = discrete_support(fam_lower, y_obs, like_params)
            pmf_obs_np = np.bincount(
                y_obs.astype(int), minlength=len(support_np)
            ).astype(float)
            pmf_obs_np /= max(pmf_obs_np.sum(), 1e-16)
            pmf_obs_t = torch.as_tensor(pmf_obs_np, dtype=dtype, device=torch_dev)
            support_t = torch.as_tensor(support_np, dtype=dtype, device=torch_dev)
            dx_t = (x_t[1] - x_t[0])

            # Precompute likelihood matrix once for fixed knots
            L_fixed = None
            if not adaptive_knots:
                L_fixed = loglik_matrix_torch(fam_lower, support_np, x_t.detach(), like_params)
                # Normalise each column so it's a proper conditional PMF over support
                # (needed only if L has rows that don't sum to 1, e.g. truncated Poisson)

            def _marginal_pmf_loss(dens_norm_t, L_mat):
                """Compute IPM between marginal PMF under current prior and observed PMF."""
                pmf_sim = (L_mat * dens_norm_t[:, None]).sum(dim=0) * dx_t  # (K,)
                pmf_sim = pmf_sim / torch.clamp(pmf_sim.sum(), min=1e-16)
                if objective == "mmd":
                    return mmd_discrete_torch(pmf_sim, pmf_obs_t, gamma=gamma)
                else:
                    return wasserstein1_discrete_torch(pmf_sim, pmf_obs_t)

        def _build_loss(params_t, x_eval, B_free_fixed_):
            """Forward pass: density → IPM loss.

            Discrete families: marginal PMF matching (no simulation needed).
            Continuous families: simulate θ → y_sim → IPM(y_sim, y_obs).
            """
            dens_t, cdf_t = _density_cdf_torch(
                params_t, x_eval, spec, n_free, k,
                adaptive_knots, domain, n_inner, B_free_fixed_,
            )

            if is_discrete:
                # Recompute likelihood matrix from current knots (adaptive) or use cached (fixed)
                if adaptive_knots:
                    L_mat = loglik_matrix_torch(fam_lower, support_np, x_eval.detach(), like_params)
                else:
                    L_mat = L_fixed
                return _marginal_pmf_loss(dens_t, L_mat)

            # Continuous path: simulate and compare
            losses = []
            for b in range(max(1, n_batches)):
                seed_b = seed + 10007 * b
                theta_t = _sample_theta_torch(x_eval, cdf_t, u_crn_t)
                with torch.random.fork_rng(
                    devices=[torch_dev] if torch_dev == "cuda" else []
                ):
                    torch.manual_seed(seed_b)
                    y_sim_t = sample_torch(likelihood, theta_t, like_params)
                if objective == "mmd":
                    losses.append(mmd_rbf_torch(y_sim_t, y_obs_t, gamma=gamma))
                else:
                    losses.append(wasserstein1_torch(y_sim_t, y_obs_t))
            return torch.stack(losses).mean()

        # ── Fixed knots: trust-constr with exact normalization constraint ────────
        # Parameters are the raw B-spline coefficients c >= 0 with A@c = k+1.
        # trust-constr enforces the constraint at every step, keeping the density
        # exactly normalized — the same approach as BMEB, which is much more
        # stable than softplus + normalization inside the objective for this case.
        if not adaptive_knots:
            c_init = initial_coef(spec)
            params0 = c_init.copy()

            def obj_and_grad_fixed(params_np: np.ndarray):
                params_t = torch.tensor(
                    params_np, dtype=dtype, device=torch_dev, requires_grad=True
                )
                # Direct clamping; bounds in trust-constr keep params >= 0
                # so this is effectively identity in the feasible region
                c_t_override = torch.clamp(params_t, min=1e-16)
                # Temporarily redirect _density_cdf_torch via a thin wrapper
                # that injects c_t_override instead of softplus(params_t)
                dens_t = torch.clamp(B_free_fixed @ c_t_override, min=0.0)
                dx = x_t[1:] - x_t[:-1]
                area = torch.clamp(
                    (0.5 * (dens_t[1:] + dens_t[:-1]) * dx).sum(), min=1e-16
                )
                dens_norm = dens_t / area
                cdf_t = torch.zeros_like(dens_norm)
                cdf_t[1:] = torch.cumsum(
                    0.5 * (dens_norm[1:] + dens_norm[:-1]) * dx, dim=0
                )
                cdf_t = cdf_t / torch.clamp(cdf_t[-1], min=1e-16)

                if is_discrete:
                    loss = _marginal_pmf_loss(dens_norm, L_fixed)
                else:
                    losses = []
                    for b in range(max(1, n_batches)):
                        seed_b = seed + 10007 * b
                        theta_t = _sample_theta_torch(x_t, cdf_t, u_crn_t)
                        with torch.random.fork_rng(
                            devices=[torch_dev] if torch_dev == "cuda" else []
                        ):
                            torch.manual_seed(seed_b)
                            y_sim_t = sample_torch(likelihood, theta_t, like_params)
                        if objective == "mmd":
                            losses.append(mmd_rbf_torch(y_sim_t, y_obs_t, gamma=gamma))
                        else:
                            losses.append(wasserstein1_torch(y_sim_t, y_obs_t))
                    loss = torch.stack(losses).mean()

                loss.backward()
                grad = params_t.grad.detach().cpu().numpy().copy()
                return float(loss.item()), grad

            res = minimize(
                obj_and_grad_fixed, params0,
                method="trust-constr", jac=True,
                constraints=[spec.lincon], bounds=spec.bounds,
                options={"maxiter": 300, "verbose": 0, "initial_tr_radius": 1.0},
            )
            params_out = res.x
            obj_val = float(res.fun)
            c_free = np.maximum(params_out, 0.0)
            t_inner = None

        # ── Adaptive knots: L-BFGS-B with softplus + normalization inside obj ───
        # The normalization constraint changes at each step (A depends on knots),
        # so trust-constr's LinearConstraint can't be used. Instead we use a
        # softmax parameterization for knots and softplus for coefficients, with
        # normalization absorbed inside the objective.
        else:
            c_init = initial_coef(spec)
            u_init = _softplus_inv_np(c_init)
            v_init = np.zeros(n_inner + 1)
            params0 = np.concatenate([u_init, v_init])

            def obj_and_grad_adaptive(params_np: np.ndarray):
                params_t = torch.tensor(
                    params_np, dtype=dtype, device=torch_dev, requires_grad=True
                )
                loss = _build_loss(params_t, x_t, None)
                loss.backward()
                grad = params_t.grad.detach().cpu().numpy().copy()
                return float(loss.item()), grad

            res = minimize(
                obj_and_grad_adaptive, params0,
                method="L-BFGS-B", jac=True,
                options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-7},
            )
            params_out = res.x
            obj_val = float(res.fun)
            u_hat = params_out[:n_free]
            c_free = _softplus_np(u_hat)
            v_hat = params_out[n_free:]
            v_exp = np.exp(v_hat - v_hat.max())
            v_probs = v_exp / v_exp.sum()
            gaps = v_probs * (domain[1] - domain[0])
            _eps_k = 1e-8 * (domain[1] - domain[0])
            t_inner = np.maximum.accumulate(
                np.clip(domain[0] + np.cumsum(gaps)[:-1], domain[0] + _eps_k, domain[1] - _eps_k)
            )

        return obj_val, c_free, t_inner

    # ── NumPy / finite-difference backend ─────────────────────────────────────
    x_np = np.linspace(domain[0], domain[1], 1000)

    def _build_basis_np(t_full_np: np.ndarray) -> np.ndarray:
        B_full = BSpline.design_matrix(x_np, t_full_np, k, extrapolate=True).toarray()
        return B_full[:, k + 1: k + 1 + n_free]

    B_free_np = _build_basis_np(spec.t_full)

    c_init = initial_coef(spec)
    u_init = _softplus_inv_np(c_init)
    if adaptive_knots:
        v_init = np.zeros(n_inner + 1)
        params0 = np.concatenate([u_init, v_init])
    else:
        params0 = u_init

    def obj_np(params_np: np.ndarray) -> float:
        u = params_np[:n_free]
        c_free = _softplus_np(u)

        if adaptive_knots:
            v = params_np[n_free:]
            v_exp = np.exp(v - v.max())
            v_probs = v_exp / v_exp.sum()
            gaps = v_probs * (domain[1] - domain[0])
            t_inner_np = domain[0] + np.cumsum(gaps)[:-1]
            t_open_np = np.concatenate([[domain[0]], t_inner_np, [domain[1]]])
            t_full_np = np.concatenate([
                np.full(k + 1, domain[0]), t_open_np, np.full(k + 1, domain[1])
            ])
            B_free = _build_basis_np(t_full_np)
        else:
            B_free = B_free_np

        dens = np.maximum(B_free @ c_free, 0.0)
        area = float(np.trapz(dens, x_np))
        if area <= 0:
            return 1e10
        dens /= area

        dx = np.diff(x_np)
        cdf = np.zeros_like(dens)
        cdf[1:] = np.cumsum(0.5 * (dens[1:] + dens[:-1]) * dx)
        cdf[-1] = 1.0

        theta = sample_icdf(x_np, cdf, u_crn)
        rng_eval = np.random.default_rng(seed)
        y_sim = sample_numpy(likelihood, theta, rng_eval, like_params)

        if objective == "mmd":
            return mmd_rbf(y_sim, y_obs, gamma)
        return wasserstein1(y_sim, y_obs)

    res = minimize(
        obj_np,
        params0,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-12},
    )
    params_out = res.x
    obj_val = float(res.fun)

    u_hat = params_out[:n_free]
    c_free = _softplus_np(u_hat)
    t_inner = None
    if adaptive_knots:
        v_hat = params_out[n_free:]
        v_exp = np.exp(v_hat - v_hat.max())
        v_probs = v_exp / v_exp.sum()
        gaps = v_probs * (domain[1] - domain[0])
        _eps_np = 1e-8 * (domain[1] - domain[0])
        t_inner = np.maximum.accumulate(
            np.clip(domain[0] + np.cumsum(gaps)[:-1], domain[0] + _eps_np, domain[1] - _eps_np)
        )

    return obj_val, c_free, t_inner


# ── Likelihood-aware θ-pseudodata for knot placement ──────────────────────────

def _theta_pseudodata(y, fam, params):
    """
    Return (knot_data, natural_domain) where knot_data is a per-observation MLE
    estimate of θ_i on the natural θ-scale, used to place B-spline knots at
    informative quantiles. Returns (None, None) for Gaussian-location (where y
    is already on the θ-scale, so the legacy y-quantile path is correct).
    """
    eps = 1e-8
    y = np.asarray(y, float).ravel()
    if fam in ("gaussian", "gaussian location"):
        return None, None
    if fam == "gaussian scale":
        th = np.maximum(np.abs(y), eps)
        return th, (eps, float(th.max()) * 1.5)
    if fam == "gamma rate":
        a = float(params.get("shape", 10.0))
        th = a / np.maximum(y, eps)
        return th, (eps, float(th.max()) * 1.5)
    if fam == "gamma shape":
        c = float(params.get("rate", 1.0))
        th = c * np.maximum(y, eps)
        return th, (eps, float(th.max()) * 1.5)
    if fam == "weibull scale":
        from math import gamma as _gamma_fn
        k = float(params.get("k", 1.5))
        th = np.maximum(y, eps) / _gamma_fn(1.0 + 1.0 / k)
        return th, (eps, float(th.max()) * 1.5)
    if fam == "exponential":
        th = 1.0 / np.maximum(y, eps)
        return th, (eps, float(th.max()) * 1.5)
    # Discrete count likelihoods: add small uniform jitter so the pseudodata
    # becomes a continuous estimate of θ. Without jitter, integer y collapses
    # the MLE pseudodata to ~n+1 unique values and quantile-knot placement
    # silently falls back to uniform (defeating the point of MLE pseudodata).
    # Jitter is Bayesian-style: (y + U(0,1)) ≈ posterior under Jeffreys prior.
    rng = np.random.default_rng(0)
    if fam == "poisson":
        th = y + rng.uniform(size=y.shape)
        return th, (eps, float(th.max()) * 1.5 + 1.0)
    if fam == "binomial":
        n = int(params.get("n", 10))
        th = (y + rng.uniform(size=y.shape)) / (n + 1)
        return th, (eps, 1.0 - eps)
    if fam == "negative binomial":
        r = float(params.get("r", 10.0))
        th = (r + rng.uniform(size=y.shape)) / (r + np.maximum(y, 0.0) + 1.0)
        return th, (eps, 1.0 - eps)
    if fam in ("negative binomial mean", "nb mean", "negbinom mean"):
        # theta = mean mu; MLE of the mean given y is ~y (jittered, positive domain)
        th = y + rng.uniform(size=y.shape)
        return th, (eps, float(th.max()) * 1.5 + 1.0)
    return None, None


# ── Public API ─────────────────────────────────────────────────────────────────

def estimate_prior(
    y,
    likelihood: str = "gaussian",
    likelihood_params: Optional[Dict[str, Any]] = None,
    *,
    n_knots: int = 36,
    degree: int = 3,
    domain: Optional[Tuple[float, float]] = None,
    knots_method: str = "quantile",
    grid_size: int = 1000,
    objective: str = "mmd",
    gamma: Optional[float] = None,
    mmd_samples: int = 500,
    repeats: int = 10,
    n_jobs: Optional[int] = None,
    n_batches: int = 1,
    adaptive_knots: bool = False,
    device: Optional[str] = None,
    random_state: Optional[int] = 0,
    latent_name: str = "theta",
    plot: bool = False,
    save_path: Optional[str] = None,
) -> PriorEstimate:
    """
    Estimate the nonparametric empirical Bayes prior π(θ) via IPM minimization.

    Parameters
    ----------
    y            : observed data (1D array).
    likelihood   : likelihood family string (e.g. 'gaussian', 'poisson').
    likelihood_params : dict of fixed likelihood hyperparameters (e.g. {'sigma': 1}).
    n_knots      : number of B-spline knots (controls prior flexibility).
    degree       : B-spline degree (3 = cubic, recommended).
    domain       : (a, b) support of θ; auto-computed from y if None.
    knots_method : 'quantile' (data-adaptive) or 'uniform'.
    grid_size    : number of grid points for density evaluation.
    objective    : 'mmd' (RBF-MMD) or 'wass' (1-Wasserstein).
    gamma        : RBF bandwidth (scalar float). None → auto via median heuristic.
    mmd_samples  : Monte Carlo sample size for the IPM objective.
    repeats      : number of independent optimization restarts.
    n_jobs       : parallel workers for fixed-knot repeats (None = auto).
    n_batches    : CRN batches averaged per objective call (reduces MC noise).
    adaptive_knots : if True, jointly optimize knot positions and coefficients.
                   Knots cluster near high-density regions; eliminates jitter
                   for discrete likelihoods. Best repeat is returned.
    device       : None (NumPy), 'cpu' (PyTorch CPU), or 'cuda' (GPU).
    random_state : base random seed.
    latent_name  : label for the latent variable (used in plots).
    plot         : plot the estimated prior density.

    Returns
    -------
    PriorEstimate
    """
    y = np.asarray(y, _DTYPE).ravel()
    if y.size == 0:
        raise ValueError("y must be non-empty.")

    like_params = dict(likelihood_params or {})
    obj = (objective or "mmd").lower()
    if obj not in ("mmd", "wass", "wasserstein"):
        raise ValueError("objective must be 'mmd' or 'wass'.")

    fam = likelihood.lower().strip()
    use_autograd = (device is not None) and (fam in REPARAMETERIZABLE)
    if device is not None and fam not in REPARAMETERIZABLE:
        warnings.warn(
            f"'{likelihood}' is not reparameterizable; using finite-difference "
            "Jacobian (scipy). PyTorch is still used for forward evaluation on "
            f"device='{device}'.",
            RuntimeWarning,
        )

    # Auto-select or validate MMD bandwidth (must be a scalar).
    # For discrete families, gamma is calibrated to the integer y-scale;
    # for continuous, to the continuous y-scale.
    if obj == "mmd" and gamma is None:
        gamma = select_bandwidth(y)   # y is already the correct scale in both cases
    if obj == "mmd":
        gamma = float(gamma)

    knot_data, natural_dom = _theta_pseudodata(y, fam, like_params)
    if domain is None and natural_dom is not None:
        domain = natural_dom
    # Cap n_knots when the data is intrinsically low-information (few unique y).
    # With limited count diversity, marginal-PMF matching is weakly identifying:
    # too many knots → the spline collapses to a near-delta at the empirical mode
    # even when the true prior has substantial spread. The cap 3·√y_unique
    # matches the optimal n_knots found empirically across narrow/wide priors
    # (Poisson mu2=0..2, Binomial alpha=2..18). No-op for continuous data.
    if fam in ("poisson", "binomial", "negative binomial",
               "negative binomial mean", "nb mean", "negbinom mean"):
        y_unique = int(np.unique(y).size)
        cap = max(degree + 3, int(round(3.0 * np.sqrt(max(y_unique, 1)))))
        n_knots_effective = min(n_knots, cap)
        if n_knots_effective < n_knots:
            warnings.warn(
                f"Discrete likelihood with y_unique={y_unique}: capping "
                f"n_knots from {n_knots} to {n_knots_effective} to avoid "
                f"marginal-PMF identifiability spike.",
                RuntimeWarning,
            )
        n_knots = n_knots_effective
    spec = make_knots(
        y, n_knots=n_knots, degree=degree, domain=domain,
        method=knots_method, knot_data=knot_data,
    )
    xx = np.linspace(spec.domain[0], spec.domain[1], grid_size, dtype=_DTYPE)

    worker = partial(
        _run_repeat,
        y_obs=y,
        spec=spec,
        objective=obj,
        mmd_samples=mmd_samples,
        gamma=gamma,
        adaptive_knots=adaptive_knots,
        base_seed=random_state,
        device=device,
        likelihood=likelihood,
        like_params=like_params,
        n_batches=n_batches,
        use_autograd=use_autograd,
    )

    # Adaptive knots: each repeat has its own knot config → run sequentially,
    #                 pick best by final objective value.
    # Fixed knots:    all repeats share the same knot vector → run in parallel,
    #                 average coefficients.
    is_cuda = device == "cuda"
    results: List[Tuple[float, np.ndarray, Optional[np.ndarray]]]

    if adaptive_knots or is_cuda or repeats == 1:
        results = [worker(r) for r in range(repeats)]
    else:
        if n_jobs is None:
            n_jobs = max(1, min(repeats, os.cpu_count() or 1))
        if n_jobs == 1:
            results = [worker(r) for r in range(repeats)]
        else:
            _limit_threads()
            ctx = get_context("fork" if os.name != "nt" else "spawn")
            with ctx.Pool(processes=n_jobs) as pool:
                results = pool.map(worker, list(range(repeats)))

    # Aggregate
    if adaptive_knots:
        best = min(results, key=lambda t: t[0])
        best_obj, best_c, best_t_inner = best
        n_inner = len(spec.t_open) - 2
        # Guarantee monotone knots: floating-point cumsum can produce tiny
        # inversions; clip to open interior and enforce non-decreasing order.
        a_dom, b_dom = spec.domain
        _eps = 1e-8 * (b_dom - a_dom)
        best_t_inner = np.maximum.accumulate(
            np.clip(best_t_inner, a_dom + _eps, b_dom - _eps)
        )
        t_open_best = np.concatenate([
            [a_dom], best_t_inner, [b_dom]
        ])
        t_full_best = np.concatenate([
            np.full(degree + 1, a_dom),
            t_open_best,
            np.full(degree + 1, b_dom),
        ])
        c_free_final = best_c
        obj_val = best_obj
        _rdata = [(obj, c, ti) for obj, c, ti in results]
    else:
        c_free_final = np.mean(np.vstack([c for _, c, _ in results]), axis=0)
        obj_val = float(np.mean([o for o, _, _ in results]))
        t_full_best = spec.t_full
        _rdata = [c for _, c, _ in results]

    # Build final density
    density = eval_density(xx, t_full_best, degree, c_free_final)

    if plot:
        _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xx, density, lw=2, label="IPM-EB prior")
        ax.set_xlabel(latent_name)
        ax.set_ylabel("density")
        tag = "adaptive knots" if adaptive_knots else f"n_knots={n_knots}"
        ax.set_title(f"Estimated prior ({tag}, obj={obj})")
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            plt.close()
        else:
            plt.show()

    return PriorEstimate(
        spec=spec,
        t_full=t_full_best,
        c_free=c_free_final,
        grid=xx,
        density=density,
        degree=degree,
        latent_name=latent_name,
        adaptive_knots=adaptive_knots,
        objective_value=obj_val,
        _repeats_data=_rdata,
    )


def estimate_posterior(
    prior: PriorEstimate,
    y,
    likelihood: str,
    likelihood_params: Optional[Dict[str, Any]] = None,
    *,
    mode: str = "per_observation",
    credible_level: float = 0.95,
    plot: bool = False,
    save_path: Optional[str] = None,
) -> PosteriorEstimate:
    """
    Compute posterior(s) p(θ | y) ∝ p(y | θ) · π̂(θ) analytically on the prior grid.

    Parameters
    ----------
    prior         : PriorEstimate from estimate_prior.
    y             : observations to condition on.
    likelihood    : likelihood family (must match the one used in estimate_prior).
    mode          : 'per_observation' (one posterior per yᵢ) or 'pooled'
                    (product likelihood ∏ p(yᵢ|θ)).
    credible_level: coverage for the reported credible interval.

    Returns
    -------
    PosteriorEstimate
    """
    like_params = dict(likelihood_params or {})
    y_arr = np.asarray(y, _DTYPE).ravel()
    x = prior.grid
    pth = prior.density

    LL = loglik_on_grid(likelihood, y_arr, x, like_params)  # (n_obs, G)

    if mode == "pooled":
        ll = LL.sum(axis=0)
        ll -= ll.max()
        post = _normalize(x, np.exp(ll) * pth)
        sums = _summaries(x, post, credible_level)
        pe = PosteriorEstimate(prior, y_arr, "pooled", x, pth, post, credible_level, sums)

    elif mode == "per_observation":
        LL -= LL.max(axis=1, keepdims=True)
        post = _normalize(x, np.exp(LL) * pth[None, :])
        sums = _summaries(x, post, credible_level)
        pe = PosteriorEstimate(prior, y_arr, "per_observation", x, pth, post, credible_level, sums)

    else:
        raise ValueError("mode must be 'per_observation' or 'pooled'.")

    if plot:
        if mode == "per_observation":
            pe.plot(i=0, show=True, save_path=save_path)
        else:
            pe.plot(show=True, save_path=save_path)

    return pe
