#!/usr/bin/env python3
"""
Combine out_ipmeb/trend_metrics_ipmeb.csv + trend_baselines_fixed.csv and plot
a 2x2 trend panel (PostMSE, AvgCIlen, Coverage_pct, ISE_prior) per scenario.

Output: out_ipmeb/plot_<scenario>.{pdf,png}
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT_DIR = "out_ipmeb"
F_IPMEB = os.path.join(OUT_DIR, "trend_metrics_ipmeb.csv")
F_BASE  = os.path.join(OUT_DIR, "trend_baselines_native.csv")  # native-likelihood baselines
INCLUDE_FORCED = False  # if True, also plot rows where method was forced onto Gaussian-loc

METHOD_ORDER = ["mmd", "wass", "mmd_native", "wass_native",
                "rebayes", "deconvolver", "ebnm", "gbnpmle"]
METHOD_LABEL = {
    "mmd":         "IPM-EB (MMD)",
    "wass":        "IPM-EB (W$_1$)",
    "mmd_native":  "IPM-EB (MMD, native)",
    "wass_native": "IPM-EB (W$_1$, native)",
    "rebayes":     "REBayes",
    "deconvolver": "deconvolveR",
    "ebnm":        "ebnm",
    "gbnpmle":     "GB-NPMLE",
}
# Per-scenario overrides: name the actual function/family inside each package.
SCENARIO_LABELS = {
    "GaussLoc_Separation": {
        "rebayes":     "REBayes (GLmix)",
        "deconvolver": "deconvolveR (Normal)",
        "gbnpmle":     "GB-NPMLE (Normal)",
        "ebnm":        "ebnm (NPMLE)",
    },
    "GaussScale_Separation": {
        "rebayes":     "REBayes (GVmix)",
        "gbnpmle":     "GB-NPMLE (Gauss-scale)",
    },
    "BinomialVST_Skew": {
        "mmd":         "IPM-EB (MMD, VST)",
        "wass":        "IPM-EB (W$_1$, VST)",
        "mmd_native":  "IPM-EB (MMD)",
        "wass_native": "IPM-EB (W$_1$)",
        "rebayes":     "REBayes (Bmix)",
        "deconvolver": "deconvolveR (Binomial)",
        "ebnm":        "ebnm (VST)",
        "gbnpmle":     "GB-NPMLE (Binomial)",
    },
    "PoissonVST_Separation": {
        "mmd":         "IPM-EB (MMD, VST)",
        "wass":        "IPM-EB (W$_1$, VST)",
        "mmd_native":  "IPM-EB (MMD)",
        "wass_native": "IPM-EB (W$_1$)",
        "rebayes":     "REBayes (Pmix)",
        "deconvolver": "deconvolveR (Poisson)",
        "ebnm":        "ebnm (VST)",
        "gbnpmle":     "GB-NPMLE (Poisson)",
    },
    "GammaRate_Skew": {
        "rebayes":     "REBayes (Gammamix)",
        "gbnpmle":     "GB-NPMLE (Gamma rate)",
    },
    "GammaShape_Separation": {
        "gbnpmle":     "GB-NPMLE (Gamma shape)",
    },
    "WeibullScale_Skew": {
        "rebayes":     "REBayes (Weibullmix)",
        "gbnpmle":     "GB-NPMLE (Weibull scale)",
    },
}
SCENARIO_DISPLAY = {
    "BinomialVST_Skew":      "Binomial Skew",
    "PoissonVST_Separation": "Poisson Separation",
}
def label_for(method, scenario):
    return SCENARIO_LABELS.get(scenario, {}).get(method, METHOD_LABEL.get(method, method))

METHOD_MARKER = {
    "mmd":         "o",
    "wass":        "s",
    "mmd_native":  "^",
    "wass_native": "v",
    "rebayes":     "^",
    "deconvolver": "D",
    "ebnm":        "v",
    "gbnpmle":     "X",
}
METHOD_LINESTYLE = {
    "mmd":         "-",
    "wass":        "--",
    "mmd_native":  (0, (3, 1, 1, 1)),  # dash-dot-dot
    "wass_native": (0, (1, 1)),         # densely dotted
    "rebayes":     "-.",
    "deconvolver": ":",
    "ebnm":        "-",
    "gbnpmle":     "--",
}
METRIC_LABEL = {
    "PostMSE":      "Posterior MSE",
    "AvgCIlen":     "Avg. 95% CI Length",
    "Coverage_pct": "95% CI Coverage (%)",
    "ISE_prior":    "Prior ISE",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="trend_baselines_native.csv",
                    help="baseline CSV basename in out_ipmeb; pass the _kw file for bwKW")
    ap.add_argument("--ipmeb", default="trend_metrics_ipmeb.csv",
                    help="IPM-EB metrics CSV basename in out_ipmeb")
    ap.add_argument("--suffix", default="",
                    help="appended to output filenames, e.g. _kw (keeps old outputs intact)")
    args = ap.parse_args()
    f_ipmeb = os.path.join(OUT_DIR, args.ipmeb)
    f_base  = os.path.join(OUT_DIR, args.base)
    SUFFIX  = args.suffix

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    plt.rcParams.update({
        "font.family": "serif",
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "legend.fontsize": 11,
        "legend.title_fontsize": 12,
    })

    dfs = []
    for f in (f_ipmeb, f_base):
        if not os.path.exists(f):
            print(f"missing: {f}"); continue
        dfs.append(pd.read_csv(f))
    if not dfs:
        print("No input CSVs found."); return

    df = pd.concat(dfs, ignore_index=True)
    metrics = list(METRIC_LABEL)
    df = df.dropna(subset=metrics)

    # IPM-EB CSV has no data_mode column → its methods are always native by construction.
    if "data_mode" not in df.columns:
        df["data_mode"] = "native"
    else:
        df["data_mode"] = df["data_mode"].fillna("native")

    if not INCLUDE_FORCED:
        before = len(df)
        # Keep "native" rows globally, plus ebnm rows on the two discrete scenarios:
        # ebnm has no native discrete-likelihood solver, so its VST dispatch is the
        # methodologically intended workaround (marked "gaussian_forced" in the R script)
        # and should still be plotted on Binomial / Poisson.
        keep_native = df["data_mode"] == "native"
        keep_ebnm_vst = ((df["method"] == "ebnm") &
                         df["scenario"].isin({"BinomialVST_Skew", "PoissonVST_Separation"}))
        df = df[keep_native | keep_ebnm_vst].copy()
        dropped = before - len(df)
        if dropped:
            print(f"  dropped {dropped} rows where method was Gaussian-forced (data_mode != 'native')")

    # For count scenarios that have both VST (mmd/wass) and native (*_native) IPM-EB,
    # keep only the native variants. The VST IPM-EB lines clutter the plot without
    # adding methodological information since native is the preferred dispatch.
    vst_count_scenarios = {"BinomialVST_Skew", "PoissonVST_Separation"}
    mask_drop = (df["scenario"].isin(vst_count_scenarios) &
                 df["method"].isin({"mmd", "wass"}))
    if mask_drop.any():
        print(f"  dropped {int(mask_drop.sum())} VST IPM-EB rows on count scenarios "
              f"(keeping native MMD/W₁ only)")
        df = df[~mask_drop].copy()

    # Drop (scenario, method, sweep_val) cells where the native-seed count is
    # below the per-scenario maximum: these are partial-native cells where the
    # method only succeeded on a subset of seeds and the others fell back to a
    # Gaussian-forced working model. Averaging over a partial subset would be
    # methodologically inconsistent with the fully-native rows.
    seed_counts = (df.groupby(["scenario", "method", "sweep_val"])
                     .size().rename("n_seeds").reset_index())
    max_per_method = (seed_counts.groupby(["scenario", "method"])["n_seeds"]
                                 .max().rename("max_n").reset_index())
    seed_counts = seed_counts.merge(max_per_method, on=["scenario", "method"])
    incomplete_keys = seed_counts.loc[seed_counts["n_seeds"] < seed_counts["max_n"],
                                       ["scenario", "method", "sweep_val"]]
    if len(incomplete_keys):
        before = len(df)
        df = df.merge(incomplete_keys.assign(_drop=True),
                      on=["scenario", "method", "sweep_val"], how="left")
        df = df[df["_drop"].isna()].drop(columns="_drop")
        dropped = before - len(df)
        if dropped:
            print(f"  dropped {dropped} rows from partial-native cells "
                  f"(method only succeeded on a subset of seeds)")

    # mean across seeds
    agg = (df.groupby(["scenario", "sweep_param", "sweep_val", "method"])[metrics]
             .mean().reset_index())

    methods_present = [m for m in METHOD_ORDER if m in agg["method"].unique()]
    # Distinct colors for the base methods; native variants share the base color
    # (red for MMD lineage, blue for W₁ lineage) so the VST-vs-native visual is clear.
    base_methods = [m for m in methods_present if not m.endswith("_native")]
    base_palette = dict(zip(base_methods, sns.color_palette("Set1", len(base_methods))))
    palette = dict(base_palette)
    for m in methods_present:
        if m.endswith("_native"):
            palette[m] = base_palette.get(m.replace("_native", ""), (0.3, 0.3, 0.3))

    scenarios = sorted(agg["scenario"].unique())
    for sc in scenarios:
        sub = agg[agg["scenario"] == sc].copy()
        sub["method"] = pd.Categorical(sub["method"], categories=methods_present, ordered=True)
        sub = sub.sort_values(["method", "sweep_val"])
        sweep_p = sub["sweep_param"].iloc[0]

        display_name = SCENARIO_DISPLAY.get(sc, sc.replace("_", " "))
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"{display_name}  —  trend over {sweep_p}",
                     fontsize=17, fontweight="bold", y=1.00)

        for ax, metric in zip(axes.flatten(), metrics):
            for m in methods_present:
                sub_m = sub[sub["method"] == m]
                if sub_m.empty:
                    continue
                ax.plot(sub_m["sweep_val"], sub_m[metric],
                        marker=METHOD_MARKER.get(m, "o"),
                        linestyle=METHOD_LINESTYLE.get(m, "-"),
                        color=palette[m],
                        markerfacecolor="none" if m in ("wass", "rebayes", "wass_native") else palette[m],
                        markeredgewidth=1.5,
                        label=label_for(m, sc))
            ax.set_title(METRIC_LABEL[metric])
            ax.set_xlabel(sweep_p)
            ax.set_ylabel("")

            if metric == "Coverage_pct":
                ax.axhline(95, color="black", linestyle="--", alpha=0.7, zorder=0)
                ax.set_ylim(max(0, sub["Coverage_pct"].min() - 10), 100)
            else:
                # Auto-switch to log y-scale when one outlier method (typically REBayes
                # on a misspecified low-α scenario, or ebnm boundary collapse) dominates
                # the range and squeezes every other line into a flat strip at zero.
                vals = sub[metric].replace([np.inf, -np.inf], np.nan).dropna()
                pos = vals[vals > 0]
                if len(pos) >= 2 and pos.max() / pos.min() > 20:
                    ax.set_yscale("log")
                    ax.set_title(METRIC_LABEL[metric] + " (log scale)")

            if ax is axes.flatten()[0]:
                ax.legend(title="Estimator", loc="best", frameon=True, shadow=True)
            elif ax.get_legend() is not None:
                ax.get_legend().remove()

        # Annotate any method whose line is truncated (missing sweep_vals at the
        # left or right end → typically GB-NPMLE NaN-divergence in extreme regions).
        all_sv = np.sort(sub["sweep_val"].unique())
        notes = []
        for m in methods_present:
            sv_m = np.sort(sub.loc[sub["method"] == m, "sweep_val"].unique())
            if len(sv_m) == 0 or len(sv_m) == len(all_sv):
                continue
            missing_left  = [v for v in all_sv if v < sv_m.min()]
            missing_right = [v for v in all_sv if v > sv_m.max()]
            label = label_for(m, sc)
            if missing_left:
                notes.append(f"{label}: diverges for {sweep_p} < {sv_m.min():g}")
            if missing_right:
                notes.append(f"{label}: diverges for {sweep_p} > {sv_m.max():g}")
        if notes:
            text = "Note — " + "; ".join(notes) + "\n(NaN on first iter; falls back to GLmix and is excluded)"
            fig.text(0.5, -0.02, text, ha="center", va="top",
                     fontsize=9, style="italic", color="dimgray",
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff8e1",
                               edgecolor="#bbb", linewidth=0.5))

        plt.tight_layout()
        out_pdf = os.path.join(OUT_DIR, f"plot_{sc}{SUFFIX}.pdf")
        out_png = os.path.join(OUT_DIR, f"plot_{sc}{SUFFIX}.png")
        plt.savefig(out_pdf, bbox_inches="tight")
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  wrote {out_pdf} and {out_png}")

    # also dump combined CSV for downstream use
    combined_path = os.path.join(OUT_DIR, f"trend_combined{SUFFIX}.csv")
    df.to_csv(combined_path, index=False)
    print(f"\nCombined CSV: {combined_path}  ({len(df)} rows)")

    # summary stats: mean / SE / N across seeds, wide format
    sem = lambda s: s.std(ddof=1) / np.sqrt(s.count()) if s.count() > 1 else 0.0
    keys = ["scenario", "sweep_param", "sweep_val", "method", "data_mode"]
    summary = (
        df.groupby(keys, as_index=False)
          .agg(n_seeds=("seed", "nunique"),
               **{f"{m}_{stat}": (m, fn)
                  for m in metrics
                  for stat, fn in [("mean", "mean"), ("se", sem)]},
               fit_seconds_mean=("fit_seconds", "mean"))
    )
    col_order = keys + ["n_seeds"] + [f"{m}_{s}" for m in metrics for s in ("mean", "se")] + ["fit_seconds_mean"]
    summary = summary[col_order].sort_values(keys).reset_index(drop=True)
    summary_path = os.path.join(OUT_DIR, f"trend_summary_native{SUFFIX}.csv")
    summary.to_csv(summary_path, index=False, float_format="%.6g")
    print(f"Summary CSV : {summary_path}  ({len(summary)} rows)")

    print(f"Plotted {len(scenarios)} scenarios to {OUT_DIR}/")

if __name__ == "__main__":
    main()
