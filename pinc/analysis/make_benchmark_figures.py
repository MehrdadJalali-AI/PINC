"""Generate publication-quality figures from the multi-dataset benchmark aggregated CSVs.

All numbers are read from the run's ``aggregated/`` folder. Vector PDF + SVG outputs,
consistent method ordering/names, readable labels, and correct log-axis power-of-ten
tick formatting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext
import numpy as np
import pandas as pd

from pinc.analysis.make_figures import (
    COPYING_METHODS,
    GENERATIVE_METHODS,
    METHOD_ORDER,
    _save,
    figure1_workflow,
)

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "font.family": "sans-serif",
})


def _order(methods):
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    return sorted(methods, key=lambda m: rank.get(m, len(METHOD_ORDER)))


# Compact method subset for crowded multi-dataset figures (publication readability).
CORE_DISPLAY = ["PINC", "Preferential attachment", "Random insertion", "Degree-corrected random"]
CORE_COLORS = {
    "PINC": "#C0392B",
    "Preferential attachment": "#2C6EAB",
    "Random insertion": "#7F8C8D",
    "Degree-corrected random": "#27AE60",
}


def figure2_dgl_main(dgl: pd.DataFrame, out: Path) -> None:
    if dgl.empty:
        return
    methods = _order(dgl["method"].tolist())
    d = dgl.set_index("method").reindex(methods)
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(methods))
    w = 0.38
    ax.bar(x - w / 2, d["P@k"], w, label="P@k", color="#2C6EAB")
    ax.bar(x + w / 2, d["R@k"], w, label="R@k", color="#E1812C")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("DGL PPI: global hidden-neighbor endpoint coverage")
    ax.legend()
    fig.tight_layout()
    _save(fig, out / "fig2_main_benchmark")


def figure3_cross_dataset(cd: pd.DataFrame, out: Path) -> None:
    """Simplified two-panel P@k / R@k across datasets for the four core methods."""
    if cd.empty:
        return
    datasets = sorted(cd["dataset"].unique())
    methods = [m for m in CORE_DISPLAY if m in cd["method"].unique()]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for ax, metric, label in zip(axes, ["P@k_mean", "R@k_mean"], ["Precision@k", "Recall@k"]):
        piv = cd.pivot_table(index="dataset", columns="method", values=metric, aggfunc="mean").reindex(datasets)
        x = np.arange(len(datasets))
        w = 0.8 / max(1, len(methods))
        for i, m in enumerate(methods):
            ax.bar(x + i * w, piv[m], w, label=m, color=CORE_COLORS.get(m))
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x + 0.4 - w / 2)
    axes[1].set_xticklabels(datasets, rotation=28, ha="right", fontsize=10)
    axes[0].legend(ncol=2, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    axes[0].set_title("Cross-dataset global endpoint coverage (core methods)", pad=32)
    fig.tight_layout()
    _save(fig, out / "fig3_cross_dataset")


def figure4_same_edge_budget(se: pd.DataFrame, out: Path) -> None:
    """Simplified two-panel AP / AUC across datasets for the four core methods."""
    if se.empty:
        return
    datasets = sorted(se["dataset"].unique())
    methods = [m for m in CORE_DISPLAY if m in se["method"].unique()]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for ax, metric in zip(axes, ["AP", "AUC"]):
        piv = se.pivot_table(index="dataset", columns="method", values=metric, aggfunc="mean").reindex(datasets)
        x = np.arange(len(datasets))
        w = 0.8 / max(1, len(methods))
        for i, m in enumerate(methods):
            ax.bar(x + i * w, piv[m], w, label=m, color=CORE_COLORS.get(m))
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x + 0.4 - w / 2)
    axes[1].set_xticklabels(datasets, rotation=28, ha="right", fontsize=10)
    axes[0].legend(ncol=2, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    axes[0].set_title("Same-edge-budget comparison at $k=10$ (core methods)", pad=32)
    fig.tight_layout()
    _save(fig, out / "fig4_same_edge_budget")
    _save(fig, out / "fig3_same_edge_budget")


def figure5_feature_mmd(cd: pd.DataFrame, out: Path) -> None:
    if cd.empty or "feature_MMD_mean" not in cd.columns:
        return
    # DGL PPI is the label-bearing benchmark cited in the text; report MMD there.
    src = cd[cd["dataset"] == "dgl_ppi"] if "dgl_ppi" in cd["dataset"].unique() else cd
    agg = src.groupby("method")["feature_MMD_mean"].mean()
    methods = _order(agg.index.tolist())
    vals = agg.reindex(methods).astype(float)
    floor = 1e-5
    vals_plot = vals.clip(lower=floor)
    colors = ["#C0392B" if m in GENERATIVE_METHODS else "#2C6EAB" for m in methods]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(methods)), vals_plot, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(floor, max(1e-2, float(vals_plot.max()) * 2))
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=12))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.set_ylabel("Feature MMD (lower is more realistic)")
    ax.set_title("Feature realism on DGL PPI: copied/sampled vs synthesized features")
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color="#2C6EAB", label="copied/sampled/interpolated"),
        mpatches.Patch(color="#C0392B", label="synthesized (generative)"),
    ])
    fig.tight_layout()
    _save(fig, out / "fig4_feature_mmd")
    _save(fig, out / "fig5_feature_mmd")


def figure6_threshold(th: pd.DataFrame, out: Path) -> None:
    """Simplified threshold sensitivity: PINC vs preferential attachment only."""
    if th.empty:
        return
    datasets = sorted(th["dataset"].unique())
    methods = [m for m in ["PINC", "Preferential attachment"] if m in th["method"].unique()]
    n = len(datasets)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.6 * nrows), squeeze=False)
    for idx, ds in enumerate(datasets):
        ax = axes[idx // ncols][idx % ncols]
        sub = th[th["dataset"] == ds]
        for m in methods:
            ms = sub[sub["method"] == m].sort_values("k")
            c = CORE_COLORS.get(m)
            ax.plot(ms["k"], ms["precision_at_k"], marker="o", label=f"{m} P@k", linewidth=1.6, color=c)
            ax.plot(ms["k"], ms["recall_at_k"], marker="s", linestyle="--", label=f"{m} R@k", linewidth=1.2, alpha=0.75, color=c)
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("k")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Threshold sensitivity over k: PINC vs preferential attachment", y=1.01)
    fig.tight_layout()
    _save(fig, out / "fig6_threshold_sensitivity")


def figure7_downstream(down: pd.DataFrame, out: Path) -> None:
    """Grouped bars showing both Delta micro-F1 and Delta micro-AUROC (completed - observed)."""
    if down is None or down.empty:
        return
    f1_obs = down.get("observed_incomplete_micro_f1_mean")
    f1_aug = down.get("augmented_graph_micro_f1_mean")
    au_obs = down.get("observed_incomplete_micro_auroc_mean")
    au_aug = down.get("augmented_graph_micro_auroc_mean")
    if f1_obs is None or f1_aug is None:
        return
    # Drop the trivial observed-incomplete reference row (delta == 0 by construction).
    df = down[down["method"] != "Observed incomplete PPI"].copy()
    methods = _order(df["method"].tolist())
    df = df.set_index("method").reindex(methods)
    d_f1 = (df["augmented_graph_micro_f1_mean"] - df["observed_incomplete_micro_f1_mean"]).values
    has_auroc = au_obs is not None and au_aug is not None
    d_au = (df["augmented_graph_micro_auroc_mean"] - df["observed_incomplete_micro_auroc_mean"]).values if has_auroc else None
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(methods))
    w = 0.38 if has_auroc else 0.6
    ax.bar(x - (w / 2 if has_auroc else 0), d_f1, w, label=r"$\Delta$ micro-F1", color="#2C6EAB")
    if has_auroc:
        ax.bar(x + w / 2, d_au, w, label=r"$\Delta$ micro-AUROC", color="#E1812C")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=32, ha="right", fontsize=10)
    ax.set_ylabel(r"$\Delta$ vs observed incomplete (completed $-$ observed)")
    ax.set_title("Downstream function prediction on DGL PPI (only label-bearing dataset)")
    ax.legend()
    fig.tight_layout()
    _save(fig, out / "fig5_downstream_deltas")
    _save(fig, out / "fig7_downstream_deltas")


def figure8_case_study(cs: pd.DataFrame, out: Path) -> None:
    if cs.empty:
        return
    datasets = sorted(cs["dataset"].unique())
    methods = _order(cs["method"].unique().tolist())
    fig, ax = plt.subplots(figsize=(max(10, 1.4 * len(datasets) * len(methods) / 3), 6.5))
    x = np.arange(len(datasets))
    w = 0.8 / max(1, len(methods))
    for i, m in enumerate(methods):
        means = [cs[(cs["dataset"] == d) & (cs["method"] == m)]["module_hit_rate_mean"].mean() for d in datasets]
        stds = [cs[(cs["dataset"] == d) & (cs["method"] == m)]["module_hit_rate_std"].mean() for d in datasets]
        ax.bar(x + i * w, means, w, yerr=stds, capsize=2, label=m)
    ax.set_xticks(x + 0.4)
    ax.set_xticklabels(datasets, rotation=28, ha="right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("module hit-rate (mean +/- std)")
    ax.set_title("Module case study (labels where available, else detected communities)")
    ax.legend(fontsize=10, ncol=2)
    fig.tight_layout()
    _save(fig, out / "fig6_module_case_study")
    _save(fig, out / "fig8_module_case_study")


def figure9_runtime_scalability(rt_size: pd.DataFrame, out: Path) -> None:
    if rt_size.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for m in _order(rt_size["method"].unique().tolist()):
        ms = rt_size[rt_size["method"] == m]
        agg = ms.groupby("graph_size")["runtime_mean_s"].mean().sort_index()
        ax.plot(agg.index, agg.values, marker="o", label=m, linewidth=1.8)
    ax.set_xlabel("graph size (nodes)")
    ax.set_ylabel("mean runtime per run (s)")
    ax.set_title("Runtime / scalability by graph size")
    ax.legend(fontsize=10, ncol=2)
    fig.tight_layout()
    _save(fig, out / "fig9_runtime_scalability")


def _read(agg: Path, name: str) -> pd.DataFrame:
    p = agg / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def generate(agg: Path, out: Path, downstream_csv: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)
    figure1_workflow(out)
    figure2_dgl_main(_read(agg, "main_benchmark_dgl_only.csv"), out)
    cd = _read(agg, "cross_dataset_summary.csv")
    figure3_cross_dataset(cd, out)
    figure4_same_edge_budget(_read(agg, "same_edge_budget_summary.csv"), out)
    figure5_feature_mmd(cd, out)
    figure6_threshold(_read(agg, "threshold_sensitivity_summary.csv"), out)
    down = pd.read_csv(downstream_csv) if downstream_csv and Path(downstream_csv).exists() else pd.DataFrame()
    figure7_downstream(down, out)
    figure8_case_study(_read(agg, "module_case_study_summary.csv"), out)
    figure9_runtime_scalability(_read(agg, "runtime_by_dataset_size.csv"), out)
    print(f"Figures written to {out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate benchmark figures from aggregated CSVs.")
    p.add_argument("--input", required=True, help="Path to run aggregated/ folder.")
    p.add_argument("--output", required=True, help="Output figures/ folder.")
    p.add_argument("--downstream", default=None)
    args = p.parse_args(argv)
    generate(Path(args.input), Path(args.output), Path(args.downstream) if args.downstream else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
