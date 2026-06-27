"""Generate publication-quality manuscript figures from canonical PINC CSV artifacts.

All numeric values are read from ``results/final/``; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import LogLocator, LogFormatterMathtext
import numpy as np
import pandas as pd
import seaborn as sns

from pinc.reporting.model_names import display_model_name
from pinc.utils import ensure_dir

# Consistent styling.
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
})

METHOD_ORDER = [
    "PINC",
    "GraphSAGE + learned attachment",
    "Preferential attachment",
    "Degree-corrected random",
    "Random insertion",
    "kNN protein-feature similarity",
    "Link-prediction expansion",
    "Module-aware attachment",
    "VGAE/GAE",
]

COPYING_METHODS = {
    "Random insertion",
    "Preferential attachment",
    "Degree-corrected random",
    "Module-aware attachment",
    "Link-prediction expansion",
    "kNN protein-feature similarity",
}
GENERATIVE_METHODS = {
    "PINC",
    "VGAE/GAE",
    "GraphSAGE + learned attachment",
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _order_methods(df: pd.DataFrame, col: str = "method") -> pd.DataFrame:
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    df = df.copy()
    df["_ord"] = df[col].map(lambda x: order.get(x, 999))
    return df.sort_values("_ord").drop(columns="_ord")


def figure1_workflow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.2, 2.0, "Observed\nincomplete PPI"),
        (2.0, 2.0, "Held-out proteins\n+ incident edges removed"),
        (3.8, 2.0, "Role-conditioned\ncandidate generation"),
        (5.6, 2.0, "Hybrid\nattachment"),
        (7.4, 2.0, "Completed\ninteractome"),
        (9.0, 3.2, "Neighbor\nrecovery"),
        (9.0, 2.0, "Feature\nMMD"),
        (9.0, 0.8, "Module\npreservation"),
        (9.0, -0.2, "Function\nprediction"),
    ]
    for i, (x, y, label) in enumerate(boxes[:5]):
        ax.add_patch(FancyBboxPatch((x, y), 1.5, 1.0, boxstyle="round,pad=0.05", fc="#E8F4FD", ec="#2C6EAB", lw=1.5))
        ax.text(x + 0.75, y + 0.5, label, ha="center", va="center", fontsize=8)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + 1.55, y + 0.5), (boxes[i + 1][0] - 0.05, y + 0.5), arrowstyle="->", mutation_scale=12, color="#444"))
    for x, y, label in boxes[5:]:
        ax.add_patch(FancyBboxPatch((x, y), 0.9, 0.7, boxstyle="round,pad=0.03", fc="#FFF3E0", ec="#E65100", lw=1.2))
        ax.text(x + 0.45, y + 0.35, label, ha="center", va="center", fontsize=7)
        ax.add_patch(FancyArrowPatch((8.95, 2.5), (x + 0.45, y + 0.7), arrowstyle="->", mutation_scale=10, color="#888", linestyle="dashed"))
    ax.text(5.0, 4.5, "PINC workflow (candidate protein-like insertions; no-leakage protocol)", ha="center", fontsize=12, fontweight="bold")
    ax.text(5.0, 0.2, "Inserted nodes are candidate protein-like insertions for robustness testing, not discovered proteins.", ha="center", fontsize=8, style="italic", color="#555")
    _save(fig, out / "fig1_pinc_workflow")


def figure2_main_benchmark(summary: pd.DataFrame, out: Path) -> None:
    df = _order_methods(summary.rename(columns={"method": "method"}))
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    p = df["hidden_neighbor_precision_at_k_mean"].values
    r = df["hidden_neighbor_recall_at_k_mean"].values
    ax.bar(x - w / 2, p, w, label="P@k", color="#2C6EAB")
    ax.bar(x + w / 2, r, w, label="R@k", color="#E65100")
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Hidden-neighbor precision / recall @k")
    ax.set_title("Main benchmark: precision-oriented vs recall-oriented methods (DGL PPI)")
    ax.legend(loc="upper right")
    ax.axhline(1.0, color="#ccc", ls=":", lw=0.8)
    _save(fig, out / "fig2_main_benchmark")


def figure3_edge_budget(budget: pd.DataFrame, out: Path) -> None:
    df = budget.copy()
    df["method"] = df["model"].map(display_model_name)
    df = _order_methods(df)
    metrics = [
        ("hidden_neighbor_precision_at_k", "P@k", "#2C6EAB"),
        ("hidden_neighbor_recall_at_k", "R@k", "#E65100"),
        ("attachment_ap_comparable", "AP", "#43A047"),
        ("attachment_auc_comparable", "AUC", "#8E24AA"),
    ]
    k = int(df["budget_k"].iloc[0]) if "budget_k" in df.columns else "?"
    x = np.arange(len(df))
    # Split into two stacked figures (precision/recall vs AP/AUC) for legibility.
    for suffix, pair in (("a", metrics[:2]), ("b", metrics[2:])):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, (col, title, color) in zip(axes.flat, pair):
            ax.bar(x, df[col], color=color, alpha=0.85)
            ax.set_title(f"Same edge budget: {title}")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(df["method"], rotation=40, ha="right", fontsize=9)
        fig.suptitle(f"Same-edge-budget evaluation (budget k={k} per inserted node)", y=1.02)
        fig.tight_layout()
        _save(fig, out / f"fig3{suffix}_same_edge_budget")
    # Also keep a combined 2x2 version (larger) for reference.
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, (col, title, color) in zip(axes.flat, metrics):
        ax.bar(x, df[col], color=color, alpha=0.85)
        ax.set_title(f"Same edge budget: {title}")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(df["method"], rotation=40, ha="right", fontsize=9)
    fig.suptitle(f"Same-edge-budget evaluation (budget k={k} per inserted node)", y=1.01)
    fig.tight_layout()
    _save(fig, out / "fig3_same_edge_budget")


def figure4_mmd(mmd: pd.DataFrame, out: Path) -> None:
    df = mmd.copy()
    df = _order_methods(df)
    colors = []
    for m in df["method"]:
        if m in COPYING_METHODS:
            colors.append("#90CAF9")
        elif m in GENERATIVE_METHODS:
            colors.append("#EF9A9A")
        else:
            colors.append("#BDBDBD")
    fig, ax = plt.subplots(figsize=(10, 5))
    vals = df["feature_mmd_mean"].clip(lower=1e-8)
    ax.bar(range(len(df)), vals, color=colors)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["method"], rotation=35, ha="right")
    ax.set_ylabel(r"Feature MMD (log scale, $10^{x}$)")
    ax.set_title("Feature realism: copying/sampling vs generative methods")
    leg = [
        mpatches.Patch(color="#90CAF9", label="Copied/sampled/interpolated features"),
        mpatches.Patch(color="#EF9A9A", label="Synthesized features"),
    ]
    ax.legend(handles=leg, loc="upper right")
    _save(fig, out / "fig4_feature_mmd")


def figure5_downstream(down: pd.DataFrame, out: Path) -> None:
    df = down.copy()
    if "delta_f1_vs_obs" not in df.columns and {"augmented_graph_micro_f1_mean", "observed_incomplete_micro_f1_mean"}.issubset(df.columns):
        df["delta_f1_vs_obs"] = df["augmented_graph_micro_f1_mean"] - df["observed_incomplete_micro_f1_mean"]
    if "delta_auroc_vs_obs" not in df.columns and {"augmented_graph_micro_auroc_mean", "observed_incomplete_micro_auroc_mean"}.issubset(df.columns):
        df["delta_auroc_vs_obs"] = df["augmented_graph_micro_auroc_mean"] - df["observed_incomplete_micro_auroc_mean"]
    df = df[~df["method"].str.contains("Observed", case=False, na=False)]
    df = _order_methods(df)
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - w / 2, df["delta_f1_vs_obs"], w, label=r"$\Delta$ micro-F1 vs observed", color="#78909C")
    ax.bar(x + w / 2, df["delta_auroc_vs_obs"], w, label=r"$\Delta$ micro-AUROC vs observed", color="#5C6BC0")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=35, ha="right")
    ax.set_ylabel("Change relative to observed incomplete PPI")
    ax.set_title("Downstream protein-function prediction: modest deltas")
    ax.legend()
    _save(fig, out / "fig5_downstream_deltas")


def figure6_case_study(summary: pd.DataFrame, per_module: pd.DataFrame | None, out: Path) -> None:
    df = summary.copy()
    df["method"] = df["model"].map(display_model_name) if "model" in df.columns else df.get("method")
    df = _order_methods(df)
    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
    ax0 = fig.add_subplot(gs[0])
    x = np.arange(len(df))
    ax0.bar(x, df["neighbor_module_hit_rate_mean"], yerr=df.get("neighbor_module_hit_rate_std"), capsize=3, color="#2C6EAB", alpha=0.85)
    ax0.set_xticks(x)
    ax0.set_xticklabels(df["method"], rotation=30, ha="right")
    ax0.set_ylim(0, 1.05)
    ax0.set_ylabel("Module hit-rate (mean +/- std)")
    ax0.set_title("Aggregate module hit-rate (modest, high variance)")
    ax1 = fig.add_subplot(gs[1])
    if per_module is not None and len(per_module):
        pm = per_module.copy()
        pm["method"] = pm["model"].map(display_model_name)
        pivot = pm.pivot_table(index="module_id", columns="method", values="neighbor_module_hit_rate", aggfunc="mean")
        pivot = pivot.reindex(columns=[c for c in METHOD_ORDER if c in pivot.columns])
        pivot.index = [f"module {int(m)}" if str(m).isdigit() else str(m) for m in pivot.index]
        sns.heatmap(
            pivot, annot=True, fmt=".2f", cmap="Blues", ax=ax1,
            annot_kws={"fontsize": 9}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "hit-rate", "shrink": 0.8},
        )
        ax1.set_title("Per-module hit-rates")
        ax1.set_xlabel("")
        ax1.set_ylabel("")
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha="right", fontsize=9)
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontsize=9)
    else:
        ax1.text(0.5, 0.5, "Per-module breakdown\nnot available", ha="center", va="center", transform=ax1.transAxes)
        ax1.axis("off")
    fig.suptitle("Module-level coherence (not pathway-confirmed discovery)", y=1.02, fontsize=11)
    fig.tight_layout()
    _save(fig, out / "fig6_module_case_study")


def figure_pr_sensitivity(pr: pd.DataFrame, out: Path) -> None:
    """Supplementary: precision/recall vs k."""
    focus = ["PINC", "Preferential attachment", "Random insertion", "Degree-corrected random"]
    df = pr.copy()
    df["method"] = df["model"].map(display_model_name)
    df = df[df["method"].isin(focus)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, g in df.groupby("method"):
        g = g.groupby("k")[["precision_at_k", "recall_at_k"]].mean().reset_index()
        ax.plot(g["k"], g["precision_at_k"], "o-", label=f"{method} P@k")
        ax.plot(g["k"], g["recall_at_k"], "s--", alpha=0.6, label=f"{method} R@k")
    ax.set_xlabel("Edges per inserted candidate (k)")
    ax.set_ylabel("Precision / recall")
    ax.set_title("Threshold sensitivity: PINC remains precision-oriented across k")
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0, 1.05)
    _save(fig, out / "fig_supp_pr_sensitivity")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build manuscript figures from PINC CSV artifacts.")
    parser.add_argument("--input", default="results/final")
    parser.add_argument("--output", default="manuscript/figures")
    args = parser.parse_args(argv)
    root = Path(args.input)
    out = ensure_dir(Path(args.output))

    summary = pd.read_csv(root / "pinc_summary_by_dataset.csv")
    if "dataset" in summary.columns:
        dgl = summary[summary["dataset"] == "dgl_ppi"]
        summary = dgl if len(dgl) else summary[summary["dataset"] == summary["dataset"].iloc[0]]
    budget = pd.read_csv(root / "pinc_same_edge_budget_summary.csv")
    mmd = pd.read_csv(root / "pinc_mmd_scientific_notation.csv")
    down = pd.read_csv(root / "pinc_downstream_function_prediction.csv")
    if "delta_f1_vs_obs" not in down.columns:
        down["delta_f1_vs_obs"] = down["augmented_graph_micro_f1_mean"] - down["observed_incomplete_micro_f1_mean"]
        down["delta_auroc_vs_obs"] = down["augmented_graph_micro_auroc_mean"] - down["observed_incomplete_micro_auroc_mean"]

    case_summary = root / "module_case_study_summary.csv"
    case_per = root / "module_case_study_per_module.csv"
    if not case_summary.exists():
        case_summary = root / "pinc_pathway_case_study.csv"
        cs = pd.read_csv(case_summary)
        cs_agg = cs.groupby("model").agg(
            neighbor_module_hit_rate_mean=("neighbor_module_hit_rate", "mean"),
            neighbor_module_hit_rate_std=("neighbor_module_hit_rate", "std"),
        ).reset_index()
        per_module = None
    else:
        cs_agg = pd.read_csv(case_summary)
        per_module = pd.read_csv(case_per) if case_per.exists() else None

    figure1_workflow(out)
    figure2_main_benchmark(summary, out)
    figure3_edge_budget(budget, out)
    figure4_mmd(mmd, out)
    figure5_downstream(down, out)
    figure6_case_study(cs_agg, per_module, out)
    if (root / "pinc_pr_sensitivity.csv").exists():
        figure_pr_sensitivity(pd.read_csv(root / "pinc_pr_sensitivity.csv"), out)
    print(f"Figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
