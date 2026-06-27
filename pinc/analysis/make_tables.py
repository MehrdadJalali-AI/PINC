"""Generate manuscript LaTeX tables directly from the canonical ``pinc_*.csv`` files.

Every manuscript table is produced here, so no numbers are manually typed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _fmt(x, sci=False, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if isinstance(x, str):
        return x.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    if sci:
        if x == 0:
            return "$0$"
        return f"${x:.2e}$".replace("e", r" \times 10^{").replace("$ \\times", r"\,\times").rstrip("$") + "}$"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float) and float(x).is_integer() and abs(x) >= 1:
        return f"{int(x):,}".replace(",", "{,}")
    return f"{x:.{nd}g}"


def _latex_table(df: pd.DataFrame, caption: str, label: str, colfmt=None, sci_cols=None, nd=4) -> str:
    sci_cols = sci_cols or set()
    cols = list(df.columns)
    colfmt = colfmt or ("l" + "r" * (len(cols) - 1))
    header = " & ".join("\\textbf{" + str(c).replace("_", " ") + "}" for c in cols)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colfmt}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            cells.append(_fmt(row[c], sci=(c in sci_cols), nd=nd))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate manuscript LaTeX tables from canonical PINC CSVs.")
    parser.add_argument("--input", default="results/final")
    parser.add_argument("--output", default="manuscript/tables")
    args = parser.parse_args(argv)
    root = Path(args.input)
    out = Path(args.output)

    # Dataset status.
    p = root / "pinc_dataset_status.csv"
    if p.exists():
        df = pd.read_csv(p)
        keep = ["dataset", "organism", "source", "num_proteins", "num_interactions", "feature_dim", "num_labels", "holdout_type", "run_status"]
        df = df[[c for c in keep if c in df.columns]]
        _write(out / "table_dataset_status.tex", _latex_table(
            df, "Dataset coverage and run status. Statistics are shown only for datasets that load successfully; others are marked not run.",
            "tab:dataset_status", colfmt="lllrrrrll"))

    # Neighbor recovery (DGL PPI benchmark only).
    p = root / "pinc_summary_by_dataset.csv"
    if p.exists():
        df = pd.read_csv(p)
        if "dataset" in df.columns:
            df = df[df["dataset"] == "dgl_ppi"]
        sel = {
            "method": "method",
            "hidden_neighbor_precision_at_k_mean": "P@k",
            "hidden_neighbor_recall_at_k_mean": "R@k",
            "attachment_ap_comparable_mean": "AP",
            "attachment_auc_comparable_mean": "AUC",
            "feature_mmd_mean": "feature MMD",
            "average_inserted_degree_mean": "avg ins. deg",
            "module_preservation_score_mean": "module pres.",
        }
        cols = [c for c in sel if c in df.columns]
        t = df[cols].rename(columns=sel).sort_values("P@k", ascending=False)
        _write(out / "table_neighbor_recovery.tex", _latex_table(
            t, "Held-out protein-neighbor recovery and feature realism on the DGL/GraphSAGE PPI benchmark (mean over holdout ratios and seeds). Feature MMD is reported in scientific notation; lower is better.",
            "tab:neighbor_recovery", sci_cols={"feature MMD"}))

    # Cross-dataset summary (one row per dataset/method; every row carries a dataset label).
    p = root / "cross_dataset_summary.csv"
    if p.exists():
        from pinc.reporting.model_names import display_model_name
        df = pd.read_csv(p)
        df = df[df["method"].notna() & (df["method"] != "n/a")].copy()
        # Methods already display-named in cross_dataset_summary; guard against raw names.
        df["method"] = df["method"].map(lambda m: display_model_name(m) if m in {
            "pinc", "preferential", "random", "degree_corrected_random"} else m)
        sel = {
            "dataset": "dataset",
            "method": "method",
            "hidden_neighbor_precision_at_k": "P@k",
            "hidden_neighbor_recall_at_k": "R@k",
            "attachment_ap_comparable": "AP",
            "attachment_auc_comparable": "AUC",
            "feature_mmd": "feature MMD",
            "average_inserted_degree": "avg ins. deg",
            "module_preservation_score": "module pres.",
            "runtime_sec": "runtime (s)",
        }
        cols = [c for c in sel if c in df.columns]
        t = df[cols].rename(columns=sel)
        t = t.sort_values(["dataset", "P@k"], ascending=[True, False])
        _write(out / "table_cross_dataset.tex", _latex_table(
            t, "Cross-dataset robustness: per-method recovery, feature realism, module preservation, and runtime on each completed PPI graph. Every row is labeled with its dataset. BioGRID, IntAct, and HuRI are not run (local data missing) and are therefore absent.",
            "tab:cross_dataset", sci_cols={"feature MMD"}, colfmt="llrrrrrrrr"))

    # Same-edge-budget.
    p = root / "pinc_same_edge_budget_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
        sel = {
            "model": "method",
            "budget_k": "budget k",
            "hidden_neighbor_precision_at_k": "P@k",
            "hidden_neighbor_recall_at_k": "R@k",
            "attachment_ap_comparable": "AP",
            "attachment_auc_comparable": "AUC",
            "average_inserted_degree": "avg ins. deg",
            "total_inserted_edges": "tot. ins. edges",
        }
        from pinc.reporting.model_names import display_model_name
        df["model"] = df["model"].map(display_model_name)
        cols = [c for c in sel if c in df.columns]
        t = df[cols].rename(columns=sel)
        _write(out / "table_same_edge_budget.tex", _latex_table(
            t, "Same-edge-budget evaluation: all methods compared at PINC's effective per-node edge budget on the DGL/GraphSAGE PPI benchmark (holdout 0.10).",
            "tab:same_edge_budget"))

    # Function prediction. Delta-vs-observed is computed as (completed - observed),
    # NOT the distance-to-full-reference, to avoid the mislabeling fixed in revision.
    p = root / "pinc_downstream_function_prediction.csv"
    if p.exists():
        df = pd.read_csv(p).copy()
        if {"augmented_graph_micro_f1_mean", "observed_incomplete_micro_f1_mean"}.issubset(df.columns):
            df["delta_f1_vs_obs"] = df["augmented_graph_micro_f1_mean"] - df["observed_incomplete_micro_f1_mean"]
        if {"augmented_graph_micro_auroc_mean", "observed_incomplete_micro_auroc_mean"}.issubset(df.columns):
            df["delta_auroc_vs_obs"] = df["augmented_graph_micro_auroc_mean"] - df["observed_incomplete_micro_auroc_mean"]
        sel = {
            "method": "method",
            "observed_incomplete_micro_f1_mean": "obs micro-F1",
            "augmented_graph_micro_f1_mean": "compl. micro-F1",
            "delta_f1_vs_obs": "$\\Delta$F1 vs obs",
            "observed_incomplete_micro_auroc_mean": "obs micro-AUROC",
            "augmented_graph_micro_auroc_mean": "compl. micro-AUROC",
            "delta_auroc_vs_obs": "$\\Delta$AUROC vs obs",
        }
        cols = [c for c in sel if c in df.columns]
        t = df[cols].rename(columns=sel)
        _write(out / "table_function_prediction.tex", _latex_table(
            t, "Protein-function multilabel prediction (mean over seeds). Differences between completion methods are small; values anchor against the observed incomplete and full reference networks. $\\Delta$ is the change of the completed interactome relative to the observed incomplete network.",
            "tab:function_prediction", nd=5))

    # Ablation.
    p = root / "summary" / "pinc_ablation.csv"
    if p.exists():
        df = pd.read_csv(p)
        rename = {c: c.replace("model_label", "variant").replace("_mean", "").replace("hidden_neighbor_", "") for c in df.columns}
        keep = [c for c in df.columns if c.endswith("_mean") or c == "model_label"]
        t = df[keep].rename(columns={c: c.replace("model_label", "variant").replace("_mean", "").replace("hidden_neighbor_", "") for c in keep})
        _write(out / "table_ablation.tex", _latex_table(
            t, "PINC component ablation (mean over seeds, holdout 0.10).",
            "tab:ablation", sci_cols={"feature_mmd"}))

    # Runtime.
    p = root / "pinc_runtime.csv"
    if p.exists():
        df = pd.read_csv(p)
        df = df.rename(columns={"mean": "runtime mean (s)", "std": "runtime std (s)", "count": "runs"})
        _write(out / "table_runtime.tex", _latex_table(
            df, "Mean per-run wall-clock runtime per method (CPU).", "tab:runtime"))

    # Biological case study (module/pathway-aware holdout).
    p = root / "module_case_study_summary.csv"
    if not p.exists():
        p = root / "pinc_pathway_case_study.csv"
    if p.exists():
        from pinc.reporting.model_names import display_model_name
        df = pd.read_csv(p)
        n_modules = int(df["modules_evaluated"].iloc[0]) if "modules_evaluated" in df.columns and len(df) else 5
        n_seeds = int(df["runs"].iloc[0] // n_modules) if "runs" in df.columns and n_modules else 5
        if "neighbor_module_hit_rate_mean" in df.columns:
            g = df.copy()
            g["method"] = g["model"].map(display_model_name) if "model" in g.columns else g["method"]
            g = g.rename(columns={
                "neighbor_module_hit_rate_mean": "module hit-rate (mean)",
                "neighbor_module_hit_rate_std": "module hit-rate (std)",
            })
            cols = ["method", "module hit-rate (mean)", "module hit-rate (std)", "runs"]
            g = g[[c for c in cols if c in g.columns]]
        else:
            g = df.groupby("model").agg(
                neighbor_module_hit_rate_mean=("neighbor_module_hit_rate", "mean"),
                neighbor_module_hit_rate_std=("neighbor_module_hit_rate", "std"),
                runs=("neighbor_module_hit_rate", "count"),
            ).reset_index()
            g["method"] = g["model"].map(display_model_name)
            g = g.rename(columns={
                "neighbor_module_hit_rate_mean": "module hit-rate (mean)",
                "neighbor_module_hit_rate_std": "module hit-rate (std)",
            }).drop(columns=["model"], errors="ignore")
        g = g.sort_values("module hit-rate (mean)", ascending=False)
        _write(out / "table_case_study.tex", _latex_table(
            g,
            f"Multi-module biological case study ({n_modules} annotation-derived modules, {n_seeds} seeds each). "
            "Module hit-rate is the fraction of inserted candidate-to-protein edges that connect to the held-out "
            "proteins' target functional module (mean over modules and seeds).",
            "tab:case_study", nd=4))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
