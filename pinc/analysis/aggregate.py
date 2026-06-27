"""Aggregate raw experiment CSVs into the canonical ``pinc_*.csv`` artifacts.

All manuscript tables are generated from these files, so numbers in the paper always
trace back to released CSVs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pinc.reporting.model_names import display_model_name

RECOVERY_METRICS = [
    "hidden_neighbor_precision_at_k",
    "hidden_neighbor_recall_at_k",
    "attachment_ap_comparable",
    "attachment_auc_comparable",
    "feature_mmd",
    "density_error",
    "average_degree_error",
    "clustering_error",
    "connected_components_error",
    "average_inserted_degree",
    "total_inserted_edges",
    "module_preservation_score",
    "pathway_enrichment_consistency",
    "runtime_sec",
]


def _sci(x: float) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "n/a"
    if x == 0:
        return "0 (exactly)"
    return f"{x:.2e}".replace("e", " \\times 10^{") + "}"


def _mean_std(group: pd.DataFrame, metrics):
    out = {}
    for m in metrics:
        if m in group.columns:
            vals = group[m].dropna().astype(float)
            if len(vals):
                out[f"{m}_mean"] = vals.mean()
                out[f"{m}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
                out[f"{m}_n"] = int(len(vals))
    return out


def aggregate(input_dir: str | Path) -> None:
    root = Path(input_dir)
    raw_path = root / "raw" / "protein_holdout_results.csv"
    raw = pd.read_csv(raw_path)
    raw["method"] = raw["model"].map(display_model_name)
    ok = raw[raw["status"] == "ok"].copy()

    # 1. Canonical raw runs.
    raw.to_csv(root / "pinc_raw_runs.csv", index=False)

    # 2. Summary by dataset.
    rows = []
    for (dataset, method), g in ok.groupby(["dataset", "method"]):
        rows.append({"dataset": dataset, "method": method, **_mean_std(g, RECOVERY_METRICS)})
    pd.DataFrame(rows).to_csv(root / "pinc_summary_by_dataset.csv", index=False)

    # 3. Summary by holdout ratio.
    rows = []
    for (dataset, ratio, method), g in ok.groupby(["dataset", "holdout_ratio", "method"]):
        rows.append({"dataset": dataset, "holdout_ratio": ratio, "method": method, **_mean_std(g, RECOVERY_METRICS)})
    pd.DataFrame(rows).to_csv(root / "pinc_summary_by_holdout.csv", index=False)

    # 4. MMD in scientific notation with feature-origin annotation.
    mmd_rows = []
    origin = ok.groupby("method")["feature_origin"].first() if "feature_origin" in ok.columns else {}
    for method, g in ok.groupby("method"):
        vals = g["feature_mmd"].dropna().astype(float)
        mean = float(vals.mean()) if len(vals) else float("nan")
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        mmd_rows.append({
            "method": method,
            "feature_origin": origin.get(method, "see method") if hasattr(origin, "get") else "see method",
            "feature_mmd_mean": mean,
            "feature_mmd_std": std,
            "feature_mmd_scientific": _sci(mean),
        })
    pd.DataFrame(mmd_rows).to_csv(root / "pinc_mmd_scientific_notation.csv", index=False)

    # 5. Module preservation.
    if "module_preservation_score" in ok.columns:
        mp = ok.groupby("method")["module_preservation_score"].agg(["mean", "std", "count"]).reset_index()
        mp.to_csv(root / "pinc_module_preservation.csv", index=False)

    # 6. Runtime.
    if "runtime_sec" in ok.columns:
        rt = ok.groupby("method")["runtime_sec"].agg(["mean", "std", "count"]).reset_index()
        rt.to_csv(root / "pinc_runtime.csv", index=False)

    # 7. Downstream protein-function prediction.
    down_path = root / "raw" / "downstream_classification.csv"
    if down_path.exists():
        down = pd.read_csv(down_path)
        down["method"] = down["model"].map(display_model_name)
        d_ok = down[down.get("status", "ok") == "ok"]
        cols = [c for c in [
            "observed_incomplete_micro_f1", "augmented_graph_micro_f1", "full_graph_reference_micro_f1", "delta_to_full_micro_f1",
            "observed_incomplete_macro_f1", "augmented_graph_macro_f1", "full_graph_reference_macro_f1", "delta_to_full_macro_f1",
            "observed_incomplete_micro_auroc", "augmented_graph_micro_auroc", "full_graph_reference_micro_auroc", "delta_to_full_micro_auroc",
            "observed_incomplete_macro_auroc", "augmented_graph_macro_auroc", "full_graph_reference_macro_auroc", "delta_to_full_macro_auroc",
        ] if c in d_ok.columns]
        rows = []
        for method, g in d_ok.groupby("method"):
            row = {"method": method}
            for c in cols:
                vals = g[c].dropna().astype(float)
                if len(vals):
                    row[f"{c}_mean"] = vals.mean()
                    row[f"{c}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
            rows.append(row)
        pd.DataFrame(rows).to_csv(root / "pinc_downstream_function_prediction.csv", index=False)

    # 8. Cross-dataset summary (completed datasets only).
    status_path = root / "pinc_dataset_status.csv"
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()
    cross_rows = []
    summary_ds = pd.read_csv(root / "pinc_summary_by_dataset.csv")
    for _, row in summary_ds.iterrows():
        ds = row["dataset"]
        st = "completed"
        if not status.empty and "dataset" in status.columns:
            match = status[status["dataset"] == ds]
            if len(match):
                st = str(match.iloc[0].get("run_status", "completed"))
        cross_rows.append({
            "dataset": ds,
            "run_status": st,
            "method": row["method"],
            "hidden_neighbor_precision_at_k": row.get("hidden_neighbor_precision_at_k_mean"),
            "hidden_neighbor_recall_at_k": row.get("hidden_neighbor_recall_at_k_mean"),
            "attachment_ap_comparable": row.get("attachment_ap_comparable_mean"),
            "attachment_auc_comparable": row.get("attachment_auc_comparable_mean"),
            "feature_mmd": row.get("feature_mmd_mean"),
            "average_inserted_degree": row.get("average_inserted_degree_mean"),
            "module_preservation_score": row.get("module_preservation_score_mean"),
            "runtime_sec": row.get("runtime_sec_mean"),
        })
    if status_path.exists() and not status.empty:
        for _, srow in status.iterrows():
            if str(srow.get("run_status", "")).lower().startswith("not"):
                cross_rows.append({"dataset": srow["dataset"], "run_status": srow["run_status"], "method": "n/a"})
    pd.DataFrame(cross_rows).to_csv(root / "cross_dataset_summary.csv", index=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate raw PINC runs into canonical CSV artifacts.")
    parser.add_argument("--input", default="results/final")
    args = parser.parse_args(argv)
    aggregate(args.input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
