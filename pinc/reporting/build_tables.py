from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from pinc.utils import ensure_dir
from pinc.reporting.model_names import apply_model_display_names


TABLE_MAP = {
    "main_protein_holdout_results.csv": "MANUSCRIPT_Table_endpoint_recovery.csv",
    "ppi_dataset_summary.csv": "MANUSCRIPT_Table_dataset_statistics.csv",
    "sensitivity_grid.csv": "MANUSCRIPT_Table_sensitivity.csv",
    "scalability.csv": "MANUSCRIPT_Table_runtime_scalability.csv",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build manuscript-ready CSV tables from PINC PPI results.")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args(argv)
    root = Path(args.results_dir)
    summary = root / "summary"
    tables = ensure_dir(root / "tables")
    for source, target in TABLE_MAP.items():
        src = summary / source
        if src.exists():
            try:
                apply_model_display_names(pd.read_csv(src)).to_csv(tables / target, index=False)
            except EmptyDataError:
                pd.DataFrame().to_csv(tables / target, index=False)
    dataset_summary = summary / "ppi_dataset_summary.csv"
    if dataset_summary.exists():
        ds = pd.read_csv(dataset_summary)
        rename = {
            "num_nodes": "proteins",
            "num_edges": "interactions",
            "feature_dim": "feature dimension",
            "num_function_labels": "function labels",
            "average_degree": "average degree",
        }
        cols = [
            "dataset",
            "domain",
            "num_nodes",
            "num_edges",
            "feature_dim",
            "num_function_labels",
            "density",
            "average_degree",
            "num_connected_components",
        ]
        ds[[c for c in cols if c in ds.columns]].rename(columns=rename).to_csv(
            tables / "table_dataset_statistics.csv", index=False
        )
    raw = root / "raw" / "protein_holdout_results.csv"
    if raw.exists():
        df = apply_model_display_names(pd.read_csv(raw))
        ok = df[df.get("status", "") == "ok"].copy()
        if not ok.empty:
            cols = [
                c
                for c in [
                    "dataset",
                    "holdout_ratio",
                    "feature_mode",
                    "model",
                    "density_error",
                    "average_degree_error",
                    "feature_mmd",
                    "hidden_neighbor_precision_at_k",
                    "hidden_neighbor_recall_at_k",
                    "module_preservation_score",
                    "pathway_enrichment_consistency",
                ]
                if c in ok.columns
            ]
            ok[cols].to_csv(tables / "baseline_comparison.csv", index=False)
            if "model" in ok.columns:
                ok[ok["model"].isin(["PINC", "VGAE/GAE"])][cols].to_csv(
                    tables / "ablation_feature_generation.csv", index=False
                )
                ok[ok["model"].isin(["PINC", "Random insertion", "Preferential attachment", "GraphSAGE + learned attachment"])][
                    cols
                ].to_csv(tables / "ablation_attachment_strategy.csv", index=False)
            table_b_cols = [
                c
                for c in [
                    "dataset",
                    "model",
                    "hidden_neighbor_precision_at_k",
                    "hidden_neighbor_recall_at_k",
                    "attachment_auc_comparable",
                    "attachment_ap_comparable",
                    "feature_mmd",
                    "module_preservation_score",
                ]
                if c in ok.columns
            ]
            ok[table_b_cols].to_csv(tables / "table_endpoint_recovery.csv", index=False)
    downstream = root / "raw" / "downstream_classification.csv"
    if downstream.exists():
        down = apply_model_display_names(pd.read_csv(downstream))
        cols = [
            c
            for c in [
                "dataset",
                "model",
                "observed_incomplete_micro_f1",
                "augmented_graph_micro_f1",
                "full_graph_reference_micro_f1",
                "observed_incomplete_macro_f1",
                "augmented_graph_macro_f1",
                "full_graph_reference_macro_f1",
            ]
            if c in down.columns
        ]
        down[cols].to_csv(tables / "table_function_prediction.csv", index=False)
    ablation = summary / "pinc_ablation.csv"
    if ablation.exists():
        apply_model_display_names(pd.read_csv(ablation)).to_csv(tables / "table_ablation_results.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
