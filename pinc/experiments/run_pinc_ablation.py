from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from pinc.data import load_ppi_network
from pinc.eval.metrics import evaluate_all
from pinc.experiments.run_protein_holdout import run_pinc_ablation
from pinc.splits import protein_holdout
from pinc.utils import apply_feature_mode, ensure_dir, set_seed


ABLATION_MODELS = [
    "pinc_decoder_only",
    "pinc_preferential_blend",
    "pinc_feature_mmd",
    "pinc_role_interpolation",
    "pinc_hybrid_feature_hybrid_attachment",
]

DISPLAY = {
    "pinc_decoder_only": "PINC (decoder only)",
    "pinc_preferential_blend": "PINC + preferential blend",
    "pinc_feature_mmd": "PINC + feature MMD loss",
    "pinc_role_interpolation": "PINC + role interpolation",
    "pinc_hybrid_feature_hybrid_attachment": "PINC (hybrid feature + hybrid attachment)",
}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PINC component ablation grid on PPI networks.")
    parser.add_argument("--datasets", nargs="+", default=["ppi"])
    parser.add_argument("--data_root", default="data/real")
    parser.add_argument("--dataset_root", default=None)
    parser.add_argument("--ppi_root", default=None)
    parser.add_argument("--ppi_mode", default="selected_graph", choices=["selected_graph", "disjoint_union"])
    parser.add_argument("--ppi_graph_index", type=int, default=0)
    parser.add_argument("--ppi_max_nodes", type=int, default=None)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--holdout_ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--models", nargs="+", default=ABLATION_MODELS)
    parser.add_argument("--feature_mode", default="raw")
    parser.add_argument("--split_strategy", default="degree_stratified")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--attachment_epochs", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--encoder", default="gcn", choices=["gcn", "sage", "gat"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--attachment_threshold", type=float, default=0.0)
    parser.add_argument("--pinc_feature_mode", default="hybrid_feature")
    parser.add_argument("--pinc_attachment_mode", default="hybrid")
    parser.add_argument("--feature_mmd_weight", type=float, default=0.5)
    parser.add_argument("--feature_centroid_weight", type=float, default=0.5)
    parser.add_argument("--interpolation_lambda", type=float, default=0.5)
    parser.add_argument("--hybrid_alpha", type=float, default=0.6)
    parser.add_argument("--hybrid_beta", type=float, default=0.2)
    parser.add_argument("--hybrid_gamma", type=float, default=0.1)
    parser.add_argument("--hybrid_delta", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.dataset_root:
        args.data_root = args.dataset_root

    out = Path(args.output_dir)
    raw_dir = ensure_dir(out / "raw")
    summary_dir = ensure_dir(out / "summary")
    table_dir = ensure_dir(out / "tables")
    rows = []
    for dataset in args.datasets:
        base, _ = load_ppi_network(
            dataset,
            args.data_root,
            ppi_root=args.ppi_root,
            ppi_mode=args.ppi_mode,
            ppi_graph_index=args.ppi_graph_index,
            ppi_max_nodes=args.ppi_max_nodes,
        )
        data = apply_feature_mode(base, args.feature_mode)
        for ratio in args.holdout_ratios:
            for seed in args.seeds:
                set_seed(seed)
                split = protein_holdout(data, ratio, seed, args.split_strategy)
                for model_name in args.models:
                    row = {
                        "dataset": dataset,
                        "holdout_ratio": ratio,
                        "seed": seed,
                        "model": model_name,
                        "model_label": DISPLAY.get(model_name, model_name),
                    }
                    try:
                        result = run_pinc_ablation(model_name, split.observed_data, len(split.hidden_node_ids), seed, args)
                        row["status"] = result["status"]
                        if result["status"] == "ok":
                            row.update(evaluate_all(split, result["generated_x"], result["edge_index"]))
                            row["pinc_feature_mode"] = result.get("pinc_feature_mode")
                            row["pinc_attachment_mode"] = result.get("pinc_attachment_mode")
                        else:
                            row["reason"] = result.get("reason", "unavailable")
                    except Exception as exc:
                        row["status"] = "not_run"
                        row["reason"] = str(exc)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_dir / "pinc_ablation_raw.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.to_csv(raw_dir / "pinc_ablation_raw.csv", index=False)
    metrics = [
        "feature_mmd",
        "hidden_neighbor_precision_at_k",
        "hidden_neighbor_recall_at_k",
        "attachment_auc_comparable",
        "attachment_ap_comparable",
        "module_preservation_score",
    ]
    ok = raw[raw["status"] == "ok"]
    present = [m for m in metrics if m in ok.columns]
    if not ok.empty and present:
        summary = ok.groupby(["dataset", "holdout_ratio", "model", "model_label"], dropna=False)[present].agg(["mean", "std", "count"]).reset_index()
        summary.columns = ["_".join([str(c) for c in col if c != ""]).rstrip("_") for col in summary.columns]
    else:
        summary = pd.DataFrame()
    summary.to_csv(summary_dir / "pinc_ablation.csv", index=False)
    summary.to_csv(table_dir / "table_ablation_results.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
