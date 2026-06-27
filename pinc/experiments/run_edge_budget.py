from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from pinc.baselines import run_baseline
from pinc.data import load_ppi_network
from pinc.eval.metrics import evaluate_all, insertion_budget_metrics
from pinc.experiments.run_protein_holdout import run_pinc
from pinc.splits import protein_holdout
from pinc.utils import apply_feature_mode, ensure_dir, set_seed

BUDGET_METRICS = [
    "hidden_neighbor_precision_at_k",
    "hidden_neighbor_recall_at_k",
    "attachment_ap_comparable",
    "attachment_auc_comparable",
    "average_inserted_degree",
    "total_inserted_edges",
]


def _run_method(model_name, split, num_candidates, seed, args, k):
    local = copy(args)
    local.k = k
    if model_name in {"pinc", "pinc_model"}:
        return run_pinc(split.observed_data, num_candidates, seed, local)
    return run_baseline(
        model_name,
        split.observed_data,
        num_candidates,
        seed=seed,
        k=k,
        threshold=args.attachment_threshold,
        epochs=args.epochs,
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Same-edge-budget evaluation: compare all methods at a common per-node edge budget."
    )
    parser.add_argument("--datasets", nargs="+", default=["ppi"])
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data_root", default="data/real")
    parser.add_argument("--ppi_root", default=None)
    parser.add_argument("--ppi_mode", default="selected_graph")
    parser.add_argument("--ppi_graph_index", type=int, default=0)
    parser.add_argument("--ppi_max_nodes", type=int, default=None)
    parser.add_argument("--holdout_ratios", nargs="+", type=float, default=[0.10])
    parser.add_argument("--ratios", nargs="+", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split_strategy", default="degree_stratified")
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--models", nargs="+", default=["pinc", "random", "preferential", "knn_raw", "vgae", "sage_attach", "link_prediction", "degree_corrected_random", "module_aware"])
    parser.add_argument("--budget_k_sweep", nargs="+", type=int, default=[1, 2, 5, 10, 20])
    parser.add_argument("--output_dir", default="results/final")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--attachment_epochs", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--encoder", default="gcn")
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
    if args.dataset:
        args.datasets = [args.dataset]
    if args.ratios is not None:
        args.holdout_ratios = args.ratios
    if args.holdout is not None:
        args.split_strategy = args.holdout

    out = ensure_dir(Path(args.output_dir))
    budget_rows = []
    sweep_rows = []
    for dataset in args.datasets:
        base, _ = load_ppi_network(
            dataset, args.data_root, ppi_root=args.ppi_root, ppi_mode=args.ppi_mode,
            ppi_graph_index=args.ppi_graph_index, ppi_max_nodes=args.ppi_max_nodes,
        )
        data = apply_feature_mode(base, "raw")
        for ratio in args.holdout_ratios:
            for seed in args.seeds:
                set_seed(seed)
                split = protein_holdout(data, ratio, seed, args.split_strategy)
                num_candidates = len(split.hidden_node_ids)
                # Effective per-node edge budget chosen by PINC at the configured k.
                pinc_result = run_pinc(split.observed_data, num_candidates, seed, args)
                pinc_budget = insertion_budget_metrics(split, pinc_result["generated_x"], pinc_result["edge_index"])
                k_eff = max(1, int(round(pinc_budget["average_inserted_degree"])))
                for model_name in args.models:
                    set_seed(seed)
                    res = _run_method(model_name, split, num_candidates, seed, args, k_eff)
                    if res.get("status") != "ok":
                        continue
                    metrics = evaluate_all(split, res["generated_x"], res["edge_index"])
                    row = {"dataset": dataset, "holdout_ratio": ratio, "seed": seed, "model": model_name, "budget_k": k_eff}
                    for m in BUDGET_METRICS:
                        row[m] = metrics.get(m)
                    budget_rows.append(row)
                # Precision-recall / threshold sensitivity sweep over k.
                for k in args.budget_k_sweep:
                    for model_name in args.models:
                        set_seed(seed)
                        res = _run_method(model_name, split, num_candidates, seed, args, k)
                        if res.get("status") != "ok":
                            continue
                        metrics = evaluate_all(split, res["generated_x"], res["edge_index"])
                        sweep_rows.append({
                            "dataset": dataset, "holdout_ratio": ratio, "seed": seed, "model": model_name, "k": k,
                            "precision_at_k": metrics.get("hidden_neighbor_precision_at_k"),
                            "recall_at_k": metrics.get("hidden_neighbor_recall_at_k"),
                            "average_inserted_degree": metrics.get("average_inserted_degree"),
                            "total_inserted_edges": metrics.get("total_inserted_edges"),
                        })
        pd.DataFrame(budget_rows).to_csv(out / "pinc_same_edge_budget.csv", index=False)
        pd.DataFrame(sweep_rows).to_csv(out / "pinc_pr_sensitivity.csv", index=False)

    budget = pd.DataFrame(budget_rows)
    if not budget.empty:
        agg = budget.groupby(["dataset", "model", "budget_k"], as_index=False)[BUDGET_METRICS].mean()
        agg.to_csv(out / "pinc_same_edge_budget_summary.csv", index=False)
    budget.to_csv(out / "pinc_same_edge_budget.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(out / "pinc_pr_sensitivity.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
