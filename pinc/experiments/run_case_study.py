from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from pinc.baselines import run_baseline
from pinc.data import load_ppi_network
from pinc.experiments.run_protein_holdout import run_pinc
from pinc.splits.protein_holdout import ProteinHoldoutSplit, protein_holdout
from pinc.utils import apply_feature_mode, ensure_dir, set_seed


def _dominant_module_labels(data) -> Tuple[np.ndarray, str]:
    y = getattr(data, "y", None)
    if torch.is_tensor(y) and y.numel() and y.dim() > 1 and y.size(1) > 1:
        return y.argmax(dim=1).cpu().numpy(), "function-label module (annotation-derived)"
    if torch.is_tensor(y) and y.numel():
        return y.view(-1).cpu().numpy(), "function-label module (annotation-derived)"
    raise ValueError("Multi-module case study requires multilabel or single-label annotations.")


def _select_modules(module_labels: np.ndarray, min_size: int, max_modules: int) -> List[int]:
    counts = pd.Series(module_labels).value_counts()
    eligible = [int(m) for m, c in counts.items() if c >= min_size]
    return eligible[:max_modules]


def _module_targeted_holdout(data, module_id: int, module_labels: np.ndarray, holdout_ratio: float, seed: int) -> ProteinHoldoutSplit:
    """Hold out proteins belonging to one functional module (plus all incident edges)."""
    rng = np.random.default_rng(seed)
    in_mod = np.where(module_labels == module_id)[0].tolist()
    n_holdout = max(1, int(round(holdout_ratio * len(in_mod))))
    hidden = rng.choice(in_mod, size=min(n_holdout, len(in_mod)), replace=False).tolist()
    hidden_set = set(int(i) for i in hidden)
    observed_nodes = [i for i in range(data.num_nodes) if i not in hidden_set]
    src, dst = data.edge_index
    hidden_mask = torch.tensor([(int(s) in hidden_set) or (int(d) in hidden_set) for s, d in zip(src, dst)], dtype=torch.bool)
    hidden_edges = data.edge_index[:, hidden_mask].clone()
    from pinc.utils import relabel_subgraph

    observed_data, old_to_new, new_to_old = relabel_subgraph(data, observed_nodes)
    return ProteinHoldoutSplit(
        observed_data=observed_data,
        hidden_node_ids=torch.tensor(sorted(hidden_set), dtype=torch.long),
        hidden_edges=hidden_edges,
        full_data_reference=data.clone(),
        old_to_observed=old_to_new,
        observed_to_old=new_to_old,
        strategy=f"module_{module_id}",
        seed=seed,
        holdout_ratio=holdout_ratio,
    )


def _neighbor_module_consistency(split, generated_edges, module_labels, target_module: int) -> Dict[str, float]:
    n_obs = split.observed_data.num_nodes
    if generated_edges.numel() == 0:
        return {"neighbor_module_hit_rate": 0.0, "neighbor_edges_considered": 0}
    src, dst = generated_edges
    hits, total = 0, 0
    for s, d in zip(src.tolist(), dst.tolist()):
        obs = None
        if s >= n_obs and d < n_obs:
            obs = d
        elif d >= n_obs and s < n_obs:
            obs = s
        if obs is None:
            continue
        old = split.observed_to_old.get(int(obs))
        if old is None or old >= len(module_labels):
            continue
        total += 1
        if int(module_labels[old]) == int(target_module):
            hits += 1
    return {
        "neighbor_module_hit_rate": float(hits / total) if total else 0.0,
        "neighbor_edges_considered": total,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-module biological case study for PINC.")
    parser.add_argument("--datasets", nargs="+", default=["dgl_ppi"])
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data_root", default="data/real")
    parser.add_argument("--ppi_root", default="data/real/ppi")
    parser.add_argument("--ppi_mode", default="selected_graph")
    parser.add_argument("--ppi_graph_index", type=int, default=0)
    parser.add_argument("--ppi_max_nodes", type=int, default=None)
    parser.add_argument("--holdout_ratio", type=float, default=0.10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--num_modules", type=int, default=5)
    parser.add_argument("--min_module_size", type=int, default=20)
    parser.add_argument("--models", nargs="+", default=["pinc", "preferential", "random", "module_aware"])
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

    out = ensure_dir(Path(args.output_dir))
    per_rows, summary_rows = [], []
    for dataset in args.datasets:
        base, _ = load_ppi_network(
            dataset, args.data_root, ppi_root=args.ppi_root, ppi_mode=args.ppi_mode,
            ppi_graph_index=args.ppi_graph_index, ppi_max_nodes=args.ppi_max_nodes,
        )
        data = apply_feature_mode(base, "raw")
        module_labels, module_kind = _dominant_module_labels(data)
        modules = _select_modules(module_labels, args.min_module_size, args.num_modules)
        if len(modules) < args.num_modules:
            print(f"Warning: only {len(modules)} modules with size >= {args.min_module_size}")
        for module_id in modules:
            mod_size = int((module_labels == module_id).sum())
            for seed in args.seeds:
                set_seed(seed)
                split = _module_targeted_holdout(data, module_id, module_labels, args.holdout_ratio, seed)
                num_candidates = len(split.hidden_node_ids)
                for model_name in args.models:
                    set_seed(seed)
                    if model_name in {"pinc", "pinc_model"}:
                        res = run_pinc(split.observed_data, num_candidates, seed, args)
                    else:
                        res = run_baseline(
                            model_name, split.observed_data, num_candidates,
                            seed=seed, k=args.k, threshold=args.attachment_threshold, epochs=args.epochs,
                        )
                    if res.get("status") != "ok":
                        continue
                    cons = _neighbor_module_consistency(split, res["edge_index"], module_labels, module_id)
                    per_rows.append({
                        "dataset": dataset,
                        "module_id": module_id,
                        "module_size": mod_size,
                        "seed": seed,
                        "module_kind": module_kind,
                        "model": model_name,
                        "held_out_proteins": num_candidates,
                        **cons,
                    })
    per = pd.DataFrame(per_rows)
    per.to_csv(out / "module_case_study_per_module.csv", index=False)
    if not per.empty:
        summary = per.groupby(["dataset", "model"]).agg(
            neighbor_module_hit_rate_mean=("neighbor_module_hit_rate", "mean"),
            neighbor_module_hit_rate_std=("neighbor_module_hit_rate", "std"),
            modules_evaluated=("module_id", "nunique"),
            runs=("neighbor_module_hit_rate", "count"),
        ).reset_index()
        summary.to_csv(out / "module_case_study_summary.csv", index=False)
        # Backward-compatible aggregate file.
        per.groupby(["dataset", "seed", "model"]).agg(
            neighbor_module_hit_rate=("neighbor_module_hit_rate", "mean"),
            target_module=("module_id", "first"),
        ).reset_index().to_csv(out / "pinc_pathway_case_study.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
