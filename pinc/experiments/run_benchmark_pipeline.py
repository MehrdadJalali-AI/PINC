"""Multi-dataset PINC benchmark pipeline.

Runs PINC and baselines on every processed benchmark subnetwork, plus the native DGL
PPI benchmark, then aggregates everything into the manuscript-ready CSV package.

All numbers in the manuscript must come from the CSVs this script writes; nothing is
hand-typed. Failed/skipped datasets are recorded with reasons (never silently dropped),
and there is no silent fallback to DGL PPI.

PINC inserted nodes are candidate protein-like insertions for robustness testing, not
discovered proteins.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import torch

from pinc.baselines import run_baseline
from pinc.data import load_ppi_network
from pinc.eval.metrics import evaluate_all, insertion_budget_metrics
from pinc.experiments.run_case_study import (
    _module_targeted_holdout,
    _neighbor_module_consistency,
    _select_modules,
)
from pinc.experiments.run_protein_holdout import FEATURE_ORIGIN, run_pinc
from pinc.reporting.model_names import display_model_name
from pinc.splits import check_split_leakage, protein_holdout
from pinc.utils import apply_feature_mode, ensure_dir, pyg_to_networkx, set_seed

# Consistent method ordering / set across all tables and figures.
FULL_METHODS = [
    "pinc",
    "preferential",
    "degree_corrected_random",
    "random",
    "knn_raw",
    "link_prediction",
    "module_aware",
    "vgae",
    "sage_attach",
]
GNN_METHODS = {"vgae", "sage_attach"}  # parametric; may be skipped on large graphs
CORE_METHODS = ["pinc", "preferential", "degree_corrected_random", "random", "knn_raw"]
CASE_STUDY_METHODS = ["pinc", "preferential", "random", "module_aware"]

PINC_DEFAULTS = dict(
    hidden_dim=64,
    latent_dim=32,
    encoder="gcn",
    epochs=30,
    attachment_epochs=10,
    k=10,
    attachment_threshold=0.5,
    device="cpu",
    pinc_feature_mode="hybrid_feature",
    pinc_attachment_mode="hybrid",
    feature_mmd_weight=0.5,
    feature_centroid_weight=0.5,
    interpolation_lambda=0.5,
    hybrid_alpha=0.6,
    hybrid_beta=0.2,
    hybrid_gamma=0.1,
    hybrid_delta=0.1,
)

# Representative datasets for the threshold sweep and case study (Parts G/H).
REPRESENTATIVE = [
    "dgl_ppi",
    "huri_human",
    "string_human_score700",
    "biogrid_human",
    "intact_human",
]

MIN_NODES = 50  # graphs smaller than this are skipped with a reason


@dataclass
class DatasetTask:
    key: str            # canonical label, e.g. "biogrid_human" / "string_yeast_score700"
    dataset: str        # source database, e.g. "biogrid"
    organism: str
    filter_label: str
    edge_file: str
    node_file: str
    metadata_file: str
    sizes: Dict[int, dict] = field(default_factory=dict)  # max_nodes -> summary row


def _pinc_args(**overrides) -> SimpleNamespace:
    cfg = dict(PINC_DEFAULTS)
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


# --------------------------------------------------------------------------- #
# Part B: discovery
# --------------------------------------------------------------------------- #
def discover_datasets(summary_csv: Path) -> tuple[List[DatasetTask], List[dict]]:
    """Read the benchmark summary and build per-dataset tasks. Returns (tasks, skipped)."""
    df = pd.read_csv(summary_csv)
    tasks: Dict[str, DatasetTask] = {}
    skipped: List[dict] = []
    for _, row in df.iterrows():
        dataset = str(row["dataset"])
        organism = str(row["organism"])
        filt = str(row["filter"])
        max_nodes = row["max_nodes_requested"]
        if str(max_nodes) == "full" or organism == "NA":
            # 'full' HuRI handled via the capped variants; NA-organism (negatives) skip.
            if organism == "NA":
                skipped.append({"dataset": dataset, "organism": organism, "filter": filt,
                                "reason": "no organism label (negative/control set)"})
            continue
        try:
            max_nodes = int(max_nodes)
        except (TypeError, ValueError):
            continue
        # Canonical key: include score threshold for STRING to avoid mixing.
        if dataset == "string" and "score" in filt:
            score = filt.replace("physical_", "")
            key = f"{dataset}_{organism}_{score}"
        else:
            key = f"{dataset}_{organism}"
        final_nodes = int(row["final_num_nodes"])
        if final_nodes < MIN_NODES:
            skipped.append({"dataset": key, "organism": organism, "filter": filt,
                            "max_nodes": max_nodes, "final_num_nodes": final_nodes,
                            "reason": f"graph too small (<{MIN_NODES} nodes after filtering)"})
            continue
        if key not in tasks:
            tasks[key] = DatasetTask(
                key=key, dataset=dataset, organism=organism, filter_label=filt,
                edge_file=str(row["output_edge_file"]),
                node_file=str(row["output_edge_file"]).replace("_edges.csv", "_nodes.csv"),
                metadata_file=str(row["output_metadata_file"]),
            )
        tasks[key].sizes[max_nodes] = {
            "final_num_nodes": final_nodes,
            "final_num_edges": int(row["final_num_edges"]),
            "edge_file": str(row["output_edge_file"]),
            "metadata_file": str(row["output_metadata_file"]),
        }
    return list(tasks.values()), skipped


def load_task(task: DatasetTask, max_nodes: int, data_root: str, ppi_root: str | None):
    """Load a dataset task at a given node cap, returning (data_struct, meta)."""
    if task.key == "dgl_ppi":
        base, meta = load_ppi_network("dgl_ppi", data_root, ppi_root=ppi_root, ppi_max_nodes=max_nodes)
    else:
        size = task.sizes.get(max_nodes)
        edge_file = size["edge_file"] if size else task.edge_file
        meta_file = size["metadata_file"] if size else task.metadata_file
        node_file = edge_file.replace("_edges.csv", "_nodes.csv")
        base, meta = load_ppi_network(
            "processed_benchmark", data_root,
            edge_path=edge_file, node_path=node_file, metadata_path=meta_file,
            dataset_name=task.key, organism=task.organism,
        )
    # DGL ships biological features; processed benchmarks use topological fallback.
    feature_mode = "raw" if (task.key == "dgl_ppi" and getattr(base, "x", None) is not None and base.x.size(1) > 1) else "structural_only"
    data = apply_feature_mode(base, feature_mode)
    meta["feature_mode"] = feature_mode
    meta["has_labels"] = bool(getattr(base, "y", None) is not None and base.y.numel())
    return base, data, meta, feature_mode


# --------------------------------------------------------------------------- #
# Part D/E: holdout benchmark
# --------------------------------------------------------------------------- #
def run_holdout_for_dataset(
    task: DatasetTask, data, meta, max_nodes: int, seeds: Sequence[int], ratio: float,
    methods: Sequence[str], split_strategy: str, raw_dir: Path, log,
) -> List[dict]:
    rows: List[dict] = []
    graph_size = int(data.num_nodes)
    for seed in seeds:
        set_seed(seed)
        try:
            split = protein_holdout(data, ratio, seed, split_strategy)
        except Exception as exc:
            for m in methods:
                rows.append(_status_row(task, max_nodes, graph_size, m, seed, ratio,
                                        "not_run", f"split failed: {exc}", meta))
            continue
        num_candidates = len(split.hidden_node_ids)
        leakage = check_split_leakage(split)
        for m in methods:
            if m in GNN_METHODS and max_nodes >= 5000:
                rows.append(_status_row(task, max_nodes, graph_size, m, seed, ratio,
                                        "not_run", "computational budget (parametric GNN on >=5000-node graph)", meta))
                continue
            start = time.perf_counter()
            row = _status_row(task, max_nodes, graph_size, m, seed, ratio, "ok", "", meta)
            row["num_held_out_proteins"] = num_candidates
            row["feature_origin"] = FEATURE_ORIGIN.get(m, "see method")
            row["leakage_ok"] = leakage["leakage_ok"]
            row["split_strategy"] = split_strategy
            try:
                if m in {"pinc", "pinc_model"}:
                    res = run_pinc(split.observed_data, num_candidates, seed, _pinc_args())
                else:
                    res = run_baseline(m, split.observed_data, num_candidates, seed=seed,
                                       k=PINC_DEFAULTS["k"], threshold=PINC_DEFAULTS["attachment_threshold"],
                                       epochs=PINC_DEFAULTS["epochs"])
                row["status"] = res.get("status", "not_run")
                if row["status"] == "ok":
                    row.update(evaluate_all(split, res["generated_x"], res["edge_index"]))
                else:
                    row["reason"] = res.get("reason", "unavailable")
            except Exception as exc:
                row["status"] = "not_run"
                row["reason"] = str(exc)[:200]
            row["runtime_sec"] = time.perf_counter() - start
            rows.append(row)
        log(f"    [{task.key} n={graph_size} seed={seed}] holdout done")
        pd.DataFrame(rows).to_csv(raw_dir / f"holdout_{task.key}_{max_nodes}.csv", index=False)
    return rows


def _status_row(task, max_nodes, graph_size, model, seed, ratio, status, reason, meta) -> dict:
    return {
        "dataset": task.key,
        "organism": task.organism,
        "source_database": task.dataset,
        "filter": task.filter_label,
        "max_nodes": max_nodes,
        "graph_size": graph_size,
        "model": model,
        "method": display_model_name(model),
        "seed": seed,
        "holdout_ratio": ratio,
        "status": status,
        "reason": reason,
        "feature_mode": meta.get("feature_mode"),
        "has_labels": meta.get("has_labels", False),
    }


# --------------------------------------------------------------------------- #
# Part F: same-edge-budget
# --------------------------------------------------------------------------- #
def run_same_edge_budget(task, data, meta, max_nodes, seeds, ratio, methods, raw_dir, log) -> List[dict]:
    rows: List[dict] = []
    graph_size = int(data.num_nodes)
    for seed in seeds:
        set_seed(seed)
        try:
            split = protein_holdout(data, ratio, seed, "degree_stratified")
        except Exception as exc:
            log(f"    [{task.key}] same-edge-budget split failed: {exc}")
            continue
        num_candidates = len(split.hidden_node_ids)
        try:
            pinc_res = run_pinc(split.observed_data, num_candidates, seed, _pinc_args())
            pinc_budget = insertion_budget_metrics(split, pinc_res["generated_x"], pinc_res["edge_index"])
            k_eff = max(1, int(round(pinc_budget["average_inserted_degree"])))
        except Exception as exc:
            log(f"    [{task.key}] same-edge-budget PINC failed: {exc}")
            continue
        for m in methods:
            if m in GNN_METHODS and max_nodes >= 5000:
                continue
            set_seed(seed)
            try:
                if m in {"pinc", "pinc_model"}:
                    res = run_pinc(split.observed_data, num_candidates, seed, _pinc_args(k=k_eff))
                else:
                    res = run_baseline(m, split.observed_data, num_candidates, seed=seed,
                                       k=k_eff, threshold=PINC_DEFAULTS["attachment_threshold"], epochs=PINC_DEFAULTS["epochs"])
                if res.get("status") != "ok":
                    continue
                mt = evaluate_all(split, res["generated_x"], res["edge_index"])
            except Exception:
                continue
            rows.append({
                "dataset": task.key, "organism": task.organism, "graph_size": graph_size,
                "method": display_model_name(m), "model": m, "budget_k": k_eff,
                "P@k": mt.get("hidden_neighbor_precision_at_k"),
                "R@k": mt.get("hidden_neighbor_recall_at_k"),
                "AP": mt.get("attachment_ap_comparable"),
                "AUC": mt.get("attachment_auc_comparable"),
                "avg_inserted_degree": mt.get("average_inserted_degree"),
                "total_inserted_edges": mt.get("total_inserted_edges"),
                "seed": seed, "holdout_ratio": ratio,
            })
        log(f"    [{task.key} n={graph_size} seed={seed}] same-edge-budget done (k_eff={k_eff})")
        pd.DataFrame(rows).to_csv(raw_dir / f"sameedge_{task.key}_{max_nodes}.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
# Part G: threshold sensitivity
# --------------------------------------------------------------------------- #
def run_threshold_sensitivity(task, data, meta, max_nodes, seeds, ratio, methods, ks, raw_dir, log) -> List[dict]:
    rows: List[dict] = []
    graph_size = int(data.num_nodes)
    for seed in seeds:
        set_seed(seed)
        try:
            split = protein_holdout(data, ratio, seed, "degree_stratified")
        except Exception as exc:
            log(f"    [{task.key}] threshold split failed: {exc}")
            continue
        num_candidates = len(split.hidden_node_ids)
        for k in ks:
            for m in methods:
                set_seed(seed)
                try:
                    if m in {"pinc", "pinc_model"}:
                        res = run_pinc(split.observed_data, num_candidates, seed, _pinc_args(k=k))
                    else:
                        res = run_baseline(m, split.observed_data, num_candidates, seed=seed,
                                           k=k, threshold=PINC_DEFAULTS["attachment_threshold"], epochs=PINC_DEFAULTS["epochs"])
                    if res.get("status") != "ok":
                        continue
                    mt = evaluate_all(split, res["generated_x"], res["edge_index"])
                except Exception:
                    continue
                rows.append({
                    "dataset": task.key, "organism": task.organism, "graph_size": graph_size,
                    "method": display_model_name(m), "model": m, "k": k, "seed": seed,
                    "precision_at_k": mt.get("hidden_neighbor_precision_at_k"),
                    "recall_at_k": mt.get("hidden_neighbor_recall_at_k"),
                    "AP": mt.get("attachment_ap_comparable"),
                    "AUC": mt.get("attachment_auc_comparable"),
                })
        log(f"    [{task.key} n={graph_size} seed={seed}] threshold sweep done")
        pd.DataFrame(rows).to_csv(raw_dir / f"threshold_{task.key}_{max_nodes}.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
# Part H: module/community case study
# --------------------------------------------------------------------------- #
def _module_labels(base_data, data, log, task_key: str):
    """Use biological labels if available; otherwise detected communities."""
    y = getattr(data, "y", None)
    if torch.is_tensor(y) and y.numel():
        if y.dim() > 1 and y.size(1) > 1:
            return y.argmax(dim=1).cpu().numpy(), "function-label module (annotation-derived)"
        return y.view(-1).cpu().numpy(), "function-label module (annotation-derived)"
    g = pyg_to_networkx(data, undirected=True)
    try:
        comms = nx.community.greedy_modularity_communities(g)
    except Exception as exc:
        log(f"    [{task_key}] community detection failed: {exc}")
        return None, "none"
    labels = np.full(data.num_nodes, -1, dtype=int)
    for cid, nodes in enumerate(comms):
        for n in nodes:
            labels[int(n)] = cid
    return labels, "detected community (greedy modularity; NOT pathway-confirmed)"


def run_module_case_study(task, base_data, data, meta, max_nodes, seeds, methods, num_modules, min_size, raw_dir, log) -> List[dict]:
    rows: List[dict] = []
    labels, kind = _module_labels(base_data, data, log, task.key)
    if labels is None:
        return rows
    modules = _select_modules(labels, min_size, num_modules)
    if not modules:
        log(f"    [{task.key}] no modules with size>={min_size}; skipping case study")
        return rows
    for module_id in modules:
        mod_size = int((labels == module_id).sum())
        for seed in seeds:
            set_seed(seed)
            split = _module_targeted_holdout(data, module_id, labels, 0.10, seed)
            nc = len(split.hidden_node_ids)
            if nc == 0:
                continue
            for m in methods:
                set_seed(seed)
                try:
                    if m in {"pinc", "pinc_model"}:
                        res = run_pinc(split.observed_data, nc, seed, _pinc_args())
                    else:
                        res = run_baseline(m, split.observed_data, nc, seed=seed,
                                           k=PINC_DEFAULTS["k"], threshold=0.0, epochs=PINC_DEFAULTS["epochs"])
                    if res.get("status") != "ok":
                        continue
                    cons = _neighbor_module_consistency(split, res["edge_index"], labels, module_id)
                except Exception:
                    continue
                rows.append({
                    "dataset": task.key, "organism": task.organism,
                    "module_id": int(module_id), "module_size": mod_size,
                    "method": display_model_name(m), "model": m, "seed": seed,
                    "module_hit_rate": cons["neighbor_module_hit_rate"],
                    "inserted_edges": cons["neighbor_edges_considered"],
                    "notes": kind,
                })
        log(f"    [{task.key}] module {module_id} (size {mod_size}) done")
        pd.DataFrame(rows).to_csv(raw_dir / f"casestudy_{task.key}_{max_nodes}.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def make_run_dirs(base: Path) -> Dict[str, Path]:
    sub = {}
    for name in ["raw", "aggregated", "tables", "figures", "logs", "metadata"]:
        sub[name] = ensure_dir(base / name)
    return sub


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run PINC multi-dataset benchmark pipeline.")
    p.add_argument("--summary", default="data/processed/benchmark_subnetworks/benchmark_subnetwork_summary.csv")
    p.add_argument("--data-root", default="data/real")
    p.add_argument("--ppi-root", default="data/real/ppi")
    p.add_argument("--output-root", default="results/benchmark_runs")
    p.add_argument("--run-name", default=None, help="Defaults to a UTC timestamp.")
    p.add_argument("--primary-size", type=int, default=3000)
    p.add_argument("--scalability-sizes", type=int, nargs="*", default=[1200, 5000])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ratio", type=float, default=0.10)
    p.add_argument("--threshold-ks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    p.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset keys.")
    p.add_argument("--parts", nargs="+", default=["holdout", "scalability", "sameedge", "threshold", "casestudy"],
                   help="Subset of pipeline parts to run.")
    args = p.parse_args(argv)

    run_name = args.run_name or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_name
    dirs = make_run_dirs(run_dir)
    log_path = dirs["logs"] / "pipeline.log"

    def log(msg: str) -> None:
        stamp = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with log_path.open("a") as fh:
            fh.write(line + "\n")

    log(f"Run folder: {run_dir}")
    tasks, skipped = discover_datasets(Path(args.summary))
    if args.datasets:
        tasks = [t for t in tasks if t.key in set(args.datasets)]

    # Always include the native DGL PPI benchmark as the main detailed dataset.
    if not args.datasets or "dgl_ppi" in args.datasets:
        dgl = DatasetTask(key="dgl_ppi", dataset="dgl_ppi", organism="human",
                          filter_label="graphsage_ppi", edge_file="", node_file="", metadata_file="")
        dgl.sizes = {args.primary_size: {}, **{s: {} for s in args.scalability_sizes}}
        tasks = [dgl] + tasks

    coverage_rows: List[dict] = []
    for s in skipped:
        coverage_rows.append({
            "dataset": s.get("dataset"), "organism": s.get("organism", "NA"), "source": "processed_benchmark",
            "input_file": "", "num_nodes": s.get("final_num_nodes", 0), "num_edges": 0,
            "feature_dim": 0, "num_labels": 0, "holdout_type": "degree_stratified",
            "run_status": "skipped", "failure_reason": s.get("reason", ""), "notes": "",
        })

    log(f"Discovered {len(tasks)} dataset tasks; {len(skipped)} skipped.")
    for t in tasks:
        log(f"  TASK {t.key} ({t.organism}) sizes={sorted(t.sizes)}")

    run_metadata = {
        "run_name": run_name,
        "created_utc": datetime.utcnow().isoformat(),
        "primary_size": args.primary_size,
        "scalability_sizes": args.scalability_sizes,
        "seeds": args.seeds,
        "ratio": args.ratio,
        "parts": args.parts,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "methods": FULL_METHODS,
        "feature_provenance_note": "DGL PPI uses biological tissue features; processed benchmarks use topological fallback (structural_only).",
        "candidate_note": "PINC inserted nodes are candidate protein-like insertions for robustness testing, not discovered proteins.",
    }

    holdout_all: List[dict] = []
    sameedge_all: List[dict] = []
    threshold_all: List[dict] = []
    casestudy_all: List[dict] = []

    for task in tasks:
        log(f"=== DATASET {task.key} ===")
        # ---- primary + scalability holdout ----
        sizes_to_run = [args.primary_size]
        if "scalability" in args.parts:
            sizes_to_run += [s for s in args.scalability_sizes if s != args.primary_size]
        for max_nodes in sizes_to_run:
            if task.key != "dgl_ppi" and max_nodes not in task.sizes:
                coverage_rows.append({
                    "dataset": task.key, "organism": task.organism, "source": task.dataset,
                    "input_file": task.edge_file, "num_nodes": 0, "num_edges": 0,
                    "feature_dim": 0, "num_labels": 0, "holdout_type": "degree_stratified",
                    "run_status": "skipped", "failure_reason": f"no {max_nodes}-node subnetwork", "notes": "",
                })
                continue
            try:
                base_data, data, meta, fmode = load_task(task, max_nodes, args.data_root, args.ppi_root)
            except Exception as exc:
                log(f"  LOAD FAILED {task.key} @ {max_nodes}: {exc}")
                for m in FULL_METHODS:
                    holdout_all.append(_status_row(task, max_nodes, 0, m, -1, args.ratio, "not_run", f"load failed: {exc}",
                                                   {"feature_mode": None, "has_labels": False}))
                coverage_rows.append({
                    "dataset": task.key, "organism": task.organism, "source": task.dataset,
                    "input_file": task.edge_file, "num_nodes": 0, "num_edges": 0,
                    "feature_dim": 0, "num_labels": 0, "holdout_type": "degree_stratified",
                    "run_status": "failed", "failure_reason": f"load failed: {exc}", "notes": "",
                })
                continue

            if "holdout" in args.parts or (max_nodes != args.primary_size and "scalability" in args.parts):
                methods = FULL_METHODS
                rows = run_holdout_for_dataset(task, data, meta, max_nodes, args.seeds, args.ratio,
                                               methods, "degree_stratified", dirs["raw"], log)
                holdout_all.extend(rows)
                pd.DataFrame(holdout_all).to_csv(dirs["aggregated"] / "_holdout_raw_all.csv", index=False)

            if max_nodes == args.primary_size:
                n_labels = int(base_data.y.size(1)) if (getattr(base_data, "y", None) is not None and base_data.y.dim() > 1) else (1 if getattr(base_data, "y", None) is not None else 0)
                coverage_rows.append({
                    "dataset": task.key, "organism": task.organism, "source": task.dataset,
                    "input_file": meta.get("edge_path", task.edge_file), "num_nodes": int(data.num_nodes),
                    "num_edges": int(data.edge_index.size(1) // 2), "feature_dim": int(data.x.size(1)),
                    "num_labels": n_labels, "holdout_type": "degree_stratified",
                    "run_status": "completed", "failure_reason": "",
                    "notes": f"feature_mode={fmode}; labels={'yes' if meta.get('has_labels') else 'no'}",
                })

                if "sameedge" in args.parts:
                    sameedge_all.extend(run_same_edge_budget(task, data, meta, max_nodes, args.seeds,
                                                             args.ratio, FULL_METHODS, dirs["raw"], log))
                    pd.DataFrame(sameedge_all).to_csv(dirs["aggregated"] / "same_edge_budget_by_dataset.csv", index=False)

                if "threshold" in args.parts and task.key in REPRESENTATIVE:
                    threshold_all.extend(run_threshold_sensitivity(task, data, meta, max_nodes, args.seeds,
                                                                   args.ratio, CORE_METHODS, args.threshold_ks, dirs["raw"], log))
                    pd.DataFrame(threshold_all).to_csv(dirs["aggregated"] / "threshold_sensitivity_by_dataset.csv", index=False)

                if "casestudy" in args.parts and task.key in REPRESENTATIVE:
                    casestudy_all.extend(run_module_case_study(task, base_data, data, meta, max_nodes,
                                                               [0, 1, 2, 3, 4], CASE_STUDY_METHODS, 5, 20, dirs["raw"], log))
                    pd.DataFrame(casestudy_all).to_csv(dirs["aggregated"] / "module_case_study_by_dataset.csv", index=False)

    # ---- Part I: aggregation ----
    log("=== AGGREGATION ===")
    aggregate_all(dirs, holdout_all, sameedge_all, threshold_all, casestudy_all, coverage_rows, log)
    (dirs["metadata"] / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2))
    log(f"DONE. Outputs in {run_dir}")
    print(f"RUN_DIR={run_dir}")
    return 0


def aggregate_all(dirs, holdout_rows, sameedge_rows, threshold_rows, casestudy_rows, coverage_rows, log):
    agg = dirs["aggregated"]
    holdout = pd.DataFrame(holdout_rows)
    holdout.to_csv(agg / "holdout_raw_all.csv", index=False)

    metrics = ["hidden_neighbor_precision_at_k", "hidden_neighbor_recall_at_k",
               "attachment_ap_comparable", "attachment_auc_comparable", "feature_mmd",
               "average_inserted_degree", "module_preservation_score", "runtime_sec"]
    rename = {
        "hidden_neighbor_precision_at_k": "P@k", "hidden_neighbor_recall_at_k": "R@k",
        "attachment_ap_comparable": "AP", "attachment_auc_comparable": "AUC",
        "feature_mmd": "feature_MMD",
    }

    ok = holdout[(holdout["status"] == "ok")].copy() if not holdout.empty else pd.DataFrame()

    # 1. cross_dataset_summary.csv (primary 3000-node cap only; never mix scalability sizes).
    cross_rows = []
    if not ok.empty:
        primary = ok[ok["max_nodes"] == 3000]
        if primary.empty:
            primary = ok[ok["max_nodes"] == ok["max_nodes"].max()]
        for (ds, org, mn), g in primary.groupby(["dataset", "organism", "max_nodes"]):
            num_nodes = int(g["graph_size"].iloc[0])
            for method, gm in g.groupby("method"):
                row = {"dataset": ds, "organism": org, "max_nodes": mn,
                       "num_nodes": num_nodes, "num_edges": "", "method": method, "runs": int(len(gm)),
                       "status": "completed"}
                for met in metrics:
                    if met in gm.columns:
                        vals = gm[met].dropna().astype(float)
                        if len(vals):
                            base = rename.get(met, met)
                            if met in {"average_inserted_degree", "module_preservation_score", "runtime_sec"}:
                                row[f"{base}_mean"] = vals.mean()
                            else:
                                row[f"{base}_mean"] = vals.mean()
                                row[f"{base}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
                cross_rows.append(row)
    pd.DataFrame(cross_rows).to_csv(agg / "cross_dataset_summary.csv", index=False)

    # 2. dataset_coverage_and_status.csv
    cov = pd.DataFrame(coverage_rows).drop_duplicates(subset=["dataset", "run_status", "failure_reason"], keep="first")
    cov.to_csv(agg / "dataset_coverage_and_status.csv", index=False)

    # 3. main_benchmark_dgl_only.csv (DGL at primary 3000-node cap).
    if not ok.empty:
        dgl = ok[(ok["dataset"] == "dgl_ppi") & (ok["max_nodes"] == 3000)]
        if dgl.empty:
            dgl = ok[(ok["dataset"] == "dgl_ppi") & (ok["max_nodes"] == ok["max_nodes"].max())]
        rows = []
        for method, gm in dgl.groupby("method"):
            row = {"dataset": "dgl_ppi", "method": method, "runs": int(len(gm))}
            for met in metrics:
                if met in gm.columns:
                    vals = gm[met].dropna().astype(float)
                    if len(vals):
                        row[rename.get(met, met)] = vals.mean()
            rows.append(row)
        pd.DataFrame(rows).to_csv(agg / "main_benchmark_dgl_only.csv", index=False)

    # 4. main_benchmark_multidataset.csv (one row per dataset-method)
    pd.DataFrame(cross_rows).to_csv(agg / "main_benchmark_multidataset.csv", index=False)

    # 5. same_edge_budget_summary.csv
    se = pd.DataFrame(sameedge_rows)
    if not se.empty:
        summ = se.groupby(["dataset", "organism", "graph_size", "method", "budget_k"], as_index=False)[
            ["P@k", "R@k", "AP", "AUC", "avg_inserted_degree", "total_inserted_edges"]].mean()
        summ.to_csv(agg / "same_edge_budget_summary.csv", index=False)
    se.to_csv(agg / "same_edge_budget_by_dataset.csv", index=False)

    # 6. threshold_sensitivity_summary.csv
    th = pd.DataFrame(threshold_rows)
    if not th.empty:
        tsum = th.groupby(["dataset", "method", "k"], as_index=False)[
            ["precision_at_k", "recall_at_k", "AP", "AUC"]].mean()
        tsum.to_csv(agg / "threshold_sensitivity_summary.csv", index=False)
    th.to_csv(agg / "threshold_sensitivity_by_dataset.csv", index=False)

    # 7. module_case_study_summary.csv
    cs = pd.DataFrame(casestudy_rows)
    if not cs.empty:
        csum = cs.groupby(["dataset", "method"], as_index=False).agg(
            module_hit_rate_mean=("module_hit_rate", "mean"),
            module_hit_rate_std=("module_hit_rate", "std"),
            modules_evaluated=("module_id", "nunique"),
            runs=("module_hit_rate", "count"),
        )
        csum["notes"] = cs.groupby("dataset")["notes"].first().reindex(csum["dataset"]).values
        csum.to_csv(agg / "module_case_study_summary.csv", index=False)
    cs.to_csv(agg / "module_case_study_by_dataset.csv", index=False)

    # 8. runtime_summary.csv (by method and by dataset size)
    if not ok.empty and "runtime_sec" in ok.columns:
        rt = ok.groupby("method")["runtime_sec"].agg(runtime_mean_s="mean", runtime_std_s="std", runs="count").reset_index()
        rt.to_csv(agg / "runtime_summary.csv", index=False)
        rt_size = ok.groupby(["dataset", "graph_size", "method"], as_index=False)["runtime_sec"].mean()
        rt_size.rename(columns={"runtime_sec": "runtime_mean_s"}).to_csv(agg / "runtime_by_dataset_size.csv", index=False)

    log("Aggregated CSVs written.")


if __name__ == "__main__":
    raise SystemExit(main())
