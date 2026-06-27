"""Build the dataset coverage and run-status table.

Attempts to load each candidate PPI dataset and records whether an end-to-end run is
completed, preliminary, or not run (e.g. local data missing). Never fabricates
statistics for datasets that cannot be loaded.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pinc.data import DATASET_ORGANISM, SUPPORTED_PPI_SOURCES, load_ppi_network

# Candidate datasets surfaced in the manuscript dataset-status table.
CANDIDATES = [
    ("dgl_ppi", "DGL/GraphSAGE PPI benchmark"),
    ("string_subnetwork", "STRING (curated human/yeast subnetwork)"),
    ("biogrid", "BioGRID physical PPI"),
    ("intact", "IntAct PPI"),
    ("huri", "HuRI human interactome"),
]


def build_status(data_root: str, ppi_root: str | None, completed_datasets) -> pd.DataFrame:
    completed = set(completed_datasets or [])
    rows = []
    for name, source in CANDIDATES:
        organism = DATASET_ORGANISM.get(name, "unspecified (depends on user-provided file)")
        record = {
            "dataset": name,
            "organism": organism,
            "source": source,
            "num_proteins": None,
            "num_interactions": None,
            "feature_dim": None,
            "num_labels": None,
            "holdout_type": "degree/random/module-stratified",
            "run_status": "not run",
            "note": "",
        }
        try:
            data, meta = load_ppi_network(name, data_root, ppi_root=ppi_root if name in {"dgl_ppi", "ppi"} else None)
            record.update({
                "num_proteins": int(meta.get("num_nodes", data.num_nodes)),
                "num_interactions": int(meta.get("num_edges", data.edge_index.size(1) // 2)),
                "feature_dim": int(meta.get("feature_dim", data.x.size(1) if getattr(data, "x", None) is not None else 0)),
                "num_labels": meta.get("num_function_labels"),
                "run_status": "completed" if name in completed else "preliminary (loadable; full run pending)",
            })
        except Exception as exc:
            record["note"] = f"local data missing: {type(exc).__name__}"
        rows.append(record)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the PINC dataset coverage / run-status table.")
    parser.add_argument("--data_root", default="data/real")
    parser.add_argument("--ppi_root", default="data/real/ppi")
    parser.add_argument("--completed", nargs="*", default=["dgl_ppi"], help="Datasets with completed end-to-end runs.")
    parser.add_argument("--output", default="results/final/pinc_dataset_status.csv")
    args = parser.parse_args(argv)
    df = build_status(args.data_root, args.ppi_root, args.completed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
