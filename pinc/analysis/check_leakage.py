"""No-leakage verification for the held-out-protein protocol.

Performs both a structural check (reconstruct splits and audit invariants) and a CSV
check (confirm every recorded run passed its leakage audit).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pinc.data import load_ppi_network
from pinc.splits import check_split_leakage, protein_holdout
from pinc.utils import apply_feature_mode, set_seed


def structural_check(dataset: str, data_root: str, ppi_root: str | None, holdout: str, ratios, seeds) -> pd.DataFrame:
    base, _ = load_ppi_network(dataset, data_root, ppi_root=ppi_root)
    data = apply_feature_mode(base, "raw")
    rows = []
    for ratio in ratios:
        for seed in seeds:
            set_seed(seed)
            split = protein_holdout(data, ratio, seed, holdout)
            checks = check_split_leakage(split)
            # Validation-inside-observed check: a validation split drawn from the
            # observed graph must not reintroduce any test held-out protein.
            val = protein_holdout(split.observed_data, ratio, seed + 1009, "degree_stratified")
            test_hidden = set(split.hidden_node_ids.tolist())
            val_hidden_old = {split.observed_to_old[int(i)] for i in val.hidden_node_ids.tolist()}
            checks["validation_excludes_test_heldout"] = len(val_hidden_old & test_hidden) == 0
            checks["leakage_ok"] = all(v for k, v in checks.items() if k != "leakage_ok")
            rows.append({"dataset": dataset, "holdout_ratio": ratio, "seed": seed, **checks})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify no-leakage invariants for PINC held-out-protein splits.")
    parser.add_argument("--input", default=None, help="Optional pinc_raw_runs.csv to verify recorded leakage_ok flags.")
    parser.add_argument("--dataset", default="ppi")
    parser.add_argument("--data_root", default="data/real")
    parser.add_argument("--ppi_root", default="data/real/ppi")
    parser.add_argument("--holdout", default="degree_stratified")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    ok_all = True
    struct = structural_check(args.dataset, args.data_root, args.ppi_root, args.holdout, args.ratios, args.seeds)
    n_fail = int((~struct["leakage_ok"]).sum())
    print(f"[structural] {len(struct)} splits checked, {n_fail} failures")
    if n_fail:
        ok_all = False
        print(struct[~struct["leakage_ok"]].to_string(index=False))

    if args.input and Path(args.input).exists():
        raw = pd.read_csv(args.input)
        if "leakage_ok" in raw.columns:
            runs_ok = raw[raw.get("status", "ok") == "ok"]
            bad = runs_ok[~runs_ok["leakage_ok"].astype(bool)]
            print(f"[csv] {len(runs_ok)} ok runs, {len(bad)} with leakage_ok=False")
            if len(bad):
                ok_all = False
        else:
            print("[csv] no leakage_ok column found in input")

    if args.output:
        struct.to_csv(args.output, index=False)
    print("LEAKAGE CHECK:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
