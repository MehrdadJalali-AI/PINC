"""Generate manuscript LaTeX tables from the multi-dataset benchmark aggregated CSVs.

Every number traces back to a CSV in the run's ``aggregated/`` folder; nothing is typed
by hand. Consistent method names/ordering come from ``pinc.reporting.model_names``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pinc.reporting.model_names import MAIN_MODEL_ORDER


def _fmt(x, sci=False, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)) or x == "":
        return "--"
    if isinstance(x, str):
        return x.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    if sci:
        if x == 0:
            return "$0$"
        return f"${x:.2e}$".replace("e", r" \times 10^{").replace("$ \\times", r"\,\times").rstrip("$") + "}$"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", "{,}")
    if isinstance(x, float) and float(x).is_integer() and abs(x) >= 1000:
        return f"{int(x):,}".replace(",", "{,}")
    return f"{x:.{nd}g}"


def _order_methods(df, col="method"):
    cats = MAIN_MODEL_ORDER + [m for m in df[col].unique() if m not in MAIN_MODEL_ORDER]
    df = df.copy()
    df[col] = pd.Categorical(df[col], categories=cats, ordered=True)
    return df.sort_values(col)


def _table(df, caption, label, colfmt=None, sci_cols=None, nd=4, headers=None, supplement=False):
    sci_cols = sci_cols or set()
    cols = list(df.columns)
    colfmt = colfmt or ("l" + "r" * (len(cols) - 1))
    head = headers or cols
    header = " & ".join("\\textbf{" + str(c).replace("_", " ") + "}" for c in head)
    wide = len(cols) >= 6  # genuinely wide tables get scaled to text width
    size = "\\scriptsize" if supplement else "\\small"
    lines = [
        "\\begin{table}[p]" if supplement else "\\begin{table}[htbp]",
        "\\centering", size,
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
    ]
    if wide or supplement:
        box = (
            "\\adjustbox{width=\\linewidth,max height=0.82\\textheight,keepaspectratio}{%"
            if supplement else "\\resizebox{\\textwidth}{!}{%"
        )
        lines.append(box)
    lines += [f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(_fmt(row[c], sci=(c in sci_cols), nd=nd) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}" + ("}" if (wide or supplement) else ""), "\\end{table}", ""]
    return "\n".join(lines)


def _write_split_by_dataset(df, out: Path, base: str, caption_base: str, label_base: str,
                            sci_cols=None, colfmt=None, chunk_size: int = 3):
    """Write large per-dataset tables as landscape-friendly parts plus a wrapper."""
    datasets = list(df["dataset"].unique())
    n_parts = -(-len(datasets) // chunk_size)
    parts = []
    for i in range(0, len(datasets), chunk_size):
        chunk_ds = datasets[i:i + chunk_size]
        part = df[df["dataset"].isin(chunk_ds)]
        part_id = i // chunk_size + 1
        cap = (f"{caption_base} (part {part_id}/{n_parts}: "
               f"{', '.join(chunk_ds)}).")
        if part_id == 1 and base == "table_same_edge_budget":
            cap += (" Link-prediction expansion and module-aware attachment have smaller "
                    "effective budgets (see avg ins.\\ deg).")
        label = label_base if part_id == 1 else f"{label_base}_part{part_id}"
        fname = f"{base}_part{part_id}.tex"
        _write(out / fname, _table(part, cap, label, sci_cols=sci_cols, colfmt=colfmt, supplement=True))
        parts.append(fname)
    wrapper = "\n".join(f"\\input{{tables/{p}}}" for p in parts) + "\n"
    _write(out / f"{base}.tex", wrapper)


def _write(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    print(f"wrote {path}")


def generate(agg: Path, out: Path, downstream_csv: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)

    # Table 1: dataset coverage and run status.
    cov_p = agg / "dataset_coverage_and_status.csv"
    if cov_p.exists():
        cov = pd.read_csv(cov_p)
        keep = ["dataset", "organism", "source", "num_nodes", "num_edges", "feature_dim",
                "num_labels", "run_status", "failure_reason"]
        cov = cov[[c for c in keep if c in cov.columns]]
        _write(out / "table_dataset_status.tex", _table(
            cov, "Benchmark dataset coverage and run status. Subnetworks are deterministic "
            "degree-capped largest connected components; \\emph{skipped}/\\emph{failed} rows "
            "include the reason. Inserted nodes are candidate protein-like insertions for "
            "robustness testing, not discovered proteins.",
            "tab:dataset_status", colfmt="lllrrrrll"))

    # Table 2: DGL PPI benchmark only.
    dgl_p = agg / "main_benchmark_dgl_only.csv"
    if dgl_p.exists():
        dgl = pd.read_csv(dgl_p)
        ren = {"P@k": "P@k", "R@k": "R@k", "AP": "AP", "AUC": "AUC", "feature_MMD": "feature MMD",
               "average_inserted_degree": "avg ins. deg", "module_preservation_score": "module pres."}
        cols = ["method"] + [c for c in ren if c in dgl.columns]
        dgl = _order_methods(dgl[cols].rename(columns=ren))
        _write(out / "table_neighbor_recovery.tex", _table(
            dgl, "Global hidden-neighbor endpoint coverage and feature MMD on the "
            "DGL/GraphSAGE PPI benchmark (mean over seeds, holdout 0.10). P@k and R@k "
            "pool all candidate edges against the union $N(H)$ of hidden-neighbor "
            "endpoints (Section~\\ref{sec:method}); feature MMD in scientific notation; "
            "lower is better.", "tab:neighbor_recovery", sci_cols={"feature MMD"}))

    # Table 3: cross-dataset summary.
    cd_p = agg / "cross_dataset_summary.csv"
    if cd_p.exists():
        cd = pd.read_csv(cd_p)
        sel = {"dataset": "dataset", "organism": "organism", "num_nodes": "nodes",
               "method": "method", "P@k_mean": "P@k", "R@k_mean": "R@k", "AP_mean": "AP",
               "AUC_mean": "AUC", "feature_MMD_mean": "feature MMD",
               "average_inserted_degree_mean": "avg ins. deg",
               "module_preservation_score_mean": "module pres.", "runtime_sec_mean": "runtime (s)"}
        cols = [c for c in sel if c in cd.columns]
        t = cd[cols].rename(columns=sel)
        cats = MAIN_MODEL_ORDER + [m for m in t["method"].unique() if m not in MAIN_MODEL_ORDER]
        t["method"] = pd.Categorical(t["method"], categories=cats, ordered=True)
        t = t.sort_values(["dataset", "method"])
        _write_split_by_dataset(
            t, out, "table_cross_dataset",
            "Cross-dataset global hidden-neighbor endpoint coverage (full)",
            "tab:cross_dataset", sci_cols={"feature MMD"},
            colfmt="ll" + "r" * (len(cols) - 2))

        # Compact main-text version: PINC vs preferential attachment per dataset.
        pivP = cd.pivot_table(index=["dataset", "organism", "num_nodes"], columns="method",
                              values=["P@k_mean", "R@k_mean", "AP_mean"], aggfunc="mean")
        comp_rows = []
        for (ds, org, nn), _ in pivP.iterrows():
            def g(metric, method):
                try:
                    return pivP.loc[(ds, org, nn), (metric, method)]
                except KeyError:
                    return float("nan")
            comp_rows.append({
                "dataset": ds, "organism": org, "nodes": int(nn),
                "PINC P@k": g("P@k_mean", "PINC"), "PINC R@k": g("R@k_mean", "PINC"), "PINC AP": g("AP_mean", "PINC"),
                "Pref. P@k": g("P@k_mean", "Preferential attachment"),
                "Pref. R@k": g("R@k_mean", "Preferential attachment"),
                "Pref. AP": g("AP_mean", "Preferential attachment"),
            })
        comp = pd.DataFrame(comp_rows).sort_values("dataset")
        _write(out / "table_cross_dataset_compact.tex", _table(
            comp, "Cross-dataset robustness (summary): PINC versus preferential attachment on each "
            "completed benchmark subnetwork (primary 3000-node cap, holdout 0.10, mean over seeds). "
            "PINC is high-precision/low-recall on every graph; preferential attachment leads on recall "
            "and ranking. Full per-method values are in the supplement (Table~\\ref{tab:cross_dataset}).",
            "tab:cross_dataset_compact", colfmt="llr" + "r" * 6))

    # Table 4: same-edge-budget.
    se_p = agg / "same_edge_budget_summary.csv"
    if se_p.exists():
        se = pd.read_csv(se_p)
        sel = {"dataset": "dataset", "method": "method", "budget_k": "budget k",
               "P@k": "P@k", "R@k": "R@k", "AP": "AP", "AUC": "AUC",
               "avg_inserted_degree": "avg ins. deg", "total_inserted_edges": "tot. ins. edges"}
        cols = [c for c in sel if c in se.columns]
        t = se[cols].rename(columns=sel)
        cats = MAIN_MODEL_ORDER + [m for m in t["method"].unique() if m not in MAIN_MODEL_ORDER]
        t["method"] = pd.Categorical(t["method"], categories=cats, ordered=True)
        t = t.sort_values(["dataset", "method"])
        _write_split_by_dataset(
            t, out, "table_same_edge_budget",
            "Same-edge-budget evaluation (full); link-prediction/module-aware rows have smaller effective budgets",
            "tab:same_edge_budget", colfmt="ll" + "r" * (len(cols) - 2))

        # Compact main-text version: PINC vs preferential attachment per dataset.
        pivS = se.pivot_table(index=["dataset", "budget_k"], columns="method",
                              values=["AP", "AUC"], aggfunc="mean")
        comp_rows = []
        for (ds, bk), _ in pivS.iterrows():
            def g(metric, method):
                try:
                    return pivS.loc[(ds, bk), (metric, method)]
                except KeyError:
                    return float("nan")
            comp_rows.append({
                "dataset": ds, "budget k": int(bk),
                "PINC AP": g("AP", "PINC"), "PINC AUC": g("AUC", "PINC"),
                "Pref. AP": g("AP", "Preferential attachment"), "Pref. AUC": g("AUC", "Preferential attachment"),
            })
        comp = pd.DataFrame(comp_rows).sort_values("dataset")
        _write(out / "table_same_edge_budget_compact.tex", _table(
            comp, "Same-edge-budget evaluation (summary): PINC versus preferential attachment at "
            "per-node budget $k=10$ with matched average inserted degree (holdout 0.10, mean "
            "over seeds). Methods with smaller effective budgets are in the supplement "
            "(Table~\\ref{tab:same_edge_budget}).",
            "tab:same_edge_budget_compact", colfmt="lr" + "r" * 4))

    # Table 5: feature realism / MMD by method and dataset.
    if cd_p.exists():
        cd = pd.read_csv(cd_p)
        if {"dataset", "method", "feature_MMD_mean"}.issubset(cd.columns):
            piv = cd.pivot_table(index="method", columns="dataset", values="feature_MMD_mean", aggfunc="mean")
            piv = piv.reindex([m for m in MAIN_MODEL_ORDER if m in piv.index] +
                              [m for m in piv.index if m not in MAIN_MODEL_ORDER])
            piv = piv.reset_index()
            _write(out / "table_feature_mmd.tex", _table(
                piv, "Feature realism (feature MMD, lower is better) by method and dataset. "
                "Copying/sampling/interpolating baselines achieve near-zero MMD trivially; PINC "
                "and other generative methods synthesize features and have higher MMD.",
                "tab:feature_mmd", sci_cols=set(piv.columns) - {"method"},
                colfmt="l" + "r" * (len(piv.columns) - 1)))

    # Table 6: downstream function prediction (labels only; only DGL).
    if downstream_csv and Path(downstream_csv).exists():
        down = pd.read_csv(downstream_csv)
        sel = {
            "method": "method",
            "observed_incomplete_micro_f1_mean": "obs micro-F1",
            "augmented_graph_micro_f1_mean": "compl. micro-F1",
            "observed_incomplete_micro_auroc_mean": "obs micro-AUROC",
            "augmented_graph_micro_auroc_mean": "compl. micro-AUROC",
        }
        cols = [c for c in sel if c in down.columns]
        if len(cols) > 1:
            t = down[cols].rename(columns=sel)
            t.insert(0, "dataset", "dgl_ppi")
            _write(out / "table_function_prediction.tex", _table(
                t, "Protein-function multilabel prediction on the only label-bearing benchmark "
                "(DGL PPI; mean over seeds). Differences between completion methods are small. "
                "Other benchmark subnetworks lack multilabel annotations, so downstream "
                "function prediction is not applicable for them.",
                "tab:function_prediction", nd=5, colfmt="ll" + "r" * (len(cols) - 1)))

    # Table 7: multi-module case study.
    cs_p = agg / "module_case_study_summary.csv"
    if cs_p.exists():
        cs = pd.read_csv(cs_p)
        if not cs.empty:
            sel = {"dataset": "dataset", "method": "method", "module_hit_rate_mean": "hit-rate mean",
                   "module_hit_rate_std": "hit-rate std", "modules_evaluated": "modules", "runs": "runs"}
            cols = [c for c in sel if c in cs.columns]
            t = cs[cols].rename(columns=sel)
            cats = MAIN_MODEL_ORDER + [m for m in t["method"].unique() if m not in MAIN_MODEL_ORDER]
            t["method"] = pd.Categorical(t["method"], categories=cats, ordered=True)
            t = t.sort_values(["dataset", "method"])
            _write(out / "table_case_study.tex", _table(
                t, "Multi-module case study (five modules, five seeds). Modules are "
                "annotation-derived where labels exist (DGL PPI) and otherwise detected "
                "communities (greedy modularity), which are module-level and not "
                "pathway-confirmed. PINC shows only a small mean advantage with high variance.",
                "tab:case_study", colfmt="ll" + "r" * (len(cols) - 2)))

    # Table 8: runtime summary.
    rt_p = agg / "runtime_summary.csv"
    if rt_p.exists():
        rt = pd.read_csv(rt_p)
        rt = rt.rename(columns={"runtime_mean_s": "runtime mean (s)", "runtime_std_s": "runtime std (s)", "runs": "runs"})
        rt = _order_methods(rt)
        _write(out / "table_runtime.tex", _table(
            rt, "Mean per-run wall-clock runtime per method across all benchmark datasets and "
            "sizes (CPU).", "tab:runtime"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate benchmark LaTeX tables from aggregated CSVs.")
    p.add_argument("--input", required=True, help="Path to run aggregated/ folder.")
    p.add_argument("--output", required=True, help="Output tables/ folder.")
    p.add_argument("--downstream", default=None, help="Optional downstream function-prediction CSV (DGL).")
    args = p.parse_args(argv)
    generate(Path(args.input), Path(args.output), Path(args.downstream) if args.downstream else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
