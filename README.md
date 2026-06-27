# PINC: Controlled Node Insertion in Incomplete Protein-Protein Interaction Networks under a No-Leakage Evaluation Protocol

PINC is a controlled node-insertion framework for **incomplete protein-protein interaction (PPI) networks** under a **no-leakage held-out-protein evaluation protocol**. It inserts **candidate protein-like nodes** into an observed incomplete PPI graph and evaluates whether completion changes robustness of bioinformatics analyses such as:

- global hidden-neighbor endpoint coverage
- protein-function prediction
- functional module preservation
- pathway/disease-network consistency

**Important:** PINC does not claim that inserted nodes are real discovered proteins. They are candidate protein-like insertions used for robustness testing and biological network completion analysis.

## Supported PPI sources

- DGL/GraphSAGE PPI benchmark (`ppi`, `graphsage_ppi`)
- Local STRING/BioGRID/HuRI-style edge lists (`string`, `biogrid`, `huri`, `edge_list`)
- Optional dynamic PPI snapshots (`dppin`) when local time-stamped edge files are provided

Citation networks (Cora, CiteSeer, PubMed), co-authorship graphs, and product graphs are **not** supported in this pipeline.

## Main command

```bash
python -m pinc.experiments.run_protein_holdout \
  --datasets ppi \
  --holdout_ratios 0.05 0.10 0.20 \
  --seeds 0 1 2 3 4 \
  --feature_modes raw \
  --models pinc random preferential knn_raw vgae sage_attach link_prediction \
  --output_dir results/
```

Quick smoke run:

```bash
python -m pinc.experiments.run_protein_holdout \
  --datasets ppi \
  --holdout_ratios 0.05 \
  --seeds 0 \
  --models pinc random \
  --epochs 2 \
  --attachment_epochs 2 \
  --output_dir results/smoke
```

## Protein holdout strategies

- `random` - random protein holdout
- `degree_stratified` - degree-stratified holdout (default)
- `pathway_stratified` / `function_stratified` - module/pathway-aware holdout when labels are available
- `module_stratified` / `community_stratified` - topology-based module holdout

Held-out proteins and all incident edges are removed before training. Validation is performed only inside the observed PPI network.

## Local edge-list PPI files

Place files under `data/real/<source>/`:

- `edges.csv` with `source,target` or `protein_a,protein_b` columns
- optional `features.csv` (protein embeddings or attributes, indexed by protein ID)
- optional `labels.csv` (multilabel GO/Reactome/pathway annotations)
- optional `id_map.csv` for identifier standardization

Example:

```bash
python -m pinc.experiments.run_protein_holdout \
  --datasets string \
  --edge_path data/real/string/edges.csv \
  --feature_path data/real/string/features.csv \
  --label_path data/real/string/labels.csv \
  --output_dir results/string
```

## Tables and plots

```bash
python -m pinc.reporting.build_tables --results_dir results/
python -m pinc.reporting.build_figures --results_dir results/
```

Outputs (numeric CSV tables and review plots only - no manuscript figure redesign):

- `results/raw/protein_holdout_results.csv`
- `results/summary/ppi_dataset_summary.csv`
- `results/summary/main_protein_holdout_results.csv`
- `results/tables/*.csv`
- `results/figures/*.png` and `*.pdf`

## Downstream protein-function evaluation

```bash
python -m pinc.experiments.run_downstream_classification \
  --datasets ppi \
  --seeds 0 1 2 3 4 \
  --models pinc vgae knn_raw preferential random \
  --output_dir results/
```

Reports micro/macro F1 and AUROC for multilabel PPI function prediction under observed-incomplete, PINC-completed, and full-reference conditions.

## Tests

```bash
pytest tests
```

## Terminology

| Term | Meaning |
|---|---|
| candidate protein-like insertions | inserted nodes used only for robustness testing (never claimed as real proteins) |
| held-out proteins | proteins removed with all incident edges to simulate incompleteness |
| observed PPI network | the incomplete training graph |
| completed interactome | computational completion of the observed network for robustness analysis |
