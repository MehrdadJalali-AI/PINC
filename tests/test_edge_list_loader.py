import pandas as pd
import torch
from pathlib import Path

from pinc.data.load_edgelist import load_edge_list_ppi


def test_edge_list_loader_builds_ppi_graph(tmp_path: Path):
    edge_path = tmp_path / "edges.csv"
    pd.DataFrame({"protein_a": ["P1", "P2", "P3"], "protein_b": ["P2", "P3", "P1"]}).to_csv(edge_path, index=False)
    feat_path = tmp_path / "features.csv"
    pd.DataFrame({"f0": [1.0, 2.0, 3.0], "f1": [0.1, 0.2, 0.3]}, index=["P1", "P2", "P3"]).to_csv(feat_path)
    data, meta = load_edge_list_ppi(edge_path, feature_path=feat_path, source_name="string")
    assert data.num_nodes == 3
    assert data.x.shape == (3, 2)
    assert data.edge_index.size(1) >= 3
    assert meta["source"].startswith("edge_list")
