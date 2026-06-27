from pinc.splits.protein_holdout import protein_holdout
from pinc.utils import set_seed
from torch_geometric.data import Data
import torch


def _toy_ppi():
    x = torch.eye(6)
    edges = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 2, 3, 3, 5, 5]], dtype=torch.long)
    y = torch.zeros(6, 3)
    y[0, 0] = 1
    y[1, 0] = 1
    y[2, 1] = 1
    y[3, 1] = 1
    y[4, 2] = 1
    y[5, 2] = 1
    return Data(x=x, edge_index=edges, y=y, num_nodes=6)


def test_protein_holdout_removes_held_out_proteins_and_incident_edges():
    set_seed(0)
    data = _toy_ppi()
    split = protein_holdout(data, holdout_ratio=0.33, seed=0, strategy="random")
    hidden = set(split.hidden_node_ids.tolist())
    assert hidden
    observed = split.observed_data
    for s, d in observed.edge_index.t().tolist():
        assert s not in hidden and d not in hidden
    assert observed.num_nodes == data.num_nodes - len(hidden)
