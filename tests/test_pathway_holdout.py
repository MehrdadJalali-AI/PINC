import torch
from pinc.splits.protein_holdout import protein_holdout
from pinc.utils import set_seed
from torch_geometric.data import Data


def test_pathway_stratified_holdout_uses_labels():
    set_seed(1)
    x = torch.eye(8)
    edges = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    y = torch.zeros(8, 2)
    y[:4, 0] = 1
    y[4:, 1] = 1
    data = Data(x=x, edge_index=edges, y=y, num_nodes=8)
    split = protein_holdout(data, holdout_ratio=0.25, seed=1, strategy="pathway_stratified")
    assert len(split.hidden_node_ids) == 2
