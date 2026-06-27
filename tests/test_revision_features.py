import torch
from torch_geometric.data import Data

from pinc.baselines import available_baselines, run_baseline
from pinc.eval.metrics import insertion_budget_metrics
from pinc.splits import check_split_leakage, protein_holdout


def _toy_data(n=24, dim=6):
    edges = [[i for i in range(n)], [(i + 1) % n for i in range(n)]]
    return Data(
        x=torch.rand(n, dim),
        y=torch.randint(0, 2, (n, 4)).float(),
        edge_index=torch.tensor(edges, dtype=torch.long),
        num_nodes=n,
    )


def test_new_baselines_registered_and_run():
    names = available_baselines()
    assert "degree_corrected_random" in names
    assert "module_aware" in names
    data = _toy_data()
    for name in ["degree_corrected_random", "module_aware"]:
        res = run_baseline(name, data, num_nodes=3, seed=0, k=4)
        assert res["status"] == "ok"
        assert res["generated_x"].size(0) == 3
        assert res["edge_index"].dim() == 2


def test_insertion_budget_metrics():
    split = protein_holdout(_toy_data(), 0.2, 0, "degree_stratified")
    n_obs = split.observed_data.num_nodes
    gen_x = torch.rand(2, split.observed_data.x.size(1))
    # Two candidates, one edge each (undirected -> duplicated columns).
    ei = torch.tensor([[n_obs, 0, n_obs + 1, 1], [0, n_obs, 1, n_obs + 1]], dtype=torch.long)
    m = insertion_budget_metrics(split, gen_x, ei)
    assert m["total_inserted_edges"] == 2.0
    assert m["average_inserted_degree"] == 1.0
    assert m["inserted_nodes"] == 2.0


def test_check_split_leakage_passes():
    split = protein_holdout(_toy_data(), 0.25, 1, "degree_stratified")
    checks = check_split_leakage(split)
    assert checks["leakage_ok"] is True
    assert checks["no_hidden_incident_edges"] is True
    assert checks["no_hidden_ids_in_training"] is True
