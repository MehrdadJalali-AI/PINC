from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

from pinc.models.attachment_ranker import attach_generated_nodes, train_attachment_ranker
from pinc.models.pinc_model import PINCConfig, generate_nodes, train_model
from pinc.utils import apply_feature_mode


def available_baselines() -> Dict[str, str]:
    return {
        "random": "Random candidate protein-like features plus random attachment.",
        "preferential": "Observed-like protein features plus preferential attachment.",
        "knn_raw": "Protein-feature kNN prototype interpolation.",
        "knn_raw_plus_structural": "kNN prototype baseline with raw plus structural features.",
        "knn_feature": "Alias for knn_raw.",
        "vgae": "VGAE/GAE-style latent generation with cosine top-k attachment.",
        "gae": "Deterministic GAE adapter is unavailable in this lightweight implementation.",
        "standard_vgae": "Unconditioned VGAE baseline.",
        "unconditioned_cosine": "Unconditioned VGAE with cosine top-k attachment.",
        "sage_attach": "GraphSAGE encoder with learned attachment ranker.",
        "link_prediction": "Simple link-prediction expansion using observed feature dot products.",
        "degree_corrected_random": "Random attachment with degree-corrected (sqrt-degree) target probabilities.",
        "module_aware": "Attach candidates to high-degree proteins within an assigned observed community/module.",
    }


def _sample_observed_features(observed_data: Data, num_nodes: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    idx = rng.choice(observed_data.num_nodes, size=num_nodes, replace=True)
    noise = torch.randn((num_nodes, observed_data.x.size(1))) * 0.01
    return observed_data.x[torch.tensor(idx)].float() + noise


def _knn_features(observed_data: Data, num_nodes: int) -> torch.Tensor:
    x = observed_data.x.detach().cpu().numpy()
    n_neighbors = min(5, len(x))
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(x)
    _, indices = nn.kneighbors(x[: min(num_nodes, len(x))])
    rows = []
    for i in range(num_nodes):
        rows.append(x[indices[i % len(indices)]].mean(axis=0))
    return torch.tensor(np.vstack(rows), dtype=torch.float32)


def _link_prediction_baseline(observed_data: Data, num_nodes: int, seed: int, k: int) -> Dict[str, object]:
    x = _sample_observed_features(observed_data, num_nodes, seed)
    obs_x = observed_data.x.float()
    gen_x = x.float()
    scores = gen_x @ obs_x.t()
    edges = []
    n_obs = observed_data.num_nodes
    for g in range(num_nodes):
        topk = torch.topk(scores[g], k=min(k, n_obs)).indices.tolist()
        for obs_idx in topk:
            edges.append((n_obs + g, int(obs_idx)))
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return {
        "status": "ok",
        "generated_x": x,
        "edge_index": edge_index,
        "attachment_mode": "link_prediction_dot_product",
    }


def _degree_corrected_random(observed_data: Data, num_nodes: int, seed: int, k: int) -> Dict[str, object]:
    import networkx as nx

    from pinc.utils import pyg_to_networkx

    rng = np.random.default_rng(seed)
    x = _sample_observed_features(observed_data, num_nodes, seed)
    g = pyg_to_networkx(observed_data)
    n_obs = observed_data.num_nodes
    deg = np.array([g.degree(i) + 1.0 for i in range(n_obs)], dtype=float)
    probs = np.sqrt(deg)
    probs = probs / probs.sum()
    edges = []
    for gi in range(num_nodes):
        targets = rng.choice(n_obs, size=min(k, n_obs), replace=False, p=probs)
        edges.extend([(n_obs + gi, int(t)) for t in targets])
    if edges:
        ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
        ei = torch.cat([ei, ei.flip(0)], dim=1)
    else:
        ei = torch.empty((2, 0), dtype=torch.long)
    return {"status": "ok", "generated_x": x, "edge_index": ei, "attachment_mode": "degree_corrected_random"}


def _module_aware(observed_data: Data, num_nodes: int, seed: int, k: int) -> Dict[str, object]:
    import networkx as nx

    from pinc.utils import pyg_to_networkx

    rng = np.random.default_rng(seed)
    x = _sample_observed_features(observed_data, num_nodes, seed)
    g = pyg_to_networkx(observed_data)
    n_obs = observed_data.num_nodes
    try:
        if n_obs > 1000:
            comms = [sorted(c) for c in nx.community.asyn_lpa_communities(g, seed=0)]
        else:
            comms = [sorted(c) for c in nx.community.greedy_modularity_communities(g)]
    except Exception:
        comms = [list(range(n_obs))]
    comms = [c for c in comms if c]
    deg = {i: g.degree(i) for i in range(n_obs)}
    edges = []
    for gi in range(num_nodes):
        module = comms[int(rng.integers(0, len(comms)))]
        ranked = sorted(module, key=lambda v: deg.get(v, 0), reverse=True)[: min(k, len(module))]
        edges.extend([(n_obs + gi, int(t)) for t in ranked])
    if edges:
        ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
        ei = torch.cat([ei, ei.flip(0)], dim=1)
    else:
        ei = torch.empty((2, 0), dtype=torch.long)
    return {"status": "ok", "generated_x": x, "edge_index": ei, "attachment_mode": "module_aware"}


def run_baseline(
    name: str,
    observed_data: Data,
    num_nodes: int,
    seed: int = 0,
    k: int = 10,
    threshold: float = 0.5,
    epochs: int = 30,
) -> Dict[str, object]:
    name = name.lower()
    if name in {"gae"}:
        return {
            "status": "unavailable",
            "reason": f"{name} adapter is present but not run without a deterministic GAE implementation.",
            "generated_x": None,
            "edge_index": None,
        }
    if name == "random":
        x = _sample_observed_features(observed_data, num_nodes, seed)
        edges = attach_generated_nodes(observed_data, x, mode="random", k=k, threshold=threshold, seed=seed)
        return {"status": "ok", "generated_x": x, "edge_index": edges, "attachment_mode": "random"}
    if name == "preferential":
        x = _sample_observed_features(observed_data, num_nodes, seed)
        edges = attach_generated_nodes(observed_data, x, mode="preferential", k=k, threshold=threshold, seed=seed)
        return {"status": "ok", "generated_x": x, "edge_index": edges, "attachment_mode": "preferential"}
    if name in {"knn_raw", "knn_raw_plus_structural", "knn_feature"}:
        mode = "raw" if name != "knn_raw_plus_structural" else "raw_plus_structural"
        data = apply_feature_mode(observed_data, mode)
        x = _knn_features(data, num_nodes)
        edges = attach_generated_nodes(data, x, mode="cosine_topk", k=k, threshold=threshold, seed=seed)
        return {"status": "ok", "generated_x": x, "edge_index": edges, "attachment_mode": "cosine_topk"}
    if name == "link_prediction":
        return _link_prediction_baseline(observed_data, num_nodes, seed, k)
    if name == "degree_corrected_random":
        return _degree_corrected_random(observed_data, num_nodes, seed, k)
    if name == "module_aware":
        return _module_aware(observed_data, num_nodes, seed, k)
    if name in {"unconditioned_cosine", "standard_vgae"}:
        name = "vgae"
    if name in {"vgae", "sage_attach"}:
        encoder = "sage" if name == "sage_attach" else "gcn"
        cfg = PINCConfig(
            input_dim=observed_data.x.size(1),
            encoder_type=encoder,
            conditional_prior=False,
            epochs=epochs,
            seed=seed,
        )
        model, train_info = train_model(observed_data, cfg)
        gen = generate_nodes(model, num_nodes)
        if name == "sage_attach":
            ranker, ranker_info = train_attachment_ranker(
                observed_data, config={"epochs": max(5, epochs // 2), "seed": seed}
            )
            edges = attach_generated_nodes(
                observed_data, gen["x"], gen["z"], ranker=ranker, mode="learned_ranker", k=k, threshold=threshold, seed=seed
            )
            attach_info = ranker_info
        else:
            edges = attach_generated_nodes(
                observed_data, gen["x"], gen["z"], mode="cosine_topk", k=k, threshold=threshold, seed=seed
            )
            attach_info = {"mode": "cosine_topk"}
        return {
            "status": "ok",
            "generated_x": gen["x"],
            "generated_z": gen["z"],
            "edge_index": edges,
            "train_info": train_info,
            "attachment_info": attach_info,
        }
    raise ValueError(f"Unknown baseline '{name}'. Available: {sorted(available_baselines())}")
