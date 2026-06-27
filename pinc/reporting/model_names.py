from __future__ import annotations

MODEL_NAME_MAP = {
    "pinc": "PINC",
    "pinc_model": "PINC",
    "standard_vgae": "VGAE/GAE",
    "unconditioned_cosine": "VGAE/GAE",
    "vgae": "VGAE/GAE",
    "gae": "VGAE/GAE",
    "knn_raw": "kNN protein-feature similarity",
    "knn_feature": "kNN protein-feature similarity",
    "knn_raw_plus_structural": "kNN + structural features",
    "preferential": "Preferential attachment",
    "random": "Random insertion",
    "sage_attach": "GraphSAGE + learned attachment",
    "link_prediction": "Link-prediction expansion",
    "degree_corrected_random": "Degree-corrected random",
    "module_aware": "Module-aware attachment",
    "observed_incomplete": "Observed incomplete PPI",
    "all": "All methods",
}

MAIN_MODEL_ORDER = [
    "PINC",
    "Random insertion",
    "Preferential attachment",
    "kNN protein-feature similarity",
    "VGAE/GAE",
    "GraphSAGE + learned attachment",
    "Link-prediction expansion",
    "Degree-corrected random",
    "Module-aware attachment",
]


def display_model_name(name: object) -> object:
    if not isinstance(name, str):
        return name
    return MODEL_NAME_MAP.get(name, name)


def apply_model_display_names(df):
    out = df.copy()
    if "model" in out.columns:
        out["model"] = out["model"].map(display_model_name)
    if "baseline" in out.columns:
        out["baseline"] = out["baseline"].map(display_model_name)
    return out
