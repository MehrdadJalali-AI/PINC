#!/usr/bin/env python3
"""Prepare a high-confidence yeast STRING subnetwork for PINC evaluation.

Downloads STRING v12.0 yeast (taxon 4932) protein links, filters by combined score,
keeps the largest connected component (optionally capped), and writes
``data/real/string/edges.csv``.

Feature construction for this dataset uses one-hot node identity (documented in
dataset status); do not mix with DGL PPI tissue-expression features.
"""
from __future__ import annotations

import argparse
import gzip
import urllib.request
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

STRING_URL = "https://stringdb-static.org/download/protein.links.v12.0/4932.protein.links.v12.0.txt.gz"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
    else:
        print(f"Using cached {dest}")


def build_edges(min_score: int = 700, max_proteins: int = 1500) -> pd.DataFrame:
    cache = Path("/tmp/4932.protein.links.v12.0.txt.gz")
    _download(STRING_URL, cache)
    rows = []
    with gzip.open(cache, "rt") as fh:
        header = fh.readline()
        for line in fh:
            a, b, score = line.strip().split()
            if int(score) >= min_score:
                rows.append((a, b, int(score)))
    print(f"Edges with score >= {min_score}: {len(rows)}")
    g = nx.Graph()
    for a, b, s in rows:
        g.add_edge(a, b, weight=s)
    # Largest connected component.
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    g = g.subgraph(comps[0]).copy()
    if g.number_of_nodes() > max_proteins:
        ranked = sorted(g.degree, key=lambda x: x[1], reverse=True)[:max_proteins]
        keep = {n for n, _ in ranked}
        g = g.subgraph(keep).copy()
        comps = sorted(nx.connected_components(g), key=len, reverse=True)
        g = g.subgraph(comps[0]).copy()
    edge_df = pd.DataFrame(
        [(u, v, g[u][v]["weight"]) for u, v in g.edges()],
        columns=["protein_a", "protein_b", "score"],
    )
    print(f"Final subnetwork: {g.number_of_nodes()} proteins, {g.number_of_edges()} interactions")
    return edge_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare yeast STRING subnetwork for PINC.")
    parser.add_argument("--output", default="data/real/string/edges.csv")
    parser.add_argument("--min_score", type=int, default=700)
    parser.add_argument("--max_proteins", type=int, default=1500)
    args = parser.parse_args()
    out = Path(args.output)
    df = build_edges(args.min_score, args.max_proteins)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
