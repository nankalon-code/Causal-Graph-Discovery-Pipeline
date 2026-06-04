"""
lingam_discovery.py
===================
DirectLiNGAM: full DAG orientation without equivalence class ambiguity.

PC and GES only recover a CPDAG (Markov equivalence class) — many edges
remain undirected. LiNGAM exploits non-Gaussianity of real economic
distributions to orient ALL edges uniquely.

Reference: Shimizu et al. (2011), DirectLiNGAM: A direct method for
           learning a linear non-Gaussian structural equation model.
           JMLR 12(4):1225-1248.
"""

import warnings
import time
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import List

warnings.filterwarnings("ignore")


@dataclass
class LiNGAMResult:
    """Result of DirectLiNGAM."""
    adj_matrix:   np.ndarray   # (p, p) weighted adjacency; B[i,j] = edge weight j→i
    causal_order: List[str]    # topological order of variables
    edge_list:    list         # [(src, dst, weight)]
    nx_graph:     nx.DiGraph
    runtime_s:    float
    n_nodes:      int
    n_edges:      int
    metadata:     dict = field(default_factory=dict)


def run_lingam(
    data:      np.ndarray,
    col_names: List[str],
    verbose:   bool = True,
) -> LiNGAMResult:
    """
    DirectLiNGAM on standardized continuous data.

    Returns a fully oriented DAG (no CPDAG ambiguity) exploiting the
    non-Gaussianity of residuals to identify causal direction.

    The adjacency matrix B satisfies:  X = B^T X + epsilon
    so B[i,j] != 0  means j causes i  (with weight B[i,j]).
    """
    from causallearn.search.FCMBased.lingam import DirectLiNGAM

    t0   = time.time()
    data = np.ascontiguousarray(data, dtype=np.float64)
    p    = len(col_names)

    if verbose:
        print(f"[LiNGAM] Running DirectLiNGAM on ({data.shape[0]}, {p}) array ...")

    model = DirectLiNGAM()
    model.fit(data)

    # B_[i,j] = coefficient: X_j -> X_i
    B = model.adjacency_matrix_     # shape (p, p)
    order_idx = model.causal_order_ # integer indices

    runtime = time.time() - t0

    causal_order = [col_names[i] for i in order_idx]

    # Build edge list and networkx graph
    edge_list = []
    g = nx.DiGraph()
    g.add_nodes_from(col_names)

    for i in range(p):
        for j in range(p):
            if B[i, j] != 0:
                # B[i,j] means j → i
                w = float(B[i, j])
                edge_list.append((col_names[j], col_names[i], round(abs(w), 4)))
                g.add_edge(col_names[j], col_names[i], weight=abs(w))

    # Build symmetric adj matrix (presence, not weights)
    adj = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if B[i, j] != 0:
                adj[j, i] = 1   # j → i

    if verbose:
        print(f"[LiNGAM] Done in {runtime:.2f}s — causal order: {causal_order}")
        print(f"[LiNGAM] {len(edge_list)} directed edges found")

    return LiNGAMResult(
        adj_matrix=adj,
        causal_order=causal_order,
        edge_list=edge_list,
        nx_graph=g,
        runtime_s=runtime,
        n_nodes=p,
        n_edges=len(edge_list),
        metadata={
            "causal_order": causal_order,
            "B_matrix": B.tolist(),
        },
    )


def run_var_lingam(
    data:      np.ndarray,
    col_names: List[str],
    lags:      int = 3,
    verbose:   bool = True,
) -> LiNGAMResult:
    """
    VAR-LiNGAM: extends DirectLiNGAM to time-series data.
    Discovers both contemporaneous and lagged causal effects.
    """
    from causallearn.search.FCMBased.lingam import VARLiNGAM

    t0   = time.time()
    data = np.ascontiguousarray(data, dtype=np.float64)
    p    = len(col_names)

    if verbose:
        print(f"[VARLiNGAM] Running with {lags} lags ...")

    model = VARLiNGAM(lags=lags)
    model.fit(data)

    runtime   = time.time() - t0
    adjacency = model.adjacency_matrices_  # list of (p,p) matrices, one per lag

    # Contemporaneous graph (lag=0)
    B0 = adjacency[0] if len(adjacency) > 0 else np.zeros((p, p))

    edge_list = []
    g = nx.DiGraph()
    g.add_nodes_from(col_names)

    for i in range(p):
        for j in range(p):
            if B0[i, j] != 0:
                w = float(B0[i, j])
                edge_list.append((col_names[j], col_names[i], round(abs(w), 4)))
                g.add_edge(col_names[j], col_names[i], weight=abs(w))

    lagged_effects = {}
    for lag_idx, Bl in enumerate(adjacency[1:], start=1):
        for i in range(p):
            for j in range(p):
                if abs(Bl[i, j]) > 0.05:
                    key = f"{col_names[j]}(t-{lag_idx}) -> {col_names[i]}(t)"
                    lagged_effects[key] = round(float(Bl[i, j]), 4)

    adj = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if B0[i, j] != 0:
                adj[j, i] = 1

    if verbose:
        print(f"[VARLiNGAM] Done in {runtime:.2f}s — {len(edge_list)} contemporaneous edges, {len(lagged_effects)} lagged effects")

    return LiNGAMResult(
        adj_matrix=adj,
        causal_order=[col_names[i] for i in range(p)],
        edge_list=edge_list,
        nx_graph=g,
        runtime_s=runtime,
        n_nodes=p,
        n_edges=len(edge_list),
        metadata={
            "lags": lags,
            "lagged_effects": lagged_effects,
            "B_matrices": [m.tolist() for m in adjacency],
        },
    )
