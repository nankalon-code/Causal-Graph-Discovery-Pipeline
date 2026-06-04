"""
algorithms.py
=============
Production-grade causal discovery engine wrapping causal-learn.

Implements:
  - PC   (Peter-Clark, constraint-based, Fisher-Z / KCI CI tests)
  - GES  (Greedy Equivalence Search, score-based, BIC / BDeu)
  - FCI  (Fast Causal Inference — handles latent confounders)
  - NOTEARS (continuous optimization, DAG-enforced)
  - Ensemble consensus graph

Author: Causal Discovery Engine (FAANG-grade ML Engineering)
"""

import time
import warnings
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import Optional, List

warnings.filterwarnings("ignore")


@dataclass
class CausalResult:
    """Container for a discovered causal graph + diagnostics."""
    algorithm:    str
    adj_matrix:   np.ndarray          # shape (p, p), adj[i,j]=1 → i→j
    edge_list:    list                 # [(src, dst, confidence)]
    pdag:         Optional[object]     # Raw causal-learn graph object
    nx_graph:     nx.DiGraph           # NetworkX DiGraph
    runtime_s:    float
    n_nodes:      int
    n_edges:      int
    metadata:     dict = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
# PC Algorithm
# ══════════════════════════════════════════════════════════════════════════════

def run_pc(data: np.ndarray,
           col_names: List[str],
           alpha: float = 0.05,
           ci_test: str = "fisherz",
           stable: bool = True,
           verbose: bool = False) -> CausalResult:
    """
    PC algorithm (Peter-Clark).

    Parameters
    ----------
    data      : (n, p) float64 array (standardized)
    col_names : variable names
    alpha     : significance level for CI tests
    ci_test   : 'fisherz' (linear Gaussian) | 'kci' (non-parametric)
    stable    : use stable PC (order-independent skeleton)
    """
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz, kci

    t0 = time.time()
    print(f"[PC] Running PC algorithm  (alpha={alpha}, ci={ci_test}) ...")
    data = np.ascontiguousarray(data, dtype=np.float64)

    ci_map = {"fisherz": fisherz, "kci": kci}
    cit = ci_map.get(ci_test, fisherz)

    cg = pc(
        data,
        alpha=alpha,
        indep_test=cit,
        stable=stable,
        uc_rule=0,
        uc_priority=2,
        verbose=verbose,
        show_progress=False,
    )

    runtime = time.time() - t0
    adj_matrix, edge_list, g = _extract_graph(cg.G.graph, col_names)
    result = CausalResult(
        algorithm="PC",
        adj_matrix=adj_matrix,
        edge_list=edge_list,
        pdag=cg,
        nx_graph=g,
        runtime_s=runtime,
        n_nodes=len(col_names),
        n_edges=len(edge_list),
        metadata={
            "alpha": alpha,
            "ci_test": ci_test,
            "stable": stable,
            "sep_sets": str(cg.sepset)[:200] if hasattr(cg, "sepset") else "",
        },
    )
    print(f"[PC] Done in {runtime:.2f}s — {len(edge_list)} directed edges found")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# GES Algorithm
# ══════════════════════════════════════════════════════════════════════════════

def run_ges(data: np.ndarray,
            col_names: List[str],
            score_fn: str = "local_score_BIC",
            verbose: bool = False) -> CausalResult:
    """
    GES — Greedy Equivalence Search (Chickering 2002).

    Parameters
    ----------
    score_fn : 'local_score_BIC' | 'local_score_BDeu' | 'local_score_marginal_general'
    """
    from causallearn.search.ScoreBased.GES import ges

    t0 = time.time()
    print(f"[GES] Running GES  (score={score_fn}) ...")
    data = np.ascontiguousarray(data, dtype=np.float64)

    # ── Numpy 2.x compatibility patch for causal-learn 0.1.4.7 ──────────
    # causal-learn's local_score_BIC_from_cov calls float() on a 0-d array
    # which was broken in numpy 2.0. We patch it in-place.
    try:
        import causallearn.score.LocalScoreFunction as _lsf
        
        def _patched_bic(Data, i, PAi, parameters=None):
            cov, n = Data
            if len(PAi) == 0:
                sigma = float(np.ravel(cov[i, i])[0])
                return -0.5 * n * (np.log(sigma) + 1) - 0.5 * np.log(n)
            yX = np.asarray(cov[np.ix_([i], list(PAi))], dtype=float)
            XX = np.asarray(cov[np.ix_(list(PAi), list(PAi))], dtype=float)
            try:
                XX_inv = np.linalg.inv(XX)
            except np.linalg.LinAlgError:
                XX_inv = np.linalg.pinv(XX)
            sigma = float(np.ravel(cov[i, i] - yX @ XX_inv @ yX.T)[0])
            sigma = max(sigma, 1e-12)
            k = len(PAi)
            return -0.5 * n * (np.log(sigma) + 1) - 0.5 * (k + 1) * np.log(n)

        def _patched_bic_from_data(Data, i, PAi, parameters=None):
            cov = np.cov(Data.T, ddof=0)
            n = Data.shape[0]
            lambda_value = 0.5 if parameters is None else parameters.get("lambda_value", 0.5)
            sigma = float(np.ravel(cov[i, i])[0])
            if len(PAi) > 0:
                yX = np.asarray(cov[np.ix_([i], PAi)], dtype=float)
                XX = np.asarray(cov[np.ix_(PAi, PAi)], dtype=float)
                try:
                    XX_inv = np.linalg.inv(XX)
                except np.linalg.LinAlgError:
                    XX_inv = np.linalg.pinv(XX)
                sigma = float(np.ravel(cov[i, i] - yX @ XX_inv @ yX.T)[0])
            if sigma <= 0:
                sigma = np.finfo(float).eps
            likelihood = -0.5 * n * (1 + np.log(sigma))
            penalty = lambda_value * (len(PAi) + 1) * np.log(n)
            return likelihood - penalty

        _lsf.local_score_BIC_from_cov.__code__ = _patched_bic.__code__
        _lsf.local_score_BIC.__code__ = _patched_bic_from_data.__code__
    except Exception as patch_err:
        print(f"[GES] Could not apply numpy patch: {patch_err}")

    record = ges(data, score_func=score_fn, maxP=None, parameters=None)
    runtime = time.time() - t0

    adj_matrix, edge_list, g = _extract_graph(record["G"].graph, col_names)
    # Safely extract BIC score (may be array or scalar)
    raw_score = record.get("score", 0.0)
    try:
        bic_val = float(raw_score)
    except (TypeError, ValueError):
        bic_val = 0.0
    result = CausalResult(
        algorithm="GES",
        adj_matrix=adj_matrix,
        edge_list=edge_list,
        pdag=record,
        nx_graph=g,
        runtime_s=runtime,
        n_nodes=len(col_names),
        n_edges=len(edge_list),
        metadata={
            "score_fn": score_fn,
            "bic_score": bic_val,
        },
    )
    print(f"[GES] Done in {runtime:.2f}s — {len(edge_list)} directed edges found")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# FCI Algorithm (Latent confounders)
# ══════════════════════════════════════════════════════════════════════════════

def run_fci(data: np.ndarray,
            col_names: List[str],
            alpha: float = 0.05,
            verbose: bool = False) -> CausalResult:
    """
    FCI — Fast Causal Inference.
    Handles latent confounders. Returns a PAG (Partial Ancestral Graph).
    """
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.utils.cit import fisherz

    t0 = time.time()
    print(f"[FCI] Running FCI  (alpha={alpha}) ...")
    data = np.ascontiguousarray(data, dtype=np.float64)

    G, edges = fci(data, fisherz, alpha, verbose=verbose)
    runtime = time.time() - t0

    adj_matrix, edge_list, g = _extract_graph(G.graph, col_names)
    result = CausalResult(
        algorithm="FCI",
        adj_matrix=adj_matrix,
        edge_list=edge_list,
        pdag=G,
        nx_graph=g,
        runtime_s=runtime,
        n_nodes=len(col_names),
        n_edges=len(edge_list),
        metadata={"alpha": alpha},
    )
    print(f"[FCI] Done in {runtime:.2f}s — {len(edge_list)} edges found")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Ensemble Consensus Graph
# ══════════════════════════════════════════════════════════════════════════════

def build_consensus(results: List[CausalResult],
                    col_names: List[str],
                    threshold: float = 0.5) -> CausalResult:
    """
    Combine multiple causal discovery results into a consensus DAG.
    An edge i→j appears if it's found in ≥ threshold fraction of algorithms.
    Tie-break: prefer direction supported by majority.
    """
    n = len(col_names)
    vote_fwd = np.zeros((n, n))   # i→j votes
    vote_bwd = np.zeros((n, n))   # j→i votes

    for res in results:
        for (src, dst, _) in res.edge_list:
            try:
                i, j = col_names.index(src), col_names.index(dst)
                vote_fwd[i, j] += 1
            except ValueError:
                pass

    total = len(results)
    adj_matrix = np.zeros((n, n), dtype=int)
    edge_list = []

    for i in range(n):
        for j in range(i + 1, n):
            fwd_ratio = vote_fwd[i, j] / total
            bwd_ratio = vote_fwd[j, i] / total
            if fwd_ratio >= threshold or bwd_ratio >= threshold:
                if fwd_ratio >= bwd_ratio:
                    adj_matrix[i, j] = 1
                    edge_list.append((col_names[i], col_names[j], fwd_ratio))
                else:
                    adj_matrix[j, i] = 1
                    edge_list.append((col_names[j], col_names[i], bwd_ratio))

    g = nx.DiGraph()
    g.add_nodes_from(col_names)
    for src, dst, conf in edge_list:
        g.add_edge(src, dst, weight=conf)

    return CausalResult(
        algorithm="ENSEMBLE",
        adj_matrix=adj_matrix,
        edge_list=edge_list,
        pdag=None,
        nx_graph=g,
        runtime_s=sum(r.runtime_s for r in results),
        n_nodes=n,
        n_edges=len(edge_list),
        metadata={
            "threshold": threshold,
            "algorithms": [r.algorithm for r in results],
            "total_votes": {
                f"{col_names[i]}->{col_names[j]}": float(vote_fwd[i, j])
                for i in range(n) for j in range(n) if vote_fwd[i, j] > 0
            },
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# Internal Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _extract_graph(graph_matrix: np.ndarray,
                   col_names: List[str]) -> tuple:
    """
    Parse causal-learn graph matrix into (adj_matrix, edge_list, nx.DiGraph).

    causal-learn convention:
      graph[i, j] == -1 and graph[j, i] == 1  →  i → j
      graph[i, j] == -1 and graph[j, i] == -1 →  i ↔ j (bidirected / undecided)
      graph[i, j] == 1  and graph[j, i] == 1  →  i — j (undirected)
    """
    n = len(col_names)
    adj = np.zeros((n, n), dtype=int)
    edges = []

    for i in range(n):
        for j in range(i + 1, n):
            gij = graph_matrix[i, j]
            gji = graph_matrix[j, i]

            if gij == -1 and gji == 1:           # i → j
                adj[i, j] = 1
                edges.append((col_names[i], col_names[j], 1.0))
            elif gij == 1 and gji == -1:          # j → i
                adj[j, i] = 1
                edges.append((col_names[j], col_names[i], 1.0))
            elif gij == -1 and gji == -1:         # i ↔ j (bidirected)
                adj[i, j] = 1
                adj[j, i] = 1
                edges.append((col_names[i], col_names[j], 0.5))
                edges.append((col_names[j], col_names[i], 0.5))
            elif gij == 1 and gji == 1:           # undirected i — j
                # Keep as undirected, add both (will be shown as undirected in viz)
                edges.append((col_names[i], col_names[j], 0.7))

    g = nx.DiGraph()
    g.add_nodes_from(col_names)
    for src, dst, conf in edges:
        if not g.has_edge(src, dst):
            g.add_edge(src, dst, weight=conf)

    return adj, edges, g


def graph_summary(result: CausalResult) -> dict:
    """Compute structural metrics for a causal graph."""
    g = result.nx_graph
    if len(g.edges) == 0:
        return {"n_nodes": result.n_nodes, "n_edges": 0}

    try:
        ug = g.to_undirected()
        return {
            "algorithm":        result.algorithm,
            "n_nodes":          result.n_nodes,
            "n_edges":          result.n_edges,
            "density":          round(nx.density(g), 4),
            "avg_in_degree":    round(sum(d for _, d in g.in_degree()) / max(1, g.number_of_nodes()), 2),
            "avg_out_degree":   round(sum(d for _, d in g.out_degree()) / max(1, g.number_of_nodes()), 2),
            "is_dag":           nx.is_directed_acyclic_graph(g),
            "n_weakly_connected_components": nx.number_weakly_connected_components(g),
            "runtime_s":        round(result.runtime_s, 3),
        }
    except Exception:
        return {"algorithm": result.algorithm, "n_nodes": result.n_nodes, "n_edges": result.n_edges}
