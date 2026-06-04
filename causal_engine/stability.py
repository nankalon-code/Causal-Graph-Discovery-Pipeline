"""
stability.py
============
Bootstrap stability selection for causal discovery.

Runs PC on B random subsamples and reports edge selection frequency
as a probability matrix — much more reliable than a single PC run.

Reference: Meinshausen & Buhlmann (2010), Stability Selection, JRSS-B.
"""

import warnings
import numpy as np
from typing import List, Optional
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")


@dataclass
class StabilityResult:
    """Result of stability selection."""
    prob_matrix:  np.ndarray        # (p, p) selection probabilities
    col_names:    List[str]
    stable_edges: list              # [(src, dst, prob)] above threshold
    B:            int               # bootstrap iterations
    subsample_ratio: float
    threshold:    float
    alpha:        float


def run_stability_selection(
    data:            np.ndarray,
    col_names:       List[str],
    B:               int   = 50,
    subsample_ratio: float = 0.80,
    threshold:       float = 0.60,
    alpha:           float = 0.05,
    ci_test:         str   = "fisherz",
    verbose:         bool  = True,
) -> StabilityResult:
    """
    Stability selection wrapper around PC.

    For each of B subsamples:
      - Draw n * subsample_ratio rows without replacement
      - Run PC on the subsample
      - Record which edges were discovered

    Edges whose selection frequency exceeds `threshold` are considered stable.

    Parameters
    ----------
    B               : number of bootstrap subsamples (50–100 recommended)
    subsample_ratio : fraction of data per subsample (0.6–0.8)
    threshold       : minimum selection frequency to call an edge stable
    alpha           : significance level for PC within each subsample
    """
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz, kci

    ci_map = {"fisherz": fisherz, "kci": kci}
    cit    = ci_map.get(ci_test, fisherz)

    n, p = data.shape
    sub_n = max(int(n * subsample_ratio), p + 2)
    vote  = np.zeros((p, p), dtype=np.float64)

    if verbose:
        print(f"[Stability] Running {B} subsamples (n={sub_n}, alpha={alpha}) ...")

    for b in range(B):
        idx = np.random.choice(n, sub_n, replace=False)
        sub = np.ascontiguousarray(data[idx], dtype=np.float64)
        try:
            cg = pc(sub, alpha=alpha, indep_test=cit,
                    stable=True, uc_rule=0, uc_priority=2,
                    verbose=False, show_progress=False)
            G = cg.G.graph
            for i in range(p):
                for j in range(p):
                    # i → j: G[i,j]==-1 and G[j,i]==1
                    if G[i, j] == -1 and G[j, i] == 1:
                        vote[i, j] += 1
                    # undirected i–j: count both directions at 0.5
                    elif G[i, j] == 1 and G[j, i] == 1:
                        vote[i, j] += 0.5
                        vote[j, i] += 0.5
        except Exception:
            pass  # skip failed subsamples

        if verbose and (b + 1) % 10 == 0:
            print(f"  [{b+1}/{B}] done")

    prob = vote / B

    stable_edges = []
    for i in range(p):
        for j in range(p):
            if prob[i, j] >= threshold:
                stable_edges.append((col_names[i], col_names[j], round(prob[i, j], 4)))

    stable_edges.sort(key=lambda x: -x[2])

    if verbose:
        print(f"[Stability] {len(stable_edges)} stable edges at threshold={threshold}")

    return StabilityResult(
        prob_matrix=prob,
        col_names=col_names,
        stable_edges=stable_edges,
        B=B,
        subsample_ratio=subsample_ratio,
        threshold=threshold,
        alpha=alpha,
    )
