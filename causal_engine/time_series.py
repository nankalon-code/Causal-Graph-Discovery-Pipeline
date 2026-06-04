"""
time_series.py
==============
PCMCI: time-series causal discovery with lagged causal links.

Cross-sectional PC treats each observation as i.i.d. — wrong for macro data
which is strongly autocorrelated. PCMCI explicitly models temporal structure
and discovers LAGGED causal effects: e.g. MoneyGrowth(t-2) → Inflation(t).

Reference: Runge, J. et al. (2019). Detecting and quantifying causal
           associations in large nonlinear time series datasets.
           Science Advances, 5(11).

Fallback: Granger causality test (statsmodels) when tigramite unavailable.
"""

import warnings
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

warnings.filterwarnings("ignore")


@dataclass
class TimeSeriesResult:
    """Result of PCMCI / Granger causal discovery."""
    method:         str
    lagged_edges:   List[Dict]          # {src, dst, lag, coeff, p_value}
    contemp_edges:  List[Dict]          # contemporaneous {src, dst, coeff}
    val_matrix:     np.ndarray          # (p, p, tau_max+1) MCI test values
    p_matrix:       np.ndarray          # (p, p, tau_max+1) p-values
    col_names:      List[str]
    tau_max:        int
    runtime_s:      float
    n_nodes:        int
    metadata:       dict = field(default_factory=dict)


def run_pcmci(
    data:      np.ndarray,
    col_names: List[str],
    tau_max:   int   = 3,
    alpha:     float = 0.05,
    verbose:   bool  = True,
) -> TimeSeriesResult:
    """
    PCMCI via tigramite with linear partial correlation (ParCorr).

    Parameters
    ----------
    tau_max : maximum lag to consider (1..tau_max)
    alpha   : significance threshold for MCI test
    """
    t0 = time.time()
    n, p = data.shape

    try:
        import tigramite.data_processing as pp
        from tigramite.pcmci import PCMCI
        from tigramite.independence_tests.parcorr import ParCorr

        df_tig = pp.DataFrame(
            data,
            datatime=np.arange(n),
            var_names=col_names,
        )

        pcmci = PCMCI(dataframe=df_tig, cond_ind_test=ParCorr(), verbosity=0)

        if verbose:
            print(f"[PCMCI] Running PCMCI (tau_max={tau_max}, alpha={alpha}) ...")

        results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=alpha)

        val_matrix = results["val_matrix"]   # (p, p, tau_max+1)
        p_matrix   = results["p_matrix"]     # (p, p, tau_max+1)

        lagged_edges  = []
        contemp_edges = []

        for i in range(p):
            for j in range(p):
                for tau in range(0, tau_max + 1):
                    pval  = p_matrix[i, j, tau]
                    coeff = val_matrix[i, j, tau]
                    if pval < alpha and abs(coeff) > 0.01 and i != j:
                        entry = {
                            "src":     col_names[j],
                            "dst":     col_names[i],
                            "lag":     tau,
                            "coeff":   round(float(coeff), 4),
                            "p_value": round(float(pval), 4),
                        }
                        if tau == 0:
                            contemp_edges.append(entry)
                        else:
                            lagged_edges.append(entry)

        lagged_edges.sort(key=lambda x: x["p_value"])
        runtime = time.time() - t0

        if verbose:
            print(f"[PCMCI] Done in {runtime:.2f}s — {len(lagged_edges)} lagged, {len(contemp_edges)} contemporaneous edges")

        return TimeSeriesResult(
            method="PCMCI",
            lagged_edges=lagged_edges,
            contemp_edges=contemp_edges,
            val_matrix=val_matrix,
            p_matrix=p_matrix,
            col_names=col_names,
            tau_max=tau_max,
            runtime_s=runtime,
            n_nodes=p,
            metadata={"alpha": alpha, "tau_max": tau_max},
        )

    except ImportError:
        if verbose:
            print("[PCMCI] tigramite not available, falling back to Granger causality")
        return run_granger(data, col_names, max_lag=tau_max, alpha=alpha, verbose=verbose)


def run_granger(
    data:      np.ndarray,
    col_names: List[str],
    max_lag:   int   = 3,
    alpha:     float = 0.05,
    verbose:   bool  = True,
) -> TimeSeriesResult:
    """
    Bivariate Granger causality tests as fallback.
    H0: X does NOT Granger-cause Y.
    Reject H0 → X Granger-causes Y at given lag.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    t0 = time.time()
    p  = len(col_names)

    if verbose:
        print(f"[Granger] Running pairwise Granger causality (max_lag={max_lag}) ...")

    lagged_edges = []
    n_test = p * (p - 1)  # Bonferroni correction
    adj_alpha = alpha / max(n_test, 1)

    val_matrix = np.zeros((p, p, max_lag + 1))
    p_matrix   = np.ones((p, p, max_lag + 1))

    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            try:
                # Test: X_j Granger-causes X_i
                xy    = np.column_stack([data[:, i], data[:, j]])
                res   = grangercausalitytests(xy, maxlag=max_lag, verbose=False)
                for lag in range(1, max_lag + 1):
                    f_test  = res[lag][0]["ssr_ftest"]
                    fstat   = f_test[0]
                    pval    = f_test[1]
                    val_matrix[i, j, lag] = fstat
                    p_matrix[i, j, lag]   = pval
                    if pval < adj_alpha:
                        lagged_edges.append({
                            "src":     col_names[j],
                            "dst":     col_names[i],
                            "lag":     lag,
                            "coeff":   round(float(fstat), 4),
                            "p_value": round(float(pval), 6),
                        })
            except Exception:
                pass

    lagged_edges.sort(key=lambda x: x["p_value"])
    runtime = time.time() - t0

    if verbose:
        print(f"[Granger] Done in {runtime:.2f}s — {len(lagged_edges)} significant edges")

    return TimeSeriesResult(
        method="Granger",
        lagged_edges=lagged_edges,
        contemp_edges=[],
        val_matrix=val_matrix,
        p_matrix=p_matrix,
        col_names=col_names,
        tau_max=max_lag,
        runtime_s=runtime,
        n_nodes=p,
        metadata={"alpha": alpha, "adj_alpha": adj_alpha, "max_lag": max_lag},
    )
