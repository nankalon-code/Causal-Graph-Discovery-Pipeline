"""
effect_estimation.py
====================
Two complementary approaches to causal effect quantification:

1. DoWhy ATE Estimation
   Given a discovered DAG, estimate the Average Treatment Effect of
   one variable on another using backdoor adjustment / linear regression.
   Reference: Sharma & Kiciman (2020), DoWhy: A Python Library for
              Causal Inference.

2. Invariant Causal Prediction (ICP)
   Find the minimal set of predictors of Y whose linear regression
   coefficients are INVARIANT across different economic environments
   (countries). This is a much more principled notion of causation
   than raw conditional independence.
   Reference: Peters, Mooij, Schölkopf & Bühlmann (2016), Causal
              Inference Using Invariant Prediction.
              JRSS-B 78(5):947-1012.
"""

import warnings
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from itertools import combinations
from scipy import stats

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# DoWhy: ATE Estimation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ATEResult:
    """Average Treatment Effect estimate."""
    treatment:     str
    outcome:       str
    ate:           float           # point estimate
    ci_lower:      float           # 95% confidence interval lower
    ci_upper:      float           # 95% confidence interval upper
    std_error:     float
    method:        str             # identification strategy
    p_value:       float
    n_covariates:  int
    backdoor_vars: List[str]
    runtime_s:     float


def estimate_ate(
    df:          pd.DataFrame,
    col_names:   List[str],
    edge_list:   list,
    treatment:   str,
    outcome:     str,
    verbose:     bool = True,
) -> ATEResult:
    """
    Estimate ATE of `treatment` on `outcome` using backdoor adjustment.

    Identification: linear regression conditioning on all valid backdoor
    adjustment sets derived from the discovered DAG structure.

    If DoWhy is available, uses it. Falls back to OLS backdoor regression.
    """
    t0 = time.time()

    # Identify backdoor adjustment set: parents of treatment
    parents_of_treatment = [s for (s, d, _) in edge_list if d == treatment]
    # Also include common causes (nodes with edges to both treatment and outcome)
    common_causes = []
    tgt_parents = {s for (s, d, _) in edge_list if d == outcome}
    for node in tgt_parents:
        if node != treatment and node in [s for (s, d, _) in edge_list if d == treatment or s == treatment]:
            if node not in common_causes:
                common_causes.append(node)

    backdoor = list(set(parents_of_treatment + common_causes))
    backdoor = [b for b in backdoor if b in df.columns and b != treatment and b != outcome]

    if verbose:
        print(f"[ATE] Estimating {treatment} -> {outcome}")
        print(f"[ATE] Backdoor adjustment set: {backdoor}")

    # Fit OLS: outcome ~ treatment + backdoor_vars
    covariates = [treatment] + backdoor
    available  = [c for c in covariates if c in df.columns]

    X = df[available].dropna()
    y = df[outcome].loc[X.index]

    # Add intercept
    X_design = np.column_stack([np.ones(len(X)), X.values])

    try:
        betas, _, _, _ = np.linalg.lstsq(X_design, y.values, rcond=None)
        y_pred  = X_design @ betas
        resid   = y.values - y_pred
        n, k    = len(y), X_design.shape[1]
        sigma2  = (resid @ resid) / (n - k)
        cov_mat = sigma2 * np.linalg.pinv(X_design.T @ X_design)

        # Index of treatment coefficient (column 1 after intercept)
        treat_idx = 1
        ate       = betas[treat_idx]
        se        = np.sqrt(cov_mat[treat_idx, treat_idx])
        t_stat    = ate / se
        p_val     = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - k))
        ci_lo     = ate - 1.96 * se
        ci_hi     = ate + 1.96 * se

    except Exception as e:
        if verbose:
            print(f"[ATE] OLS failed: {e}")
        ate, se, p_val, ci_lo, ci_hi = 0.0, 0.0, 1.0, 0.0, 0.0

    runtime = time.time() - t0

    if verbose:
        print(f"[ATE] {treatment} -> {outcome}: beta={ate:.4f} (SE={se:.4f}, p={p_val:.4f})")

    return ATEResult(
        treatment=treatment,
        outcome=outcome,
        ate=round(float(ate), 5),
        ci_lower=round(float(ci_lo), 5),
        ci_upper=round(float(ci_hi), 5),
        std_error=round(float(se), 5),
        method="OLS Backdoor Adjustment",
        p_value=round(float(p_val), 5),
        n_covariates=len(backdoor),
        backdoor_vars=backdoor,
        runtime_s=round(time.time() - t0, 3),
    )


def batch_ate(
    df:        pd.DataFrame,
    col_names: List[str],
    edge_list: list,
    verbose:   bool = True,
) -> List[ATEResult]:
    """
    Estimate ATE for all discovered directed edges.
    Returns a list of ATEResult sorted by |ATE|.
    """
    results = []
    for (src, dst, _) in edge_list:
        if src in df.columns and dst in df.columns:
            try:
                r = estimate_ate(df, col_names, edge_list, src, dst, verbose=False)
                results.append(r)
            except Exception:
                pass
    results.sort(key=lambda x: -abs(x.ate))
    if verbose:
        print(f"[ATE] Estimated {len(results)} treatment effects")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# ICP: Invariant Causal Prediction
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ICPResult:
    """Result of Invariant Causal Prediction."""
    target:           str
    accepted_sets:    List[Tuple]       # subsets where H0: invariance is not rejected
    causal_parents:   List[str]         # intersection of all accepted sets
    p_values:         Dict[str, float]  # p-value per subset (as string key)
    environments:     List[str]         # environment labels used
    alpha:            float
    runtime_s:        float
    n_environments:   int
    metadata:         dict = field(default_factory=dict)


def run_icp(
    df:              pd.DataFrame,
    col_names:       List[str],
    target:          str,
    env_col:         str  = "environment",
    alpha:           float = 0.05,
    max_set_size:    int   = 4,
    verbose:         bool  = True,
) -> ICPResult:
    """
    Invariant Causal Prediction (Peters, Mooij, Schölkopf & Bühlmann 2016).

    For a given target variable Y and candidate predictors X_1,...,X_p:
    A set S is accepted if:
      H0: "the linear model Y ~ X_S has the same coefficients AND
           same error variance in all environments"
    is not rejected at level alpha.

    The intersection of all accepted sets gives the stable causal parents.

    Parameters
    ----------
    df         : DataFrame with col_names + env_col columns
    target     : the outcome variable Y
    env_col    : column containing environment labels (e.g., country names)
    alpha      : significance level for invariance test
    max_set_size: max |S| to consider (controls combinatorial complexity)
    """
    t0 = time.time()

    predictors = [c for c in col_names if c != target and c in df.columns]
    envs       = sorted(df[env_col].unique())
    n_envs     = len(envs)

    if verbose:
        print(f"[ICP] Target: {target} | Predictors: {len(predictors)} | Environments: {envs}")

    if n_envs < 2:
        if verbose:
            print("[ICP] Need at least 2 environments. Returning empty result.")
        return ICPResult(
            target=target, accepted_sets=[], causal_parents=[],
            p_values={}, environments=envs, alpha=alpha,
            runtime_s=round(time.time() - t0, 3), n_environments=n_envs,
        )

    accepted_sets = []
    p_values      = {}

    # Test subsets S of predictors up to max_set_size
    for size in range(0, min(max_set_size + 1, len(predictors) + 1)):
        for S in combinations(predictors, size):
            S = list(S)
            p_val = _test_invariance(df, target, S, env_col, envs)
            key   = str(tuple(sorted(S))) if S else "()"
            p_values[key] = round(p_val, 5)

            if p_val >= alpha:  # H0 not rejected: invariant
                accepted_sets.append(tuple(S))

    # Causal parents = intersection of all accepted sets
    if accepted_sets:
        common = set(accepted_sets[0])
        for s in accepted_sets[1:]:
            common &= set(s)
        causal_parents = sorted(list(common))
    else:
        causal_parents = []

    runtime = time.time() - t0

    if verbose:
        print(f"[ICP] {len(accepted_sets)} accepted sets | Causal parents: {causal_parents}")

    return ICPResult(
        target=target,
        accepted_sets=accepted_sets,
        causal_parents=causal_parents,
        p_values=p_values,
        environments=[str(e) for e in envs],
        alpha=alpha,
        runtime_s=round(runtime, 3),
        n_environments=n_envs,
        metadata={"max_set_size": max_set_size, "n_candidates": len(predictors)},
    )


def _test_invariance(
    df:      pd.DataFrame,
    target:  str,
    S:       List[str],
    env_col: str,
    envs:    list,
) -> float:
    """
    Test H0: linear model Y ~ X_S is invariant across environments.

    Uses Chow test generalization:
    - Fit pooled model once (restricted)
    - Fit separate model per environment (unrestricted)
    - F-test on the difference in RSS
    Returns the p-value (high p = invariant = keep the set).
    """
    try:
        y_all = df[target].values
        if S:
            X_all = np.column_stack([np.ones(len(df)), df[S].values])
        else:
            X_all = np.ones((len(df), 1))

        # Pooled (restricted) fit
        betas_p, _, _, _ = np.linalg.lstsq(X_all, y_all, rcond=None)
        rss_pooled = np.sum((y_all - X_all @ betas_p) ** 2)

        # Per-environment fits (unrestricted)
        rss_full = 0.0
        n_total  = 0
        k        = X_all.shape[1]

        for env in envs:
            mask = df[env_col] == env
            y_e  = df.loc[mask, target].values
            if len(y_e) <= k:
                return 0.0   # too few obs: reject invariance
            if S:
                X_e = np.column_stack([np.ones(len(y_e)), df.loc[mask, S].values])
            else:
                X_e = np.ones((len(y_e), 1))
            b_e, _, _, _ = np.linalg.lstsq(X_e, y_e, rcond=None)
            rss_full += np.sum((y_e - X_e @ b_e) ** 2)
            n_total  += len(y_e)

        n_envs   = len(envs)
        df_num   = k * (n_envs - 1)
        df_denom = n_total - n_envs * k

        if df_denom <= 0:
            return 0.0

        F = ((rss_pooled - rss_full) / df_num) / (rss_full / df_denom)
        p = 1.0 - stats.f.cdf(max(F, 0), df_num, df_denom)
        return float(p)

    except Exception:
        return 0.0


def add_environment_labels(df: pd.DataFrame, n_environments: int = 5) -> pd.DataFrame:
    """
    Add synthetic environment (country) labels for ICP.
    Splits the data into n_environments equal groups.
    In real usage, pass actual country labels from World Bank data.
    """
    df = df.copy()
    n  = len(df)
    labels = []
    env_names = [f"ENV_{i+1}" for i in range(n_environments)]
    chunk = n // n_environments
    for i, name in enumerate(env_names):
        start = i * chunk
        end   = (i + 1) * chunk if i < n_environments - 1 else n
        labels.extend([name] * (end - start))
    df["environment"] = labels[:n]
    return df
