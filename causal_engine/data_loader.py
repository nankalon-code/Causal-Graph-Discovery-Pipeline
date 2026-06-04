"""
data_loader.py
==============
Robust macroeconomic data pipeline for causal discovery.
Fetches World Bank WDI indicators, handles missing data, outliers,
stationarity, and normalization — ready for PC/GES/FCI algorithms.

Author: Causal Discovery Engine (FAANG-grade ML Engineering)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from scipy import stats
from statsmodels.tsa.stattools import adfuller

# ── Indicator catalogue ─────────────────────────────────────────────────────
WB_INDICATORS = {
    "GDP_GROWTH":          "NY.GDP.MKTP.KD.ZG",   # GDP growth (annual %)
    "INFLATION_CPI":       "FP.CPI.TOTL.ZG",       # Inflation, CPI (annual %)
    "UNEMPLOYMENT":        "SL.UEM.TOTL.ZS",        # Unemployment (% total)
    "TRADE_OPENNESS":      "NE.TRD.GNFS.ZS",        # Trade (% of GDP)
    "GOVT_EXPENDITURE":    "NE.CON.GOVT.ZS",        # Gov. consumption (% GDP)
    "FDI_INFLOWS":         "BX.KLT.DINV.WD.GD.ZS", # FDI net inflows (% GDP)
    "CURRENT_ACCOUNT":     "BN.CAB.XOKA.GD.ZS",     # Current account (% GDP)
    "GROSS_SAVINGS":       "NY.GNS.ICTR.ZS",         # Gross savings (% GDP)
    "INTEREST_RATE":       "FR.INR.LEND",            # Lending interest rate (%)
    "BROAD_MONEY_GROWTH":  "FM.LBL.BMNY.ZG",         # Broad money growth (annual %)
}

COUNTRIES = ["US", "GB", "DE", "FR", "JP", "CN", "IN", "BR", "CA", "AU"]
YEARS_RANGE = (2000, 2022)
DATA_CACHE = Path(__file__).parent.parent / "data" / "macro_data.csv"
# Ensure data dir exists
(Path(__file__).parent.parent / "data").mkdir(parents=True, exist_ok=True)


def fetch_world_bank_data(use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch macroeconomic indicators from World Bank API.
    Falls back to a bundled sample dataset if API is unavailable.
    """
    if use_cache and DATA_CACHE.exists():
        print(f"[DataLoader] Loading cached dataset from {DATA_CACHE}")
        return pd.read_csv(DATA_CACHE, index_col=0)

    try:
        import wbgapi as wb
        print("[DataLoader] Fetching World Bank WDI data ...")
        frames = []
        for name, code in WB_INDICATORS.items():
            try:
                df = wb.data.DataFrame(
                    code,
                    economy=COUNTRIES,
                    time=range(*YEARS_RANGE),
                    skipBlanks=True,
                    columns="time",
                ).T
                df.columns = [f"{c}_{name}" for c in df.columns]
                frames.append(df)
            except Exception as e:
                print(f"  [WARN] Could not fetch {name}: {e}")

        raw = pd.concat(frames, axis=1)
        raw.index = pd.to_numeric(raw.index.str.replace("YR", ""), errors="coerce")
        raw.sort_index(inplace=True)
        DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(DATA_CACHE)
        print(f"[DataLoader] Saved to {DATA_CACHE} — shape: {raw.shape}")
        return raw

    except Exception as e:
        print(f"[DataLoader] World Bank API unavailable ({e}). Generating synthetic dataset ...")
        return _generate_synthetic_economics_data()


def _generate_synthetic_economics_data() -> pd.DataFrame:
    """
    Generate a structurally-grounded synthetic macroeconomic dataset
    that respects known economic causal relationships:

    True DAG (domain knowledge):
        BROAD_MONEY_GROWTH → INFLATION_CPI
        INFLATION_CPI → INTEREST_RATE
        INTEREST_RATE → GDP_GROWTH
        GDP_GROWTH → UNEMPLOYMENT (Okun's Law)
        GDP_GROWTH → GROSS_SAVINGS
        GROSS_SAVINGS → FDI_INFLOWS
        TRADE_OPENNESS → GDP_GROWTH
        GOVT_EXPENDITURE → GDP_GROWTH  (Keynesian multiplier)
        CURRENT_ACCOUNT ← GDP_GROWTH + TRADE_OPENNESS
    """
    np.random.seed(42)
    n = 400  # observations (10 countries × ~22 years + noise)

    # Exogenous shocks
    money_shock   = np.random.normal(0, 1, n)
    trade_shock   = np.random.normal(0, 1, n)
    govt_shock    = np.random.normal(0, 1, n)

    # Causal chain
    broad_money   = 6  + 2.0 * money_shock + np.random.normal(0, 0.5, n)
    inflation     = 2  + 0.45 * broad_money + np.random.normal(0, 0.8, n)
    interest_rate = 4  + 0.55 * inflation   + np.random.normal(0, 0.6, n)
    trade_open    = 55 + 8.0 * trade_shock  + np.random.normal(0, 2, n)
    govt_exp      = 18 + 3.0 * govt_shock   + np.random.normal(0, 1, n)
    gdp_growth    = (3.5
                     - 0.30 * interest_rate
                     + 0.08 * trade_open
                     + 0.10 * govt_exp
                     + np.random.normal(0, 0.7, n))
    unemployment  = 6  - 0.55 * gdp_growth  + np.random.normal(0, 0.5, n)
    gross_savings = 22 + 0.65 * gdp_growth  + np.random.normal(0, 1.2, n)
    fdi_inflows   = 2.5 + 0.35 * gross_savings - 0.15 * interest_rate + np.random.normal(0, 0.4, n)
    current_acct  = -1 + 0.25 * gdp_growth  + 0.12 * trade_open + np.random.normal(0, 0.6, n)

    df = pd.DataFrame({
        "BROAD_MONEY_GROWTH": broad_money,
        "INFLATION_CPI":      inflation,
        "INTEREST_RATE":      interest_rate,
        "TRADE_OPENNESS":     trade_open,
        "GOVT_EXPENDITURE":   govt_exp,
        "GDP_GROWTH":         gdp_growth,
        "UNEMPLOYMENT":       unemployment,
        "GROSS_SAVINGS":      gross_savings,
        "FDI_INFLOWS":        fdi_inflows,
        "CURRENT_ACCOUNT":    current_acct,
    })

    DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_CACHE)
    print(f"[DataLoader] Synthetic dataset created — shape: {df.shape}")
    return df


def preprocess(df: pd.DataFrame,
               method: str = "mixed",
               winsorize_pct: float = 0.02,
               verbose: bool = True) -> dict:
    """
    Full preprocessing pipeline:
      1. Column selection & renaming
      2. Winsorization (outlier clipping)
      3. Missing-value imputation (spline → median fallback)
      4. Stationarity enforcement (ADF → differencing)
      5. Robust normalization (mean-center + scale)

    Returns a dict with 'data' (np.ndarray), 'columns', 'df_clean', and 'stats'.
    """
    # ── Sanitize column names ──────────────────────────────────────────────
    known_cols = list(WB_INDICATORS.keys())
    found_cols = []
    for col in df.columns:
        for k in known_cols:
            if k in col:
                found_cols.append(col)
                break

    if len(found_cols) < 3:
        # Already clean short-name format
        found_cols = df.columns.tolist()

    df = df[found_cols].copy()
    df.columns = [c.split("_", 1)[-1] if "_" in c and any(k in c for k in ["US", "GB", "DE", "FR", "JP", "CN", "IN", "BR", "CA", "AU"]) else c for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    # ── Drop columns with > 40% missing ────────────────────────────────────
    thresh = int(0.6 * len(df))
    df.dropna(axis=1, thresh=thresh, inplace=True)

    if verbose:
        print(f"[Preprocess] Working with {len(df.columns)} variables, {len(df)} samples")

    # ── Winsorize outliers ─────────────────────────────────────────────────
    for col in df.select_dtypes(include=np.number).columns:
        lo, hi = df[col].quantile([winsorize_pct, 1 - winsorize_pct])
        df[col] = df[col].clip(lo, hi)

    # ── Impute missing values ──────────────────────────────────────────────
    for col in df.columns:
        if df[col].isna().any():
            try:
                df[col] = df[col].interpolate(method="spline", order=3, limit_direction="both")
            except Exception:
                df[col] = df[col].fillna(df[col].median())
    df.dropna(inplace=True)

    # ── Stationarity check + differencing ─────────────────────────────────
    stationary_flags = {}
    for col in df.columns:
        try:
            result = adfuller(df[col].dropna(), autolag="AIC")
            p_val = result[1]
            if p_val > 0.05:            # non-stationary → first-difference
                df[col] = df[col].diff()
                stationary_flags[col] = "differenced"
            else:
                stationary_flags[col] = "stationary"
        except Exception:
            stationary_flags[col] = "skip"
    df.dropna(inplace=True)

    if verbose:
        nd = sum(1 for v in stationary_flags.values() if v == "differenced")
        print(f"[Preprocess] Stationarity: {len(df.columns) - nd} already stationary, {nd} differenced")

    # ── Normalize (Z-score robust) ─────────────────────────────────────────
    df_norm = df.copy()
    scale_stats = {}
    for col in df_norm.columns:
        mu, sigma = df_norm[col].mean(), df_norm[col].std()
        df_norm[col] = (df_norm[col] - mu) / (sigma + 1e-8)
        scale_stats[col] = {"mean": mu, "std": sigma}

    arr = df_norm.values.astype(np.float64)
    col_names = df_norm.columns.tolist()

    if verbose:
        print(f"[Preprocess] Final array shape: {arr.shape}")
        print(f"[Preprocess] Variables: {col_names}")

    return {
        "data":           arr,
        "columns":        col_names,
        "df_clean":       df_norm,
        "df_original":    df,
        "scale_stats":    scale_stats,
        "stationarity":   stationary_flags,
        "n_samples":      arr.shape[0],
        "n_variables":    arr.shape[1],
    }
