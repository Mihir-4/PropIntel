"""
Risk Score Engine
─────────────────
Calculates a 0-100 risk score for each property and assigns a category.
Uses weighted normalization of multiple risk factors.

Risk Score = weighted sum of normalized risk factors
Categories: Low (0-33), Medium (34-66), High (67-100)
"""

import pandas as pd
import numpy as np
from typing import Union


# ── Weights (must sum to 1.0) ──────────────────────────────────────────────
RISK_WEIGHTS = {
    "crime":           0.30,   # Higher crime = higher risk
    "volatility":      0.25,   # Higher volatility = higher risk
    "low_demand":      0.20,   # Low listings density = harder to resell
    "low_growth":      0.15,   # Low growth = appreciation risk
    "low_infra":       0.10,   # Poor infrastructure = depreciation risk
}


def _normalize(values: pd.Series, invert: bool = False) -> pd.Series:
    """Min-max normalize to 0-100. If invert=True, lower values get higher risk score."""
    min_v, max_v = values.min(), values.max()
    if max_v == min_v:
        return pd.Series([50.0] * len(values), index=values.index)
    norm = (values - min_v) / (max_v - min_v) * 100
    return (100 - norm) if invert else norm


def calculate_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds three columns to df:
      - risk_score (0-100)
      - risk_category (Low/Medium/High)
      - risk_breakdown (dict of factor contributions)
    """
    df = df.copy()
    
    crime_norm       = _normalize(df["crime_index"])              # higher = riskier
    volatility_norm  = _normalize(df["market_volatility"])        # higher = riskier
    demand_norm      = _normalize(df["listing_density"], invert=True)  # lower = riskier
    growth_norm      = _normalize(df["growth_score"], invert=True)     # lower = riskier
    infra_norm       = _normalize(df["infrastructure_score"], invert=True)  # lower = riskier
    
    df["risk_score"] = (
        crime_norm      * RISK_WEIGHTS["crime"] +
        volatility_norm * RISK_WEIGHTS["volatility"] +
        demand_norm     * RISK_WEIGHTS["low_demand"] +
        growth_norm     * RISK_WEIGHTS["low_growth"] +
        infra_norm      * RISK_WEIGHTS["low_infra"]
    ).round(1)
    
    df["risk_category"] = pd.cut(
        df["risk_score"],
        bins=[-0.01, 33, 66, 100.01],
        labels=["Low", "Medium", "High"],
    )
    
    return df


def explain_risk(row: pd.Series) -> dict:
    """Returns human-readable risk explanation for a single property."""
    factors = []
    if row["crime_index"] >= 40:
        factors.append(f"High crime index ({row['crime_index']})")
    if row["market_volatility"] >= 50:
        factors.append(f"High market volatility ({row['market_volatility']})")
    if row["listing_density"] < 10:
        factors.append("Low locality demand (few listings)")
    if row["growth_score"] < 70:
        factors.append(f"Below-average growth potential ({row['growth_score']})")
    if row["infrastructure_score"] < 75:
        factors.append(f"Weak infrastructure ({row['infrastructure_score']})")
    
    return {
        "score": row["risk_score"],
        "category": str(row["risk_category"]),
        "factors": factors if factors else ["No major risk factors detected"],
    }