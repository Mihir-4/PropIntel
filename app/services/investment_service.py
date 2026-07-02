"""
Investment Service
──────────────────
High-level investment analytics: comparisons, rankings, portfolio analysis.
"""

import pandas as pd
import numpy as np


def compare_properties(properties: list) -> pd.DataFrame:
    """
    Takes a list of property dicts (output of predict_existing_property).
    Returns a comparison DataFrame.
    """
    if not properties:
        return pd.DataFrame()
    
    rows = []
    for i, p in enumerate(properties):
        rows.append({
            "Label":             f"Property {chr(65+i)}",
            "City":              p.get("city"),
            "Locality":          p.get("locality"),
            "BHK":               int(p.get("bhk", 0)),
            "Area (sqft)":       p.get("area_sqft"),
            "Listed Price":      p.get("listed_price"),
            "Predicted Price":   p.get("predicted_price"),
            "Valuation":         p.get("valuation"),
            "Risk":              str(p.get("risk_category")),
            "ROI 3Y %":          p.get("roi_3y_pct"),
            "Confidence":        p.get("confidence"),
            "Recommendation":    p.get("recommendation", "—"),
        })
    return pd.DataFrame(rows)


def rank_properties(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Rank properties by an investment score combining:
      - Valuation (undervalued = good)
      - ROI (higher = better)
      - Risk (lower = better)
    
    Requires df to have: price_gap_pct, roi_3y_pct, risk_score
    """
    if len(df) == 0:
        return df
    
    df = df.copy()
    
    # Score components (all 0-1, higher = better)
    # Undervaluation is good → invert sign of price_gap_pct
    valuation_score = -df["price_gap_pct"].clip(-50, 50) / 50  # -1 to +1
    valuation_score = (valuation_score + 1) / 2  # 0 to 1
    
    # ROI score
    roi_score = (df["roi_3y_pct"].clip(0, 80) / 80)
    
    # Risk score (invert: lower risk = better)
    risk_norm = 1 - (df["risk_score"] / 100)
    
    df["investment_score"] = (
        0.4 * valuation_score +
        0.35 * roi_score +
        0.25 * risk_norm
    ) * 100
    df["investment_score"] = df["investment_score"].round(1)
    
    return df.nlargest(top_n, "investment_score").reset_index(drop=True)