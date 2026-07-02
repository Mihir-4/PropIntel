"""
Buy / Hold / Sell Recommendation Engine
────────────────────────────────────────
Combines:
  - Valuation (5-tier, based on predicted vs listed price)
  - Risk category (from risk_engine)
  - ROI category (from roi_engine)
  - Prediction confidence (from confidence.py)

Conservative logic: only recommends BUY/SELL when signals are strong AND
the model is confident. Otherwise defaults to HOLD.
"""

import pandas as pd
import numpy as np


# ── Documented constants ──────────────────────────────────────────────────
VALUATION_FAIR_BAND     = 15.0   # ±15% from predicted = "Fair"
VALUATION_STRONG_BAND   = 25.0   # Beyond ±25% = "Strongly" classified


def add_valuation(df: pd.DataFrame,
                  predicted_price_col: str = "predicted_price") -> pd.DataFrame:
    """
    5-tier valuation based on price gap vs model prediction:
        < -25%        : Strongly Undervalued
        -25% to -15%  : Undervalued
        -15% to +15%  : Fair
        +15% to +25%  : Overvalued
        > +25%        : Strongly Overvalued
    """
    df = df.copy()
    
    df["price_gap_pct"] = (
        (df["listed_price"] - df[predicted_price_col]) / df[predicted_price_col] * 100
    ).round(2)
    
    def classify(gap: float) -> str:
        if   gap < -VALUATION_STRONG_BAND:  return "Strongly Undervalued"
        elif gap < -VALUATION_FAIR_BAND:    return "Undervalued"
        elif gap <=  VALUATION_FAIR_BAND:   return "Fair"
        elif gap <=  VALUATION_STRONG_BAND: return "Overvalued"
        else:                                return "Strongly Overvalued"
    
    df["valuation"] = df["price_gap_pct"].apply(classify)
    return df


def make_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decision rules:
    
    BUY  : Strongly Undervalued AND Risk != High AND ROI != Low AND Confidence != Low
    
    SELL : Strongly Overvalued
         | (Risk = High AND ROI = Low)
    
    HOLD : Everything else (including all low-confidence cases)
    
    Requires columns: valuation, risk_category, roi_category, confidence
    """
    df = df.copy()
    recommendations, reasons = [], []
    
    for _, row in df.iterrows():
        risk = str(row["risk_category"])
        roi  = str(row["roi_category"])
        val  = str(row["valuation"])
        conf = str(row["confidence"])
        gap  = row["price_gap_pct"]
        
        # ── Low-confidence override: always HOLD ──────────────────────────
        if conf == "Low":
            recommendations.append("HOLD")
            reasons.append(
                f"Insufficient data confidence ({val.lower()}, "
                f"{risk.lower()} risk) — recommendation deferred"
            )
            continue
        
        # ── BUY ───────────────────────────────────────────────────────────
        if val == "Strongly Undervalued" and risk != "High" and roi != "Low":
            recommendations.append("BUY")
            reasons.append(
                f"Listed {abs(gap):.1f}% below model estimate, "
                f"{risk.lower()} risk, {roi.lower()} ROI"
            )
        
        # ── SELL ──────────────────────────────────────────────────────────
        elif val == "Strongly Overvalued":
            recommendations.append("SELL")
            reasons.append(f"Listed {gap:+.1f}% above model estimate — overpriced")
        
        elif risk == "High" and roi == "Low":
            recommendations.append("SELL")
            reasons.append("High risk combined with low expected returns")
        
        # ── HOLD ──────────────────────────────────────────────────────────
        else:
            recommendations.append("HOLD")
            reasons.append(
                f"{val} ({gap:+.1f}%), {risk.lower()} risk, "
                f"{roi.lower()} ROI — signal not strong enough"
            )
    
    df["recommendation"] = recommendations
    df["recommendation_reason"] = reasons
    return df