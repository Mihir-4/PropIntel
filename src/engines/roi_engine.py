"""
ROI Calculator
──────────────
Property-specific ROI = city baseline × locality adjustment × amenity adjustment + rental income.

All adjustment weights are explicit constants for defendable methodology.
"""

import pandas as pd
import numpy as np


# ── Documented constants ──────────────────────────────────────────────────
# How much locality quality modulates the city's base appreciation rate.
# At locality_rank = 1.0 (top), appreciation is boosted by +LOCALITY_WEIGHT × 0.5 = +12.5%
# At locality_rank = 0.0 (bottom), appreciation is reduced by -12.5%
LOCALITY_WEIGHT = 0.25

# How much amenity quality modulates the appreciation rate.
# Well-maintained properties (amenity_score = 100) get +5%, poor ones -5%
AMENITY_WEIGHT  = 0.10

# Fixed business thresholds for ROI categorization
# Based on Indian real estate norms: <20% over 3 years = poor, >40% = strong
ROI_LOW_THRESHOLD  = 20.0
ROI_HIGH_THRESHOLD = 40.0


def _adjusted_appreciation(df: pd.DataFrame) -> pd.Series:
    """
    Apply documented adjustments to the city's base appreciation rate.
    
    Formula:
        adjusted = base × (1 + LOCALITY_WEIGHT × (rank - 0.5) 
                             + AMENITY_WEIGHT × (amenity/100 - 0.5))
    
    Centered at 0.5 so that median-quality properties get the base rate.
    """
    base_rate    = df["annual_appreciation_pct"] / 100
    locality_adj = LOCALITY_WEIGHT * (df["locality_price_pct_rank"].fillna(0.5) - 0.5)
    amenity_adj  = AMENITY_WEIGHT  * (df["amenity_score"].fillna(50) / 100 - 0.5)
    
    return base_rate * (1 + locality_adj + amenity_adj)


def calculate_roi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds columns:
      - adjusted_appreciation_pct
      - future_price_{1,3,5}y
      - rental_income_{1,3,5}y
      - roi_{1,3,5}y_pct
      - roi_category (Low/Medium/High based on 3-year ROI)
    """
    df = df.copy()
    price = df["listed_price"]
    
    appr      = _adjusted_appreciation(df)
    yield_pct = df["rental_yield_pct"] / 100
    
    df["adjusted_appreciation_pct"] = (appr * 100).round(2)
    
    for years in [1, 3, 5]:
        # Compound future price
        df[f"future_price_{years}y"] = (
            price * (1 + appr) ** years
        ).round(0)
        
        # Cumulative rental income (annuity formula)
        # Total rent over N years assuming rent rises with appreciation
        df[f"rental_income_{years}y"] = (
            price * yield_pct * ((1 + appr) ** years - 1) / appr
        ).round(0)
        
        # Total ROI %
        df[f"roi_{years}y_pct"] = (
            (df[f"future_price_{years}y"] + df[f"rental_income_{years}y"] - price)
            / price * 100
        ).round(2)
    
    # Fixed-threshold categorization (not percentile-based)
    df["roi_category"] = pd.cut(
        df["roi_3y_pct"],
        bins=[-np.inf, ROI_LOW_THRESHOLD, ROI_HIGH_THRESHOLD, np.inf],
        labels=["Low", "Medium", "High"],
    )
    
    return df