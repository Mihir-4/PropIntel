"""
Prediction Confidence Engine
─────────────────────────────
Estimates how reliable the model's prediction is for each property.

Confidence factors:
  - Locality data density (how many listings exist in this locality)
  - Price within training distribution
  - Locality rank availability

Returns: High / Medium / Low
"""

import pandas as pd
import numpy as np


# ── Documented thresholds ─────────────────────────────────────────────────
# Locality density (listings per locality)
DENSITY_HIGH_MIN  = 40   # 40+ listings = robust locality signal
DENSITY_MED_MIN   = 15   # 15-39 listings = moderate signal
# Below 15 = sparse, low confidence

# Training distribution bounds (matches outlier filter from data_preparation.py)
TRAINING_PRICE_MIN = 500_000        # ₹5 Lakhs
TRAINING_PRICE_MAX = 500_000_000    # ₹50 Crore
TRAINING_PPSF_MIN  = 500
TRAINING_PPSF_MAX  = 500_000


def _in_training_range(row: pd.Series) -> bool:
    """Check if property characteristics match training distribution."""
    price_ok = TRAINING_PRICE_MIN <= row["listed_price"] <= TRAINING_PRICE_MAX
    ppsf_ok  = TRAINING_PPSF_MIN  <= row["price_per_sqft"] <= TRAINING_PPSF_MAX
    return price_ok and ppsf_ok


def calculate_confidence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds two columns:
      - confidence: High / Medium / Low
      - confidence_reason: short text explaining the classification
    """
    df = df.copy()
    confidences, reasons = [], []
    
    for _, row in df.iterrows():
        density = row.get("listing_density", 0)
        rank    = row.get("locality_price_pct_rank")
        in_range = _in_training_range(row)
        
        # ── LOW confidence ────────────────────────────────────────────────
        if not in_range:
            confidences.append("Low")
            reasons.append("Property characteristics outside training distribution")
            continue
        
        if pd.isna(rank):
            confidences.append("Low")
            reasons.append("No locality benchmark data available")
            continue
        
        if density < DENSITY_MED_MIN:
            confidences.append("Low")
            reasons.append(
                f"Sparse locality data ({int(density)} listings) — "
                f"insufficient to benchmark"
            )
            continue
        
        # ── HIGH confidence ───────────────────────────────────────────────
        if density >= DENSITY_HIGH_MIN:
            confidences.append("High")
            reasons.append(
                f"Strong locality benchmark ({int(density)} comparable listings)"
            )
            continue
        
        # ── MEDIUM confidence (everything else) ───────────────────────────
        confidences.append("Medium")
        reasons.append(
            f"Moderate locality data ({int(density)} listings) — "
            f"prediction reasonably reliable"
        )
    
    df["confidence"] = confidences
    df["confidence_reason"] = reasons
    return df