"""
Prediction Service
──────────────────
Single entry point for ALL prediction workflows.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data_preparation import prepare_features_and_target
from src.engines import (
    calculate_risk_score, calculate_roi,
    add_valuation, calculate_confidence, make_recommendation,
)


# Columns the dataset has but data_preparation drops.
# Must exist in DataFrame even if None.
DROPPED_BUT_REQUIRED = [
    "property_type", "furnishing",
    "population_density", "market_volatility", "infrastructure_score",
    "property_id", "source_dataset", "source_file",
    "locality_raw",
]


def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing columns that prepare_features_and_target expects to exist."""
    df = df.copy()
    for col in DROPPED_BUT_REQUIRED:
        if col not in df.columns:
            df[col] = None
    return df


def _run_full_pipeline(df: pd.DataFrame, model, preprocessor) -> pd.DataFrame:
    """Internal: runs predict + all engines."""
    df = df.copy().reset_index(drop=True)
    df = _ensure_required_columns(df)
    
    # Engines that don't need predicted price
    df = calculate_risk_score(df)
    df = calculate_roi(df)
    
    # Predict
    X, _, _ = prepare_features_and_target(df)
    X_t = preprocessor.transform(X)
    df["predicted_price"] = np.expm1(model.predict(X_t)).round(0)
    
    # Engines that need predicted price
    df = add_valuation(df)
    df = calculate_confidence(df)
    df = make_recommendation(df)
    
    return df


def predict_existing_property(property_row: pd.Series, model, preprocessor) -> dict:
    """Run full pipeline on a single property already in the dataset."""
    df = pd.DataFrame([property_row])
    result_df = _run_full_pipeline(df, model, preprocessor)
    return result_df.iloc[0].to_dict()


def predict_custom_property(inputs: dict, market_stats: pd.DataFrame,
                             locality_stats: pd.DataFrame,
                             model, preprocessor) -> dict:
    """Predict for a user-entered custom property."""
    row = {**inputs}
    
    # Enrich with market_stats
    market_row = market_stats[market_stats["city"] == inputs["city"]].iloc[0]
    for col in ["crime_index", "population_density", "annual_appreciation_pct",
                "rental_yield_pct", "market_volatility", "growth_score",
                "infrastructure_score"]:
        row[col] = market_row[col]
    
    # Locality enrichment
    loc_match = locality_stats[
        (locality_stats["city"] == inputs["city"]) &
        (locality_stats["locality"] == inputs["locality"])
    ]
    row["listing_density"] = int(loc_match["listings"].iloc[0]) if len(loc_match) else 5
    
    # Locality price rank
    city_locs = locality_stats[locality_stats["city"] == inputs["city"]].copy()
    if len(city_locs) > 0 and len(loc_match) > 0:
        city_locs["rank"] = city_locs["median_price_per_sqft"].rank(pct=True)
        match = city_locs[city_locs["locality"] == inputs["locality"]]
        row["locality_price_pct_rank"] = float(match["rank"].iloc[0]) if len(match) else 0.5
    else:
        row["locality_price_pct_rank"] = 0.5
    
    # Derived features
    row["area_per_bhk"] = row["area_sqft"] / row["bhk"]
    
    # Amenity score
    amen_cols = [k for k in row if k.startswith("amen_")]
    if amen_cols:
        vals = [float(row[c]) for c in amen_cols if row[c] is not None]
        row["amenity_score"] = (sum(vals) / len(vals) * 100) if vals else 50.0
    else:
        row["amenity_score"] = 50.0
    
    # Categorical bins
    if row["area_sqft"] < 700:    row["area_category"] = "Small"
    elif row["area_sqft"] < 1200: row["area_category"] = "Medium"
    elif row["area_sqft"] < 2000: row["area_category"] = "Large"
    else:                         row["area_category"] = "XLarge"
    
    if row["bhk"] <= 2:    row["bhk_category"] = "Compact"
    elif row["bhk"] == 3:  row["bhk_category"] = "Family"
    elif row["bhk"] == 4:  row["bhk_category"] = "Large"
    else:                  row["bhk_category"] = "Luxury"
    
    row["prime_location_flag"] = bool(row["locality_price_pct_rank"] >= 0.80)
    
    # Placeholders
    row["listed_price"] = 0.0
    row["price_per_sqft"] = 0.0
    
    # Predict
    df_row = pd.DataFrame([row])
    df_row = _ensure_required_columns(df_row)
    
    X, _, _ = prepare_features_and_target(df_row)
    X_t = preprocessor.transform(X)
    predicted = float(np.expm1(model.predict(X_t)[0]))
    
    df_row["listed_price"] = predicted
    df_row["price_per_sqft"] = predicted / row["area_sqft"]
    df_row["predicted_price"] = predicted
    
    # Run engines
    df_row = calculate_risk_score(df_row)
    df_row = calculate_roi(df_row)
    df_row = add_valuation(df_row)
    df_row = calculate_confidence(df_row)
    
    return df_row.iloc[0].to_dict()


def predict_bulk(df: pd.DataFrame, model, preprocessor) -> pd.DataFrame:
    """For CSV uploads: predict on many properties at once."""
    return _run_full_pipeline(df, model, preprocessor)