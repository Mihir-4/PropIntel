"""
Typed loader for the engineered dataset.

CSV does not preserve dtypes — this module restores them on read.
Any module that needs the cleaned, feature-engineered data should use
load_feature_engineered() instead of pd.read_csv directly.
"""

import pandas as pd
from utils.config import FEATURE_ENGINEERED_CSV


# ── Dtype map for 03_feature_engineered_properties.csv ─────────────────────
FEATURE_ENGINEERED_DTYPES = {
    # Identifiers / metadata (strings)
    "property_id": "string",
    "source_dataset": "string",
    "source_file": "string",
    
    # Location
    "city": "string",
    "locality_raw": "string",
    "locality": "string",
    
    # Property basics
    "property_type": "string",
    "bhk": "float64",
    "area_sqft": "float64",
    "furnishing": "string",
    "parking": "boolean",
    
    # Amenities (all nullable boolean)
    "amen_gymnasium": "boolean",
    "amen_swimming_pool": "boolean",
    "amen_clubhouse": "boolean",
    "amen_24x7_security": "boolean",
    "amen_lift_available": "boolean",
    "amen_power_backup": "boolean",
    "amen_landscaped_gardens": "boolean",
    "amen_shopping_mall": "boolean",
    "amen_hospital": "boolean",
    "amen_school": "boolean",
    
    # Target & derived
    "listed_price": "float64",
    "price_per_sqft": "float64",
    
    # Locality-derived
    "listing_density": "Int64",
    "locality_price_pct_rank": "float64",
    "amenity_score": "float64",
    
    # Market stats (city-level)
    "crime_index": "Int64",
    "population_density": "Int64",
    "annual_appreciation_pct": "float64",
    "rental_yield_pct": "float64",
    "market_volatility": "Int64",
    "growth_score": "Int64",
    "infrastructure_score": "Int64",
    
    # Derived features
    "city_price_percentile": "float64",
    "luxury_flag": "boolean",
    "prime_location_flag": "boolean",
    "area_category": "string",
    "bhk_category": "string",
    "area_per_bhk": "float64",
}


def load_feature_engineered() -> pd.DataFrame:
    """
    Load the engineered dataset with correct dtypes.
    
    Returns:
        DataFrame with 34,990 rows × 39 columns, properly typed.
    """
    return pd.read_csv(FEATURE_ENGINEERED_CSV, dtype=FEATURE_ENGINEERED_DTYPES)