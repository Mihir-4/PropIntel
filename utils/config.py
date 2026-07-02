"""
Constants and configuration.

Schema split:
- SCHEMA_COLUMNS: Ordered list defining existence and position.
- COLUMN_DTYPES: Expected Pandas dtype per column (nullable where marked).
- NULLABLE_NUMERIC: Columns where missing values are expected/valid.
"""

from typing import List

# ── Target Cities ──────────────────────────────────────────────────────────
CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", 
    "Chennai", "Kolkata", "Ahmedabad"
]
REFERENCE_YEAR = 2026
# ── Column Order & Definition ──────────────────────────────────────────────
# Phase 1.1 produces exactly these columns in this exact order.
# Semantic transformations happen in later phases.

SCHEMA_COLUMNS = [
    # Metadata
    "source_dataset",
    "source_file",
    "city",
    
    # Location
    "locality_raw",
    "locality",
    
    # Property Basics
    "property_type",
    "bhk",
    "area_sqft",
    "furnishing",
    "parking",
    
    # Amenities
    "amen_gymnasium",
    "amen_swimming_pool",
    "amen_clubhouse",
    "amen_24x7_security",
    "amen_lift_available",
    "amen_power_backup",
    "amen_landscaped_gardens",
    "amen_shopping_mall",
    "amen_hospital",
    "amen_school",
    
    # Target
    "listed_price",
]

# ── Engineered Feature Names (populated by Phase 1.3C) ─────────────────────
ENGINEERED_COLUMNS = [
    "price_per_sqft",
    "amenity_score",
    "listing_density",
    "city_price_percentile",
    "locality_price_percentile",
    "area_category",
    "bhk_category",
    "area_per_bhk",
    "luxury_flag",
    "prime_location_flag",
]

# ── Market Stats Columns ────────────────────────────────────────────────────
MARKET_STATS_COLS = [
    "crime_index",
    "population_density",
    "annual_appreciation_pct",
    "rental_yield_pct",
    "market_volatility",
    "growth_score",
    "infrastructure_score",
]

# ── Data Types ──────────────────────────────────────────────────────────────
COLUMN_DTYPES = {
    "source_dataset": "string",
    "source_file": "string",
    "city": "string",
    "locality_raw": "string",
    "locality": "string",
    "property_type": "string",
    "bhk": "Int64",
    "area_sqft": "float64",
    "furnishing": "string",
    "parking": "boolean",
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
    "listed_price": "float64",
}

# ── Dataset Inventory ───────────────────────────────────────────────────────
METRO_DATASETS: List[dict] = [
    {"city": "Mumbai",     "dataset_name": "metro_mumbai", 
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Mumbai.csv"},
    {"city": "Delhi",      "dataset_name": "metro_delhi",
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Delhi.csv"},
    {"city": "Bangalore",  "dataset_name": "metro_bangalore",
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Bangalore.csv"},
    {"city": "Chennai",    "dataset_name": "metro_chennai",
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Chennai.csv"},
    {"city": "Hyderabad",  "dataset_name": "metro_hyderabad", 
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Hyderabad.csv"},
    {"city": "Kolkata",    "dataset_name": "metro_kolkata",
     "filepath": "data/raw/Housing Prices in Metropolitan Areas of India/Kolkata.csv"},
]

MAGICBRICKS_DATASETS: List[dict] = [
    {"city": "Ahmedabad", "dataset_name": "magicbricks_ahmedabad",
     "filepath": "data/raw/MagicBricks Housing Dataset for Ahmedabad/ahmedabad.csv"},
]

# ── Paths ──────────────────────────────────────────────────────────────────
PROCESSED_DIR = "data/processed"
REPORTS_DIR   = "reports"
STANDARDIZED_CSV      = f"{PROCESSED_DIR}/01_standardized_properties.csv"
STANDARDIZATION_REPORT = f"{REPORTS_DIR}/standardization_report.txt"
CLEAN_CSV = f"{PROCESSED_DIR}/02_clean_properties.csv"
CLEANING_REPORT = f"{REPORTS_DIR}/cleaning_report.txt"
VALIDATION_FAILURES = f"{REPORTS_DIR}/validation_failures.csv"
FEATURE_ENGINEERED_CSV = f"{PROCESSED_DIR}/03_feature_engineered_properties.csv"
LOCALITY_STATS_CSV = f"{PROCESSED_DIR}/locality_statistics.csv"
FEATURE_REPORT = f"{REPORTS_DIR}/feature_engineering_report.txt"
FEATURE_METADATA = f"{REPORTS_DIR}/feature_metadata.json"