"""
Phase 2.1 — Data Preparation for ML
────────────────────────────────────
Responsibilities:
  1. Load engineered dataset with correct dtypes
  2. Separate features from target
  3. Apply log transformation to target (log1p)
  4. Stratified train/test split by city (80/20)
  5. Build sklearn ColumnTransformer preprocessor:
       - Numeric: median imputation + StandardScaler
       - Categorical: most_frequent imputation + OneHotEncoder
       - Boolean: median imputation (effectively mode) + passthrough
  6. Save preprocessor + feature names for reproducibility
"""

import sys
import json
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.ml.data_loader import load_feature_engineered


# ── Paths ──────────────────────────────────────────────────────────────────
MODELS_DIR = PROJECT_ROOT / "data" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
SPLIT_INDICES_PATH = MODELS_DIR / "split_indices.json"


# ── Feature Definitions ────────────────────────────────────────────────────
DROP_COLUMNS = [
    # Identifiers
    "property_id", "source_dataset", "source_file",
    "locality_raw", "locality",
    
    # Target (handled separately)
    "listed_price",
    
    # Leakage
    "price_per_sqft", "city_price_percentile", "luxury_flag",
]

CATEGORICAL_FEATURES = [
    "city", "property_type", "furnishing",
    "area_category", "bhk_category",
]

NUMERIC_FEATURES = [
    # Property
    "bhk", "area_sqft", "area_per_bhk",
    # Locality context
    "listing_density", "locality_price_pct_rank", "amenity_score",
    # City market
    "crime_index", "population_density", "annual_appreciation_pct",
    "rental_yield_pct", "market_volatility", "growth_score",
    "infrastructure_score",
]

BOOLEAN_FEATURES = [
    "parking",
    "amen_gymnasium", "amen_swimming_pool", "amen_clubhouse",
    "amen_24x7_security", "amen_lift_available", "amen_power_backup",
    "amen_landscaped_gardens", "amen_shopping_mall",
    "amen_hospital", "amen_school",
    "prime_location_flag",
]

TARGET_COLUMN = "listed_price"
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ═══════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def remove_proven_corrupt_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, pd.DataFrame, dict]:
    """
    Remove only records that violate physical or economic reality.
    Preserves legitimate luxury properties while eliminating parsing errors.
    Returns: (clean_df, removed_count, removed_df, per_rule_counts)
    """
    before = len(df)

    # Rule 1: PPSF bounds (₹500 – ₹500,000)
    mask_ppsf_low  = df["price_per_sqft"] >= 500
    mask_ppsf_high = df["price_per_sqft"] <= 500_000

    # Rule 2: Physical impossibilities
    mask_bhk_area = ~(
        ((df["bhk"] >= 4) & (df["area_sqft"] < 300)) |
        ((df["bhk"] == 1) & (df["area_sqft"] > 8000))
    )

    # Rule 3: Extreme outlier relative to locality median (100×)
    loc_median = df.groupby(["city", "locality"])["listed_price"].transform("median")
    mask_locality = df["listed_price"] <= (loc_median * 100)

    # Per-rule counts for your report
    rule_counts = {
        "ppsf < 500":            (~mask_ppsf_low).sum(),
        "ppsf > 500k":           (~mask_ppsf_high).sum(),
        "bhk/area mismatch":     (~mask_bhk_area).sum(),
        "100x locality median":  (~mask_locality).sum(),
    }

    # Combine all rules
    mask = mask_ppsf_low & mask_ppsf_high & mask_bhk_area & mask_locality

    removed_df = df[~mask].copy()
    df_clean   = df[mask].reset_index(drop=True)
    removed_count = before - len(df_clean)

    return df_clean, removed_count, removed_df, rule_counts


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate features (X), target (y_raw), and log-transformed target (y_log).
    
    Returns:
        X: DataFrame of 28 feature columns with sklearn-compatible dtypes
        y_raw: Series of raw prices (for inverse-transform evaluation)
        y_log: Series of log1p(prices) used for training
    """
    y_raw = df[TARGET_COLUMN].astype("float64").copy()
    y_log = np.log1p(y_raw)
    
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BOOLEAN_FEATURES
    X = df[feature_cols].copy()
    
    # ── Force sklearn-compatible dtypes ─────────────────────────────────────
    # sklearn 1.5+ chokes on pandas nullable types (Int64, boolean, string)
    # because pd.NA doesn't behave like np.nan in __bool__ comparisons.
    # Solution: convert everything to numpy-native dtypes.
    
    # Numeric features → float64 (handles NaN via np.nan)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    
    # Boolean features → float64 (True=1.0, False=0.0, NA=np.nan)
    for col in BOOLEAN_FEATURES:
        # Map handles both pd.NA and np.nan correctly
        X[col] = X[col].map({True: 1.0, False: 0.0}).astype("float64")
    
    # Categorical features → object (str) with np.nan for missing
    for col in CATEGORICAL_FEATURES:
        # Convert nullable string to plain object, replace pd.NA with np.nan
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    
    return X, y_raw, y_log

def stratified_split(X: pd.DataFrame, y_raw: pd.Series, y_log: pd.Series,
                      city_series: pd.Series) -> dict:
    """
    Stratified 80/20 split by city.
    Ensures every city is represented in both train and test.
    """
    indices = np.arange(len(X))
    
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        stratify=city_series,
        random_state=RANDOM_STATE,
    )
    
    split = {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "X_test":  X.iloc[test_idx].reset_index(drop=True),
        "y_train_log": y_log.iloc[train_idx].reset_index(drop=True),
        "y_test_log":  y_log.iloc[test_idx].reset_index(drop=True),
        "y_train_raw": y_raw.iloc[train_idx].reset_index(drop=True),
        "y_test_raw":  y_raw.iloc[test_idx].reset_index(drop=True),
        "train_idx": train_idx.tolist(),
        "test_idx":  test_idx.tolist(),
    }
    
    return split


def build_preprocessor() -> ColumnTransformer:
    """
    Build sklearn ColumnTransformer:
      - Numeric → median impute + StandardScaler
      - Categorical → most_frequent impute + OneHotEncoder (handle_unknown=ignore)
      - Boolean → most_frequent impute + passthrough
    """
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    
    boolean_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", missing_values=np.nan)),
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("bool", boolean_pipeline, BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    
    return preprocessor


def save_artifacts(preprocessor: ColumnTransformer, split: dict, X: pd.DataFrame):
    """Persist preprocessor, feature columns, and split indices."""
    
    # 1. Preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    
    # 2. Feature columns metadata
    feature_meta = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "boolean_features": BOOLEAN_FEATURES,
        "all_input_features": list(X.columns),
        "target_column": TARGET_COLUMN,
        "target_transform": "log1p",
        "dropped_columns": DROP_COLUMNS,
        "n_features_input": len(X.columns),
        "n_features_output_after_preprocessor": int(
            preprocessor.transform(X.head(2)).shape[1]
        ),
    }
    
    with open(FEATURE_COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_meta, f, indent=2)
    
    # 3. Split indices (for reproducibility)
    split_info = {
        "train_size": len(split["train_idx"]),
        "test_size": len(split["test_idx"]),
        "test_pct": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified_by": "city",
        "train_indices_first_10": split["train_idx"][:10],
        "test_indices_first_10": split["test_idx"][:10],
    }
    
    with open(SPLIT_INDICES_PATH, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def run_data_preparation() -> Tuple[dict, ColumnTransformer]:
    """
    Orchestrates Phase 2.1 end to end.
    Returns the split dict and fitted preprocessor for chaining to training.
    """
    print("=" * 70)
    print("PHASE 2.1 — DATA PREPARATION")
    print("=" * 70)
    
    # Load
    print("\n[1/6] Loading engineered dataset...")
    df = load_feature_engineered()
    print(f"  Rows: {len(df):,}  Columns: {len(df.columns)}")

    # Remove proven corrupt records (training data only)
    print("\n[1.5/6] Removing proven corrupt records for ML training...")
    df, removed, removed_df, rule_counts = remove_proven_corrupt_rows(df)

    print(f"  Removed: {removed} rows total")
    print(f"  Breakdown:")
    for rule, count in rule_counts.items():
        print(f"    {rule:<25} {count:>4}")
    print(f"  Remaining: {len(df):,} rows")
    print(f"  New PPSF range: ₹{df['price_per_sqft'].min():,.0f}"
          f" – ₹{df['price_per_sqft'].max():,.0f}/sqft")

    # Log removed rows for your report
    if removed > 0:
        corrupt_log_path = PROJECT_ROOT / "reports" / "corrupt_rows_removed.csv"
        corrupt_log_path.parent.mkdir(parents=True, exist_ok=True)
        removed_df.to_csv(corrupt_log_path, index=False)
        print(f"  Logged to: {corrupt_log_path}")
    
    # Features + target
    print("\n[2/6] Separating features and target...")
    X, y_raw, y_log = prepare_features_and_target(df)
    print(f"  Input features:    {X.shape[1]}")
    print(f"  Target (raw):      min=₹{y_raw.min():,.0f}  max=₹{y_raw.max():,.0f}")
    print(f"  Target (log1p):    min={y_log.min():.2f}    max={y_log.max():.2f}")
    
    # Split
    print("\n[3/6] Stratified train/test split by city...")
    split = stratified_split(X, y_raw, y_log, df["city"])
    print(f"  Train: {len(split['X_train']):,}  Test: {len(split['X_test']):,}")
    
    # Show city balance
    train_cities = df.iloc[split["train_idx"]]["city"].value_counts()
    test_cities  = df.iloc[split["test_idx"]]["city"].value_counts()
    print("\n  City balance (train | test):")
    for city in sorted(train_cities.index):
        print(f"    {city:<15} {train_cities[city]:>6,}  |  {test_cities[city]:>5,}")
    
    # Build & fit preprocessor (on train only — no leakage)
    print("\n[4/6] Building and fitting preprocessor on training data...")
    preprocessor = build_preprocessor()
    preprocessor.fit(split["X_train"])
    
    # Sanity check transforms
    X_train_transformed = preprocessor.transform(split["X_train"])
    X_test_transformed = preprocessor.transform(split["X_test"])
    print(f"  Transformed train shape: {X_train_transformed.shape}")
    print(f"  Transformed test shape:  {X_test_transformed.shape}")
    print(f"  Output feature count:    {X_train_transformed.shape[1]}")
    
    # Save
    print("\n[5/6] Saving artifacts...")
    save_artifacts(preprocessor, split, X)
    print(f"  Preprocessor:      {PREPROCESSOR_PATH}")
    print(f"  Feature metadata:  {FEATURE_COLUMNS_PATH}")
    print(f"  Split info:        {SPLIT_INDICES_PATH}")
    
    print("\n" + "=" * 70)
    print("PHASE 2.1 COMPLETE")
    print("=" * 70)
    
    return split, preprocessor


if __name__ == "__main__":
    run_data_preparation()