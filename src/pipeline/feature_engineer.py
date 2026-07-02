"""
Phase 1.3C — Feature Engineering
─────────────────────────────────
Reads:  data/processed/02_clean_properties.csv
        data/lookup/market_stats.csv
Writes: data/processed/03_feature_engineered_properties.csv
        data/processed/locality_statistics.csv
        reports/feature_engineering_report.txt
        reports/feature_metadata.json

Order follows dependency chain:
  price_per_sqft → locality_stats → merge locality → amenity_score →
  merge market_stats → percentiles → flags → categories → property_id
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    CLEAN_CSV, PROCESSED_DIR, REPORTS_DIR,
    FEATURE_ENGINEERED_CSV, LOCALITY_STATS_CSV,
    FEATURE_REPORT, FEATURE_METADATA,
    MARKET_STATS_COLS,
)

CLEAN_DATA_PATH = Path(CLEAN_CSV)
MARKET_STATS_PATH = Path("data/lookup/market_stats.csv")
REFERENCE_YEAR = 2026


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: price_per_sqft
# ═══════════════════════════════════════════════════════════════════════════
def compute_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    df["price_per_sqft"] = (df["listed_price"] / df["area_sqft"]).round(2)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: Build locality_statistics.csv from the dataset itself
# ═══════════════════════════════════════════════════════════════════════════
def build_locality_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-locality aggregated statistics.
    This file is also saved as a standalone CSV for the dashboard.
    """
    g = df.groupby(["city", "locality"], dropna=False)
    
    stats = pd.DataFrame({
        "listings": g["listed_price"].count(),
        "median_price": g["listed_price"].median().round(0),
        "median_price_per_sqft": g["price_per_sqft"].median().round(0),
        "median_area": g["area_sqft"].median().round(0),
        "median_bhk": g["bhk"].median(),
        "amenity_coverage": g.apply(
            lambda x: x[[c for c in x.columns if c.startswith("amen_")]]
            .notna().mean().mean(),
            include_groups=False
        ).round(3),
    }).reset_index()
    
    # Sort by median_price_per_sqft descending
    stats = stats.sort_values(
        ["city", "median_price_per_sqft"], ascending=[True, False]
    ).reset_index(drop=True)
    
    return stats


def merge_locality_statistics(df: pd.DataFrame, 
                               loc_stats: pd.DataFrame) -> pd.DataFrame:
    """Merge locality-level stats into main dataset."""
    
    # Compute listing_density (count of listings per locality)
    density = loc_stats[["city", "locality", "listings"]].rename(
        columns={"listings": "listing_density"}
    )
    df = df.merge(density, on=["city", "locality"], how="left")
    
    # Compute locality price percentile within each city
    # (what % of localities in this city have LOWER median price_per_sqft?)
    loc_stats_sorted = loc_stats.sort_values(["city", "median_price_per_sqft"])
    loc_stats_sorted["locality_price_pct_rank"] = loc_stats_sorted.groupby("city")[
        "median_price_per_sqft"
    ].rank(pct=True).round(3)
    
    pct_rank = loc_stats_sorted[["city", "locality", "locality_price_pct_rank"]]
    df = df.merge(pct_rank, on=["city", "locality"], how="left")
    
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: amenity_score
# ═══════════════════════════════════════════════════════════════════════════
def compute_amenity_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Amenity score = (True count) / (known count) * 100
    NaN-aware: if no amenities are known, score is NaN (not 0).
    """
    amen_cols = [c for c in df.columns if c.startswith("amen_")]
    
    if not amen_cols:
        df["amenity_score"] = np.nan
        return df
    
    amen_data = df[amen_cols]
    known_count = amen_data.notna().sum(axis=1)
    true_count = amen_data.sum(axis=1)
    
    # Initialize as float64 explicitly to avoid dtype warning
    score = pd.Series(np.nan, index=df.index, dtype="float64")
    mask = known_count > 0
    score[mask] = ((true_count[mask] / known_count[mask]) * 100).round(1)
    
    df["amenity_score"] = score
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: Merge market_stats (city-level)
# ═══════════════════════════════════════════════════════════════════════════
def merge_market_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Left join city-level market indicators."""
    market = pd.read_csv(MARKET_STATS_PATH)
    df = df.merge(market, on="city", how="left")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: city_price_percentile
# ═══════════════════════════════════════════════════════════════════════════
def compute_city_price_percentile(df: pd.DataFrame) -> pd.DataFrame:
    """Where does this property rank within its city?"""
    df["city_price_percentile"] = df.groupby("city")["price_per_sqft"].rank(
        pct=True
    ).round(3)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: luxury_flag (city-relative)
# ═══════════════════════════════════════════════════════════════════════════
def compute_luxury_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Luxury = city_price_percentile >= 0.95 AND area >= 2000 AND bhk >= 3
    """
    df["luxury_flag"] = (
        (df["city_price_percentile"] >= 0.95) &
        (df["area_sqft"] >= 2000) &
        (df["bhk"] >= 3)
    ).astype("boolean")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: prime_location_flag (data-driven)
# ═══════════════════════════════════════════════════════════════════════════
def compute_prime_location_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prime locality = top 20% by median price_per_sqft within the city.
    Uses the locality_price_pct_rank computed earlier.
    """
    df["prime_location_flag"] = (df["locality_price_pct_rank"] >= 0.80).astype("boolean")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 8: area_category (quantile-based)
# ═══════════════════════════════════════════════════════════════════════════
def compute_area_category(df: pd.DataFrame) -> pd.DataFrame:
    """Quantile-based: Small / Medium / Large / XLarge"""
    df["area_category"] = pd.cut(
        df["area_sqft"],
        bins=[0, df["area_sqft"].quantile(0.25),
              df["area_sqft"].quantile(0.50),
              df["area_sqft"].quantile(0.75),
              float("inf")],
        labels=["Small", "Medium", "Large", "XLarge"],
        include_lowest=True,
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 9: bhk_category (fixed bins)
# ═══════════════════════════════════════════════════════════════════════════
def compute_bhk_category(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed bins: Compact(1-2) / Family(3) / Large(4) / Luxury(5+)"""
    def categorize_bhk(bhk):
        if pd.isna(bhk):
            return pd.NA
        if bhk <= 2:
            return "Compact"
        elif bhk == 3:
            return "Family"
        elif bhk == 4:
            return "Large"
        else:
            return "Luxury"
    
    df["bhk_category"] = df["bhk"].apply(categorize_bhk)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 10: area_per_bhk
# ═══════════════════════════════════════════════════════════════════════════
def compute_area_per_bhk(df: pd.DataFrame) -> pd.DataFrame:
    df["area_per_bhk"] = (df["area_sqft"] / df["bhk"]).round(1)
    # Handle inf where bhk=0 (shouldn't happen but safety)
    df["area_per_bhk"] = df["area_per_bhk"].replace([np.inf, -np.inf], np.nan)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 11: Generate stable property IDs (LAST STEP)
# ═══════════════════════════════════════════════════════════════════════════
def generate_property_ids(df: pd.DataFrame) -> pd.DataFrame:
    df.insert(0, "property_id", [f"PROP{i+1:06d}" for i in range(len(df))])
    return df


# ═══════════════════════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════════════════════
def write_report(df: pd.DataFrame, loc_stats: pd.DataFrame, elapsed: float):
    lines = []
    lines.append("=" * 70)
    lines.append("FEATURE ENGINEERING REPORT (PHASE 1.3C)")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append(f"Runtime:   {elapsed:.2f} seconds")
    lines.append("=" * 70)
    lines.append("")
    
    # Dataset summary
    lines.append("OUTPUT DATASET SUMMARY:")
    lines.append("-" * 70)
    lines.append(f"  Rows:       {len(df):,}")
    lines.append(f"  Columns:    {len(df.columns)}")
    lines.append(f"  File Size:  {Path(FEATURE_ENGINEERED_CSV).stat().st_size / (1024*1024):.2f} MB")
    lines.append("")
    
    # Column inventory
    lines.append("COLUMN INVENTORY:")
    lines.append("-" * 70)
    lines.append(f"  {'Column':<35} {'Dtype':<10} {'Non-Null%':<10} {'Source'}")
    lines.append("  " + "-" * 66)
    
    meta_columns = {"source_dataset", "source_file", "property_id"}
    base_columns = {"city", "locality_raw", "locality", "bhk", "area_sqft",
                     "listed_price", "furnishing", "parking", "property_type"}
    amenity_columns = {c for c in df.columns if c.startswith("amen_")}
    lookup_columns = set(MARKET_STATS_COLS)
    
    for col in df.columns:
        pct = df[col].notna().mean() * 100
        dtype = str(df[col].dtype)
        
        if col in meta_columns:
            source = "metadata"
        elif col in base_columns:
            source = "raw"
        elif col in amenity_columns:
            source = "raw (amenity)"
        elif col in lookup_columns:
            source = "lookup (market)"
        elif col == "price_per_sqft":
            source = "derived (price/area)"
        elif col == "amenity_score":
            source = "derived (amenities)"
        elif col in ("listing_density", "locality_price_pct_rank"):
            source = "derived (locality)"
        elif col in ("city_price_percentile", "locality_price_percentile"):
            source = "derived (rank)"
        elif col in ("luxury_flag", "prime_location_flag"):
            source = "derived (flag)"
        elif col in ("area_category", "bhk_category"):
            source = "derived (binned)"
        elif col == "area_per_bhk":
            source = "derived (ratio)"
        else:
            source = "derived"
        
        lines.append(f"  {col:<35} {dtype:<10} {pct:>6.1f}%     {source}")
    
    lines.append("")
    
    # Locality statistics summary
    lines.append("LOCALITY STATISTICS GENERATED:")
    lines.append("-" * 70)
    lines.append(f"  Total localities: {len(loc_stats)}")
    for city in sorted(loc_stats["city"].unique()):
        n = len(loc_stats[loc_stats["city"] == city])
        lines.append(f"    {city:<15} {n:>5} localities")
    lines.append("")
    
    # Feature value distributions
    lines.append("FEATURE VALUE DISTRIBUTIONS:")
    lines.append("-" * 70)
    
    for col in ["area_category", "bhk_category", "luxury_flag", "prime_location_flag"]:
        if col in df.columns:
            lines.append(f"\n  {col}:")
            vc = df[col].value_counts(dropna=False)
            for val, cnt in vc.items():
                label = f"NaN" if pd.isna(val) else str(val)
                lines.append(f"    {label:<20} {cnt:>6}  ({cnt/len(df)*100:>5.1f}%)")
    
    lines.append("")
    lines.append(f"Output: {FEATURE_ENGINEERED_CSV}")
    lines.append(f"Localities: {LOCALITY_STATS_CSV}")
    lines.append("=" * 70)
    
    Path(FEATURE_REPORT).parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_metadata(df: pd.DataFrame, loc_stats: pd.DataFrame):
    meta = {
        "dataset_version": "1.0.0",
        "created_at": datetime.now().isoformat(),
        "rows": len(df),
        "columns": len(df.columns),
        "column_list": list(df.columns),
        "raw_columns": 21,
        "engineered_columns": len(df.columns) - 21,
        "lookup_tables": [
            {"name": "market_stats", "rows": 7, "level": "city"},
            {"name": "locality_statistics", "rows": len(loc_stats), "level": "locality"},
        ],
        "cities": sorted(df["city"].unique().tolist()),
        "city_distribution": df["city"].value_counts().to_dict(),
        "property_id_format": "PROP000001",
    }
    
    Path(FEATURE_METADATA).parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_METADATA, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
def run_feature_engineering():
    import time
    start = time.time()
    
    print("=" * 70)
    print("PHASE 1.3C — FEATURE ENGINEERING")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)
    
    # Load
    print(f"\nLoading: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH, low_memory=False)
    print(f"  {len(df):,} rows × {len(df.columns)} columns")
    input_rows = len(df)
    
    # Step 1: price_per_sqft
    print("\n[1/11] Computing price_per_sqft...")
    df = compute_price_per_sqft(df)
    print(f"  Done. Median: ₹{df['price_per_sqft'].median():,.0f}/sqft")
    
    # Step 2: Build locality statistics
    print("\n[2/11] Building locality statistics from data...")
    loc_stats = build_locality_statistics(df)
    Path(LOCALITY_STATS_CSV).parent.mkdir(parents=True, exist_ok=True)
    loc_stats.to_csv(LOCALITY_STATS_CSV, index=False)
    print(f"  {len(loc_stats)} localities across {loc_stats['city'].nunique()} cities")
    
    # Step 3: Merge locality statistics
    print("\n[3/11] Merging locality statistics (listing_density, price_pct_rank)...")
    df = merge_locality_statistics(df, loc_stats)
    print(f"  listing_density range: {df['listing_density'].min():.0f} - {df['listing_density'].max():.0f}")
    print(f"  locality_price_pct_rank coverage: {df['locality_price_pct_rank'].notna().mean()*100:.1f}%")
    
    # Step 4: amenity_score
    print("\n[4/11] Computing amenity_score...")
    df = compute_amenity_score(df)
    known = df["amenity_score"].notna().sum()
    print(f"  {known:,}/{len(df):,} rows ({known/len(df)*100:.1f}%) have amenity scores")
    
    # Step 5: Merge market stats
    print("\n[5/11] Merging market_stats (city-level indicators)...")
    df = merge_market_stats(df)
    missing_market = df[MARKET_STATS_COLS].isnull().any(axis=1).sum()
    print(f"  {missing_market} rows missing market data (should be 0)")
    
    # Step 6: city_price_percentile
    print("\n[6/11] Computing city_price_percentile...")
    df = compute_city_price_percentile(df)
    print(f"  P50 percentile: {df['city_price_percentile'].median():.3f}")
    
    # Step 7: luxury_flag
    print("\n[7/11] Computing luxury_flag...")
    df = compute_luxury_flag(df)
    luxury_count = df["luxury_flag"].sum()
    print(f"  {luxury_count} luxury properties ({luxury_count/len(df)*100:.1f}%)")
    
    # Step 8: prime_location_flag
    print("\n[8/11] Computing prime_location_flag...")
    df = compute_prime_location_flag(df)
    prime_count = df["prime_location_flag"].sum()
    print(f"  {prime_count} prime locations ({prime_count/len(df)*100:.1f}%)")
    
    # Step 9: area_category
    print("\n[9/11] Computing area_category (quantile-based)...")
    df = compute_area_category(df)
    print(f"  Distribution: {df['area_category'].value_counts().to_dict()}")
    
    # Step 10: bhk_category + area_per_bhk
    print("\n[10/11] Computing bhk_category, area_per_bhk...")
    df = compute_bhk_category(df)
    df = compute_area_per_bhk(df)
    print(f"  BHK categories: {df['bhk_category'].value_counts().to_dict()}")
    print(f"  area_per_bhk median: {df['area_per_bhk'].median():.0f}")
    
    # Step 11: Property IDs (LAST)
    print("\n[11/11] Generating property IDs...")
    df = generate_property_ids(df)
    print(f"  {df['property_id'].iloc[0]} → {df['property_id'].iloc[-1]}")

        # Step 11.5: Force correct dtypes for ML downstream
    print("\n[11.5] Normalizing dtypes for ML...")
    
    # Boolean columns
    bool_cols = ["parking"] + [c for c in df.columns if c.startswith("amen_")]
    for col in bool_cols:
        df[col] = df[col].map({True: True, False: False, 
                                "True": True, "False": False,
                                "true": True, "false": False})
        df[col] = df[col].astype("boolean")
    
    print(f"  Converted {len(bool_cols)} columns to nullable boolean")
    
    # Save
    print("\n" + "=" * 70)
    Path(FEATURE_ENGINEERED_CSV).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURE_ENGINEERED_CSV, index=False)
    
    elapsed = time.time() - start
    
    print(f"SAVED:  {FEATURE_ENGINEERED_CSV}")
    print(f"SHAPE:  {df.shape}")
    print(f"SIZE:   {Path(FEATURE_ENGINEERED_CSV).stat().st_size / (1024*1024):.2f} MB")
    print(f"TIME:   {elapsed:.1f}s")
    print("=" * 70)
    
    # Reports
    write_report(df, loc_stats, elapsed)
    write_metadata(df, loc_stats)
    print(f"Report: {FEATURE_REPORT}")
    print(f"Meta:   {FEATURE_METADATA}")
    print(f"Localities: {LOCALITY_STATS_CSV}")
    print()
    
    return df


if __name__ == "__main__":
    run_feature_engineering()