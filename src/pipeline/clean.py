"""
Phase 1.2 — Data Cleaning (Conservative)
────────────────────────────────────────
Philosophy: Reject only what is clearly invalid.
Statistical outlier detection deferred to EDA / Feature Engineering.

Reads:  data/processed/01_standardized_properties.csv
Writes: data/processed/02_clean_properties.csv
        reports/cleaning_report.txt
        reports/validation_failures.csv
"""

import sys
import re
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    STANDARDIZED_CSV, CLEAN_CSV, CLEANING_REPORT, VALIDATION_FAILURES,
    CITIES, REFERENCE_YEAR
)


# ── Step 1: Drop rows missing critical fields ──────────────────────────────
def drop_critical_nulls(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows where listed_price, area_sqft, or bhk is missing."""
    before = len(df)
    critical = ["listed_price", "area_sqft", "bhk"]
    df = df.dropna(subset=critical).reset_index(drop=True)
    return df, before - len(df)


# ── Step 2: Minimal Locality Normalization ─────────────────────────────────
def normalize_locality(raw: str, city: str) -> str:
    """
    Conservative normalization:
      - Strip whitespace
      - Collapse multiple spaces
      - Remove trailing city name if redundant
      - Title case
    
    Does NOT strip sector numbers, parentheses, or other potentially
    meaningful identifiers.
    """
    if not isinstance(raw, str) or not raw.strip():
        return ""
    
    s = raw.strip()
    
    # Remove redundant city suffix: "Powai, Mumbai" → "Powai"
    # Only if city appears at the very end after comma or space
    pattern = rf'(?i)[,\s]+{re.escape(city)}\s*$'
    s = re.sub(pattern, '', s)
    
    # Collapse internal whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    
    # Title case (preserves "Sector 62" as "Sector 62")
    s = s.title()
    
    return s


def apply_locality_normalization(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Apply normalization to all rows. Returns df and sample changes."""
    df = df.copy()
    df["locality"] = df.apply(
        lambda row: normalize_locality(row["locality_raw"], row["city"]),
        axis=1
    )
    
    # Collect samples where raw != normalized (for the report)
    changed_mask = df["locality_raw"].astype(str).str.strip() != df["locality"]
    changed = df.loc[changed_mask, ["locality_raw", "locality"]].head(20)
    samples = list(zip(changed["locality_raw"], changed["locality"]))
    
    return df, samples


# ── Step 3: Exact Duplicates ───────────────────────────────────────────────
def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop fully-identical rows ignoring source metadata."""
    before = len(df)
    
    # Exclude provenance fields from duplicate detection
    dup_check_cols = [c for c in df.columns 
                      if c not in ("source_dataset", "source_file")]
    
    df = df.drop_duplicates(subset=dup_check_cols, keep="first").reset_index(drop=True)
    return df, before - len(df)


# ── Step 4: Validation ─────────────────────────────────────────────────────
def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply conservative validation rules. Returns (valid_df, failed_df).
    Multiple failure reasons concatenated with '|'.
    """
    df = df.copy()
    df["failure_reason"] = ""
    
    def add_failure(mask, reason):
        """Append reason to existing failure_reason for matching rows."""
        existing = df.loc[mask, "failure_reason"]
        df.loc[mask, "failure_reason"] = existing.where(
            existing == "", existing + "|"
        ) + reason
    
    # ── HARD REJECTS (data integrity) ───────────────────────────────────────
    add_failure(df["listed_price"] <= 0, "price_non_positive")
    add_failure(df["area_sqft"] < 100, "area_below_100_sqft")
    add_failure(df["area_sqft"] > 50_000, "area_above_50000_sqft")
    add_failure(df["bhk"] < 1, "bhk_below_1")
    
    loc_empty = df["locality"].isna() | (df["locality"].astype(str).str.strip() == "")
    add_failure(loc_empty, "empty_locality")
    
    add_failure(~df["city"].isin(CITIES), "city_not_in_whitelist")
    
    # Split
    failed = df[df["failure_reason"] != ""].copy()
    valid = df[df["failure_reason"] == ""].drop(columns=["failure_reason"]).copy()
    
    return valid.reset_index(drop=True), failed.reset_index(drop=True)


# ── Reporting ──────────────────────────────────────────────────────────────
def write_report(stats: dict):
    lines = []
    lines.append("=" * 70)
    lines.append("DATA CLEANING REPORT (PHASE 1.2)")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append(f"Reference Year: {REFERENCE_YEAR}")
    lines.append("=" * 70)
    lines.append("")
    
    def pct(num, denom):
        return (num / denom * 100) if denom else 0.0
    
    input_n = stats["input"]
    
    lines.append("PIPELINE STEPS:")
    lines.append("-" * 70)
    lines.append(f"  Input rows                       : {input_n:>8,}")
    lines.append(f"  Dropped (critical nulls)         : {stats['nulls_dropped']:>8,}  ({pct(stats['nulls_dropped'], input_n):5.2f}%)")
    lines.append(f"  Dropped (exact duplicates)       : {stats['exact_dups']:>8,}  ({pct(stats['exact_dups'], input_n):5.2f}%)")
    lines.append(f"  Dropped (validation failures)    : {stats['validation_failures']:>8,}  ({pct(stats['validation_failures'], input_n):5.2f}%)")
    lines.append(f"  FINAL CLEAN ROWS                 : {stats['final']:>8,}  ({pct(stats['final'], input_n):5.2f}%)")
    lines.append("")
    
    if stats["failure_reasons"]:
        lines.append("VALIDATION FAILURE BREAKDOWN:")
        lines.append("-" * 70)
        for reason, count in sorted(stats["failure_reasons"].items(), 
                                     key=lambda x: -x[1]):
            lines.append(f"  {reason:<45} {count:>6,}")
        lines.append("")
    else:
        lines.append("VALIDATION: All rows passed.")
        lines.append("")
    
    lines.append("CITY DISTRIBUTION AFTER CLEANING:")
    lines.append("-" * 70)
    for city in CITIES:
        count = stats["city_dist"].get(city, 0)
        lines.append(f"  {city:<15} {count:>6,}  ({pct(count, stats['final']):5.2f}%)")
    lines.append("")
    
    if stats["locality_samples"]:
        lines.append("LOCALITY NORMALIZATION SAMPLES (first 20 changes):")
        lines.append("-" * 70)
        for raw, clean in stats["locality_samples"]:
            lines.append(f"  '{raw}'  →  '{clean}'")
        lines.append("")
    else:
        lines.append("LOCALITY NORMALIZATION: No changes needed (data already clean).")
        lines.append("")
    
    lines.append("=" * 70)
    
    Path(CLEANING_REPORT).parent.mkdir(parents=True, exist_ok=True)
    with open(CLEANING_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── Main ───────────────────────────────────────────────────────────────────
def run_cleaning():
    print("=" * 70)
    print("PHASE 1.2 — DATA CLEANING (CONSERVATIVE)")
    print(f"Timestamp:      {datetime.now().isoformat()}")
    print(f"Reference Year: {REFERENCE_YEAR}")
    print("=" * 70)
    
    # Load
    print(f"\nLoading: {STANDARDIZED_CSV}")
    df = pd.read_csv(STANDARDIZED_CSV)
    print(f"  Loaded {len(df):,} rows")
    
    stats = {"input": len(df)}
    
    # Step 1: Critical nulls
    print("\n[1/4] Dropping rows with missing price / area / bhk...")
    df, dropped = drop_critical_nulls(df)
    stats["nulls_dropped"] = dropped
    print(f"  Removed {dropped:,}  →  {len(df):,} remain")
    
    # Step 2: Locality normalization
    print("\n[2/4] Normalizing localities (minimal)...")
    df, samples = apply_locality_normalization(df)
    stats["locality_samples"] = samples
    print(f"  Sample changes captured: {len(samples)}")
    
    # Step 3: Exact dedup
    print("\n[3/4] Removing exact duplicates...")
    df, exact_dups = remove_exact_duplicates(df)
    stats["exact_dups"] = exact_dups
    print(f"  Removed {exact_dups:,}  →  {len(df):,} remain")
    
    # Step 4: Validation
    print("\n[4/4] Running validation rules...")
    valid_df, failed_df = validate_rows(df)
    stats["validation_failures"] = len(failed_df)
    stats["final"] = len(valid_df)
    
    if len(failed_df) > 0:
        # Expand failure_reason into individual reasons for counting
        all_reasons = []
        for reasons in failed_df["failure_reason"]:
            all_reasons.extend(reasons.split("|"))
        stats["failure_reasons"] = pd.Series(all_reasons).value_counts().to_dict()
        
        Path(VALIDATION_FAILURES).parent.mkdir(parents=True, exist_ok=True)
        failed_df.to_csv(VALIDATION_FAILURES, index=False)
        print(f"  {len(failed_df):,} rows failed → {VALIDATION_FAILURES}")
    else:
        stats["failure_reasons"] = {}
        print("  All rows passed validation")
    
    print(f"  Final: {len(valid_df):,} clean rows")
    
    stats["city_dist"] = valid_df["city"].value_counts().to_dict()
    
    # Save
    Path(CLEAN_CSV).parent.mkdir(parents=True, exist_ok=True)
    valid_df.to_csv(CLEAN_CSV, index=False)
    
    print("\n" + "=" * 70)
    print(f"SAVED:  {CLEAN_CSV}")
    print(f"SHAPE:  {valid_df.shape}")
    print(f"SIZE:   {Path(CLEAN_CSV).stat().st_size / (1024*1024):.2f} MB")
    print("=" * 70)
    
    write_report(stats)
    print(f"REPORT: {CLEANING_REPORT}")
    print()
    
    return valid_df


if __name__ == "__main__":
    run_cleaning()