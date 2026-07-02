import sys
from pathlib import Path
from datetime import datetime
import pandas as pd

# Allow running as module: python -m src.pipeline.standardize
# Adds project root to path automatically when run this way
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    METRO_DATASETS, MAGICBRICKS_DATASETS,
    STANDARDIZED_CSV, STANDARDIZATION_REPORT, CITIES
)
from src.loaders.metro_loader import MetroLoader
from src.loaders.magicbricks_loader import MagicBricksLoader


def run_standardization() -> pd.DataFrame:
    """
    Phase 1.1: Standardization Orchestrator.
    
    Loads all sources, maps to unified schema, concatenates, saves CSV.
    Does NOT generate property_ids (deferred to post-deduplication phase).
    """
    
    frames = []
    stats_all = []
    
    print("=" * 70)
    print(f"PHASE 1.1 — DATA STANDARDIZATION")
    print(f"Timestamp : {datetime.now().isoformat()}")
    print("=" * 70)
    
    # ── Process Sources ─────────────────────────────────────────────────────
    
    # 1. Metro Datasets
    print("\n[GROUP 1/2] HOUSING PRICES IN METROPOLITAN AREAS OF INDIA")
    for cfg in METRO_DATASETS:
        try:
            loader = MetroLoader(city=cfg["city"], filepath=cfg["filepath"], 
                                 dataset_name=cfg["dataset_name"])
            df, stats = loader.load_and_standardize()
            frames.append(df)
            stats_all.append(stats)
            print(f"  [OK] {cfg['city']:12} | Raw:{stats['rows_raw']:>6} | "
                  f"Out:{stats['rows_final']:>6}")
        except Exception as e:
            print(f"  [FAIL] {cfg['city']}: {e}")

    # 2. MagicBricks Datasets
    print("\n[GROUP 2/2] MAGICBRICKS HOUSING DATASET")
    for cfg in MAGICBRICKS_DATASETS:
        try:
            loader = MagicBricksLoader(city=cfg["city"], filepath=cfg["filepath"],
                                        dataset_name=cfg["dataset_name"])
            df, stats = loader.load_and_standardize()
            frames.append(df)
            stats_all.append(stats)
            print(f"  [OK] {cfg['city']:12} | Raw:{stats['rows_raw']:>6} | "
                  f"Out:{stats['rows_final']:>6}")
        except Exception as e:
            print(f"  [FAIL] {cfg['city']}: {e}")

    if not frames:
        raise RuntimeError("Zero datasets loaded successfully. Aborting.")
    
    # ── Combine ─────────────────────────────────────────────────────────────
    combined = pd.concat(frames, ignore_index=True)
    
    # NOTE: Property IDs deliberately NOT generated here.
    # They are assigned in Phase 1.4 (Post-Deduplication) to ensure stability.
    
    # ── Validation Check ────────────────────────────────────────────────────
    cities_found = sorted(combined["city"].unique())
    print("\n" + "-"*70)
    print(f"CITIES COVERAGE ({len(cities_found)}/{len(CITIES)}):")
    for c in CITIES:
        status = "✓" if c in cities_found else "✗"
        count = (combined['city'] == c).sum()
        print(f"  {status} {c:<15} ({count:,} rows)")
        
    # ── Persist ─────────────────────────────────────────────────────────────
    Path(STANDARDIZED_CSV).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(STANDARDIZED_CSV, index=False)
    
    file_size = Path(STANDARDIZED_CSV).stat().st_size / (1024 * 1024)
    print("\n" + "="*70)
    print(f"SAVED: {STANDARDIZED_CSV}")
    print(f"SHAPE: {combined.shape}")
    print(f"SIZE : {file_size:.2f} MB")
    print("="*70)
    
    # ── Reporting ───────────────────────────────────────────────────────────
    _generate_report(stats_all, combined)
    
    return combined


def _generate_report(stats_list: list, df: pd.DataFrame):
    lines = []
    lines.append("=" * 70)
    lines.append("STANDARDIZATION REPORT (PHASE 1.1)")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append("=" * 70)
    lines.append("")
    
    lines.append("SOURCE INVENTORY:")
    lines.append("-"*70)
    for s in stats_list:
        lines.append(f"File:    {s['file']}")
        lines.append(f"City:    {s['city']}")
        lines.append(f"Dataset: {s['dataset']}")
        lines.append(f"Rows:    {s['rows_raw']} → {s['rows_final']}")
        if s.get('missing_from_source'):
            lines.append(f"Missing Columns Added: {s['missing_from_source']}")
        lines.append("")
    
    lines.append("OUTPUT SCHEMA VERIFICATION:")
    lines.append("-"*70)
    for col in df.columns:
        non_null = df[col].notna().sum()
        pct = non_null / len(df) * 100
        lines.append(f"{col:<30} | Non-Null: {pct:>6.1f}% | Dtype: {df[col].dtype}")
        
    lines.append("")
    lines.append("="*70)
    
    report_path = Path(STANDARDIZATION_REPORT)
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    # Run via python -m src.pipeline.standardize from root
    run_standardization()