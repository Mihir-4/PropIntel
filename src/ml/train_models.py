"""
Phase 2.2 — Train 5 ML Models
─────────────────────────────
Loads:
  - data/processed/03_feature_engineered_properties.csv
  - data/models/preprocessor.pkl

Trains:
  1. Linear Regression  (baseline)
  2. Random Forest
  3. XGBoost
  4. LightGBM
  5. CatBoost

For each model:
  - Train on log-transformed target
  - Evaluate on test set (MAE, RMSE, MSE, R², MAPE in ₹ space)
  - Save model artifact to data/models/<model_name>.pkl

Outputs:
  - data/models/{linear, rf, xgb, lgbm, catboost}.pkl
  - reports/model_comparison_report.txt
  - reports/model_metrics.json
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from src.ml.data_preparation import run_data_preparation


# ── Paths ──────────────────────────────────────────────────────────────────
MODELS_DIR = PROJECT_ROOT / "data" / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

COMPARISON_REPORT = REPORTS_DIR / "model_comparison_report.txt"
METRICS_JSON = REPORTS_DIR / "model_metrics.json"

RANDOM_STATE = 42


# ═══════════════════════════════════════════════════════════════════════════
# MODEL FACTORY
# ═══════════════════════════════════════════════════════════════════════════
def get_models() -> dict:
    """
    Return dict of model_name → estimator.
    Hyperparameters are sensible defaults, not tuned (tuning in Phase 2.5).
    """
    return {
        "linear_regression": LinearRegression(),
        
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        
        "xgboost": XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        
        "lightgbm": LGBMRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=-1,
        ),
        
        "catboost": CatBoostRegressor(
            iterations=500,
            depth=8,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            verbose=False,
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true_raw: np.ndarray, y_pred_raw: np.ndarray) -> dict:
    """
    Compute regression metrics in RAW price space (rupees).
    All metrics are computed AFTER inverse-transforming predictions.
    """
    mae = mean_absolute_error(y_true_raw, y_pred_raw)
    mse = mean_squared_error(y_true_raw, y_pred_raw)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_raw, y_pred_raw)
    
    # MAPE — guard against zero division
    mape = np.mean(np.abs((y_true_raw - y_pred_raw) / np.where(y_true_raw == 0, 1, y_true_raw))) * 100
    
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MSE": float(mse),
        "R2": float(r2),
        "MAPE_pct": float(mape),
    }


def predict_in_raw_space(model, X_transformed: np.ndarray) -> np.ndarray:
    """Inverse-transform log predictions back to rupees."""
    y_pred_log = model.predict(X_transformed)
    y_pred_raw = np.expm1(y_pred_log)
    # Clip negatives to 0 (shouldn't happen but safety)
    y_pred_raw = np.maximum(y_pred_raw, 0)
    return y_pred_raw


# ═══════════════════════════════════════════════════════════════════════════
# TRAIN + EVALUATE ONE MODEL
# ═══════════════════════════════════════════════════════════════════════════
def train_and_evaluate(name: str, model, X_train_t, y_train_log,
                        X_test_t, y_test_raw) -> dict:
    """Train one model and return metrics + timing + artifact path."""
    print(f"\n  Training {name}...")
    
    t0 = time.time()
    model.fit(X_train_t, y_train_log)
    train_time = time.time() - t0
    
    t0 = time.time()
    y_pred_raw = predict_in_raw_space(model, X_test_t)
    pred_time = time.time() - t0
    
    metrics = compute_metrics(y_test_raw.values, y_pred_raw)
    
    # Save model
    artifact_path = MODELS_DIR / f"{name}.pkl"
    joblib.dump(model, artifact_path)
    
    print(f"    MAE:  ₹{metrics['MAE']/1e5:>8.2f}L  "
          f"RMSE: ₹{metrics['RMSE']/1e5:>8.2f}L  "
          f"R²: {metrics['R2']:.4f}  "
          f"MAPE: {metrics['MAPE_pct']:.2f}%")
    print(f"    Train: {train_time:.2f}s  Pred: {pred_time:.2f}s")
    
    return {
        "name": name,
        "metrics": metrics,
        "train_time_sec": train_time,
        "predict_time_sec": pred_time,
        "artifact": str(artifact_path),
    }


# ═══════════════════════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════════════════════
def write_comparison_report(results: list):
    """Pretty comparison table + JSON dump."""
    
    # Sort by R² descending (best first)
    results_sorted = sorted(results, key=lambda r: -r["metrics"]["R2"])
    
    lines = []
    lines.append("=" * 90)
    lines.append("MODEL COMPARISON REPORT (PHASE 2.2)")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append("=" * 90)
    lines.append("")
    lines.append("Target: log1p(listed_price)")
    lines.append("Metrics computed on RAW price space (₹) after expm1 inverse-transform")
    lines.append("")
    
    # Header
    header = (f"{'Model':<22} {'MAE (₹L)':>12} {'RMSE (₹L)':>12} "
              f"{'R²':>8} {'MAPE %':>10} {'Train(s)':>10}")
    lines.append(header)
    lines.append("-" * 90)
    
    for r in results_sorted:
        m = r["metrics"]
        lines.append(
            f"{r['name']:<22} "
            f"{m['MAE']/1e5:>12.2f} "
            f"{m['RMSE']/1e5:>12.2f} "
            f"{m['R2']:>8.4f} "
            f"{m['MAPE_pct']:>10.2f} "
            f"{r['train_time_sec']:>10.2f}"
        )
    
    lines.append("")
    lines.append("=" * 90)
    lines.append(f"BEST MODEL (by R²): {results_sorted[0]['name']}")
    lines.append(f"  Saved to: {results_sorted[0]['artifact']}")
    lines.append("=" * 90)
    
    # Detailed per-model
    lines.append("")
    lines.append("DETAILED METRICS:")
    lines.append("-" * 90)
    for r in results_sorted:
        lines.append(f"\n  {r['name']}:")
        for metric, value in r["metrics"].items():
            if metric == "R2":
                lines.append(f"    {metric:<10} {value:.6f}")
            elif metric == "MAPE_pct":
                lines.append(f"    {metric:<10} {value:.4f}%")
            else:
                lines.append(f"    {metric:<10} ₹{value:,.2f}")
        lines.append(f"    train_time: {r['train_time_sec']:.2f}s")
        lines.append(f"    pred_time:  {r['predict_time_sec']:.2f}s")
    
    with open(COMPARISON_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    # JSON for programmatic use
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "best_model": results_sorted[0]["name"],
            "results": results_sorted,
        }, f, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def run_training():
    print("=" * 70)
    print("PHASE 2.2 — MODEL TRAINING")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)
    
    # Step 1: Get prepared data (runs Phase 2.1 internally)
    print("\n[1/3] Running Phase 2.1 data preparation...")
    split, preprocessor = run_data_preparation()
    
    # Step 2: Transform features
    print("\n[2/3] Transforming features through preprocessor...")
    X_train_t = preprocessor.transform(split["X_train"])
    X_test_t = preprocessor.transform(split["X_test"])
    print(f"  X_train: {X_train_t.shape}")
    print(f"  X_test:  {X_test_t.shape}")
    
    # Step 3: Train all models
    print("\n[3/3] Training models...")
    print("-" * 70)
    
    models = get_models()
    results = []
    
    for name, model in models.items():
        result = train_and_evaluate(
            name=name,
            model=model,
            X_train_t=X_train_t,
            y_train_log=split["y_train_log"],
            X_test_t=X_test_t,
            y_test_raw=split["y_test_raw"],
        )
        results.append(result)
    
    # Step 4: Report
    print("\n" + "=" * 70)
    write_comparison_report(results)
    print(f"REPORT:  {COMPARISON_REPORT}")
    print(f"METRICS: {METRICS_JSON}")
    print("=" * 70)
    
    # Quick summary
    best = sorted(results, key=lambda r: -r["metrics"]["R2"])[0]
    print(f"\nBEST MODEL: {best['name']}")
    print(f"  R²:    {best['metrics']['R2']:.4f}")
    print(f"  MAE:   ₹{best['metrics']['MAE']/1e5:.2f} Lakhs")
    print(f"  MAPE:  {best['metrics']['MAPE_pct']:.2f}%")
    print()
    
    return results


if __name__ == "__main__":
    run_training()