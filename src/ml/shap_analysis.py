"""
Phase 2.3 — Explainable AI (SHAP)
───────────────────────────────────
Generates:
  - Global feature importance (bar plot)
  - SHAP summary plot (beeswarm)
  - Local explanation for one sample property
  - Saves all plots to reports/figures/shap/
  - Saves shap_values.pkl for dashboard use
"""

import sys
import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import train_test_split
from src.ml.data_preparation import (
    remove_proven_corrupt_rows,
    prepare_features_and_target,
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, BOOLEAN_FEATURES,
)
from src.ml.data_loader import load_feature_engineered

# ── Paths ──────────────────────────────────────────────────────────────────
SHAP_DIR    = PROJECT_ROOT / "reports" / "figures" / "shap"
MODELS_DIR  = PROJECT_ROOT / "data" / "models"
SHAP_DIR.mkdir(parents=True, exist_ok=True)

BACKGROUND_SAMPLES = 500   # rows for SHAP background (speed vs accuracy)
EXPLAIN_SAMPLES    = 300   # rows to compute SHAP values on (for summary plot)


# ── Human-readable feature names ──────────────────────────────────────────
# Maps preprocessor output names → readable labels for plots
FEATURE_LABELS = {
    # Numeric
    "bhk":                      "BHK Count",
    "area_sqft":                "Area (sqft)",
    "area_per_bhk":             "Area per BHK",
    "listing_density":          "Listings in Locality",
    "locality_price_pct_rank":  "Locality Price Rank",
    "amenity_score":            "Amenity Score",
    "annual_appreciation_pct":  "Annual Appreciation %",
    "rental_yield_pct":         "Rental Yield %",
    "crime_index":              "Crime Index",
    "growth_score":             "Growth Score",
    # Boolean
    "parking":                  "Parking Available",
    "amen_gymnasium":           "Gymnasium",
    "amen_swimming_pool":       "Swimming Pool",
    "amen_clubhouse":           "Clubhouse",
    "amen_24x7_security":       "24x7 Security",
    "amen_lift_available":      "Lift Available",
    "amen_power_backup":        "Power Backup",
    "amen_landscaped_gardens":  "Landscaped Gardens",
    "amen_shopping_mall":       "Shopping Mall",
    "amen_hospital":            "Hospital Nearby",
    "amen_school":              "School Nearby",
    "prime_location_flag":      "Prime Location",
    "market_volatility":        "Market Volatility",
    "infrastructure_score":     "Infrastructure Score",
    "population_density":       "Population Density",
}


def get_feature_names(preprocessor) -> list:
    """Extract feature names from fitted ColumnTransformer."""
    names = []

    # Numeric (in order)
    names.extend(NUMERIC_FEATURES)

    # Categorical (one-hot expanded)
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names   = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    names.extend(cat_names.tolist())

    # Boolean (in order)
    names.extend(BOOLEAN_FEATURES)

    return names


def make_readable(names: list) -> list:
    """Apply human-readable labels where available."""
    readable = []
    for n in names:
        if n in FEATURE_LABELS:
            readable.append(FEATURE_LABELS[n])
        else:
            # For one-hot columns like "city_Mumbai" → "City: Mumbai"
            for cat in CATEGORICAL_FEATURES:
                prefix = f"{cat}_"
                if n.startswith(prefix):
                    val = n[len(prefix):]
                    readable.append(f"{cat.title()}: {val}")
                    break
            else:
                readable.append(n)
    return readable


def plot_global_importance(shap_values: np.ndarray,
                           feature_names: list,
                           readable_names: list,
                           top_n: int = 20):
    """Bar chart of mean absolute SHAP values."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    order     = np.argsort(mean_abs)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        range(top_n),
        mean_abs[order][::-1],
        color="#2196F3",
        alpha=0.85,
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([readable_names[i] for i in order][::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP value| (impact on log price)", fontsize=11)
    ax.set_title("Global Feature Importance (SHAP)", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    path = SHAP_DIR / "global_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # Also save top-20 as JSON for dashboard
    top_features = {
        "feature": [feature_names[i]  for i in order],
        "label":   [readable_names[i] for i in order],
        "importance": mean_abs[order].tolist(),
    }
    with open(SHAP_DIR / "global_importance.json", "w") as f:
        json.dump(top_features, f, indent=2)

    return order


def plot_beeswarm(shap_values: np.ndarray,
                  X_sample: np.ndarray,
                  readable_names: list,
                  top_n: int = 15):
    """SHAP beeswarm (summary) plot."""
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=readable_names,
        max_display=top_n,
        show=False,
        plot_type="dot",
    )
    plt.title("SHAP Summary Plot — Feature Impact on Price",
              fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    path = SHAP_DIR / "beeswarm.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def explain_single_property(explainer,
                             X_test: pd.DataFrame,
                             y_test_raw: pd.Series,
                             preprocessor,
                             feature_names: list,
                             readable_names: list,
                             idx: int = None):
    """
    Waterfall explanation for one property.
    Picks the property closest to the median price if idx is None.
    """
    if idx is None:
        median_price = y_test_raw.median()
        idx = (y_test_raw - median_price).abs().argmin()

    X_single   = X_test.iloc[[idx]]
    X_single_t = preprocessor.transform(X_single)

    sv      = explainer(X_single_t)
    sv_vals = sv.values[0] if hasattr(sv, "values") else sv[0]
    base    = float(explainer.expected_value)

    actual_price = y_test_raw.iloc[idx]
    pred_log     = base + sv_vals.sum()
    pred_price   = np.expm1(pred_log)

    # Waterfall plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.waterfall_plot(
        shap.Explanation(
            values=sv_vals,
            base_values=base,
            data=X_single_t[0],
            feature_names=readable_names,
        ),
        max_display=15,
        show=False,
    )
    plt.title(
        f"Local Explanation — Actual: ₹{actual_price/1e7:.2f}Cr  "
        f"Predicted: ₹{pred_price/1e7:.2f}Cr",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()

    path = SHAP_DIR / "local_waterfall.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    # Save local explanation as JSON for dashboard
    order = np.argsort(np.abs(sv_vals))[::-1][:10]
    local_data = {
        "actual_price":    float(actual_price),
        "predicted_price": float(pred_price),
        "base_value_log":  base,
        "property_index":  int(idx),
        "top_factors": [
            {
                "feature":   feature_names[i],
                "label":     readable_names[i],
                "shap_value": float(sv_vals[i]),
                "direction": "increases" if sv_vals[i] > 0 else "decreases",
            }
            for i in order
        ],
    }
    with open(SHAP_DIR / "local_explanation.json", "w") as f:
        json.dump(local_data, f, indent=2)
    print(f"  Saved: {SHAP_DIR / 'local_explanation.json'}")

    return local_data


def run_shap_analysis():
    print("=" * 70)
    print("PHASE 2.3 — SHAP EXPLAINABILITY")
    print("=" * 70)

    # ── Load data + models ─────────────────────────────────────────────────
    print("\n[1/5] Loading data and models...")
    df = load_feature_engineered()
    df, _, _, _ = remove_proven_corrupt_rows(df)

    X, y_raw, y_log = prepare_features_and_target(df)
    _, X_test, _, y_test_raw = train_test_split(
        X, y_raw,
        test_size=0.2,
        stratify=df["city"],
        random_state=42,
    )

    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    model        = joblib.load(MODELS_DIR / "catboost.pkl")

    feature_names  = get_feature_names(preprocessor)
    readable_names = make_readable(feature_names)
    print(f"  Features: {len(feature_names)}")

    # ── Transform ──────────────────────────────────────────────────────────
    print("\n[2/5] Transforming test data...")
    X_test_t = preprocessor.transform(X_test)

    # ── Build SHAP explainer ───────────────────────────────────────────────
    print("\n[3/5] Building SHAP explainer...")
    print(f"  Background samples: {BACKGROUND_SAMPLES}")
    print(f"  Explanation samples: {EXPLAIN_SAMPLES}")

    # CatBoost supports TreeExplainer natively
    explainer = shap.TreeExplainer(model)

    # Sample for summary plot (full test set is slow)
    rng      = np.random.default_rng(42)
    idx_sample = rng.choice(len(X_test_t), size=min(EXPLAIN_SAMPLES, len(X_test_t)),
                            replace=False)
    X_sample = X_test_t[idx_sample]

    print("  Computing SHAP values (this may take 30–60 seconds)...")
    shap_values = explainer.shap_values(X_sample)
    print(f"  SHAP values shape: {shap_values.shape}")

    # Save shap values for dashboard
    joblib.dump(
        {"shap_values": shap_values, "X_sample": X_sample,
         "feature_names": feature_names, "readable_names": readable_names},
        MODELS_DIR / "shap_data.pkl"
    )
    print(f"  Saved: {MODELS_DIR / 'shap_data.pkl'}")

    # ── Plots ──────────────────────────────────────────────────────────────
    print("\n[4/5] Generating plots...")
    plot_global_importance(shap_values, feature_names, readable_names, top_n=20)
    plot_beeswarm(shap_values, X_sample, readable_names, top_n=15)

    # ── Local explanation ──────────────────────────────────────────────────
    print("\n[5/5] Generating local explanation...")
    y_test_raw_reset = y_test_raw.reset_index(drop=True)
    local = explain_single_property(
        explainer, X_test.reset_index(drop=True),
        y_test_raw_reset, preprocessor,
        feature_names, readable_names,
    )

    print("\n  Top factors for sample property:")
    print(f"  Actual:    ₹{local['actual_price']/1e7:.2f} Cr")
    print(f"  Predicted: ₹{local['predicted_price']/1e7:.2f} Cr")
    for f in local["top_factors"][:5]:
        direction = "▲" if f["direction"] == "increases" else "▼"
        print(f"    {direction} {f['label']:<30} SHAP={f['shap_value']:+.4f}")

    print("\n" + "=" * 70)
    print("PHASE 2.3 COMPLETE")
    print(f"Plots saved to: {SHAP_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    run_shap_analysis()