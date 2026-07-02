"""App-level constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Data paths
DATA_DIR              = PROJECT_ROOT / "data"
PROCESSED_DIR         = DATA_DIR / "processed"
MODELS_DIR            = DATA_DIR / "models"
REPORTS_DIR           = PROJECT_ROOT / "reports"

ENGINEERED_CSV        = PROCESSED_DIR / "03_feature_engineered_properties.csv"
LOCALITY_STATS_CSV    = PROCESSED_DIR / "locality_statistics.csv"
MARKET_STATS_CSV      = DATA_DIR / "lookup" / "market_stats.csv"

PREPROCESSOR_PATH     = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH            = MODELS_DIR / "catboost.pkl"
SHAP_DATA_PATH        = MODELS_DIR / "shap_data.pkl"
SHAP_FIGURES_DIR      = REPORTS_DIR / "figures" / "shap"
MODEL_METRICS_PATH    = REPORTS_DIR / "model_metrics.json"

# App metadata
APP_NAME      = "PropIntel"
APP_TAGLINE   = "AI-Powered Real Estate Intelligence"
APP_VERSION   = "1.0.0"

# UI constants
CITIES = ["Ahmedabad", "Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]

BHK_OPTIONS = [1, 2, 3, 4, 5, 6]

AMENITY_OPTIONS = [
    ("amen_gymnasium",          "Gymnasium"),
    ("amen_swimming_pool",      "Swimming Pool"),
    ("amen_clubhouse",          "Clubhouse"),
    ("amen_24x7_security",      "24x7 Security"),
    ("amen_lift_available",     "Lift"),
    ("amen_power_backup",       "Power Backup"),
    ("amen_landscaped_gardens", "Landscaped Gardens"),
    ("amen_shopping_mall",      "Shopping Mall Nearby"),
    ("amen_hospital",           "Hospital Nearby"),
    ("amen_school",             "School Nearby"),
]