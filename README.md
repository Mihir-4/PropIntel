# 🏠 PropIntel — AI-Powered Real Estate Intelligence Platform

> End-to-end AI platform for property price prediction, investment analysis, and risk assessment across 7 major Indian metropolitan cities.

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-orange.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)]()

---

## 📌 Overview

PropIntel analyzes **34,990+ real property listings** across Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata, and Ahmedabad to help investors, buyers, and real estate professionals make data-driven decisions.

**This is not just a price prediction model.** It's a complete intelligence platform combining ML, business logic engines, explainable AI, and interactive analytics.

---

## ✨ Key Features

### 🎯 AI-Powered Price Prediction
- **CatBoost gradient boosting** model (R² = 0.316)
- Compared 5 models: Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost
- Best segment (₹50L–₹1Cr) achieves **16.2% median error**

### 💼 Investment Intelligence
- **5-tier valuation** system (Strongly Undervalued → Strongly Overvalued)
- **Buy / Hold / Sell** recommendations with confidence gating
- **1, 3, 5, 10-year** ROI forecasts
- **Rental income** projections

### ⚠️ Risk Assessment
- **5-factor weighted risk score** (Crime, Volatility, Demand, Growth, Infrastructure)
- Locality-level risk profiling
- Comparative risk analysis across 2,294 unique localities

### 🔍 Explainable AI
- **SHAP (TreeExplainer)** integration for global and local explanations
- Waterfall charts for per-property prediction breakdown
- Feature importance rankings

### 📊 Interactive Dashboard
- **8 fully interactive pages** built with Streamlit + Plotly
- Real property browsing with inline filters
- Custom property analysis with user-defined specs
- Bulk CSV analysis and export

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.11 |
| **Data** | Pandas, NumPy |
| **ML** | Scikit-Learn, CatBoost, LightGBM, XGBoost |
| **Explainability** | SHAP |
| **Visualization** | Plotly, Matplotlib |
| **Dashboard** | Streamlit |
| **Persistence** | Joblib, CSV |

---

## 📂 Project Structure

```
Task 7(Real Estate Platform)/
├── app/                    # Streamlit dashboard
│   ├── Home.py
│   ├── pages/              # 8 dashboard pages
│   ├── services/           # Service layer (prediction, investment, analytics)
│   ├── components/         # Reusable UI components
│   ├── utils/              # Constants, loaders, formatting
│   └── theme/              # Colors, CSS, Plotly templates
├── src/                    # Backend code
│   ├── loaders/            # Dataset-specific loaders
│   ├── pipeline/           # Standardize → Clean → Feature Engineer
│   ├── ml/                 # Data prep, training, SHAP
│   └── engines/            # Risk, ROI, Recommendation, Confidence
├── data/
│   ├── raw/                # Original CSV files (7 datasets)
│   ├── processed/          # Pipeline outputs
│   ├── models/             # Trained models + preprocessor
│   └── lookup/             # Market stats lookup table
├── reports/                # Cleaning, feature engineering, model reports
│   └── figures/shap/       # SHAP visualizations
└── requirements.txt
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Mihir-4/PropIntel.git
cd PropIntel

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Mac/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app/Home.py
```

Open your browser to `http://localhost:8501`

---

## 🧪 Reproducing the Pipeline

To regenerate all outputs from scratch:

```bash
# 1. Standardize raw datasets → data/processed/01_standardized_properties.csv
python -m src.pipeline.standardize

# 2. Clean the data → data/processed/02_clean_properties.csv
python -m src.pipeline.clean

# 3. Feature engineering → data/processed/03_feature_engineered_properties.csv
python -m src.pipeline.feature_engineer

# 4. Train all 5 models → data/models/*.pkl
python -m src.ml.train_models

# 5. Generate SHAP explanations → reports/figures/shap/
python -m src.ml.shap_analysis
```

---

## 📊 Dataset

| Source | Cities | Records |
|---|---|---|
| Kaggle: Housing Prices in Metropolitan Areas of India | Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata | 32,963 |
| Kaggle: MagicBricks Housing Dataset for Ahmedabad | Ahmedabad | 6,853 |
| **Total Raw** | **7 cities** | **39,816** |
| **After Cleaning** | **7 cities** | **34,990** |
| **Unique Localities** | | **2,294** |

**Market Stats Lookup** (city-level indicators) sourced from:
- NCRB "Crime in India 2022"
- NHB RESIDEX 2020–2024
- Knight Frank India H1 2024
- MagicBricks Rental Yield Index 2023
- NASSCOM 2023

See `reports/lookup_methodology.md` for detailed source citations.

---

## 🤖 Model Performance

| Model | MAE (₹L) | RMSE (₹L) | R² | MAPE % |
|---|---:|---:|---:|---:|
| **CatBoost** ⭐ | **55.90** | **206.62** | **0.3164** | **42.38** |
| LightGBM | 55.56 | 209.78 | 0.2953 | 42.31 |
| Random Forest | 57.80 | 210.11 | 0.2932 | 46.15 |
| XGBoost | 57.18 | 218.08 | 0.2385 | 45.25 |
| Linear Regression | 63.09 | 228.91 | 0.1610 | 48.03 |

### Why R² = 0.316?

Median locality coefficient of variation = 0.649, meaning ~42% of price variance comes from features NOT in our dataset (floor number, building age, builder brand, facing, negotiation dynamics). Theoretical R² ceiling ≈ 0.45–0.50. Our model captures **~70% of achievable signal**.

---

## 🔬 Business Engines

Four independent, rule-based scoring systems:

1. **Risk Engine** — Weighted 5-factor scoring (Crime 30%, Volatility 25%, Demand 20%, Growth 15%, Infrastructure 10%)
2. **ROI Engine** — Compound growth × locality adjustment × amenity adjustment + rental income
3. **Recommendation Engine** — 5-tier valuation → Buy/Hold/Sell with confidence gating
4. **Confidence Engine** — Data quality classification prevents false BUY signals on sparse data

---

## 📈 Explainable AI

Top 5 features by mean |SHAP value|:

| Rank | Feature | Mean SHAP | Interpretation |
|---|---|---:|---|
| 1 | Locality Price Rank | 0.220 | Premium localities → higher predictions |
| 2 | Area (sqft) | 0.150 | Larger = pricier |
| 3 | Infrastructure Score | 0.072 | Better city infra → higher prices |
| 4 | Market Volatility | 0.050 | Volatile market → lower predictions |
| 5 | BHK Count | 0.040 | More bedrooms → higher price |

**All SHAP directions align with economic intuition** — the model learned real market dynamics.

---

## 📚 Documentation

- **`PROJECT_STATUS.md`** — Complete technical documentation (25+ pages)
- **`reports/lookup_methodology.md`** — Data source citations
- **`reports/feature_engineering_report.txt`** — Every engineered feature explained
- **`reports/model_comparison_report.txt`** — Detailed model metrics
- **`reports/eda_decisions.md`** — EDA findings and decisions

---

## 🎓 Project Highlights

- **Multi-source data unification** — 2 different schemas merged into unified 21-column format
- **Data audit that increased R² from 0.02 to 0.316** — 38 corrupt rows caused 73% of total error
- **Service layer architecture** — Pages never call models directly, all logic goes through services
- **Component-based UI** — Every visual element is a reusable component
- **Documented decisions** — Every threshold, weight, and design choice has explicit justification

---

## 👤 Author

**Mihir Pithadia**
- GitHub: [@Mihir-4](https://github.com/Mihir-4)
- Email: mihirpithadia108@gmail.com

---

## 📝 License

This project was built as part of an internship at Data Vidhya. Educational use only.

---

## 🙏 Acknowledgments

- Kaggle contributors for the housing datasets
- NCRB, NHB, Knight Frank, MagicBricks for public real estate data
- The open-source community (Scikit-Learn, CatBoost, SHAP, Streamlit teams)