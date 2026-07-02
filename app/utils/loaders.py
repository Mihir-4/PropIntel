"""Cached data and model loaders."""
import streamlit as st
import pandas as pd
import joblib
import json

from app.utils.constants import (
    ENGINEERED_CSV, LOCALITY_STATS_CSV, MARKET_STATS_CSV,
    PREPROCESSOR_PATH, MODEL_PATH, SHAP_DATA_PATH,
    MODEL_METRICS_PATH,
)


@st.cache_data(show_spinner="Loading properties...")
def load_properties() -> pd.DataFrame:
    return pd.read_csv(ENGINEERED_CSV, low_memory=False)


@st.cache_data(show_spinner=False)
def load_locality_stats() -> pd.DataFrame:
    return pd.read_csv(LOCALITY_STATS_CSV)


@st.cache_data(show_spinner=False)
def load_market_stats() -> pd.DataFrame:
    return pd.read_csv(MARKET_STATS_CSV)


@st.cache_resource(show_spinner="Loading ML model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)


@st.cache_resource(show_spinner=False)
def load_shap_data():
    return joblib.load(SHAP_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict:
    with open(MODEL_METRICS_PATH, "r") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_localities_for_city(city: str) -> list:
    df = load_properties()
    return sorted(df[df["city"] == city]["locality"].dropna().unique().tolist())