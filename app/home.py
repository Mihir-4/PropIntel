"""PropIntel — Home Page"""
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.theme import inject_css, COLORS
from app.utils.constants import APP_NAME, APP_TAGLINE, APP_VERSION
from app.utils.loaders import load_properties, load_market_stats
from app.utils.formatting import format_inr
from app.components import divider


st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css(st)


# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### {APP_NAME}")
    st.caption(APP_TAGLINE)
    st.caption(f"v{APP_VERSION}")
    
    divider()
    
    st.markdown("**About**")
    st.markdown(
        "<p style='font-size: 0.85rem; line-height: 1.5;'>"
        "An end-to-end real estate intelligence platform combining "
        "ML-based price prediction, risk analytics, and AI-powered "
        "investment recommendations across 7 major Indian cities."
        "</p>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────
st.title(APP_NAME)
st.markdown(
    f"<p style='font-size: 1.125rem; color: {COLORS['text_secondary']}; margin-top: -0.5rem;'>"
    f"{APP_TAGLINE} — Predict, Analyze, Decide."
    f"</p>",
    unsafe_allow_html=True,
)

divider()


# ── KPI Cards ─────────────────────────────────────────────────────────────
df = load_properties()
market = load_market_stats()

st.markdown("### Platform Overview")
st.markdown(
    f"<p style='color: {COLORS['text_muted']}; margin-top: -0.5rem;'>"
    f"Data spans {df['city'].nunique()} metropolitan cities and "
    f"{df.groupby('city')['locality'].nunique().sum():,} localities."
    f"</p>",
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Properties Analyzed", f"{len(df):,}")
with col2: st.metric("Cities Covered", df["city"].nunique())
with col3: st.metric("Median Price", format_inr(df["listed_price"].median()))
with col4: st.metric("Avg Annual Appreciation", f"{market['annual_appreciation_pct'].mean():.1f}%")

divider()


# ── Quick Navigation ──────────────────────────────────────────────────────
st.markdown("### Get Started")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']};'>"
    f"Choose a tool from the sidebar, or jump to a common workflow below."
    f"</p>",
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

cards = [
    ("Price Prediction", "Get an instant AI-powered valuation for any property. Choose from real listings or enter custom specs."),
    ("Investment Decision", "Buy, Hold, or Sell? Get a data-driven recommendation with risk score, ROI forecast, and valuation analysis."),
    ("Market Insights", "Discover top investment areas, growth hotspots, and low-risk neighborhoods across India."),
]

for col, (title, desc) in zip([col1, col2, col3], cards):
    with col:
        st.markdown(
            f"""
            <div class="info-card" style="min-height: 180px;">
                <div class="info-card-title">{title}</div>
                <p style="color: {COLORS['text_secondary']}; font-size: 0.875rem; 
                   margin-top: 0.75rem; line-height: 1.5;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

divider()


# ── How It Works ──────────────────────────────────────────────────────────
st.markdown("### How It Works")

step_col1, step_col2, step_col3, step_col4 = st.columns(4)

steps = [
    ("1", "Data Ingestion", "35,000+ listings from MagicBricks, 99acres, and metro datasets"),
    ("2", "ML Prediction", "CatBoost model trained on 30+ engineered features"),
    ("3", "Risk & ROI", "Weighted scoring of crime, growth, infra, and yield"),
    ("4", "Decision", "Buy / Hold / Sell with full SHAP explanations"),
]

for col, (num, title, desc) in zip([step_col1, step_col2, step_col3, step_col4], steps):
    with col:
        st.markdown(
            f"""
            <div style="text-align: center;">
                <div style="font-size: 2rem; color: {COLORS['primary']};">{num}</div>
                <div style="font-weight: 600; color: {COLORS['text_primary']};">{title}</div>
                <p style="color: {COLORS['text_muted']}; font-size: 0.8rem;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

divider()


# ── Footer ────────────────────────────────────────────────────────────────
st.markdown(
    f"<p style='text-align: center; color: {COLORS['text_muted']}; "
    f"font-size: 0.75rem; margin-top: 2rem;'>"
    f"Built with Streamlit • CatBoost • SHAP • Plotly  |  "
    f"Data refresh: Static dataset (2026 baseline)"
    f"</p>",
    unsafe_allow_html=True,
)