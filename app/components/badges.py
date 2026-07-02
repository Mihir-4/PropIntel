"""Recommendation, confidence, and risk badges."""
import streamlit as st


def recommendation_badge(recommendation: str) -> str:
    rec = recommendation.upper()
    css_class = {"BUY": "badge-buy", "HOLD": "badge-hold", "SELL": "badge-sell"}.get(rec, "badge-hold")
    return f'<span class="badge {css_class}">{rec}</span>'


def confidence_badge(confidence: str) -> str:
    conf = confidence.capitalize()
    css_class = {"High": "badge-high", "Medium": "badge-med", "Low": "badge-low"}.get(conf, "badge-med")
    return f'<span class="badge {css_class}">{conf}</span>'


def risk_badge(risk: str) -> str:
    css_class = {"Low": "badge-high", "Medium": "badge-med", "High": "badge-low"}.get(risk, "badge-med")
    return f'<span class="badge {css_class}">{risk}</span>'


def render_badge(html_badge: str):
    st.markdown(html_badge, unsafe_allow_html=True)