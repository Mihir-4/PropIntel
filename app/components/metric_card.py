"""Metric and info card components."""
import streamlit as st
from app.theme import COLORS


def metric_card(label: str, value: str, delta: str = None, help_text: str = None):
    st.metric(label=label, value=value, delta=delta, help=help_text)


def info_card(title: str, value: str, subtitle: str = None):
    html = f"""
    <div class="info-card">
        <div class="info-card-title">{title}</div>
        <div class="info-card-value">{value}</div>
        {f'<div style="color: {COLORS["text_muted"]}; font-size: 0.875rem; margin-top: 0.25rem;">{subtitle}</div>' if subtitle else ''}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def section_header(title: str, subtitle: str = None):
    html = f'<div class="section-header">{title}</div>'
    if subtitle:
        html += f'<div class="section-subtitle">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def divider():
    st.markdown(
        f'<hr style="border: none; border-top: 1px solid {COLORS["border"]}; margin: 2rem 0;" />',
        unsafe_allow_html=True,
    )