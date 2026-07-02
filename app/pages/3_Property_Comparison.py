"""
Property Comparison Page
────────────────────────
Compare two properties side-by-side. Each property can be:
  - Selected from the dataset, OR
  - Manually entered as a custom property
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from app.theme import inject_css, COLORS
from app.utils.constants import CITIES, BHK_OPTIONS, AMENITY_OPTIONS
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
    load_model, load_preprocessor, get_localities_for_city,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card, apply_theme,
)
from app.services import (
    predict_existing_property, predict_custom_property,
)
from app.services.investment_service import rank_properties


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Property Comparison", layout="wide")
inject_css(st)


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()
model        = load_model()
preprocessor = load_preprocessor()


# ── Header ────────────────────────────────────────────────────────────────
st.title("Property Comparison")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem; "
    f"margin-bottom: 1.5rem;'>"
    f"Side-by-side analysis of two properties. Pick from the dataset or "
    f"enter custom details to compare any two."
    f"</p>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# COLOR CONFIG — strong contrast for both properties
# ════════════════════════════════════════════════════════════════════════════
COLOR_A = COLORS["primary"]        # blue
COLOR_A_DARK = COLORS["primary_dark"]
COLOR_B = "#7C3AED"                # vibrant purple (strong contrast vs blue)
COLOR_B_DARK = "#5B21B6"


# ════════════════════════════════════════════════════════════════════════════
# PROPERTY INPUT (Dataset OR Custom)
# ════════════════════════════════════════════════════════════════════════════
def property_input(label: str, key_prefix: str, default_city_idx: int = 0):
    """
    Renders Dataset/Custom tabs and returns either:
      - A pd.Series (dataset property) with mode="dataset", OR
      - A dict (custom property inputs) with mode="custom"
    Returns: (mode, property_data)
    """
    st.markdown(
        f"<div style='font-size: 0.75rem; font-weight: 700; "
        f"color: {COLORS['text_muted']}; text-transform: uppercase; "
        f"letter-spacing: 0.1em; margin-bottom: 0.5rem;'>{label}</div>",
        unsafe_allow_html=True,
    )
    
    mode = st.radio(
        "Source",
        ["From Dataset", "Custom Property"],
        key=f"{key_prefix}_mode",
        horizontal=True,
        label_visibility="collapsed",
    )
    
    if mode == "From Dataset":
        return _dataset_selector(key_prefix, default_city_idx)
    else:
        return _custom_form(key_prefix, default_city_idx)


def _dataset_selector(key_prefix: str, default_city_idx: int):
    """Dropdown chain: city → locality → BHK → property"""
    city = st.selectbox(
        "City",
        CITIES,
        index=default_city_idx,
        key=f"{key_prefix}_ds_city",
    )
    
    localities = get_localities_for_city(city)
    if not localities:
        st.warning(f"No localities for {city}")
        return ("dataset", None)
    
    locality = st.selectbox(
        "Locality",
        localities,
        key=f"{key_prefix}_ds_locality",
    )
    
    matching = df_all[
        (df_all["city"] == city) &
        (df_all["locality"] == locality)
    ].reset_index(drop=True)
    
    if len(matching) == 0:
        st.info(f"No properties in {locality}")
        return ("dataset", None)
    
    bhk_options = sorted(matching["bhk"].dropna().unique().astype(int).tolist())
    bhk = st.selectbox("BHK", bhk_options, key=f"{key_prefix}_ds_bhk")
    
    bhk_filtered = matching[matching["bhk"] == bhk].reset_index(drop=True)
    if len(bhk_filtered) == 0:
        st.info(f"No {bhk} BHK in {locality}")
        return ("dataset", None)
    
    options = [
        f"{format_area(r['area_sqft'])} · {format_inr(r['listed_price'])}"
        for _, r in bhk_filtered.iterrows()
    ]
    
    selected_label = st.selectbox(
        f"Pick property ({len(bhk_filtered)} available)",
        options,
        key=f"{key_prefix}_ds_property",
    )
    
    selected_idx = options.index(selected_label)
    return ("dataset", bhk_filtered.iloc[selected_idx])


def _custom_form(key_prefix: str, default_city_idx: int):
    """Custom property form."""
    city = st.selectbox(
        "City",
        CITIES,
        index=default_city_idx,
        key=f"{key_prefix}_cs_city",
    )
    
    localities = get_localities_for_city(city)
    locality = st.selectbox(
        "Locality",
        localities,
        key=f"{key_prefix}_cs_locality",
        help="Pick a known locality for accurate predictions",
    )
    
    col1, col2 = st.columns(2)
    with col1:
        bhk = st.selectbox(
            "BHK", BHK_OPTIONS, index=1,
            key=f"{key_prefix}_cs_bhk",
        )
    with col2:
        area_sqft = st.number_input(
            "Area (sqft)",
            min_value=200, max_value=15000, value=1200, step=50,
            key=f"{key_prefix}_cs_area",
        )
    
    listed_price = st.number_input(
        "Listed Price (₹)",
        min_value=500_000, max_value=500_000_000, value=10_000_000,
        step=100_000,
        key=f"{key_prefix}_cs_price",
        help="Used to compare against the model's prediction",
    )
    
    parking = st.checkbox("Parking", value=True, key=f"{key_prefix}_cs_parking")
    
    # Amenities in expander to save space
    with st.expander(f"Amenities ({key_prefix.upper()})"):
        amen_cols = st.columns(2)
        amenity_values = {}
        for i, (amen_key, amen_label) in enumerate(AMENITY_OPTIONS):
            with amen_cols[i % 2]:
                amenity_values[amen_key] = st.checkbox(
                    amen_label,
                    key=f"{key_prefix}_cs_{amen_key}",
                )
    
    inputs = {
        "city": city,
        "locality": locality,
        "bhk": float(bhk),
        "area_sqft": float(area_sqft),
        "listed_price": float(listed_price),
        "parking": parking,
        **amenity_values,
    }
    return ("custom", inputs)


# ════════════════════════════════════════════════════════════════════════════
# RESOLVE INPUT → FULL RESULT DICT
# ════════════════════════════════════════════════════════════════════════════
def resolve_property(mode: str, data) -> dict:
    """Run the appropriate prediction pipeline."""
    if mode == "dataset":
        return predict_existing_property(data, model, preprocessor)
    else:
        # Custom: predict, then we need to also compute valuation against user's listed_price
        user_listed = data["listed_price"]
        
        # Predict (which sets listed_price = predicted internally for engine compatibility)
        result = predict_custom_property(
            data, market_stats, loc_stats, model, preprocessor,
        )
        
        # Restore user's listed_price and recompute valuation properly
        predicted = result["predicted_price"]
        result["listed_price"] = user_listed
        result["price_per_sqft"] = user_listed / data["area_sqft"]
        result["price_gap_pct"] = round(
            (user_listed - predicted) / predicted * 100, 2
        )
        
        # Re-classify valuation against user-supplied price
        gap = result["price_gap_pct"]
        if   gap < -25:  result["valuation"] = "Strongly Undervalued"
        elif gap < -15:  result["valuation"] = "Undervalued"
        elif gap <=  15: result["valuation"] = "Fair"
        elif gap <=  25: result["valuation"] = "Overvalued"
        else:            result["valuation"] = "Strongly Overvalued"
        
        # Add a basic recommendation for custom too
        risk = str(result.get("risk_category", "Medium"))
        roi  = str(result.get("roi_category", "Medium"))
        conf = result.get("confidence", "Medium")
        val  = result["valuation"]
        
        if conf == "Low":
            result["recommendation"] = "HOLD"
        elif val == "Strongly Undervalued" and risk != "High" and roi != "Low":
            result["recommendation"] = "BUY"
        elif val == "Strongly Overvalued":
            result["recommendation"] = "SELL"
        elif risk == "High" and roi == "Low":
            result["recommendation"] = "SELL"
        else:
            result["recommendation"] = "HOLD"
        
        return result


# ════════════════════════════════════════════════════════════════════════════
# HEADER CARD
# ════════════════════════════════════════════════════════════════════════════
def render_property_header(label: str, result: dict, color: str):
    st.markdown(
        f"""
        <div style="background: {color}10;
                    border: 2px solid {color};
                    border-radius: 12px;
                    padding: 1.25rem 1.5rem;
                    margin-bottom: 1rem;
                    min-height: 140px;">
            <div style="font-size: 0.7rem; font-weight: 700; 
                        color: {color}; text-transform: uppercase;
                        letter-spacing: 0.1em;">
                {label}
            </div>
            <div style="font-size: 1.25rem; font-weight: 700; 
                        color: {COLORS['text_primary']}; margin-top: 0.5rem;
                        line-height: 1.3;">
                {result.get('locality', '—')}, {result.get('city', '—')}
            </div>
            <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;
                        margin-top: 0.25rem;">
                {int(result.get('bhk', 0))} BHK · {format_area(result.get('area_sqft', 0))}
            </div>
            <div style="color: {COLORS['text_primary']}; font-size: 1.5rem; font-weight: 700;
                        margin-top: 0.5rem;">
                {format_inr(result.get('listed_price', 0))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# COMPARISON ROW — with meaningful "Better" only
# ════════════════════════════════════════════════════════════════════════════
def comparison_row(label: str, val_a: str, val_b: str,
                   raw_a=None, raw_b=None,
                   lower_better: bool = None,
                   threshold_pct: float = 5.0):
    """
    label: metric name
    val_a, val_b: display strings
    raw_a, raw_b: numerical values for comparison (optional)
    lower_better: True if lower wins, False if higher wins, None if no winner determined
    threshold_pct: minimum % difference to call a winner
    """
    badge_a = ""
    badge_b = ""
    
    # Pre-compute badge HTML to avoid f-string escape issues
    success_bg = COLORS["success_light"]
    success_fg = COLORS["success"]
    badge_html = (
        f'<span style="background: {success_bg}; color: {success_fg}; '
        f'font-size: 0.65rem; font-weight: 700; padding: 0.15rem 0.5rem; '
        f'border-radius: 4px; margin-left: 0.5rem; text-transform: uppercase; '
        f'letter-spacing: 0.05em;">Better</span>'
    )
    
    if (raw_a is not None and raw_b is not None and
        lower_better is not None and raw_a != raw_b):
        diff = abs(raw_a - raw_b)
        denom = max(abs(raw_a), abs(raw_b), 1)
        pct_diff = (diff / denom) * 100
        
        if pct_diff >= threshold_pct:
            if lower_better:
                winner = "A" if raw_a < raw_b else "B"
            else:
                winner = "A" if raw_a > raw_b else "B"
            
            if winner == "A":
                badge_a = badge_html
            else:
                badge_b = badge_html
    
    border_color = COLORS["border"]
    text_color = COLORS["text_primary"]
    label_color = COLORS["text_muted"]
    
    html = (
        f'<div style="display: grid; grid-template-columns: 1fr 0.8fr 1fr; '
        f'align-items: center; padding: 0.875rem 1rem; '
        f'border-bottom: 1px solid {border_color};">'
        f'<div style="text-align: right; color: {text_color}; '
        f'font-weight: 600; font-size: 1rem;">{val_a}{badge_a}</div>'
        f'<div style="text-align: center; color: {label_color}; '
        f'font-size: 0.75rem; font-weight: 600; text-transform: uppercase; '
        f'letter-spacing: 0.05em;">{label}</div>'
        f'<div style="text-align: left; color: {text_color}; '
        f'font-weight: 600; font-size: 1rem;">{badge_b}{val_b}</div>'
        f'</div>'
    )
    
    st.markdown(html, unsafe_allow_html=True)


def comparison_row_text(label: str, val_a: str, val_b: str):
    """Plain text comparison without 'Better' badge."""
    border_color = COLORS["border"]
    text_color = COLORS["text_primary"]
    label_color = COLORS["text_muted"]
    
    html = (
        f'<div style="display: grid; grid-template-columns: 1fr 0.8fr 1fr; '
        f'align-items: center; padding: 0.875rem 1rem; '
        f'border-bottom: 1px solid {border_color};">'
        f'<div style="text-align: right; color: {text_color}; '
        f'font-weight: 600; font-size: 1rem;">{val_a}</div>'
        f'<div style="text-align: center; color: {label_color}; '
        f'font-size: 0.75rem; font-weight: 600; text-transform: uppercase; '
        f'letter-spacing: 0.05em;">{label}</div>'
        f'<div style="text-align: left; color: {text_color}; '
        f'font-weight: 600; font-size: 1rem;">{val_b}</div>'
        f'</div>'
    )
    
    st.markdown(html, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# VERDICT CARD
# ════════════════════════════════════════════════════════════════════════════
def render_verdict(result_a: dict, result_b: dict, label_a: str, label_b: str):
    mini = pd.DataFrame([result_a, result_b])
    ranked = rank_properties(mini, top_n=2)
    
    if len(ranked) == 0:
        return
    
    winner_result = ranked.iloc[0].to_dict()
    is_a_winner = (
        winner_result.get("locality") == result_a.get("locality") and
        winner_result.get("city") == result_a.get("city") and
        abs(winner_result.get("listed_price", 0) - result_a.get("listed_price", 0)) < 1
    )
    
    winner_label = label_a if is_a_winner else label_b
    winner_color = COLOR_A_DARK if is_a_winner else COLOR_B_DARK
    winner_score = winner_result["investment_score"]
    loser_score = ranked.iloc[1]["investment_score"] if len(ranked) > 1 else 0
    
    winner_prop = result_a if is_a_winner else result_b
    
    # Only call out meaningful differences
    score_diff = winner_score - loser_score
    if score_diff < 2:
        verdict_text = f"{label_a} and {label_b} are roughly equivalent"
        sub_text = f"Score difference is only {score_diff:.1f} points — both are viable choices"
    else:
        verdict_text = f"{winner_label} is the better investment"
        sub_text = (
            f"{winner_prop.get('locality', '')}, {winner_prop.get('city', '')} · "
            f"Score {winner_score:.1f} vs {loser_score:.1f}"
        )
    
    # Build reasons (only meaningful ones)
    reasons = []
    gap_diff = abs(result_a["price_gap_pct"] - result_b["price_gap_pct"])
    if gap_diff > 5:
        better_gap = min(result_a["price_gap_pct"], result_b["price_gap_pct"])
        if better_gap < -10:
            reasons.append(f"{format_pct(-better_gap, signed=True)} below model estimate")
    
    roi_diff = abs(result_a["roi_3y_pct"] - result_b["roi_3y_pct"])
    if roi_diff > 3:
        better_roi = max(result_a["roi_3y_pct"], result_b["roi_3y_pct"])
        reasons.append(f"Higher 3-year ROI ({format_pct(better_roi)})")
    
    risk_diff = abs(result_a["risk_score"] - result_b["risk_score"])
    if risk_diff > 5:
        reasons.append("Lower risk profile")
    
    if winner_prop.get("confidence") == "High" and ranked.iloc[1].get("confidence") != "High":
        reasons.append("Higher data confidence")
    
    reason_text = " · ".join(reasons) if reasons else "Marginally better overall combination"
    
    st.markdown(
        f"""
        <div style="background: {winner_color}10;
                    border: 2px solid {winner_color};
                    border-radius: 16px;
                    padding: 1.5rem 2rem;
                    margin: 1.5rem 0;
                    text-align: center;">
            <div style="font-size: 0.7rem; font-weight: 700; 
                        color: {winner_color}; text-transform: uppercase;
                        letter-spacing: 0.1em;">
                Verdict
            </div>
            <div style="font-size: 1.5rem; color: {COLORS['text_primary']};
                        font-weight: 700; margin-top: 0.5rem;">
                {verdict_text}
            </div>
            <div style="color: {COLORS['text_secondary']}; font-size: 0.95rem;
                        margin-top: 0.5rem;">
                {sub_text}
            </div>
            <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;
                        margin-top: 1rem; padding-top: 1rem;
                        border-top: 1px solid {winner_color}33; line-height: 1.5;">
                {reason_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# FORECAST CHART (already works, keep as-is but update colors)
# ════════════════════════════════════════════════════════════════════════════
def render_forecast_comparison(result_a: dict, result_b: dict,
                                label_a: str, label_b: str):
    section_header("5-Year Forecast", "Price trajectory comparison")
    
    years = [0, 1, 3, 5]
    prices_a = [
        result_a["listed_price"],
        result_a.get("future_price_1y", result_a["listed_price"] * 1.07),
        result_a.get("future_price_3y", result_a["listed_price"] * 1.23),
        result_a.get("future_price_5y", result_a["listed_price"] * 1.41),
    ]
    prices_b = [
        result_b["listed_price"],
        result_b.get("future_price_1y", result_b["listed_price"] * 1.07),
        result_b.get("future_price_3y", result_b["listed_price"] * 1.23),
        result_b.get("future_price_5y", result_b["listed_price"] * 1.41),
    ]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=prices_a, mode="lines+markers", name=label_a,
        line=dict(color=COLOR_A, width=3),
        marker=dict(size=10),
        hovertemplate=f"<b>{label_a}</b><br>Year %{{x}}<br>₹%{{y:,.0f}}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=prices_b, mode="lines+markers", name=label_b,
        line=dict(color=COLOR_B, width=3, dash="dash"),
        marker=dict(size=10),
        hovertemplate=f"<b>{label_b}</b><br>Year %{{x}}<br>₹%{{y:,.0f}}<extra></extra>",
    ))
    fig.update_layout(
        title="Price Trajectory",
        xaxis_title="Year",
        yaxis_title="Price (₹)",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(apply_theme(fig), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ════════════════════════════════════════════════════════════════════════════
col_a, col_b = st.columns(2)

with col_a:
    mode_a, data_a = property_input("Property A", "comp_a", default_city_idx=0)

with col_b:
    mode_b, data_b = property_input("Property B", "comp_b", default_city_idx=1)

divider()

btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
with btn_col2:
    compare_btn = st.button(
        "Compare Properties",
        use_container_width=True,
        key="compare_btn",
    )

# ── Analysis ──────────────────────────────────────────────────────────────
if compare_btn:
    if data_a is None or data_b is None:
        st.warning("Please fully specify both properties before comparing.")
    else:
        with st.spinner("Running comparison analysis..."):
            try:
                result_a = resolve_property(mode_a, data_a)
                result_b = resolve_property(mode_b, data_b)
                
                divider()
                
                # Headers
                hcol_a, hcol_b = st.columns(2)
                with hcol_a:
                    render_property_header("Property A", result_a, COLOR_A)
                with hcol_b:
                    render_property_header("Property B", result_b, COLOR_B)
                
                # Verdict
                render_verdict(result_a, result_b, "Property A", "Property B")
                
                # Detailed comparison
                section_header("Detailed Comparison", "Metric-by-metric breakdown")
                
                # Price metrics (numerical, with thresholds)
                comparison_row(
                    "Listed Price",
                    format_inr(result_a["listed_price"]),
                    format_inr(result_b["listed_price"]),
                    raw_a=result_a["listed_price"],
                    raw_b=result_b["listed_price"],
                    lower_better=True,
                    threshold_pct=10,
                )
                
                comparison_row_text(
                    "Predicted Price",
                    format_inr(result_a["predicted_price"]),
                    format_inr(result_b["predicted_price"]),
                )
                
                ppsf_a = result_a["listed_price"] / result_a["area_sqft"]
                ppsf_b = result_b["listed_price"] / result_b["area_sqft"]
                comparison_row(
                    "Price per Sqft",
                    f"₹{ppsf_a:,.0f}",
                    f"₹{ppsf_b:,.0f}",
                    raw_a=ppsf_a, raw_b=ppsf_b,
                    lower_better=True,
                    threshold_pct=10,
                )
                
                # Valuation — text only (categorical)
                comparison_row_text(
                    "Valuation",
                    str(result_a["valuation"]),
                    str(result_b["valuation"]),
                )
                
                # Price gap — numerical
                comparison_row(
                    "Price Gap vs Predicted",
                    format_pct(result_a["price_gap_pct"], signed=True),
                    format_pct(result_b["price_gap_pct"], signed=True),
                    raw_a=result_a["price_gap_pct"],
                    raw_b=result_b["price_gap_pct"],
                    lower_better=True,
                    threshold_pct=5,
                )
                
                # Risk — text only when category matches, numerical winner via score
                comparison_row_text(
                    "Risk Level",
                    str(result_a["risk_category"]),
                    str(result_b["risk_category"]),
                )
                
                comparison_row(
                    "Risk Score",
                    f"{result_a['risk_score']:.0f}/100",
                    f"{result_b['risk_score']:.0f}/100",
                    raw_a=result_a["risk_score"],
                    raw_b=result_b["risk_score"],
                    lower_better=True,
                    threshold_pct=10,
                )
                
                # ROI — numerical
                comparison_row(
                    "3-Year ROI",
                    format_pct(result_a["roi_3y_pct"]),
                    format_pct(result_b["roi_3y_pct"]),
                    raw_a=result_a["roi_3y_pct"],
                    raw_b=result_b["roi_3y_pct"],
                    lower_better=False,
                    threshold_pct=5,
                )
                
                # 5Y forecast
                comparison_row(
                    "5-Year Forecast",
                    format_inr(result_a.get("future_price_5y", 0)),
                    format_inr(result_b.get("future_price_5y", 0)),
                    raw_a=result_a.get("future_price_5y", 0),
                    raw_b=result_b.get("future_price_5y", 0),
                    lower_better=False,
                    threshold_pct=10,
                )
                
                # Confidence — text
                comparison_row_text(
                    "Confidence",
                    result_a["confidence"],
                    result_b["confidence"],
                )
                
                # Recommendation — text
                comparison_row_text(
                    "Recommendation",
                    str(result_a.get("recommendation", "HOLD")),
                    str(result_b.get("recommendation", "HOLD")),
                )
                
                # Forecast chart
                render_forecast_comparison(
                    result_a, result_b,
                    "Property A", "Property B",
                )
                
                # Explanation
                with st.expander("How the Verdict is Calculated"):
                    st.markdown(
                        """
                        The verdict is based on a composite **Investment Score**:
                        
                        - **Valuation (40%)** — How much below the model's estimated price the property is listed
                        - **3-Year ROI (35%)** — Expected total return from appreciation + rental income
                        - **Risk (25%)** — Inverted city-level risk score
                        
                        **"Better" tags** appear only when the difference is meaningful 
                        (more than 5-10% depending on the metric). Equal or near-equal 
                        values get no winner badge.
                        
                        **Categorical fields** (Risk Level, Valuation, Recommendation) don't 
                        show winner badges — the underlying numerical metrics do.
                        """
                    )
            
            except Exception as e:
                st.error(f"Comparison failed: {e}")
                st.exception(e)
else:
    st.info("Select or enter two properties above and click **Compare Properties**.")