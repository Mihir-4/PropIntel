"""
Price Prediction Page
─────────────────────
3 tabs:
  1. Real Properties — browse + analyze existing listings
  2. Custom Property — predict for user-entered specs
  3. Bulk CSV       — upload CSV and download analyzed results
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np

from app.theme import inject_css, COLORS
from app.utils.constants import (
    CITIES, BHK_OPTIONS, AMENITY_OPTIONS,
)
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
    load_model, load_preprocessor, get_localities_for_city,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card,
    apply_theme, forecast_chart,
    property_filter_inline, apply_filters, render_property_table,
)
from app.services import (
    predict_existing_property, predict_custom_property, predict_bulk,
)


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Price Prediction", layout="wide")
inject_css(st)


# ── Cached Resources ──────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()
model        = load_model()
preprocessor = load_preprocessor()


# ── Page Header ───────────────────────────────────────────────────────────
st.title("Price Prediction")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem;'>"
    f"AI-powered property valuation with risk, ROI, and investment recommendation."
    f"</p>",
    unsafe_allow_html=True,
)

divider()


# ════════════════════════════════════════════════════════════════════════════
# SHARED RENDERING HELPER
# ════════════════════════════════════════════════════════════════════════════
def render_analysis_panel(result: dict, show_recommendation: bool = True):
    """
    Renders the full analysis panel for a single property.
    
    show_recommendation=True  → Real property (has actual listed_price)
    show_recommendation=False → Custom property (predicted_price is the only price)
    """
    listed       = result.get("listed_price", 0)
    predicted    = result.get("predicted_price", 0)
    gap_pct      = result.get("price_gap_pct", 0)
    valuation    = result.get("valuation", "—")
    risk_cat     = str(result.get("risk_category", "—"))
    risk_score   = result.get("risk_score", 0)
    roi_3y       = result.get("roi_3y_pct", 0)
    roi_cat      = str(result.get("roi_category", "—"))
    confidence   = result.get("confidence", "—")
    area_sqft    = result.get("area_sqft", 1)
    
    # ── Top metrics ────────────────────────────────────────────────────────
    if show_recommendation:
        # Real property — 4 metrics including Listed vs Predicted comparison
        section_header("Valuation Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Listed Price", format_inr(listed))
        
        with col2:
            delta_text = format_pct(gap_pct, signed=True) if gap_pct else None
            st.metric(
                "Predicted Price",
                format_inr(predicted),
                delta=delta_text,
                delta_color="inverse",
            )
        
        with col3:
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Valuation</div>
                    <div data-testid="stMetricValue" style="font-size: 1.5rem !important;">
                        {valuation}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        
        with col4:
            conf_color = {
                "High":   COLORS["success"],
                "Medium": COLORS["warning"],
                "Low":    COLORS["danger"],
            }.get(confidence, COLORS["warning"])
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Model Confidence</div>
                    <div data-testid="stMetricValue" 
                         style="font-size: 1.5rem !important; color: {conf_color} !important;">
                        {confidence}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
    else:
        # Custom property — hero prediction card + supporting metrics
        section_header("Predicted Valuation")
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown(
                f"""
                <div data-testid="stMetric" 
                     style="background: {COLORS['primary_light']} !important;
                            border-color: {COLORS['primary']} !important;">
                    <div data-testid="stMetricLabel" 
                         style="color: {COLORS['primary_dark']} !important;">
                        AI Predicted Value
                    </div>
                    <div data-testid="stMetricValue" 
                         style="font-size: 2.5rem !important; 
                                color: {COLORS['primary_dark']} !important;">
                        {format_inr(predicted)}
                    </div>
                    <div style="color: {COLORS['text_secondary']}; font-size: 0.85rem; 
                                margin-top: 0.5rem;">
                        ₹{predicted/area_sqft:,.0f}/sqft
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        
        with col2:
            conf_color = {
                "High":   COLORS["success"],
                "Medium": COLORS["warning"],
                "Low":    COLORS["danger"],
            }.get(confidence, COLORS["warning"])
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Confidence</div>
                    <div data-testid="stMetricValue" 
                         style="font-size: 1.5rem !important; 
                                color: {conf_color} !important;">
                        {confidence}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        
        with col3:
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Area</div>
                    <div data-testid="stMetricValue" style="font-size: 1.5rem !important;">
                        {format_area(area_sqft)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
    # ── Investment Snapshot ────────────────────────────────────────────────
    section_header("Investment Snapshot")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        risk_color = {
            "Low":    COLORS["success"],
            "Medium": COLORS["warning"],
            "High":   COLORS["danger"],
        }.get(risk_cat, COLORS["warning"])
        st.markdown(
            f"""
            <div data-testid="stMetric">
                <div data-testid="stMetricLabel">Risk Level</div>
                <div data-testid="stMetricValue" 
                     style="font-size: 1.5rem !important; color: {risk_color} !important;">
                    {risk_cat}
                </div>
                <div style="color: {COLORS['text_muted']}; font-size: 0.75rem; 
                            margin-top: 0.25rem;">
                    Score: {risk_score:.0f}/100
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    with col2:
        st.metric(
            "3-Year ROI",
            format_pct(roi_3y),
            delta=f"{roi_cat}",
            delta_color="off",
        )
    
    with col3:
        if show_recommendation and "recommendation" in result:
            # Real property — show BUY/HOLD/SELL
            rec = result["recommendation"]
            rec_color = {
                "BUY":  COLORS["success"],
                "HOLD": COLORS["warning"],
                "SELL": COLORS["danger"],
            }.get(rec, COLORS["warning"])
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Recommendation</div>
                    <div data-testid="stMetricValue" 
                         style="font-size: 1.875rem !important; color: {rec_color} !important;">
                        {rec}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # Custom property — show investment outlook instead
            outlook_color = {
                "High":   COLORS["success"],
                "Medium": COLORS["warning"],
                "Low":    COLORS["danger"],
            }.get(roi_cat, COLORS["warning"])
            st.markdown(
                f"""
                <div data-testid="stMetric">
                    <div data-testid="stMetricLabel">Investment Outlook</div>
                    <div data-testid="stMetricValue" 
                         style="font-size: 1.5rem !important; color: {outlook_color} !important;">
                        {roi_cat} ROI
                    </div>
                    <div style="color: {COLORS['text_muted']}; font-size: 0.75rem; 
                                margin-top: 0.25rem;">
                        {risk_cat} risk profile
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
    # ── Reasoning (only for real properties with recommendations) ──────────
    if show_recommendation and "recommendation_reason" in result:
        st.markdown(
            f"""
            <div class="info-card" style="margin-top: 1rem;">
                <div class="info-card-title">Why This Recommendation</div>
                <p style="color: {COLORS['text_primary']}; font-size: 0.95rem; 
                   margin-top: 0.5rem;">
                    {result['recommendation_reason']}
                </p>
                <p style="color: {COLORS['text_muted']}; font-size: 0.8rem; 
                   margin-top: 0.5rem;">
                    {result.get('confidence_reason', '')}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    # For custom property, show confidence reasoning instead
    if not show_recommendation and "confidence_reason" in result:
        st.markdown(
            f"""
            <div class="info-card" style="margin-top: 1rem;">
                <div class="info-card-title">Confidence Assessment</div>
                <p style="color: {COLORS['text_primary']}; font-size: 0.95rem; 
                   margin-top: 0.5rem;">
                    {result.get('confidence_reason', '')}
                </p>
                <p style="color: {COLORS['text_muted']}; font-size: 0.8rem; 
                   margin-top: 0.5rem;">
                    Note: This is a forecasted valuation. Actual market price may vary 
                    based on factors not captured in the model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    # ── Forecast ───────────────────────────────────────────────────────────
    section_header("Future Price Forecast")
    
    base_price = predicted if predicted > 0 else listed
    years = [0, 1, 3, 5]
    prices = [
        base_price,
        result.get("future_price_1y", base_price * 1.07),
        result.get("future_price_3y", base_price * 1.23),
        result.get("future_price_5y", base_price * 1.41),
    ]
    
    fcol1, fcol2 = st.columns([2, 1])
    
    with fcol1:
        fig = forecast_chart(years, prices, current_price=base_price)
        st.plotly_chart(fig, use_container_width=True)
    
    with fcol2:
        st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
        info_card(
            "Year 1 Forecast",
            format_inr(prices[1]),
            f"+{((prices[1]/base_price - 1) * 100):.1f}% vs today",
        )
        info_card(
            "Year 3 Forecast",
            format_inr(prices[2]),
            f"+{((prices[2]/base_price - 1) * 100):.1f}% vs today",
        )
        info_card(
            "Year 5 Forecast",
            format_inr(prices[3]),
            f"+{((prices[3]/base_price - 1) * 100):.1f}% vs today",
        )


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "Real Properties",
    "Custom Property",
    "Bulk CSV Analysis",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1: REAL PROPERTIES
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']};'>"
        f"Browse real listings from our 35,000-property database. "
        f"Filter below, then click any row to analyze."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # Inline filters (in main content area)
    filters = property_filter_inline(key_prefix="real")
    filtered = apply_filters(df_all, filters)
    
    # Result count
    st.markdown(
        f"<p style='color: {COLORS['text_muted']}; font-size: 0.875rem;'>"
        f"Showing <b style='color: {COLORS['text_primary']}'>{len(filtered):,}</b> "
        f"properties matching your filters."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # Property table
    selected_idx = render_property_table(filtered, key="real_table")
    
    if selected_idx is not None:
        divider()
        
        property_row = filtered.iloc[selected_idx]
        
        # Property identity header
        st.markdown(
            f"""
            <div style="background: {COLORS['primary_light']}; 
                        border-left: 4px solid {COLORS['primary']};
                        padding: 1rem 1.25rem; border-radius: 8px;
                        margin-bottom: 1rem;">
                <div style="font-size: 0.75rem; color: {COLORS['primary_dark']}; 
                            font-weight: 600; text-transform: uppercase;
                            letter-spacing: 0.05em;">
                    Selected Property
                </div>
                <div style="font-size: 1.25rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    {property_row['locality']}, {property_row['city']}
                </div>
                <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                    {int(property_row['bhk'])} BHK · {format_area(property_row['area_sqft'])} · 
                    {format_inr(property_row['listed_price'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        with st.spinner("Running full analysis..."):
            try:
                result = predict_existing_property(property_row, model, preprocessor)
                render_analysis_panel(result, show_recommendation=True)
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.exception(e)
    else:
        st.info("Click any row above to see the full analysis.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: CUSTOM PROPERTY
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']};'>"
        f"Enter property specifications manually to get a custom AI valuation. "
        f"Useful when you're considering building or buying a property that doesn't "
        f"have an existing listing."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    with st.form("custom_property_form"):
        st.markdown("### Property Details")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            city = st.selectbox("City", CITIES, key="custom_city")
        
        with col2:
            localities = get_localities_for_city(city)
            locality = st.selectbox(
                "Locality",
                localities,
                key="custom_locality",
                help="Choose from known localities to get accurate predictions",
            )
        
        with col3:
            bhk = st.selectbox("BHK", BHK_OPTIONS, index=1, key="custom_bhk")
        
        col1, col2 = st.columns(2)
        with col1:
            area_sqft = st.number_input(
                "Area (sqft)",
                min_value=200, max_value=15000, value=1200, step=50,
                key="custom_area",
            )
        with col2:
            st.markdown("<div style='margin-top: 1.75rem;'></div>", unsafe_allow_html=True)
            parking = st.checkbox("Parking Available", value=True, key="custom_parking")
        
        st.markdown("### Amenities")
        st.markdown(
            f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem; "
            f"margin-top: -0.5rem;'>"
            f"Select all that apply. More amenities typically increase valuation."
            f"</p>",
            unsafe_allow_html=True,
        )
        
        amen_cols = st.columns(5)
        amenity_values = {}
        for i, (key, label) in enumerate(AMENITY_OPTIONS):
            with amen_cols[i % 5]:
                amenity_values[key] = st.checkbox(label, key=f"custom_{key}")
        
        submitted = st.form_submit_button("Predict & Analyze", use_container_width=False)
    
    if submitted:
        inputs = {
            "city": city,
            "locality": locality,
            "bhk": float(bhk),
            "area_sqft": float(area_sqft),
            "parking": parking,
            **amenity_values,
        }
        
        with st.spinner("Predicting..."):
            try:
                result = predict_custom_property(
                    inputs, market_stats, loc_stats, model, preprocessor,
                )
                
                divider()
                
                # Property identity header
                st.markdown(
                    f"""
                    <div style="background: {COLORS['primary_light']}; 
                                border-left: 4px solid {COLORS['primary']};
                                padding: 1rem 1.25rem; border-radius: 8px;
                                margin-bottom: 1rem;">
                        <div style="font-size: 0.75rem; color: {COLORS['primary_dark']}; 
                                    font-weight: 600; text-transform: uppercase;
                                    letter-spacing: 0.05em;">
                            Custom Property Analysis
                        </div>
                        <div style="font-size: 1.25rem; font-weight: 700; 
                                    color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                            {locality}, {city}
                        </div>
                        <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                            {bhk} BHK · {format_area(area_sqft)} · 
                            {sum(amenity_values.values())} amenities selected
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                
                render_analysis_panel(result, show_recommendation=False)
                
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.exception(e)
    else:
        st.info("Fill in the form above and click **Predict & Analyze** to begin.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 3: BULK CSV ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']};'>"
        f"Upload a CSV of properties to get bulk predictions, risk scores, "
        f"and investment recommendations. Useful for portfolio analysis or "
        f"comparing many listings at once."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # Required columns info
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">Required CSV Columns</div>
            <p style="color: {COLORS['text_secondary']}; font-size: 0.875rem; 
               margin-top: 0.5rem; line-height: 1.6;">
                <b>Required:</b> city, locality, bhk, area_sqft, listed_price<br>
                <b>Optional:</b> parking, amen_gymnasium, amen_swimming_pool, 
                amen_clubhouse, amen_24x7_security, amen_lift_available, 
                amen_power_backup, amen_landscaped_gardens, amen_shopping_mall, 
                amen_hospital, amen_school
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Sample template
    sample_df = pd.DataFrame({
        "city": ["Mumbai", "Bangalore", "Delhi"],
        "locality": ["Andheri West", "Whitefield", "Vasant Kunj"],
        "bhk": [2, 3, 4],
        "area_sqft": [950, 1400, 2200],
        "listed_price": [15000000, 12000000, 38000000],
        "parking": [True, True, True],
        "amen_gymnasium": [True, True, False],
        "amen_swimming_pool": [True, False, True],
        "amen_clubhouse": [False, True, True],
        "amen_24x7_security": [True, True, True],
        "amen_lift_available": [True, True, True],
        "amen_power_backup": [True, True, True],
        "amen_landscaped_gardens": [False, True, True],
        "amen_shopping_mall": [False, False, True],
        "amen_hospital": [True, True, True],
        "amen_school": [True, True, True],
    })
    
    csv_template = sample_df.to_csv(index=False).encode("utf-8")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.download_button(
            "Download Sample CSV",
            data=csv_template,
            file_name="sample_properties.csv",
            mime="text/csv",
        )
    
    uploaded = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        key="bulk_upload",
    )
    
    if uploaded is not None:
        try:
            user_df = pd.read_csv(uploaded)
            
            st.markdown(
                f"<p style='color: {COLORS['text_secondary']}; font-size: 0.875rem;'>"
                f"Loaded <b style='color: {COLORS['text_primary']}'>{len(user_df):,}</b> "
                f"rows from <b>{uploaded.name}</b>"
                f"</p>",
                unsafe_allow_html=True,
            )
            
            with st.expander("Preview Uploaded Data"):
                st.dataframe(user_df.head(10), use_container_width=True, hide_index=True)
            
            # Validate
            required_cols = {"city", "locality", "bhk", "area_sqft", "listed_price"}
            missing = required_cols - set(user_df.columns)
            
            if missing:
                st.error(f"Missing required columns: {', '.join(sorted(missing))}")
            else:
                if st.button("Run Bulk Analysis", use_container_width=False):
                    with st.spinner(f"Analyzing {len(user_df)} properties..."):
                        try:
                            # Merge market stats
                            enriched = user_df.merge(market_stats, on="city", how="left")
                            
                            # Compute derived features
                            enriched["price_per_sqft"] = (
                                enriched["listed_price"] / enriched["area_sqft"]
                            ).round(2)
                            enriched["area_per_bhk"] = (
                                enriched["area_sqft"] / enriched["bhk"]
                            ).round(1)
                            
                            # Merge locality stats
                            enriched = enriched.merge(
                                loc_stats[["city", "locality", "listings"]].rename(
                                    columns={"listings": "listing_density"}
                                ),
                                on=["city", "locality"], how="left",
                            )
                            enriched["listing_density"] = enriched["listing_density"].fillna(5)
                            
                            # Locality price rank
                            city_locs = loc_stats.copy()
                            city_locs["locality_price_pct_rank"] = (
                                city_locs.groupby("city")["median_price_per_sqft"]
                                .rank(pct=True).round(3)
                            )
                            enriched = enriched.merge(
                                city_locs[["city", "locality", "locality_price_pct_rank"]],
                                on=["city", "locality"], how="left",
                            )
                            enriched["locality_price_pct_rank"] = enriched[
                                "locality_price_pct_rank"
                            ].fillna(0.5)
                            
                            # Amenity score
                            amen_cols_present = [
                                c for c in enriched.columns if c.startswith("amen_")
                            ]
                            if amen_cols_present:
                                enriched["amenity_score"] = (
                                    enriched[amen_cols_present].sum(axis=1) /
                                    len(amen_cols_present) * 100
                                ).round(1)
                            else:
                                enriched["amenity_score"] = 50.0
                            
                            # Categorical bins
                            enriched["area_category"] = pd.cut(
                                enriched["area_sqft"],
                                bins=[0, 700, 1200, 2000, float("inf")],
                                labels=["Small", "Medium", "Large", "XLarge"],
                            )
                            enriched["bhk_category"] = enriched["bhk"].apply(
                                lambda b: "Compact" if b <= 2 else
                                          "Family"  if b == 3 else
                                          "Large"   if b == 4 else
                                          "Luxury"
                            )
                            enriched["prime_location_flag"] = (
                                enriched["locality_price_pct_rank"] >= 0.80
                            )
                            
                            # Fill missing amenity flags as False
                            all_amen_cols = [k for k, _ in AMENITY_OPTIONS]
                            for col in all_amen_cols:
                                if col not in enriched.columns:
                                    enriched[col] = False
                            if "parking" not in enriched.columns:
                                enriched["parking"] = False
                            
                            # Run bulk pipeline
                            result_df = predict_bulk(enriched, model, preprocessor)
                            
                            st.success(f"Analysis complete for {len(result_df)} properties.")
                            
                            # Summary metrics
                            st.markdown("### Summary")
                            scol1, scol2, scol3, scol4 = st.columns(4)
                            with scol1:
                                buy_count = (result_df["recommendation"] == "BUY").sum()
                                st.metric("BUY Recommendations", buy_count)
                            with scol2:
                                hold_count = (result_df["recommendation"] == "HOLD").sum()
                                st.metric("HOLD Recommendations", hold_count)
                            with scol3:
                                sell_count = (result_df["recommendation"] == "SELL").sum()
                                st.metric("SELL Recommendations", sell_count)
                            with scol4:
                                avg_roi = result_df["roi_3y_pct"].mean()
                                st.metric("Avg 3Y ROI", format_pct(avg_roi))
                            
                            # Results table
                            st.markdown("### Detailed Results")
                            display_df = result_df[[
                                "city", "locality", "bhk", "area_sqft",
                                "listed_price", "predicted_price", "price_gap_pct",
                                "valuation", "risk_category", "roi_3y_pct",
                                "confidence", "recommendation",
                            ]].copy()
                            
                            display_df.columns = [
                                "City", "Locality", "BHK", "Area",
                                "Listed", "Predicted", "Gap %",
                                "Valuation", "Risk", "ROI 3Y %",
                                "Confidence", "Recommendation",
                            ]
                            
                            st.dataframe(
                                display_df,
                                use_container_width=True,
                                hide_index=True,
                                height=400,
                            )
                            
                            # Download
                            csv_out = result_df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "Download Full Results (CSV)",
                                data=csv_out,
                                file_name="analyzed_properties.csv",
                                mime="text/csv",
                            )
                            
                        except Exception as e:
                            st.error(f"Bulk analysis failed: {e}")
                            st.exception(e)
        
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
    else:
        st.info("Upload a CSV file above to begin bulk analysis.")