"""
Explainable AI Page
───────────────────
Shows how the ML model makes decisions using SHAP values.

Three sections:
  1. Model Performance Summary  — which model, key metrics, why it was chosen
  2. Global Explainability      — what features matter most across all predictions
  3. Local Explainability       — pick a property and see why it got its prediction
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import shap

from app.theme import inject_css, COLORS
from app.utils.constants import SHAP_FIGURES_DIR
from app.utils.loaders import (
    load_properties, load_model, load_preprocessor,
    load_model_metrics, load_shap_data,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card, apply_theme,
    property_filter_inline, apply_filters, render_property_table,
)
from app.services import predict_existing_property

from src.ml.data_preparation import prepare_features_and_target


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Explainable AI", layout="wide")
inject_css(st)


# ── Helper ─────────────────────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
model        = load_model()
preprocessor = load_preprocessor()
shap_data    = load_shap_data()
metrics_data = load_model_metrics()


# ── Header ────────────────────────────────────────────────────────────────
st.title("Explainable AI")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem; "
    f"margin-bottom: 1.5rem;'>"
    f"Understand how the model makes predictions. See which features drive prices "
    f"globally and dive into individual property explanations."
    f"</p>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1: MODEL PERFORMANCE SUMMARY
# ════════════════════════════════════════════════════════════════════════════
section_header(
    "Production Model",
    "Why CatBoost was selected over 4 other algorithms",
)

# Find CatBoost in results
catboost_metrics = next(
    (r for r in metrics_data["results"] if r["name"] == "catboost"),
    None,
)

if catboost_metrics:
    m = catboost_metrics["metrics"]
    
    # Hero card
    st.markdown(
        f"""
        <div style="background: {COLORS['primary_light']};
                    border: 2px solid {COLORS['primary']};
                    border-radius: 16px; padding: 1.5rem 2rem;
                    margin: 1rem 0;">
            <div style="display: flex; justify-content: space-between; 
                        align-items: center; flex-wrap: wrap; gap: 1rem;">
                <div>
                    <div style="font-size: 0.7rem; font-weight: 700;
                                color: {COLORS['primary_dark']}; text-transform: uppercase;
                                letter-spacing: 0.1em;">
                        Production Model
                    </div>
                    <div style="font-size: 2rem; font-weight: 800; 
                                color: {COLORS['primary_dark']}; margin-top: 0.25rem;
                                letter-spacing: -0.02em;">
                        CatBoost
                    </div>
                    <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                        Gradient boosting on decision trees · Native categorical support
                    </div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">
                        Trained on
                    </div>
                    <div style="font-size: 1.5rem; font-weight: 700; 
                                color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                        27,961 properties
                    </div>
                    <div style="color: {COLORS['text_secondary']}; font-size: 0.85rem;">
                        46 features after preprocessing
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Key metrics
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("R² Score", f"{m['R2']:.3f}")
    with mc2:
        st.metric("MAE", f"₹{m['MAE']/1e5:.1f}L")
    with mc3:
        st.metric("RMSE", f"₹{m['RMSE']/1e5:.1f}L")
    with mc4:
        st.metric("MAPE", f"{m['MAPE_pct']:.1f}%")

# Model comparison table — as cards, not Excel
section_header(
    "Model Comparison",
    "5 algorithms were trained and evaluated. CatBoost won.",
)

sorted_results = sorted(
    metrics_data["results"],
    key=lambda r: -r["metrics"]["R2"],
)

for rank, result in enumerate(sorted_results, start=1):
    m = result["metrics"]
    name = result["name"].replace("_", " ").title()
    is_best = rank == 1
    
    border_color = COLORS["primary"] if is_best else COLORS["border"]
    bg_color = COLORS["primary_light"] if is_best else COLORS["bg"]
    badge_html = ""
    if is_best:
        badge_html = (
            f'<span style="background: {COLORS["primary"]}; color: white; '
            f'font-size: 0.65rem; font-weight: 700; padding: 0.25rem 0.6rem; '
            f'border-radius: 4px; margin-left: 0.5rem; text-transform: uppercase; '
            f'letter-spacing: 0.05em;">SELECTED</span>'
        )
    
    st.markdown(
        f"""
        <div style="background: {bg_color};
                    border: {('2px' if is_best else '1px')} solid {border_color};
                    border-radius: 12px; padding: 1rem 1.5rem;
                    margin-bottom: 0.5rem;
                    display: grid;
                    grid-template-columns: 0.5fr 2fr 1fr 1fr 1fr 1fr;
                    gap: 1rem; align-items: center;">
            <div style="font-size: 1.5rem; font-weight: 800; 
                        color: {COLORS['primary'] if is_best else COLORS['text_muted']};
                        text-align: center;">
                #{rank}
            </div>
            <div>
                <div style="font-size: 1.05rem; font-weight: 700; 
                            color: {COLORS['text_primary']};">
                    {name}{badge_html}
                </div>
                <div style="font-size: 0.75rem; color: {COLORS['text_muted']};">
                    Trained in {result['train_time_sec']:.1f}s
                </div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                            text-transform: uppercase; letter-spacing: 0.05em;
                            font-weight: 600;">R²</div>
                <div style="font-size: 1rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    {m['R2']:.3f}
                </div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                            text-transform: uppercase; letter-spacing: 0.05em;
                            font-weight: 600;">MAE</div>
                <div style="font-size: 1rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    ₹{m['MAE']/1e5:.1f}L
                </div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                            text-transform: uppercase; letter-spacing: 0.05em;
                            font-weight: 600;">RMSE</div>
                <div style="font-size: 1rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    ₹{m['RMSE']/1e5:.1f}L
                </div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                            text-transform: uppercase; letter-spacing: 0.05em;
                            font-weight: 600;">MAPE</div>
                <div style="font-size: 1rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    {m['MAPE_pct']:.1f}%
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Why CatBoost explanation
st.markdown(
    f"""
    <div style="background: {COLORS['bg_secondary']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px; padding: 1.25rem 1.5rem;
                margin-top: 1rem;">
        <div style="font-size: 0.75rem; font-weight: 700;
                    color: {COLORS['text_muted']}; text-transform: uppercase;
                    letter-spacing: 0.05em; margin-bottom: 0.5rem;">
            Why CatBoost Was Selected
        </div>
        <div style="color: {COLORS['text_primary']}; font-size: 0.95rem;
                    line-height: 1.6;">
            CatBoost achieved the highest R² (0.316) and competitive MAPE (42.4%) among 
            all 5 algorithms. Its built-in handling of categorical features and resistance 
            to overfitting on noisy data makes it well-suited for real estate price prediction, 
            where intrinsic noise is high (median locality CV ≈ 0.65).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

divider()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2: GLOBAL EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════════
section_header(
    "Global Feature Importance",
    "Which features drive price predictions across the entire dataset",
)

# Load global importance JSON
global_json_path = SHAP_FIGURES_DIR / "global_importance.json"
if global_json_path.exists():
    with open(global_json_path) as f:
        global_data = json.load(f)
    
    labels = global_data["label"][:15]
    importances = global_data["importance"][:15]
    
    # Reverse for top-to-bottom display
    labels = labels[::-1]
    importances = importances[::-1]
    
    fig_global = go.Figure(go.Bar(
        x=importances,
        y=labels,
        orientation="h",
        marker_color=COLORS["primary"],
        text=[f"{v:.3f}" for v in importances],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>SHAP impact: %{x:.4f}<extra></extra>",
    ))
    fig_global.update_layout(
        title="Top 15 Features by Mean |SHAP value|",
        xaxis_title="Mean |SHAP value| (impact on log price)",
        yaxis_title="",
        height=500,
        margin=dict(l=200, t=60, b=50, r=80),
    )
    st.plotly_chart(apply_theme(fig_global), use_container_width=True)
else:
    st.warning("Global SHAP data not found. Run `python -m src.ml.shap_analysis` first.")


# ── Interpretation card ────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="background: {COLORS['bg_secondary']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px; padding: 1.25rem 1.5rem;
                margin-top: 1rem;">
        <div style="font-size: 0.75rem; font-weight: 700;
                    color: {COLORS['text_muted']}; text-transform: uppercase;
                    letter-spacing: 0.05em; margin-bottom: 0.5rem;">
            How to Read This Chart
        </div>
        <div style="color: {COLORS['text_primary']}; font-size: 0.95rem;
                    line-height: 1.6;">
            SHAP (SHapley Additive exPlanations) measures how much each feature 
            shifts the model's prediction. Higher bars = features the model relies on most. 
            <b>Locality Price Rank</b> being #1 confirms that the locality engineering work 
            was the most valuable contribution to the model.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── SHAP Beeswarm (saved image) ────────────────────────────────────────────
section_header(
    "Feature Impact Distribution (Beeswarm)",
    "How feature values affect predictions across many properties",
)

beeswarm_path = SHAP_FIGURES_DIR / "beeswarm.png"
if beeswarm_path.exists():
    col1, col2 = st.columns([3, 1])
    with col1:
        st.image(str(beeswarm_path), use_column_width=True)
    with col2:
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div style="background: {COLORS['bg_secondary']};
                        border: 1px solid {COLORS['border']};
                        border-radius: 12px; padding: 1rem 1.25rem;">
                <div style="font-size: 0.75rem; font-weight: 700;
                            color: {COLORS['text_muted']}; text-transform: uppercase;
                            letter-spacing: 0.05em; margin-bottom: 0.5rem;">
                    Reading the Beeswarm
                </div>
                <div style="color: {COLORS['text_primary']}; font-size: 0.85rem;
                            line-height: 1.5;">
                    Each dot is a property. <b style="color: {COLORS['danger']}">Red</b> = high feature 
                    value, <b style="color: {COLORS['primary']}">blue</b> = low. 
                    <br><br>
                    Dots on the right push price <b>up</b>. Dots on the left push it <b>down</b>.
                    <br><br>
                    Example: For <b>Area</b>, red dots are on the right — bigger area = higher price (as expected).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.warning("Beeswarm plot not found.")

divider()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3: LOCAL EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════════
section_header(
    "Local Explanation — Pick a Property",
    "See exactly why the model predicted a specific price for a property",
)

st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; margin-bottom: 1rem;'>"
    f"Filter and select a property to see its personalized SHAP waterfall — "
    f"showing which factors pushed the prediction up or down."
    f"</p>",
    unsafe_allow_html=True,
)

# Filter + select property
filters = property_filter_inline(key_prefix="shap_local")
filtered = apply_filters(df_all, filters)

st.markdown(
    f"<p style='color: {COLORS['text_muted']}; font-size: 0.875rem; "
    f"margin-top: 1.5rem;'>"
    f"<b style='color: {COLORS['text_primary']}'>{len(filtered):,}</b> "
    f"properties match. Click a row to see its SHAP breakdown."
    f"</p>",
    unsafe_allow_html=True,
)

selected_idx = render_property_table(filtered, key="shap_local_table")

if selected_idx is not None:
    divider()
    
    prop = filtered.iloc[selected_idx]
    
    # Property identity
    st.markdown(
        f"""
        <div style="background: {COLORS['primary_light']}; 
                    border-left: 4px solid {COLORS['primary']};
                    padding: 1rem 1.25rem; border-radius: 8px;
                    margin-bottom: 1.5rem;">
            <div style="font-size: 0.75rem; color: {COLORS['primary_dark']}; 
                        font-weight: 600; text-transform: uppercase;
                        letter-spacing: 0.05em;">
                Explaining
            </div>
            <div style="font-size: 1.25rem; font-weight: 700; 
                        color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                {prop['locality']}, {prop['city']}
            </div>
            <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                {int(prop['bhk'])} BHK · {format_area(prop['area_sqft'])} · 
                Listed at {format_inr(prop['listed_price'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    with st.spinner("Computing SHAP explanation..."):
        try:
            # Get prediction
            result = predict_existing_property(prop, model, preprocessor)
            predicted = result["predicted_price"]
            
            # Compute SHAP for this single property
            df_single = pd.DataFrame([prop])
            
            # Need to add the dropped columns expected by data_preparation
            DROPPED_BUT_REQUIRED = [
                "property_type", "furnishing",
                "population_density", "market_volatility", "infrastructure_score",
                "property_id", "source_dataset", "source_file",
                "locality_raw",
            ]
            for col in DROPPED_BUT_REQUIRED:
                if col not in df_single.columns:
                    df_single[col] = None
            
            X_single, _, _ = prepare_features_and_target(df_single)
            X_single_t = preprocessor.transform(X_single)
            
            # SHAP explainer
            explainer = shap.TreeExplainer(model)
            shap_values_single = explainer.shap_values(X_single_t)
            base_value = float(explainer.expected_value)
            
            # Get feature names + readable labels
            feature_names = shap_data["feature_names"]
            readable_names = shap_data["readable_names"]
            
            sv = shap_values_single[0]
            
            # Top contributors (positive AND negative)
            abs_sv = np.abs(sv)
            top_indices = np.argsort(abs_sv)[::-1][:10]
            
            # ── Prediction summary ─────────────────────────────────────────
            psp1, psp2, psp3 = st.columns(3)
            with psp1:
                st.metric("Actual Listed Price", format_inr(prop["listed_price"]))
            with psp2:
                st.metric("Model Predicted", format_inr(predicted))
            with psp3:
                gap = (prop["listed_price"] - predicted) / predicted * 100
                st.metric("Difference", f"{gap:+.1f}%")
            
            # ── Custom waterfall chart ─────────────────────────────────────
            section_header(
                "What Drove This Prediction",
                "Top 10 features ranked by impact (positive = pushes price up)",
            )
            
            # Build waterfall data
            wf_labels = [readable_names[i] for i in top_indices]
            wf_values = [sv[i] for i in top_indices]
            
            # Color: green for positive impact, red for negative
            wf_colors = [
                COLORS["success"] if v > 0 else COLORS["danger"]
                for v in wf_values
            ]
            
            # Sort by absolute impact (largest first) for visual clarity
            sorted_data = sorted(zip(wf_labels, wf_values, wf_colors),
                                key=lambda x: abs(x[1]), reverse=False)
            wf_labels = [d[0] for d in sorted_data]
            wf_values = [d[1] for d in sorted_data]
            wf_colors = [d[2] for d in sorted_data]
            
            fig_local = go.Figure(go.Bar(
                x=wf_values,
                y=wf_labels,
                orientation="h",
                marker_color=wf_colors,
                text=[f"{v:+.3f}" for v in wf_values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>SHAP value: %{x:+.4f}<extra></extra>",
            ))
            
            # Add vertical line at 0
            fig_local.add_vline(x=0, line_dash="solid", 
                               line_color=COLORS["text_muted"], opacity=0.5)
            
            fig_local.update_layout(
                title="Feature Contributions to This Prediction",
                xaxis_title="SHAP value (log price impact)",
                yaxis_title="",
                height=500,
                showlegend=False,
                margin=dict(l=200, t=60, b=50, r=80),
            )
            st.plotly_chart(apply_theme(fig_local), use_container_width=True)
            
            # ── Top factors as cards ───────────────────────────────────────
            section_header(
                "Top Price Drivers",
                "The 6 most influential factors for this specific property",
            )
            
            # Separate positive and negative
            pos_factors = [(readable_names[i], sv[i]) for i in top_indices if sv[i] > 0][:3]
            neg_factors = [(readable_names[i], sv[i]) for i in top_indices if sv[i] < 0][:3]
            
            pcol1, pcol2 = st.columns(2)
            
            with pcol1:
                st.markdown(
                    f"<div style='font-size: 0.85rem; font-weight: 700; "
                    f"color: {COLORS['success']}; text-transform: uppercase; "
                    f"letter-spacing: 0.05em; margin-bottom: 0.5rem;'>"
                    f"↑ Pushing Price UP"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                for name, val in pos_factors:
                    st.markdown(
                        f"""
                        <div style="background: {hex_to_rgba(COLORS['success'], 0.08)};
                                    border-left: 4px solid {COLORS['success']};
                                    border-radius: 6px; padding: 0.875rem 1.125rem;
                                    margin-bottom: 0.5rem;">
                            <div style="font-size: 0.95rem; font-weight: 600;
                                        color: {COLORS['text_primary']};">
                                {name}
                            </div>
                            <div style="font-size: 0.8rem; color: {COLORS['text_muted']};
                                        margin-top: 0.25rem;">
                                SHAP impact: <b style="color: {COLORS['success']}">
                                +{val:.4f}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            
            with pcol2:
                st.markdown(
                    f"<div style='font-size: 0.85rem; font-weight: 700; "
                    f"color: {COLORS['danger']}; text-transform: uppercase; "
                    f"letter-spacing: 0.05em; margin-bottom: 0.5rem;'>"
                    f"↓ Pulling Price DOWN"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                for name, val in neg_factors:
                    st.markdown(
                        f"""
                        <div style="background: {hex_to_rgba(COLORS['danger'], 0.08)};
                                    border-left: 4px solid {COLORS['danger']};
                                    border-radius: 6px; padding: 0.875rem 1.125rem;
                                    margin-bottom: 0.5rem;">
                            <div style="font-size: 0.95rem; font-weight: 600;
                                        color: {COLORS['text_primary']};">
                                {name}
                            </div>
                            <div style="font-size: 0.8rem; color: {COLORS['text_muted']};
                                        margin-top: 0.25rem;">
                                SHAP impact: <b style="color: {COLORS['danger']}">
                                {val:.4f}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            
            # ── Methodology note ───────────────────────────────────────────
            with st.expander("How SHAP Values Work"):
                st.markdown(
                    """
                    **SHAP (SHapley Additive exPlanations)** is a game-theory-based approach 
                    that quantifies each feature's contribution to a prediction.
                    
                    For this property:
                    - The model starts from a **base value** (average log-price across training data)
                    - Each feature **adds or subtracts** from this baseline
                    - The sum of all SHAP values + base value = the final predicted log-price
                    - We apply `exp()` to get the actual price prediction
                    
                    **Why this matters:**
                    - Every prediction is transparent — no black box
                    - Features can interact differently for different properties
                    - You can see exactly *why* the model thinks a property is worth what it predicts
                    """
                )
        
        except Exception as e:
            st.error(f"SHAP computation failed: {e}")
            st.exception(e)
else:
    st.info("Select a property from the table above to see its SHAP explanation.")