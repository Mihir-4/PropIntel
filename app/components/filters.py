"""Filter widgets for property selection."""
import streamlit as st
from app.utils.loaders import load_properties, get_localities_for_city
from app.utils.constants import CITIES, BHK_OPTIONS
from app.theme import COLORS


def property_filter_inline(key_prefix: str = "filter") -> dict:
    """
    Renders filter widgets INLINE (in main content area, not sidebar).
    Returns dict with selected filters.
    """
    df = load_properties()
    
    col1, col2, col3, col4 = st.columns([1, 1.5, 0.8, 2])
    
    with col1:
        city = st.selectbox("City", CITIES, key=f"{key_prefix}_city")
    
    with col2:
        localities = ["All"] + get_localities_for_city(city)
        locality = st.selectbox("Locality", localities, key=f"{key_prefix}_locality")
    
    with col3:
        bhk_options = ["Any"] + BHK_OPTIONS
        bhk = st.selectbox("BHK", bhk_options, key=f"{key_prefix}_bhk")
    
    with col4:
        min_area = int(df["area_sqft"].min())
        max_area = int(df["area_sqft"].quantile(0.99))
        area_range = st.slider(
            "Area (sqft)",
            min_value=min_area, max_value=max_area,
            value=(min_area, max_area),
            step=50,
            key=f"{key_prefix}_area",
        )
    
    return {
        "city": city,
        "locality": locality if locality != "All" else None,
        "bhk": bhk if bhk != "Any" else None,
        "area_min": area_range[0],
        "area_max": area_range[1],
    }


def apply_filters(df, filters: dict):
    """Apply filter dict to DataFrame."""
    out = df[df["city"] == filters["city"]]
    if filters["locality"]:
        out = out[out["locality"] == filters["locality"]]
    if filters["bhk"]:
        out = out[out["bhk"] == filters["bhk"]]
    out = out[(out["area_sqft"] >= filters["area_min"]) &
              (out["area_sqft"] <= filters["area_max"])]
    return out.reset_index(drop=True)


def property_filter_sidebar(key_prefix: str = "filter", context_label: str = ""):
    """Deprecated. Use property_filter_inline instead."""
    return property_filter_inline(key_prefix)