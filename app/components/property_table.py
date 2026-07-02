"""Selectable property table component."""
import streamlit as st
import pandas as pd
from app.utils.formatting import format_inr, format_area


def render_property_table(df: pd.DataFrame, key: str = "prop_table"):
    """
    Renders a selectable table. Returns the row index of the selected property, or None.
    """
    if len(df) == 0:
        st.info("No properties match your filters. Try widening the criteria.")
        return None
    
    display = pd.DataFrame({
        "City": df["city"],
        "Locality": df["locality"],
        "BHK": df["bhk"].astype(int),
        "Area": df["area_sqft"].apply(format_area),
        "Listed Price": df["listed_price"].apply(format_inr),
        "PPSF (Rs)": df["price_per_sqft"].apply(lambda x: f"{x:,.0f}"),
        "Amenity Score": df["amenity_score"].apply(
            lambda x: f"{x:.0f}" if pd.notna(x) else "—"
        ),
    })
    
    event = st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        height=420,
    )
    
    if event and event.selection and event.selection["rows"]:
        return event.selection["rows"][0]
    return None