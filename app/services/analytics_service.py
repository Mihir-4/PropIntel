"""
Analytics Service
─────────────────
Aggregations and statistical computations for EDA / Market Insights pages.
"""

import pandas as pd
import numpy as np


def city_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per city with key stats."""
    summary = df.groupby("city").agg(
        listings=("listed_price", "count"),
        median_price=("listed_price", "median"),
        median_ppsf=("price_per_sqft", "median"),
        median_area=("area_sqft", "median"),
        median_bhk=("bhk", "median"),
    ).round(0).reset_index()
    return summary


def top_localities_by_value(df: pd.DataFrame, city: str, top_n: int = 10) -> pd.DataFrame:
    """Top localities in a city by median price."""
    city_df = df[df["city"] == city]
    locality_stats = city_df.groupby("locality").agg(
        listings=("listed_price", "count"),
        median_price=("listed_price", "median"),
        median_ppsf=("price_per_sqft", "median"),
    ).reset_index()
    return locality_stats.nlargest(top_n, "median_ppsf")


def price_distribution_stats(df: pd.DataFrame) -> dict:
    """Summary statistics for price distribution."""
    return {
        "count": len(df),
        "mean": df["listed_price"].mean(),
        "median": df["listed_price"].median(),
        "p25": df["listed_price"].quantile(0.25),
        "p75": df["listed_price"].quantile(0.75),
        "p95": df["listed_price"].quantile(0.95),
    }