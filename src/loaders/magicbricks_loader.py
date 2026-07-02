import pandas as pd
import numpy as np
import re
from .base_loader import BaseLoader


class MagicBricksLoader(BaseLoader):
    """
    Handles MagicBricks Ahmedabad sale listings.
    
    Note: MagicBricks Mumbai was excluded from this project after EDA
    revealed it contained monthly RENTAL listings, not sale prices.
    See: reports/eda_decisions.md
    """

    def _read_file(self) -> pd.DataFrame:
        try:
            return pd.read_csv(self.filepath, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(self.filepath, encoding="latin-1")

    def _clean_numeric_string(self, series: pd.Series) -> pd.Series:
        """Clean messy numeric strings: '₹85L', '1.5 Cr', '2,50,000', etc."""
        if series is None:
            return pd.Series(dtype=float)
        
        s = series.astype(str).str.strip()
        s = s.str.replace(r'[₹,]', '', regex=True)
        s = s.str.replace(r'(?i)inr', '', regex=True)
        
        first_number = s.str.extract(r'(\d+\.?\d*)', expand=False)
        
        is_crore = s.str.contains(r'(?i)\bcr\b|crore', na=False, regex=True)
        is_lakh  = s.str.contains(r'(?i)\bl\b|lakh|lac', na=False, regex=True)
        
        numeric = pd.to_numeric(first_number, errors="coerce")
        numeric = numeric.where(~is_crore, numeric * 10_000_000)
        numeric = numeric.where(~is_lakh,  numeric * 100_000)
        
        return numeric

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame()
        n = len(df)
        
        title_str = df["Title"].astype(str)
        
        # ── BHK from Title ─────────────────────────────────────────────────
        bhk_match = title_str.str.extract(r'(\d+)\s*BHK', expand=False)
        result["bhk"] = pd.to_numeric(bhk_match, errors="coerce").astype("Int64")
        
        # ── Property Type from Title ───────────────────────────────────────
        ptype_match = title_str.str.extract(
            r'\d+\s*BHK\s+([A-Za-z\s]+?)\s+for', expand=False
        )
        result["property_type"] = ptype_match.str.strip().where(
            ptype_match.notna() & (ptype_match.str.strip() != ""), pd.NA
        )
        
        # ── Locality from Title ────────────────────────────────────────────
        locality_match = title_str.str.extract(
            r'for\s+Sale\s+in\s+(.+?)\s+Ahmedabad', expand=False, flags=re.IGNORECASE
        )
        
        def extract_locality(match):
            if not isinstance(match, str) or not match.strip():
                return ""
            parts = [p.strip() for p in match.split(",") if p.strip()]
            return parts[-1] if parts else match.strip()
        
        result["locality_raw"] = locality_match.apply(extract_locality)
        result["locality"]     = result["locality_raw"].copy()
        
        # ── Area: handle sqyrd/sqm/sqft ────────────────────────────────────
        value_area_str = df["value_area"].astype(str).str.lower().str.strip()
        area_number = value_area_str.str.extract(r'(\d+\.?\d*)', expand=False)
        area_numeric = pd.to_numeric(area_number, errors="coerce")
        
        is_sqyrd = value_area_str.str.contains(r'sqyrd|sq\s*yard|sqyd', regex=True, na=False)
        is_sqm   = value_area_str.str.contains(r'sqm|sq\s*m\b', regex=True, na=False)
        
        area_sqft = area_numeric.copy()
        area_sqft = area_sqft.where(~is_sqyrd, area_numeric * 9)
        area_sqft = area_sqft.where(~is_sqm,   area_numeric * 10.7639)
        result["area_sqft"] = area_sqft
        
        # ── Price ──────────────────────────────────────────────────────────
        result["listed_price"] = self._clean_numeric_string(df["price"])
        
        
        
                # Furnishing: whitelist only valid values (source has column-shift contamination)
        VALID_FURNISHING = {"Furnished", "Semi-Furnished", "Unfurnished"}
        fur = df.get("furnishing")
        if fur is not None:
            fur_clean = fur.astype(str).str.strip()
            # Normalize common variants
            fur_clean = fur_clean.replace({
                "Semi Furnished": "Semi-Furnished",
                "semi-furnished": "Semi-Furnished",
                "furnished": "Furnished",
                "unfurnished": "Unfurnished",
            })
            # Keep only whitelisted values, everything else becomes NA
            result["furnishing"] = fur_clean.where(fur_clean.isin(VALID_FURNISHING), pd.NA)
        else:
            result["furnishing"] = pd.Series([pd.NA] * n, dtype="object")
        
        result["parking"]    = pd.Series([pd.NA] * n, dtype="object")
        
        amen_cols = ["amen_gymnasium", "amen_swimming_pool", "amen_clubhouse",
                     "amen_24x7_security", "amen_lift_available", "amen_power_backup",
                     "amen_landscaped_gardens", "amen_shopping_mall", "amen_hospital",
                     "amen_school"]
        for c in amen_cols:
            result[c] = pd.Series([pd.NA] * n, dtype="object")
            
        return result