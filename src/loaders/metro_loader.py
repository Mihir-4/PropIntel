import pandas as pd
import numpy as np
from .base_loader import BaseLoader


class MetroLoader(BaseLoader):
    """
    Handles Housing Prices in Metropolitan Areas datasets.
    
    All 6 city CSVs share identical schema:
        Price, Area, Location, No. of Bedrooms, + 36 amenity columns (0/1)
    """
    
    AMENITY_MAP = {
        "Gymnasium":           "amen_gymnasium",
        "SwimmingPool":        "amen_swimming_pool",
        "ClubHouse":           "amen_clubhouse",
        "24X7Security":        "amen_24x7_security",
        "LiftAvailable":       "amen_lift_available",
        "PowerBackup":         "amen_power_backup",
        "LandscapedGardens":   "amen_landscaped_gardens",
        "ShoppingMall":        "amen_shopping_mall",
        "Hospital":            "amen_hospital",
        "School":              "amen_school",
    }
    
    def _read_file(self) -> pd.DataFrame:
        return pd.read_csv(self.filepath)
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame()
        
        # ── Core Properties ─────────────────────────────────────────────────
        result["area_sqft"]     = pd.to_numeric(df["Area"], errors="coerce")
        result["listed_price"]  = pd.to_numeric(df["Price"], errors="coerce")
        result["bhk"]           = pd.to_numeric(df["No. of Bedrooms"], errors="coerce").astype("Int64")
        
        # Locality: raw + copy for normalization later
        result["locality_raw"]  = df["Location"].astype(str).str.strip()
        result["locality"]      = result["locality_raw"].copy()
        
        # Property type: Not in source — leave as NA
        result["property_type"] = pd.Series([pd.NA] * len(df), dtype="object")
        
        # ── Nullable Numeric Fields (Not in metro source) ───────────────────
        n = len(df)
        result["furnishing"]   = pd.Series([pd.NA] * n, dtype="object")
        
        # ── Parking from CarParking column ──────────────────────────────────
        if "CarParking" in df.columns:
            result["parking"] = df["CarParking"].fillna(0).astype(bool)
        else:
            result["parking"] = pd.Series([pd.NA] * n, dtype="object")
            
        # ── Amenities (Preserve original semantics) ─────────────────────────
        for src_col, target_col in self.AMENITY_MAP.items():
            if src_col in df.columns:
                result[target_col] = df[src_col].fillna(0).astype(bool)
            else:
                result[target_col] = False
                
        return result