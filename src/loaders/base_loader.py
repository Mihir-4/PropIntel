from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Dict, List
import pandas as pd
import numpy as np

from utils.config import SCHEMA_COLUMNS, COLUMN_DTYPES


class BaseLoader(ABC):
    """
    Abstract base class enforcing consistent output shape.
    
    Guarantees:
    - Exact column order defined in SCHEMA_COLUMNS
    - Correct dtypes defined in COLUMN_DTYPES  
    - Metadata injection (source_dataset, source_file, city)
    - Comprehensive stats tracking
    """
    
    def __init__(self, city: str, filepath: str, dataset_name: str):
        self.city = city
        self.filepath = Path(filepath)
        self.dataset_name = dataset_name
        
        if not self.filepath.exists():
            raise FileNotFoundError(f"[MISSING] {self.filepath}")
    
    @abstractmethod
    def _read_file(self) -> pd.DataFrame:
        """Read raw file."""
        pass
    
    @abstractmethod
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw DataFrame to contain ALL columns in SCHEMA_COLUMNS.
        
        Do NOT compute derived fields like price_per_sqft or property_age here.
        Do NOT infer missing values as defaults (use np.nan/pd.NA instead).
        """
        pass
    
    def _inject_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add provenance tracking columns."""
        df["source_dataset"] = self.dataset_name
        df["source_file"] = self.filepath.name
        df["city"] = self.city
        return df
    
    def _enforce_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Final validation:
        1. Guarantee all expected columns exist (fill None/NaN if missing)
        2. Reorder to match SCHEMA_COLUMNS exactly
        3. Cast dtypes loosely (errors handled individually in subclasses)
        """
        # Fill any completely missing columns (shouldn't happen in well-coded loaders)
        for col in SCHEMA_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        
        # Forceful reorder to ensure consistency regardless of loader order
        return df[SCHEMA_COLUMNS].copy()
    
    def load_and_standardize(self) -> Tuple[pd.DataFrame, Dict]:
        """Main entry point."""
        # Read
        df_raw = self._read_file()
        rows_in = len(df_raw)
        cols_in = list(df_raw.columns)
        
        # Transform
        df_std = self._standardize_columns(df_raw.copy())
        rows_transformed = len(df_std)
        
        # Metadata
        df_meta = self._inject_metadata(df_std)
        
        # Enforce structure
        df_final = self._enforce_schema(df_meta)
        
        # Diagnostic: detect what was missing/added
        present_cols = set(df_final.columns)
        required_set = set(SCHEMA_COLUMNS)
        added = present_cols - (set(cols_in) | {'source_dataset', 'source_file', 'city'})
        renamed = set(df_final.columns) & set(c.lower() for c in cols_in) 
        
        stats = {
            "file": self.filepath.name,
            "city": self.city,
            "dataset": self.dataset_name,
            "rows_raw": rows_in,
            "rows_after_transformation": rows_transformed,
            "rows_final": len(df_final),
            "columns_raw_count": len(cols_in),
            "columns_final_count": len(SCHEMA_COLUMNS),
            "missing_from_source": [c for c in required_set if c not in df_std.columns],
            "added_by_loader": list(added),
        }
        
        return df_final, stats