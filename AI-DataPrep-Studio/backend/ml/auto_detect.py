"""
ml/auto_detect.py
Heuristics to automatically suggest the ML task type and a target column.
"""

from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def detect_task(df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[str, str, str]:
    """
    Returns (task, suggested_target, reasoning).
    task is one of: 'classification' | 'regression' | 'clustering'
    """
    if target_col and target_col in df.columns:
        col = df[target_col]
        n_unique = col.nunique()
        if pd.api.types.is_numeric_dtype(col):
            if n_unique <= 20:
                return ("classification", target_col,
                        f"Target '{target_col}' is numeric with only {n_unique} unique values → classification.")
            else:
                return ("regression", target_col,
                        f"Target '{target_col}' is numeric with {n_unique} unique values → regression.")
        else:
            return ("classification", target_col,
                    f"Target '{target_col}' is categorical → classification.")

    # Auto-pick target heuristic: last numeric column, or last column
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return ("clustering", "", "No numeric columns – suggesting unsupervised clustering.")

    # Prefer a column that looks like a label: few unique values
    best_target = None
    best_score = -1
    for col in df.columns:
        n_unique = df[col].nunique()
        n_total = len(df)
        ratio = n_unique / n_total
        # Favour low-cardinality columns (looks like a target)
        score = 1 - ratio
        if score > best_score:
            best_score = score
            best_target = col

    if best_target:
        col_data = df[best_target]
        n_unique = col_data.nunique()
        if not pd.api.types.is_numeric_dtype(col_data) or n_unique <= 20:
            return ("classification", best_target,
                    f"Auto-detected '{best_target}' as classification target ({n_unique} unique values).")
        else:
            return ("regression", best_target,
                    f"Auto-detected '{best_target}' as regression target.")

    return ("clustering", "", "Could not determine a suitable target column. Suggesting clustering.")


def dataset_profile(df: pd.DataFrame) -> dict:
    """Return a concise profile dict for a dataframe."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    total_missing = int(df.isnull().sum().sum())

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "total_missing_cells": total_missing,
        "missing_percent": round(total_missing / (len(df) * len(df.columns)) * 100, 2) if len(df) else 0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
    }
