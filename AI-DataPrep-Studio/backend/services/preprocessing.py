"""
services/preprocessing.py
Pure preprocessing functions – no FastAPI, no HTTP.
Routers delegate to these; they can also be unit-tested independently.
"""

from __future__ import annotations
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import (
    LabelEncoder, OrdinalEncoder,
    StandardScaler, MinMaxScaler, RobustScaler, Normalizer,
    PowerTransformer, PolynomialFeatures,
)


# ── Missing values ────────────────────────────────────────────────────────────

def impute_missing(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
    fill_value: Optional[str] = None,
) -> pd.DataFrame:
    cols = columns or df.columns.tolist()

    if strategy == "mean":
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

    elif strategy == "median":
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    elif strategy == "mode":
        for c in cols:
            mode_val = df[c].mode()
            if not mode_val.empty:
                df[c] = df[c].fillna(mode_val[0])

    elif strategy == "ffill":
        df[cols] = df[cols].ffill()

    elif strategy == "bfill":
        df[cols] = df[cols].bfill()

    elif strategy == "constant":
        fill = fill_value if fill_value is not None else "0"
        df[cols] = df[cols].fillna(fill)

    elif strategy == "drop_rows":
        df = df.dropna(subset=cols)

    elif strategy == "drop_cols":
        df = df.drop(columns=cols)

    else:
        raise ValueError(f"Unknown missing-value strategy: {strategy}")

    return df


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_categories(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    cat_cols = columns or df.select_dtypes(exclude="number").columns.tolist()
    if not cat_cols:
        raise ValueError("No categorical columns found.")

    if strategy == "label":
        le = LabelEncoder()
        for col in cat_cols:
            df[col] = le.fit_transform(df[col].astype(str))

    elif strategy == "onehot":
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    elif strategy == "ordinal":
        oe = OrdinalEncoder()
        df[cat_cols] = oe.fit_transform(df[cat_cols].astype(str))

    else:
        raise ValueError(f"Unknown encoding strategy: {strategy}")

    return df


# ── Scaling ───────────────────────────────────────────────────────────────────

_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "normalizer": Normalizer,
}


def scale_features(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, dict, dict]:
    """Returns (df, before_stats, after_stats)."""
    num_cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        raise ValueError("No numeric columns found.")
    if strategy not in _SCALERS:
        raise ValueError(f"Unknown scaler: {strategy}")

    before = df[num_cols].describe().round(4).to_dict()
    df[num_cols] = _SCALERS[strategy]().fit_transform(df[num_cols])
    after = df[num_cols].describe().round(4).to_dict()
    return df, before, after


# ── Outliers ──────────────────────────────────────────────────────────────────

def handle_outliers(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
    threshold: float = 3.0,
    limits: Optional[List[float]] = None,
) -> Tuple[pd.DataFrame, dict]:
    num_cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    counts: dict = {}

    if strategy == "iqr":
        mask = pd.Series([True] * len(df), index=df.index)
        for col in num_cols:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            col_mask = (df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)
            counts[col] = int((~col_mask).sum())
            mask = mask & col_mask
        df = df[mask]

    elif strategy == "zscore":
        mask = pd.Series([True] * len(df), index=df.index)
        for col in num_cols:
            valid = df[col].dropna()
            z = np.abs(stats.zscore(valid))
            col_mask = pd.Series(z < threshold, index=valid.index).reindex(df.index, fill_value=True)
            counts[col] = int((~col_mask).sum())
            mask = mask & col_mask
        df = df[mask]

    elif strategy == "winsorize":
        from scipy.stats.mstats import winsorize as _winsorize
        lim = limits or [0.05, 0.05]
        for col in num_cols:
            before = df[col].copy()
            df[col] = _winsorize(df[col], limits=lim)
            counts[col] = int((before != df[col]).sum())

    else:
        raise ValueError(f"Unknown outlier strategy: {strategy}")

    return df, counts


# ── Feature engineering ───────────────────────────────────────────────────────

def engineer_features(
    df: pd.DataFrame,
    strategy: str,
    columns: Optional[List[str]] = None,
    degree: int = 2,
) -> Tuple[pd.DataFrame, List[str]]:
    num_cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    new_cols: List[str] = []

    if strategy == "log":
        for col in num_cols:
            if (df[col] > 0).all():
                df[f"{col}_log"] = np.log(df[col])
                new_cols.append(f"{col}_log")
            else:
                df[f"{col}_log1p"] = np.log1p(df[col].clip(lower=0))
                new_cols.append(f"{col}_log1p")

    elif strategy == "sqrt":
        for col in num_cols:
            df[f"{col}_sqrt"] = np.sqrt(df[col].clip(lower=0))
            new_cols.append(f"{col}_sqrt")

    elif strategy == "boxcox":
        positive_cols = [c for c in num_cols if (df[c] > 0).all()]
        if not positive_cols:
            raise ValueError("Box-Cox requires strictly positive values.")
        pt = PowerTransformer(method="box-cox")
        transformed = pt.fit_transform(df[positive_cols])
        for i, col in enumerate(positive_cols):
            df[f"{col}_boxcox"] = transformed[:, i]
            new_cols.append(f"{col}_boxcox")

    elif strategy == "yeojohnson":
        pt = PowerTransformer(method="yeo-johnson")
        transformed = pt.fit_transform(df[num_cols])
        for i, col in enumerate(num_cols):
            df[f"{col}_yj"] = transformed[:, i]
            new_cols.append(f"{col}_yj")

    elif strategy == "polynomial":
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_arr = poly.fit_transform(df[num_cols])
        poly_names = poly.get_feature_names_out(num_cols)
        poly_df = pd.DataFrame(poly_arr, columns=poly_names, index=df.index)
        extra = [n for n in poly_names if n not in df.columns]
        df = pd.concat([df, poly_df[extra]], axis=1)
        new_cols = extra

    else:
        raise ValueError(f"Unknown feature-engineering strategy: {strategy}")

    return df, new_cols
