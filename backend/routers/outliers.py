"""routers/outliers.py - Outlier detection and treatment."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from scipy import stats
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class OutlierRequest(BaseModel):
    strategy: str                        # iqr | zscore | winsorize
    columns: Optional[List[str]] = None
    threshold: Optional[float] = 3.0    # z-score threshold
    limits: Optional[List[float]] = None  # winsorize [lower, upper] e.g. [0.05, 0.05]


@router.post("/outliers")
def handle_outliers(req: OutlierRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    rows_before = len(df)
    outlier_counts: dict = {}

    try:
        if req.strategy == "iqr":
            mask = pd.Series([True] * len(df))
            for col in num_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                col_mask = (df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)
                outlier_counts[col] = int((~col_mask).sum())
                mask = mask & col_mask
            df = df[mask]

        elif req.strategy == "zscore":
            mask = pd.Series([True] * len(df))
            for col in num_cols:
                z = np.abs(stats.zscore(df[col].dropna()))
                col_mask = pd.Series(z < req.threshold, index=df[col].dropna().index)
                col_mask = col_mask.reindex(df.index, fill_value=True)
                outlier_counts[col] = int((~col_mask).sum())
                mask = mask & col_mask
            df = df[mask]

        elif req.strategy == "winsorize":
            limits = req.limits or [0.05, 0.05]
            from scipy.stats.mstats import winsorize as _winsorize
            for col in num_cols:
                before_out = df[col].copy()
                df[col] = _winsorize(df[col], limits=limits)
                outlier_counts[col] = int((before_out != df[col]).sum())

        else:
            return error(f"Unknown strategy: {req.strategy}")

    except Exception as exc:
        return error(str(exc))

    rows_after = len(df)
    save_current(df)

    return ok({
        "strategy": req.strategy,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "outlier_counts_per_column": outlier_counts,
    })
