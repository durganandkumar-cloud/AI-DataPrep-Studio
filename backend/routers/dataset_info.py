"""routers/dataset_info.py - Dataset summary and statistics."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from utils.state import load_current
from utils.responses import ok, error

router = APIRouter()


def _safe(val):
    """Convert numpy types to Python native for JSON serialisation."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return None
    return val


@router.get("/dataset-info")
def dataset_info():
    df = load_current()
    if df is None:
        return error("No dataset loaded. Please upload a file first.", 404)

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    unique = {col: int(df[col].nunique()) for col in df.columns}

    return ok({
        "rows": len(df),
        "columns": len(df.columns),
        "shape": list(df.shape),
        "column_names": df.columns.tolist(),
        "dtypes": dtypes,
        "missing_values": missing,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        "unique_values": unique,
    })


@router.get("/summary")
def summary():
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    desc = df.describe(include="all").fillna("").astype(str)
    return ok({"summary": desc.to_dict()})


@router.get("/missing-values")
def missing_values():
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    total = len(df)
    mv = []
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        mv.append({
            "column": col,
            "missing_count": cnt,
            "missing_percent": round(cnt / total * 100, 2),
            "dtype": str(df[col].dtype),
        })
    return ok({"missing_values": mv, "total_rows": total})
