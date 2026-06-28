"""routers/dataset_info.py - Dataset summary, statistics, auto-detect, and reset."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from utils.state import load_current, load_original, reset, save_current
from utils.responses import ok, error
from ml.auto_detect import detect_task, dataset_profile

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
            "missing_percent": round(cnt / total * 100, 2) if total else 0,
            "dtype": str(df[col].dtype),
        })
    return ok({"missing_values": mv, "total_rows": total})


@router.get("/auto-detect")
def auto_detect(target_col: str = ""):
    """Auto-detect the likely ML task and suggested target column."""
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)
    task, suggested_target, reasoning = detect_task(df, target_col or None)
    profile = dataset_profile(df)
    return ok({
        "suggested_task": task,
        "suggested_target": suggested_target,
        "reasoning": reasoning,
        "profile": profile,
    })


@router.post("/reset")
def reset_dataset():
    """Reset the working dataset back to the original uploaded file."""
    original = load_original()
    if original is None:
        return error("No original dataset found. Please upload a file first.", 404)
    reset()
    df = load_current()
    return ok({
        "message": "Dataset reset to original.",
        "rows": len(df),
        "columns": len(df.columns),
    })


@router.get("/preview")
def preview(n: int = 20):
    """Return the first n rows as a list of dicts."""
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)
    n = min(max(n, 1), 500)
    rows = df.head(n).where(pd.notnull(df.head(n)), None)
    return ok({
        "rows": rows.to_dict(orient="records"),
        "columns": df.columns.tolist(),
        "total_rows": len(df),
    })
