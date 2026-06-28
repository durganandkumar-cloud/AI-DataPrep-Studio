"""routers/outliers.py - Outlier detection and treatment (uses preprocessing service)."""

import numpy as np
from fastapi import APIRouter
from utils.state import load_current, save_current
from utils.responses import ok, error
from services.preprocessing import handle_outliers as _handle
from schemas.requests import OutlierRequest

router = APIRouter()


@router.post("/outliers")
def handle_outliers(req: OutlierRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    rows_before = len(df)

    try:
        df, outlier_counts = _handle(
            df, req.strategy, req.columns, req.threshold,
            req.limits or [0.05, 0.05]
        )
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Unexpected error: {exc}")

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "rows_before": rows_before,
        "rows_after": len(df),
        "rows_removed": rows_before - len(df),
        "outlier_counts_per_column": outlier_counts,
    })
