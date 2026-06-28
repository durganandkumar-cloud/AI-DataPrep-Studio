"""routers/scaling.py - Feature scaling (uses preprocessing service)."""

import numpy as np
from fastapi import APIRouter
from utils.state import load_current, save_current
from utils.responses import ok, error
from services.preprocessing import scale_features
from schemas.requests import ScalingRequest

router = APIRouter()


@router.post("/scaling")
def scale(req: ScalingRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    try:
        df, before_stats, after_stats = scale_features(df, req.strategy, req.columns)
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Unexpected error: {exc}")

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "columns_scaled": num_cols,
        "before_stats": before_stats,
        "after_stats": after_stats,
    })
