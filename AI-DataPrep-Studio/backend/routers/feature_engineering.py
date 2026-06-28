"""routers/feature_engineering.py - Feature transformations (uses preprocessing service)."""

import numpy as np
from fastapi import APIRouter
from utils.state import load_current, save_current
from utils.responses import ok, error
from services.preprocessing import engineer_features
from schemas.requests import FeatureEngineeringRequest

router = APIRouter()


@router.post("/feature-engineering")
def feature_engineering(req: FeatureEngineeringRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    try:
        df, new_cols = engineer_features(df, req.strategy, req.columns, req.degree)
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Unexpected error: {exc}")

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "new_columns_added": new_cols,
        "total_columns": len(df.columns),
    })
