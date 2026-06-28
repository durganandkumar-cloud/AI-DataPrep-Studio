"""routers/scaling.py - Feature scaling."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "normalizer": Normalizer,
}


class ScalingRequest(BaseModel):
    strategy: str                        # standard | minmax | robust | normalizer
    columns: Optional[List[str]] = None  # None → all numeric columns


@router.post("/scaling")
def scale(req: ScalingRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    if req.strategy not in SCALERS:
        return error(f"Unknown strategy: {req.strategy}. Choose from {list(SCALERS)}")

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    # Capture before stats
    before_stats = df[num_cols].describe().round(4).to_dict()

    try:
        scaler = SCALERS[req.strategy]()
        df[num_cols] = scaler.fit_transform(df[num_cols])
    except Exception as exc:
        return error(str(exc))

    after_stats = df[num_cols].describe().round(4).to_dict()
    save_current(df)

    return ok({
        "strategy": req.strategy,
        "columns_scaled": num_cols,
        "before_stats": before_stats,
        "after_stats": after_stats,
    })
