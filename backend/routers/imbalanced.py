"""routers/imbalanced.py - Imbalanced dataset handling."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class ImbalancedRequest(BaseModel):
    strategy: str           # smote | oversample | undersample | adasyn
    target_col: str
    random_state: Optional[int] = 42


@router.post("/smote")
def handle_imbalanced(req: ImbalancedRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    if req.target_col not in df.columns:
        return error(f"Column '{req.target_col}' not found.")

    feature_cols = [c for c in df.columns if c != req.target_col]
    num_feature_cols = df[feature_cols].select_dtypes(include=np.number).columns.tolist()
    if not num_feature_cols:
        return error("No numeric feature columns found.")

    X = df[num_feature_cols].fillna(df[num_feature_cols].median())
    y = df[req.target_col]

    before_dist = y.value_counts().to_dict()

    try:
        sampler_map = {
            "smote": SMOTE(random_state=req.random_state),
            "oversample": RandomOverSampler(random_state=req.random_state),
            "undersample": RandomUnderSampler(random_state=req.random_state),
            "adasyn": ADASYN(random_state=req.random_state),
        }
        if req.strategy not in sampler_map:
            return error(f"Unknown strategy: {req.strategy}")

        sampler = sampler_map[req.strategy]
        X_res, y_res = sampler.fit_resample(X, y)

    except Exception as exc:
        return error(str(exc))

    df_res = pd.DataFrame(X_res, columns=num_feature_cols)
    df_res[req.target_col] = y_res.values

    after_dist = y_res.value_counts().to_dict()
    save_current(df_res)

    # Convert keys to str for JSON serialisation
    return ok({
        "strategy": req.strategy,
        "before_distribution": {str(k): int(v) for k, v in before_dist.items()},
        "after_distribution": {str(k): int(v) for k, v in after_dist.items()},
        "rows_before": len(df),
        "rows_after": len(df_res),
    })
