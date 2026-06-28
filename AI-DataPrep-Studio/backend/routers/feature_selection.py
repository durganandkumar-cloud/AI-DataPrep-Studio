"""routers/feature_selection.py - Feature selection methods."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, f_regression, RFE
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class FSRequest(BaseModel):
    strategy: str              # correlation | rfe | variance | kbest
    target_col: Optional[str] = None
    k: Optional[int] = 10
    threshold: Optional[float] = 0.0
    task: Optional[str] = "classification"   # classification | regression
    corr_threshold: Optional[float] = 0.9    # for correlation-based


@router.post("/feature-selection")
def feature_selection(req: FSRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns available.")

    selected: List[str] = []
    dropped: List[str] = []
    info: dict = {}

    try:
        if req.strategy == "variance":
            X = df[num_cols]
            sel = VarianceThreshold(threshold=req.threshold or 0.0)
            sel.fit(X)
            selected = [num_cols[i] for i, s in enumerate(sel.get_support()) if s]
            dropped = [c for c in num_cols if c not in selected]
            # Keep non-numeric + selected numeric
            keep = [c for c in df.columns if c not in num_cols or c in selected]
            df = df[keep]

        elif req.strategy == "correlation":
            corr_matrix = df[num_cols].corr().abs()
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            to_drop = [c for c in upper.columns if any(upper[c] > req.corr_threshold)]
            df = df.drop(columns=to_drop)
            dropped = to_drop
            selected = df.columns.tolist()
            info["corr_threshold"] = req.corr_threshold

        elif req.strategy in ("kbest", "rfe"):
            if not req.target_col or req.target_col not in df.columns:
                return error("target_col is required for kbest/rfe.")
            target = df[req.target_col]
            feature_cols = [c for c in num_cols if c != req.target_col]
            X = df[feature_cols]
            k = min(req.k or 10, len(feature_cols))

            if req.strategy == "kbest":
                score_fn = f_classif if req.task == "classification" else f_regression
                sel = SelectKBest(score_func=score_fn, k=k)
                sel.fit(X, target)
                mask = sel.get_support()
                selected = [feature_cols[i] for i, s in enumerate(mask) if s]
                scores = {feature_cols[i]: float(sel.scores_[i]) for i in range(len(feature_cols))}
                info["scores"] = scores

            else:  # rfe
                estimator = (
                    LogisticRegression(max_iter=200, solver="lbfgs")
                    if req.task == "classification"
                    else LinearRegression()
                )
                rfe = RFE(estimator=estimator, n_features_to_select=k)
                rfe.fit(X, target)
                selected = [feature_cols[i] for i, s in enumerate(rfe.support_) if s]
                info["ranking"] = {feature_cols[i]: int(rfe.ranking_[i])
                                   for i in range(len(feature_cols))}

            dropped = [c for c in feature_cols if c not in selected]
            keep_cols = selected + [req.target_col] + \
                        [c for c in df.columns if c not in num_cols]
            df = df[[c for c in keep_cols if c in df.columns]]

        else:
            return error(f"Unknown strategy: {req.strategy}")

    except Exception as exc:
        return error(str(exc))

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "selected_features": selected,
        "dropped_features": dropped,
        "total_columns": len(df.columns),
        "info": info,
    })
