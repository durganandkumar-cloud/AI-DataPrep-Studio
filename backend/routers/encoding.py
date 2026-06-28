"""routers/encoding.py - Categorical encoding."""

import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class EncodingRequest(BaseModel):
    strategy: str                       # label | onehot | ordinal
    columns: Optional[List[str]] = None  # None → auto-detect categorical


@router.post("/encoding")
def encode(req: EncodingRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    # Auto-detect categorical columns if not specified
    cat_cols = req.columns or df.select_dtypes(exclude="number").columns.tolist()
    if not cat_cols:
        return error("No categorical columns found or specified.")

    try:
        if req.strategy == "label":
            le = LabelEncoder()
            for col in cat_cols:
                df[col] = le.fit_transform(df[col].astype(str))

        elif req.strategy == "onehot":
            df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

        elif req.strategy == "ordinal":
            oe = OrdinalEncoder()
            df[cat_cols] = oe.fit_transform(df[cat_cols].astype(str))

        else:
            return error(f"Unknown encoding strategy: {req.strategy}")

    except Exception as exc:
        return error(str(exc))

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "columns_encoded": cat_cols,
        "new_columns": df.columns.tolist(),
        "rows": len(df),
        "total_columns": len(df.columns),
    })
