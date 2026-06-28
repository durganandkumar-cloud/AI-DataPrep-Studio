"""routers/missing_values.py - Handle missing value imputation."""

import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class MissingValueRequest(BaseModel):
    strategy: str           # mean | median | mode | ffill | bfill | constant | drop_rows | drop_cols
    columns: Optional[List[str]] = None   # None → apply to all applicable columns
    fill_value: Optional[str] = None      # used when strategy == "constant"


@router.post("/handle-missing")
def handle_missing(req: MissingValueRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    cols = req.columns or df.columns.tolist()
    before_missing = int(df[cols].isna().sum().sum())

    try:
        if req.strategy == "mean":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

        elif req.strategy == "median":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
            df[num_cols] = df[num_cols].fillna(df[num_cols].median())

        elif req.strategy == "mode":
            for c in cols:
                mode_val = df[c].mode()
                if not mode_val.empty:
                    df[c] = df[c].fillna(mode_val[0])

        elif req.strategy == "ffill":
            df[cols] = df[cols].ffill()

        elif req.strategy == "bfill":
            df[cols] = df[cols].bfill()

        elif req.strategy == "constant":
            fill = req.fill_value if req.fill_value is not None else 0
            df[cols] = df[cols].fillna(fill)

        elif req.strategy == "drop_rows":
            df = df.dropna(subset=cols)

        elif req.strategy == "drop_cols":
            df = df.drop(columns=cols)

        else:
            return error(f"Unknown strategy: {req.strategy}")

    except Exception as exc:
        return error(str(exc))

    after_missing = int(df.get(cols[0], pd.Series()).isna().sum()) if cols and req.strategy != "drop_cols" else 0
    after_missing_total = int(df.isnull().sum().sum())

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "columns_affected": cols,
        "missing_before": before_missing,
        "missing_after": after_missing_total,
        "rows": len(df),
        "columns": len(df.columns),
    })
