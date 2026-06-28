"""routers/feature_engineering.py - Transformations and polynomial features."""

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from sklearn.preprocessing import PowerTransformer, PolynomialFeatures
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class FERequest(BaseModel):
    strategy: str                        # log | sqrt | boxcox | yeojohnson | polynomial
    columns: Optional[List[str]] = None
    degree: Optional[int] = 2           # for polynomial


@router.post("/feature-engineering")
def feature_engineering(req: FERequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = req.columns or df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    new_cols: List[str] = []

    try:
        if req.strategy == "log":
            for col in num_cols:
                if (df[col] > 0).all():
                    df[f"{col}_log"] = np.log(df[col])
                    new_cols.append(f"{col}_log")
                else:
                    df[f"{col}_log1p"] = np.log1p(df[col].clip(lower=0))
                    new_cols.append(f"{col}_log1p")

        elif req.strategy == "sqrt":
            for col in num_cols:
                df[f"{col}_sqrt"] = np.sqrt(df[col].clip(lower=0))
                new_cols.append(f"{col}_sqrt")

        elif req.strategy == "boxcox":
            pt = PowerTransformer(method="box-cox")
            positive_cols = [c for c in num_cols if (df[c] > 0).all()]
            if not positive_cols:
                return error("Box-Cox requires all positive values. Use Yeo-Johnson instead.")
            transformed = pt.fit_transform(df[positive_cols])
            for i, col in enumerate(positive_cols):
                df[f"{col}_boxcox"] = transformed[:, i]
                new_cols.append(f"{col}_boxcox")

        elif req.strategy == "yeojohnson":
            pt = PowerTransformer(method="yeo-johnson")
            transformed = pt.fit_transform(df[num_cols])
            for i, col in enumerate(num_cols):
                df[f"{col}_yj"] = transformed[:, i]
                new_cols.append(f"{col}_yj")

        elif req.strategy == "polynomial":
            degree = req.degree or 2
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            poly_arr = poly.fit_transform(df[num_cols])
            poly_names = poly.get_feature_names_out(num_cols)
            poly_df = pd.DataFrame(poly_arr, columns=poly_names, index=df.index)
            # Only add the new columns (not the originals again)
            extra = [n for n in poly_names if n not in df.columns]
            df = pd.concat([df, poly_df[extra]], axis=1)
            new_cols = extra

        else:
            return error(f"Unknown strategy: {req.strategy}")

    except Exception as exc:
        return error(str(exc))

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "new_columns_added": new_cols,
        "total_columns": len(df.columns),
    })
