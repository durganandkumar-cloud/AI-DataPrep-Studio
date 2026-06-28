"""routers/encoding.py - Categorical encoding (uses preprocessing service)."""

from fastapi import APIRouter
from utils.state import load_current, save_current
from utils.responses import ok, error
from services.preprocessing import encode_categories
from schemas.requests import EncodingRequest

router = APIRouter()


@router.post("/encoding")
def encode(req: EncodingRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    cat_cols = req.columns or df.select_dtypes(exclude="number").columns.tolist()
    if not cat_cols:
        return error("No categorical columns found or specified.")

    try:
        df = encode_categories(df, req.strategy, req.columns)
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Unexpected error: {exc}")

    save_current(df)
    return ok({
        "strategy": req.strategy,
        "columns_encoded": cat_cols,
        "new_columns": df.columns.tolist(),
        "rows": len(df),
        "total_columns": len(df.columns),
    })
