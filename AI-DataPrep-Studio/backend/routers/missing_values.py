"""routers/missing_values.py - Handle missing value imputation (uses preprocessing service)."""

from fastapi import APIRouter
from utils.state import load_current, save_current
from utils.responses import ok, error
from services.preprocessing import impute_missing
from schemas.requests import MissingValueRequest

router = APIRouter()


@router.post("/handle-missing")
def handle_missing(req: MissingValueRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded. Please upload a file first.", 404)

    cols = req.columns or df.columns.tolist()
    before_missing = int(df.isnull().sum().sum())

    try:
        df = impute_missing(df, req.strategy, req.columns, req.fill_value)
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Unexpected error: {exc}")

    after_missing = int(df.isnull().sum().sum())
    save_current(df)

    return ok({
        "strategy": req.strategy,
        "columns_affected": cols,
        "missing_before": before_missing,
        "missing_after": after_missing,
        "rows": len(df),
        "columns": len(df.columns),
    })
