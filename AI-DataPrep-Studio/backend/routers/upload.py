"""routers/upload.py - File upload endpoint."""

import os, shutil
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException
from utils.state import UPLOAD_DIR, ORIGINAL_CSV, save_current
from utils.responses import ok, error

router = APIRouter()

ALLOWED = {".csv", ".xlsx", ".xls"}


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Accept a CSV or Excel file and persist it as the working dataset."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED:
        return error("Only CSV and Excel files are supported.")

    # Save raw upload
    raw_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(raw_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Parse
    try:
        if ext == ".csv":
            df = pd.read_csv(raw_path)
        else:
            df = pd.read_excel(raw_path)
    except Exception as exc:
        return error(f"Could not parse file: {exc}")

    # Persist as canonical copies
    df.to_csv(ORIGINAL_CSV, index=False)
    save_current(df)

    return ok({
        "filename": file.filename,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    })
