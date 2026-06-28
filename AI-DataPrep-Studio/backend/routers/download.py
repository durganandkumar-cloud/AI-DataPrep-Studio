"""routers/download.py - File download endpoints."""

import os
from fastapi import APIRouter
from fastapi.responses import FileResponse
from utils.state import CURRENT_CSV, MODEL_PATH, REPORT_PATH
from utils.responses import error

router = APIRouter()


@router.get("/download/csv")
def download_csv():
    if not os.path.exists(CURRENT_CSV):
        return error("No processed dataset found.", 404)
    return FileResponse(
        path=CURRENT_CSV,
        media_type="text/csv",
        filename="processed_dataset.csv",
    )


@router.get("/download/model")
def download_model():
    if not os.path.exists(MODEL_PATH):
        return error("No trained model found.", 404)
    return FileResponse(
        path=MODEL_PATH,
        media_type="application/octet-stream",
        filename="trained_model.pkl",
    )


@router.get("/download/report")
def download_report():
    if not os.path.exists(REPORT_PATH):
        return error("No evaluation report found.", 404)
    return FileResponse(
        path=REPORT_PATH,
        media_type="application/json",
        filename="evaluation_report.json",
    )
