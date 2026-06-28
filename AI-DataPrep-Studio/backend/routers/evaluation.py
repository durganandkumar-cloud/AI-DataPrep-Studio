"""routers/evaluation.py - Retrieve stored evaluation report."""

import json, os
from fastapi import APIRouter
from utils.state import REPORT_PATH
from utils.responses import ok, error

router = APIRouter()


@router.get("/evaluation")
def evaluation():
    if not os.path.exists(REPORT_PATH):
        return error("No evaluation report found. Please train a model first.", 404)
    with open(REPORT_PATH) as f:
        report = json.load(f)
    return ok({"report": report})
