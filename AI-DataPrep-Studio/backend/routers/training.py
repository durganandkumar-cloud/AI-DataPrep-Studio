"""routers/training.py - Model training (delegates to ml_service)."""

from fastapi import APIRouter
from utils.state import load_current, MODEL_PATH, REPORT_PATH
from utils.responses import ok, error
from services.ml_service import train
from schemas.requests import TrainRequest

router = APIRouter()


@router.post("/train")
def train_model(req: TrainRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    try:
        report = train(
            df=df,
            task=req.task,
            model_name=req.model_name,
            target_col=req.target_col,
            test_size=req.test_size,
            random_state=req.random_state,
            n_clusters=req.n_clusters,
            model_path=MODEL_PATH,
            report_path=REPORT_PATH,
        )
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Training error: {exc}")

    return ok(report)


@router.get("/feature-importances")
def feature_importances():
    """Return feature importances for tree-based models."""
    import json, os
    import joblib
    import numpy as np
    from utils.state import MODEL_PATH, REPORT_PATH
    from utils.responses import ok, error

    if not os.path.exists(MODEL_PATH):
        return error("No trained model found.", 404)

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        return error(f"Could not load model: {exc}")

    if not hasattr(model, "feature_importances_"):
        return error("This model does not expose feature importances.", 400)

    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            report = json.load(f)
        features = report.get("features_used", [])
    else:
        features = [f"feature_{i}" for i in range(len(model.feature_importances_))]

    importances = model.feature_importances_.tolist()
    pairs = sorted(zip(importances, features), reverse=True)
    imp_sorted, feat_sorted = zip(*pairs) if pairs else ([], [])

    return ok({
        "features": list(feat_sorted),
        "importances": list(imp_sorted),
    })
