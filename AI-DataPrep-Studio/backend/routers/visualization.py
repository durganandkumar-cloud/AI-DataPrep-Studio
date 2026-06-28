"""routers/visualization.py - Return Plotly JSON or Matplotlib base64 charts."""

import json
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from utils.state import load_current
from utils.responses import ok, error
from services.visualization_service import build_chart
from schemas.requests import VizRequest

router = APIRouter()


class MplRequest(BaseModel):
    """Request body for Matplotlib/Seaborn charts."""
    chart_type: str     # distribution | pairplot | boxplot | correlation | class_dist | feature_importance
    column: Optional[str] = None
    columns: Optional[list] = None
    hue: Optional[str] = None
    target_col: Optional[str] = None
    features: Optional[list] = None
    importances: Optional[list] = None


@router.post("/visualization")
def create_visualization(req: VizRequest):
    """Plotly interactive charts."""
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)
    try:
        fig = build_chart(
            df,
            chart_type=req.chart_type,
            x_col=req.x_col,
            y_col=req.y_col,
            color_col=req.color_col,
            nbins=req.nbins,
        )
        return ok({"figure": json.loads(fig.to_json())})
    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Chart error: {exc}")


@router.post("/visualization/matplotlib")
def create_mpl_chart(req: MplRequest):
    """Matplotlib/Seaborn charts returned as base64 PNG."""
    from ml.plots import (
        distribution_plot, pair_plot, boxplot,
        correlation_heatmap, class_distribution, feature_importance_plot,
    )
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    try:
        ct = req.chart_type
        if ct == "distribution":
            if not req.column:
                return error("'column' is required for distribution plot.")
            b64 = distribution_plot(df, req.column)

        elif ct == "pairplot":
            b64 = pair_plot(df, req.columns, req.hue)

        elif ct == "boxplot":
            b64 = boxplot(df, req.columns)

        elif ct == "correlation":
            b64 = correlation_heatmap(df)

        elif ct == "class_dist":
            if not req.target_col:
                return error("'target_col' is required for class distribution.")
            b64 = class_distribution(df, req.target_col)

        elif ct == "feature_importance":
            if not req.features or not req.importances:
                return error("'features' and 'importances' are required.")
            b64 = feature_importance_plot(req.features, req.importances)

        else:
            return error(f"Unknown matplotlib chart type: {ct}")

        return ok({"image_b64": b64, "chart_type": ct})

    except ValueError as exc:
        return error(str(exc))
    except Exception as exc:
        return error(f"Chart error: {exc}")
