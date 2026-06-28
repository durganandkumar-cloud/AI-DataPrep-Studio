"""routers/visualization.py - Return Plotly JSON for charts."""

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from utils.state import load_current
from utils.responses import ok, error

router = APIRouter()


class VizRequest(BaseModel):
    chart_type: str          # histogram | scatter | box | heatmap | pie | bar | correlation
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None
    nbins: Optional[int] = 30


def _fig_to_json(fig) -> dict:
    return json.loads(fig.to_json())


@router.post("/visualization")
def create_visualization(req: VizRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    try:
        if req.chart_type == "histogram":
            col = req.x_col or (num_cols[0] if num_cols else df.columns[0])
            fig = px.histogram(df, x=col, nbins=req.nbins, title=f"Histogram – {col}")

        elif req.chart_type == "scatter":
            x = req.x_col or (num_cols[0] if len(num_cols) > 0 else df.columns[0])
            y = req.y_col or (num_cols[1] if len(num_cols) > 1 else df.columns[1])
            fig = px.scatter(df, x=x, y=y, color=req.color_col,
                             title=f"Scatter – {x} vs {y}")

        elif req.chart_type == "box":
            col = req.x_col or (num_cols[0] if num_cols else df.columns[0])
            fig = px.box(df, y=col, title=f"Box Plot – {col}")

        elif req.chart_type == "heatmap":
            corr = df[num_cols].corr() if num_cols else pd.DataFrame()
            fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap")

        elif req.chart_type == "pie":
            col = req.x_col or (cat_cols[0] if cat_cols else df.columns[0])
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "count"]
            fig = px.pie(vc, names=col, values="count", title=f"Pie Chart – {col}")

        elif req.chart_type == "bar":
            col = req.x_col or (cat_cols[0] if cat_cols else df.columns[0])
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "count"]
            fig = px.bar(vc, x=col, y="count", title=f"Bar Chart – {col}")

        elif req.chart_type == "correlation":
            corr = df[num_cols].corr() if num_cols else pd.DataFrame()
            fig = go.Figure(data=go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale="RdBu",
                zmid=0,
            ))
            fig.update_layout(title="Correlation Matrix")

        else:
            return error(f"Unknown chart type: {req.chart_type}")

        return ok({"figure": _fig_to_json(fig)})

    except Exception as exc:
        return error(str(exc))
