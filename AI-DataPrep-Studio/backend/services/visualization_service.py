"""
services/visualization_service.py
Pure chart-generation functions returning Plotly Figure objects.
"""

from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    nbins: int = 30,
):
    """Return a Plotly Figure for the requested chart type."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # Fallbacks
    x = x_col or (num_cols[0] if num_cols else df.columns[0])
    y = y_col or (num_cols[1] if len(num_cols) > 1 else df.columns[0])

    if chart_type == "histogram":
        fig = px.histogram(df, x=x, nbins=nbins, title=f"Histogram – {x}",
                           template="plotly_dark")

    elif chart_type == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color_col,
                         title=f"Scatter – {x} vs {y}",
                         template="plotly_dark", opacity=0.7)

    elif chart_type == "box":
        fig = px.box(df, y=x, title=f"Box Plot – {x}", template="plotly_dark")

    elif chart_type == "heatmap":
        corr = df[num_cols].corr() if num_cols else pd.DataFrame()
        fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap",
                        template="plotly_dark", color_continuous_scale="RdBu",
                        zmin=-1, zmax=1)

    elif chart_type == "pie":
        col = x_col or (cat_cols[0] if cat_cols else df.columns[0])
        vc = df[col].value_counts().reset_index()
        vc.columns = [col, "count"]
        fig = px.pie(vc, names=col, values="count",
                     title=f"Pie Chart – {col}", template="plotly_dark")

    elif chart_type == "bar":
        col = x_col or (cat_cols[0] if cat_cols else df.columns[0])
        vc = df[col].value_counts().reset_index()
        vc.columns = [col, "count"]
        fig = px.bar(vc, x=col, y="count",
                     title=f"Bar Chart – {col}", template="plotly_dark")

    elif chart_type == "correlation":
        corr = df[num_cols].corr() if num_cols else pd.DataFrame()
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
        ))
        fig.update_layout(title="Correlation Matrix", template="plotly_dark")

    else:
        raise ValueError(f"Unknown chart type: {chart_type!r}")

    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig
