"""routers/pca.py - Principal Component Analysis."""

import json
import numpy as np
import pandas as pd
import plotly.express as px
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from utils.state import load_current, save_current
from utils.responses import ok, error

router = APIRouter()


class PCARequest(BaseModel):
    n_components: Optional[int] = None   # None → auto (keep 95 % variance)
    apply: Optional[bool] = False        # if True, replace dataset with PCA components


@router.post("/pca")
def apply_pca(req: PCARequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        return error("No numeric columns found.")

    X = df[num_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n = req.n_components or min(len(num_cols), len(X))

    try:
        pca = PCA(n_components=n)
        components = pca.fit_transform(X_scaled)
    except Exception as exc:
        return error(str(exc))

    evr = pca.explained_variance_ratio_.tolist()
    cum_evr = np.cumsum(evr).tolist()

    # Scree / cumulative variance figure
    fig_var = px.line(
        x=list(range(1, len(evr) + 1)),
        y=cum_evr,
        labels={"x": "Number of Components", "y": "Cumulative Explained Variance"},
        title="PCA – Cumulative Explained Variance",
        markers=True,
    )
    fig_var.add_hline(y=0.95, line_dash="dash", line_color="red",
                      annotation_text="95 % threshold")

    # 2D scatter of first two PCs
    pc_df = pd.DataFrame(components[:, :2], columns=["PC1", "PC2"])
    fig_scatter = px.scatter(pc_df, x="PC1", y="PC2", title="PCA – First Two Components",
                             opacity=0.6)

    result = {
        "n_components": n,
        "explained_variance_ratio": evr,
        "cumulative_variance": cum_evr,
        "variance_figure": json.loads(fig_var.to_json()),
        "scatter_figure": json.loads(fig_scatter.to_json()),
    }

    if req.apply:
        comp_cols = [f"PC{i + 1}" for i in range(n)]
        pca_df = pd.DataFrame(components, columns=comp_cols, index=X.index)
        non_numeric = df.select_dtypes(exclude=np.number)
        df_out = pd.concat([non_numeric.loc[X.index].reset_index(drop=True),
                            pca_df.reset_index(drop=True)], axis=1)
        save_current(df_out)
        result["applied"] = True
        result["new_columns"] = comp_cols

    return ok(result)
