"""
ml/plots.py
Matplotlib & Seaborn chart generators.
Each function returns a base64-encoded PNG string suitable for
embedding in a JSON response or an <img> tag.
"""

from __future__ import annotations
import base64
import io
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Shared style
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 13})


def _to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return data


# ── Distribution plot ─────────────────────────────────────────────────────────

def distribution_plot(df: pd.DataFrame, column: str) -> str:
    """KDE + histogram for a single numeric column."""
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[column].dropna(), kde=True, ax=ax, color="#4f86c6")
    ax.set_title(f"Distribution – {column}")
    ax.set_xlabel(column)
    return _to_b64(fig)


# ── Pairplot ──────────────────────────────────────────────────────────────────

def pair_plot(df: pd.DataFrame, columns: Optional[List[str]] = None,
              hue: Optional[str] = None) -> str:
    """Seaborn pairplot. Returns base64 PNG."""
    num_cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    # Cap at 6 columns to keep it readable
    num_cols = num_cols[:6]
    sub = df[num_cols + ([hue] if hue and hue not in num_cols else [])].dropna()
    grid = sns.pairplot(sub, hue=hue if hue in sub.columns else None, diag_kind="kde")
    buf = io.BytesIO()
    grid.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()
    return data


# ── Boxplot ───────────────────────────────────────────────────────────────────

def boxplot(df: pd.DataFrame, columns: Optional[List[str]] = None) -> str:
    """Side-by-side boxplots for numeric columns."""
    num_cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    num_cols = num_cols[:10]  # cap
    melted = df[num_cols].melt(var_name="Feature", value_name="Value")
    fig, ax = plt.subplots(figsize=(max(7, len(num_cols) * 1.2), 5))
    sns.boxplot(data=melted, x="Feature", y="Value", ax=ax, palette="muted")
    ax.set_title("Boxplots – Numeric Features")
    plt.xticks(rotation=45, ha="right")
    return _to_b64(fig)


# ── Correlation heatmap ───────────────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame) -> str:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        raise ValueError("No numeric columns for correlation heatmap.")
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(max(6, len(num_cols)), max(5, len(num_cols) - 1)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap")
    return _to_b64(fig)


# ── Class distribution bar ────────────────────────────────────────────────────

def class_distribution(df: pd.DataFrame, target_col: str) -> str:
    vc = df[target_col].value_counts().reset_index()
    vc.columns = [target_col, "count"]
    fig, ax = plt.subplots(figsize=(max(5, len(vc) * 0.8), 4))
    sns.barplot(data=vc, x=target_col, y="count", palette="viridis", ax=ax)
    ax.set_title(f"Class Distribution – {target_col}")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha="center", va="bottom", fontsize=10)
    return _to_b64(fig)


# ── Feature importance bar ────────────────────────────────────────────────────

def feature_importance_plot(features: List[str], importances: List[float]) -> str:
    pairs = sorted(zip(importances, features), reverse=True)[:20]
    imp, feat = zip(*pairs)
    fig, ax = plt.subplots(figsize=(7, max(4, len(feat) * 0.35)))
    sns.barplot(x=list(imp), y=list(feat), palette="Blues_d", ax=ax)
    ax.set_title("Feature Importances")
    ax.set_xlabel("Importance")
    return _to_b64(fig)
