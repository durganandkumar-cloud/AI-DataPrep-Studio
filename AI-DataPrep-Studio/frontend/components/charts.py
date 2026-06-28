"""
components/charts.py
Reusable Streamlit chart rendering components.
"""

from __future__ import annotations
import base64
import json
from typing import Optional

import plotly.io as pio
import streamlit as st

from utils.api import visualize, BASE_URL
import requests


def plotly_chart(payload: dict, key: str = "chart") -> None:
    """Fetch a Plotly chart from the backend and render it."""
    result = visualize(payload)
    if result and "figure" in result:
        fig = pio.from_json(json.dumps(result["figure"]))
        st.plotly_chart(fig, use_container_width=True, key=key)


def matplotlib_chart(payload: dict, caption: str = "") -> None:
    """Fetch a Matplotlib/Seaborn base64 PNG and render it."""
    try:
        resp = requests.post(f"{BASE_URL}/visualization/matplotlib", json=payload)
        data = resp.json()
        if data.get("status") == "success" and "image_b64" in data:
            img_bytes = base64.b64decode(data["image_b64"])
            st.image(img_bytes, caption=caption, use_column_width=True)
        else:
            st.error(f"Chart error: {data.get('detail', 'Unknown')}")
    except Exception as exc:
        st.error(f"Failed to load chart: {exc}")


def metric_cards(metrics: dict, n_cols: int = 4) -> None:
    """Render a dict of {label: value} as metric cards."""
    items = list(metrics.items())
    cols = st.columns(min(n_cols, len(items)))
    for i, (label, value) in enumerate(items):
        cols[i % n_cols].metric(label, value)


def status_badge(label: str, value: str, color: str = "blue") -> None:
    """Render a coloured badge using st.markdown."""
    colors = {
        "blue": "#3b82f6", "green": "#22c55e",
        "red": "#ef4444", "yellow": "#eab308", "gray": "#6b7280",
    }
    hex_color = colors.get(color, colors["blue"])
    st.markdown(
        f'<span style="background:{hex_color};color:white;padding:3px 10px;'
        f'border-radius:12px;font-size:12px;font-weight:600">'
        f'{label}: {value}</span>',
        unsafe_allow_html=True,
    )
