"""pages/visualization.py - Interactive charts."""

import streamlit as st
import plotly.graph_objects as go

from utils.api import get_dataset_info, visualize
from utils.helpers import section_header


CHART_TYPES = [
    "histogram",
    "scatter",
    "box",
    "heatmap",
    "pie",
    "bar",
    "correlation",
]


def render():
    section_header(
        "📈",
        "Visualization",
        "Explore your data with interactive charts."
    )

    info = get_dataset_info()

    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])

    num_cols = [
        c for c, t in info.get("dtypes", {}).items()
        if "int" in t.lower() or "float" in t.lower()
    ]

    with st.form("viz_form"):

        chart_type = st.selectbox(
            "Chart Type",
            CHART_TYPES
        )

        c1, c2 = st.columns(2)

        with c1:
            x_col = st.selectbox(
                "X Column",
                ["— auto —"] + col_names
            )

        with c2:
            y_col = st.selectbox(
                "Y Column (scatter)",
                ["— auto —"] + num_cols
            )

        color_col = st.selectbox(
            "Color By (scatter)",
            ["None"] + col_names
        )

        nbins = st.slider(
            "Bins (histogram)",
            5,
            100,
            30
        )

        submitted = st.form_submit_button(
            "Generate Chart",
            use_container_width=True
        )

    if submitted:

        payload = {
            "chart_type": chart_type,
            "x_col": None if x_col == "— auto —" else x_col,
            "y_col": None if y_col == "— auto —" else y_col,
            "color_col": None if color_col == "None" else color_col,
            "nbins": nbins,
        }

        with st.spinner("Generating chart..."):
            result = visualize(payload)

        if not result:
            st.error("No response received from API.")
            return

        if result.get("status") != "success":
            st.error(result.get("message", "Visualization failed."))
            return

        if "figure" not in result:
            st.error("API did not return a figure.")
            return

        try:
            fig_data = result["figure"]

            # If backend returned a dict
            if isinstance(fig_data, dict):
                fig = go.Figure(fig_data)

            # If backend returned JSON string
            elif isinstance(fig_data, str):
                import plotly.io as pio
                fig = pio.from_json(fig_data)

            else:
                st.error(f"Unsupported figure type: {type(fig_data)}")
                return

            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.exception(e)