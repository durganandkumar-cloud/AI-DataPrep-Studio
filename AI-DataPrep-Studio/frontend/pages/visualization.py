"""pages/visualization.py - Interactive Plotly + Matplotlib/Seaborn charts."""

import json
import base64
import streamlit as st
import plotly.io as pio
from utils.api import get_dataset_info, visualize, matplotlib_chart
from utils.helpers import section_header

PLOTLY_CHARTS = ["histogram", "scatter", "box", "heatmap", "pie", "bar", "correlation"]
MPL_CHARTS = ["distribution", "pairplot", "boxplot", "correlation", "class_dist"]


def render():
    section_header("📈", "Visualization", "Interactive Plotly charts + Matplotlib/Seaborn plots.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])
    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]
    cat_cols = [c for c in col_names if c not in num_cols]

    tab_plotly, tab_mpl = st.tabs(["🎨 Plotly (Interactive)", "📊 Matplotlib / Seaborn"])

    # ── Plotly ─────────────────────────────────────────────────────────────
    with tab_plotly:
        with st.form("plotly_form"):
            chart_type = st.selectbox("Chart Type", PLOTLY_CHARTS)
            c1, c2 = st.columns(2)
            with c1:
                x_col = st.selectbox("X Column", ["— auto —"] + col_names)
            with c2:
                y_col = st.selectbox("Y Column", ["— auto —"] + num_cols)
            color_col = st.selectbox("Color By", ["None"] + col_names)
            nbins = st.slider("Bins (histogram only)", 5, 100, 30)
            submitted = st.form_submit_button("Generate Chart ✨", use_container_width=True)

        if submitted:
            payload = {
                "chart_type": chart_type,
                "x_col": None if x_col == "— auto —" else x_col,
                "y_col": None if y_col == "— auto —" else y_col,
                "color_col": None if color_col == "None" else color_col,
                "nbins": nbins,
            }
            with st.spinner("Rendering…"):
                result = visualize(payload)
            if result and "figure" in result:
                fig = pio.from_json(json.dumps(result["figure"]))
                st.plotly_chart(fig, use_container_width=True)

    # ── Matplotlib / Seaborn ───────────────────────────────────────────────
    with tab_mpl:
        chart_type_mpl = st.selectbox("Chart Type", MPL_CHARTS, key="mpl_type")

        payload_mpl: dict = {"chart_type": chart_type_mpl}

        if chart_type_mpl == "distribution":
            col = st.selectbox("Column", num_cols, key="dist_col")
            payload_mpl["column"] = col

        elif chart_type_mpl == "pairplot":
            selected = st.multiselect("Numeric columns (max 6)", num_cols, default=num_cols[:4])
            hue = st.selectbox("Hue (color by)", ["None"] + cat_cols, key="pp_hue")
            payload_mpl["columns"] = selected or None
            payload_mpl["hue"] = None if hue == "None" else hue

        elif chart_type_mpl == "boxplot":
            selected = st.multiselect("Columns (max 10)", num_cols, default=num_cols[:6])
            payload_mpl["columns"] = selected or None

        elif chart_type_mpl == "class_dist":
            target = st.selectbox("Target Column", col_names, key="cd_target")
            payload_mpl["target_col"] = target

        if st.button("Generate Plot 🖼️", use_container_width=True):
            with st.spinner("Rendering Seaborn plot…"):
                result = matplotlib_chart(payload_mpl)
            if result and "image_b64" in result:
                img_bytes = base64.b64decode(result["image_b64"])
                st.image(img_bytes, use_column_width=True)
