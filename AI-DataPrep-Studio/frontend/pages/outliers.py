"""pages/outliers.py - Outlier detection and removal."""

import streamlit as st
from utils.api import get_dataset_info, handle_outliers, visualize
import plotly.io as pio
from utils.helpers import section_header

STRATEGIES = {
    "IQR (Interquartile Range)": "iqr",
    "Z-Score": "zscore",
    "Winsorization": "winsorize",
}


def render():
    section_header("📉", "Outlier Detection", "Detect and handle outliers.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]
    if not num_cols:
        st.warning("No numeric columns found.")
        return

    # Preview boxplots
    with st.expander("📦 Boxplot Preview", expanded=False):
        viz_col = st.selectbox("Select column for boxplot", num_cols)
        if st.button("Show Boxplot"):
            result = visualize({"chart_type": "box", "x_col": viz_col})
            if result and "figure" in result:
                import json
                fig = pio.from_json(json.dumps(result["figure"]))
                st.plotly_chart(fig, use_container_width=True)

    st.divider()

    with st.form("outlier_form"):
        strategy_label = st.selectbox("Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]
        selected_cols = st.multiselect("Columns (empty = all numeric)", num_cols)
        threshold = st.slider("Z-Score Threshold", 1.0, 5.0, 3.0, 0.1)
        win_lower = st.slider("Winsorize Lower %", 0.0, 0.2, 0.05, 0.01)
        win_upper = st.slider("Winsorize Upper %", 0.0, 0.2, 0.05, 0.01)
        submitted = st.form_submit_button("Handle Outliers", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "columns": selected_cols if selected_cols else None,
            "threshold": threshold,
            "limits": [win_lower, win_upper],
        }
        with st.spinner("Processing…"):
            result = handle_outliers(payload)

        if result:
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows Before", result["rows_before"])
            c2.metric("Rows After", result["rows_after"])
            c3.metric("Rows Removed", result["rows_removed"])

            if result.get("outlier_counts_per_column"):
                with st.expander("Outliers per Column"):
                    st.json(result["outlier_counts_per_column"])

            st.success(f"Outlier strategy **{strategy_label}** applied.")
