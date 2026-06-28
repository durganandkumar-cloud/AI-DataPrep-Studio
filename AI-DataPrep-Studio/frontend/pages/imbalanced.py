"""pages/imbalanced.py - Imbalanced data handling."""

import plotly.express as px
import streamlit as st
from utils.api import get_dataset_info, handle_imbalanced
from utils.helpers import section_header

STRATEGIES = {
    "SMOTE": "smote",
    "Random Over Sampling": "oversample",
    "Random Under Sampling": "undersample",
    "ADASYN": "adasyn",
}


def render():
    section_header("⚖️", "Imbalanced Data", "Balance class distributions.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])

    with st.form("imb_form"):
        strategy_label = st.selectbox("Resampling Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]
        target_col = st.selectbox("Target Column (class label)", col_names)
        submitted = st.form_submit_button("Apply Strategy", use_container_width=True)

    if submitted:
        payload = {"strategy": strategy, "target_col": target_col}
        with st.spinner(f"Applying {strategy_label}…"):
            result = handle_imbalanced(payload)

        if result:
            st.success(f"**{strategy_label}** applied successfully.")

            c1, c2 = st.columns(2)
            c1.metric("Rows Before", result["rows_before"])
            c2.metric("Rows After", result["rows_after"])

            # Before/after distribution charts
            before = result["before_distribution"]
            after = result["after_distribution"]

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Before**")
                fig_b = px.bar(
                    x=list(before.keys()), y=list(before.values()),
                    labels={"x": target_col, "y": "Count"},
                    title="Class Distribution Before",
                )
                st.plotly_chart(fig_b, use_container_width=True)
            with col_b:
                st.markdown("**After**")
                fig_a = px.bar(
                    x=list(after.keys()), y=list(after.values()),
                    labels={"x": target_col, "y": "Count"},
                    title="Class Distribution After",
                )
                st.plotly_chart(fig_a, use_container_width=True)
