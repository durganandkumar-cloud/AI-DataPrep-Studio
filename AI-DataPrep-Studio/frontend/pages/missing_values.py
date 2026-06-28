"""pages/missing_values.py - Missing value handling."""

import streamlit as st
from utils.api import get_dataset_info, get_missing_values, handle_missing
from utils.helpers import section_header


STRATEGIES = {
    "Mean": "mean",
    "Median": "median",
    "Mode": "mode",
    "Forward Fill": "ffill",
    "Backward Fill": "bfill",
    "Constant Value": "constant",
    "Drop Rows": "drop_rows",
    "Drop Columns": "drop_cols",
}


def render():
    section_header("🧹", "Missing Values", "Detect and handle missing data.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    mv_result = get_missing_values()
    mv_data = mv_result.get("missing_values", []) if mv_result else []
    missing_cols = [r["column"] for r in mv_data if r["missing_count"] > 0]

    if not missing_cols:
        st.success("🎉 No missing values found in the dataset!")
        return

    st.warning(f"Found missing values in **{len(missing_cols)}** column(s).")

    # Before summary
    with st.expander("View Missing Value Details", expanded=True):
        import pandas as pd
        st.dataframe(pd.DataFrame(mv_data), use_container_width=True)

    st.divider()
    st.markdown("### Configure Strategy")

    with st.form("mv_form"):
        strategy_label = st.selectbox("Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]

        apply_to = st.multiselect(
            "Apply to columns (leave empty = all with missing values)",
            missing_cols,
        )
        fill_value = None
        if strategy == "constant":
            fill_value = st.text_input("Fill value", "0")

        submitted = st.form_submit_button("Apply Strategy", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "columns": apply_to if apply_to else missing_cols,
        }
        if fill_value is not None:
            payload["fill_value"] = fill_value

        with st.spinner("Applying…"):
            result = handle_missing(payload)

        if result:
            c1, c2, c3 = st.columns(3)
            c1.metric("Missing Before", result["missing_before"])
            c2.metric("Missing After", result["missing_after"])
            c3.metric("Rows Remaining", result["rows"])
            st.success(f"Strategy **{strategy_label}** applied successfully.")
