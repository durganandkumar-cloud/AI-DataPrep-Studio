"""pages/feature_selection.py - Feature selection."""

import streamlit as st
from utils.api import get_dataset_info, feature_selection
from utils.helpers import section_header

STRATEGIES = {
    "Variance Threshold": "variance",
    "Correlation-Based": "correlation",
    "SelectKBest": "kbest",
    "Recursive Feature Elimination (RFE)": "rfe",
}


def render():
    section_header("🎯", "Feature Selection", "Select the most relevant features.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])
    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]

    with st.form("fs_form"):
        strategy_label = st.selectbox("Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]

        target_col = st.selectbox("Target Column (for RFE / KBest)", ["None"] + col_names)
        k = st.slider("K – Number of Features to Select", 1, max(len(num_cols), 1), min(5, len(num_cols)))
        variance_threshold = st.number_input("Variance Threshold", value=0.0, min_value=0.0)
        corr_threshold = st.slider("Correlation Threshold (drop if above)", 0.5, 1.0, 0.9)
        task = st.radio("Task Type (for RFE / KBest)", ["classification", "regression"], horizontal=True)

        submitted = st.form_submit_button("Apply Feature Selection", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "target_col": None if target_col == "None" else target_col,
            "k": k,
            "threshold": variance_threshold,
            "corr_threshold": corr_threshold,
            "task": task,
        }
        with st.spinner("Selecting features…"):
            result = feature_selection(payload)

        if result:
            st.success(f"Feature selection complete. **{result['total_columns']}** columns remain.")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**✅ Selected Features**")
                st.write(result.get("selected_features", []))
            with col2:
                st.markdown("**❌ Dropped Features**")
                st.write(result.get("dropped_features", []))

            if result.get("info"):
                with st.expander("Detailed Scores"):
                    st.json(result["info"])
