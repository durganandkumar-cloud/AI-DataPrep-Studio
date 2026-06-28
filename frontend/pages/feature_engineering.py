"""pages/feature_engineering.py - Feature transformations."""

import streamlit as st
from utils.api import get_dataset_info, feature_engineering
from utils.helpers import section_header

STRATEGIES = {
    "Log Transformation": "log",
    "Square Root": "sqrt",
    "Box-Cox": "boxcox",
    "Yeo-Johnson": "yeojohnson",
    "Polynomial Features": "polynomial",
}


def render():
    section_header("⚙️", "Feature Engineering", "Create new features from existing ones.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]
    if not num_cols:
        st.warning("No numeric columns available.")
        return

    with st.form("fe_form"):
        strategy_label = st.selectbox("Transformation", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]
        selected = st.multiselect("Columns (empty = all numeric)", num_cols)
        degree = 2
        if strategy == "polynomial":
            degree = st.slider("Polynomial Degree", 2, 4, 2)
        submitted = st.form_submit_button("Apply Transformation", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "columns": selected if selected else None,
            "degree": degree,
        }
        with st.spinner("Transforming…"):
            result = feature_engineering(payload)

        if result:
            st.success(f"**{strategy_label}** applied.")
            st.metric("Total Columns Now", result["total_columns"])
            if result.get("new_columns_added"):
                with st.expander("New Columns Added"):
                    st.write(result["new_columns_added"])
