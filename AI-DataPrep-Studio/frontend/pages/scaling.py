"""pages/scaling.py - Feature scaling."""

import pandas as pd
import streamlit as st
from utils.api import get_dataset_info, scale
from utils.helpers import section_header

STRATEGIES = {
    "Standard Scaler (Z-Score)": "standard",
    "MinMax Scaler (0–1)": "minmax",
    "Robust Scaler (IQR)": "robust",
    "Normalizer (L2 norm)": "normalizer",
}


def render():
    section_header("📏", "Scaling", "Normalise numeric features.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]

    if not num_cols:
        st.warning("No numeric columns found.")
        return

    st.info(f"**{len(num_cols)}** numeric column(s) available for scaling.")

    with st.form("scale_form"):
        strategy_label = st.selectbox("Scaling Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]
        selected = st.multiselect("Columns to scale (empty = all numeric)", num_cols)
        submitted = st.form_submit_button("Apply Scaling", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "columns": selected if selected else None,
        }
        with st.spinner("Scaling…"):
            result = scale(payload)

        if result:
            st.success(f"**{strategy_label}** applied to {result['columns_scaled']}.")
            tab1, tab2 = st.tabs(["Before", "After"])
            with tab1:
                st.dataframe(pd.DataFrame(result["before_stats"]), use_container_width=True)
            with tab2:
                st.dataframe(pd.DataFrame(result["after_stats"]), use_container_width=True)
