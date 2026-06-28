"""pages/pca.py - PCA analysis page."""

import json
import streamlit as st
import plotly.io as pio
from utils.api import get_dataset_info, apply_pca
from utils.helpers import section_header


def render():
    section_header("📉", "PCA", "Reduce dimensionality with Principal Component Analysis.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    dtypes = info.get("dtypes", {})
    num_cols = [c for c, t in dtypes.items() if "int" in t or "float" in t]
    max_comp = max(len(num_cols), 1)

    with st.form("pca_form"):
        n_components = st.slider("Number of Components", 1, max_comp, min(max_comp, 5))
        apply = st.checkbox("Replace dataset with PCA components", value=False)
        submitted = st.form_submit_button("Run PCA", use_container_width=True)

    if submitted:
        payload = {"n_components": n_components, "apply": apply}
        with st.spinner("Running PCA…"):
            result = apply_pca(payload)

        if result:
            st.success(f"PCA completed with **{result['n_components']}** components.")

            c1, c2 = st.columns(2)
            c1.metric("Components", result["n_components"])
            c2.metric(
                "Total Variance Explained",
                f"{result['cumulative_variance'][-1]*100:.1f}%",
            )

            tab1, tab2 = st.tabs(["Cumulative Variance", "PCA Scatter"])
            with tab1:
                fig = pio.from_json(json.dumps(result["variance_figure"]))
                st.plotly_chart(fig, use_container_width=True)
            with tab2:
                fig2 = pio.from_json(json.dumps(result["scatter_figure"]))
                st.plotly_chart(fig2, use_container_width=True)

            with st.expander("Explained Variance Ratio per Component"):
                for i, v in enumerate(result["explained_variance_ratio"], 1):
                    st.progress(v, text=f"PC{i}: {v*100:.2f}%")

            if apply:
                st.info("Dataset has been replaced with PCA components.")
