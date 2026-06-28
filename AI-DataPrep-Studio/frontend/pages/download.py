"""pages/download.py - Download processed files."""

import streamlit as st
from utils.api import download_csv, download_model, download_report
from utils.helpers import section_header


def render():
    section_header("⬇️", "Download", "Export your processed data, model, and report.")

    st.markdown("### 📦 Available Downloads")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📄 Processed Dataset")
        st.caption("Download the current processed CSV.")
        if st.button("Download CSV", use_container_width=True):
            data = download_csv()
            if data:
                st.download_button(
                    label="💾 Save CSV",
                    data=data,
                    file_name="processed_dataset.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.error("No processed dataset available.")

    with col2:
        st.markdown("#### 🤖 Trained Model")
        st.caption("Download the trained model as a .pkl file.")
        if st.button("Download Model", use_container_width=True):
            data = download_model()
            if data:
                st.download_button(
                    label="💾 Save Model",
                    data=data,
                    file_name="trained_model.pkl",
                    mime="application/octet-stream",
                    use_container_width=True,
                )
            else:
                st.error("No trained model available.")

    with col3:
        st.markdown("#### 📋 Evaluation Report")
        st.caption("Download evaluation metrics as JSON.")
        if st.button("Download Report", use_container_width=True):
            data = download_report()
            if data:
                st.download_button(
                    label="💾 Save Report",
                    data=data,
                    file_name="evaluation_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.error("No evaluation report available.")

    st.divider()
    st.markdown("""
    **Tip:** Complete all preprocessing steps before downloading for the best results.
    The model `.pkl` file can be loaded with `joblib.load('trained_model.pkl')`.
    """)
