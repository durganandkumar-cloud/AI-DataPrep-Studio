"""pages/upload.py - Dataset upload page."""

import io
import pandas as pd
import streamlit as st
from utils.api import upload_file
from utils.helpers import section_header


def render():
    section_header("📂", "Upload Dataset", "Upload a CSV or Excel file to get started.")

    uploaded = st.file_uploader(
        "Choose a file",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, Excel (.xlsx / .xls)",
    )

    if uploaded is not None:
        with st.spinner("Uploading and parsing dataset…"):
            result = upload_file(uploaded.read(), uploaded.name)

        if result:
            st.success(f"✅ **{uploaded.name}** uploaded successfully!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", f"{result['rows']:,}")
            col2.metric("Columns", result["columns"])
            col3.metric("File", uploaded.name)

            st.divider()
            st.markdown("### 👀 Data Preview (first 20 rows)")

            # Re-read for preview
            uploaded.seek(0)
            if uploaded.name.endswith(".csv"):
                df_preview = pd.read_csv(io.BytesIO(uploaded.read()))
            else:
                df_preview = pd.read_excel(io.BytesIO(uploaded.read()))

            st.dataframe(df_preview.head(20), use_container_width=True)

            with st.expander("Column Names"):
                st.write(result.get("column_names", []))
