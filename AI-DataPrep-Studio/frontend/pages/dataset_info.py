"""pages/dataset_info.py - Dataset information and statistics."""

import pandas as pd
import streamlit as st
from utils.api import get_dataset_info, get_summary, get_missing_values
from utils.helpers import section_header


def render():
    section_header("📊", "Dataset Information", "Explore structure, types, and statistics.")

    tab1, tab2, tab3 = st.tabs(["📋 Overview", "📈 Statistics", "❓ Missing Values"])

    with tab1:
        info = get_dataset_info()
        if not info:
            st.warning("No dataset loaded.")
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{info['rows']:,}")
        c2.metric("Columns", info["columns"])
        c3.metric("Duplicate Rows", info["duplicate_rows"])
        c4.metric("Memory (KB)", info["memory_usage_kb"])

        st.divider()
        st.markdown("### Column Details")
        rows = [
            {
                "Column": c,
                "Type": info["dtypes"].get(c),
                "Missing": info["missing_values"].get(c, 0),
                "Unique": info["unique_values"].get(c, 0),
            }
            for c in info["column_names"]
        ]
        st.dataframe(rows, use_container_width=True)

    with tab2:
        summary = get_summary()
        if summary:
            df_s = pd.DataFrame(summary["summary"])
            st.dataframe(df_s, use_container_width=True)

    with tab3:
        mv = get_missing_values()
        if mv:
            mv_data = mv["missing_values"]
            df_mv = pd.DataFrame(mv_data)
            total_missing = df_mv["missing_count"].sum()
            st.metric("Total Missing Cells", int(total_missing))
            st.dataframe(df_mv.style.background_gradient(
                subset=["missing_percent"], cmap="Reds"
            ), use_container_width=True)
