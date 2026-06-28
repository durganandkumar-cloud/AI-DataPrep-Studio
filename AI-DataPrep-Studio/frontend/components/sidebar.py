"""
components/sidebar.py
Helpers to show dataset status in the sidebar.
"""

import streamlit as st
from utils.api import get_dataset_info


def dataset_status_sidebar() -> None:
    """Renders a compact dataset status block at the bottom of the sidebar."""
    info = get_dataset_info()
    if info:
        st.sidebar.divider()
        st.sidebar.markdown("**📊 Current Dataset**")
        st.sidebar.caption(
            f"Rows: **{info['rows']:,}** | Cols: **{info['columns']}** | "
            f"Missing: **{sum(info['missing_values'].values())}**"
        )
    else:
        st.sidebar.divider()
        st.sidebar.caption("⚠️ No dataset loaded")
