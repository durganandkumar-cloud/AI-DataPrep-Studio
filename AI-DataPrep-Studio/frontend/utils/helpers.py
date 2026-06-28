"""frontend/utils/helpers.py - Shared UI helpers."""

import streamlit as st


def section_header(icon: str, title: str, subtitle: str = "") -> None:
    st.markdown(f"## {icon} {title}")
    if subtitle:
        st.caption(subtitle)
    st.divider()


def success_banner(msg: str) -> None:
    st.success(f"✅ {msg}")


def info_banner(msg: str) -> None:
    st.info(f"ℹ️ {msg}")


def metric_row(metrics: dict) -> None:
    """Render a dict of {label: value} as a metric row."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, value)
