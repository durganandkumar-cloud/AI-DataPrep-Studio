"""pages/dashboard.py - Home dashboard."""

import streamlit as st
from utils.api import get_dataset_info


def render():
    st.markdown("# AI DataPrep Studio")
    st.markdown("### Upload Any Dataset. Clean. Analyze. Train. Download.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.info("**Step 1 → Upload**\nStart by uploading a CSV or Excel file.")
    col2.info("**Step 2 → Preprocess**\nClean, encode, scale, and engineer features.")
    col3.info("**Step 3 → Train & Download**\nTrain a model and export everything.")

    st.divider()

    info = get_dataset_info()
    if info:
        st.markdown("### 📊 Current Dataset Status")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{info.get('rows', 0):,}")
        c2.metric("Columns", info.get("columns", 0))
        c3.metric("Missing Values", sum(info.get("missing_values", {}).values()))
        c4.metric("Duplicate Rows", info.get("duplicate_rows", 0))

        with st.expander("Column Overview"):
            dtypes = info.get("dtypes", {})
            missing = info.get("missing_values", {})
            rows = [
                {"Column": c, "Type": dtypes.get(c, ""), "Missing": missing.get(c, 0)}
                for c in info.get("column_names", [])
            ]
            st.dataframe(rows, use_container_width=True)
    else:
        st.warning("No dataset loaded yet. Go to **📂 Upload Dataset** to get started.")

    st.divider()
    st.markdown("#### ✨ Supported ML Workflows")
    t1, t2, t3 = st.tabs(["🔵 Classification", "🟢 Regression", "🟡 Clustering"])
    with t1:
        st.markdown("- Logistic Regression · Decision Tree · Random Forest\n"
                    "- KNN · SVM · Naive Bayes")
    with t2:
        st.markdown("- Linear Regression · Ridge · Lasso\n"
                    "- Decision Tree · Random Forest Regressor")
    with t3:
        st.markdown("- KMeans · DBSCAN · Agglomerative Clustering")
