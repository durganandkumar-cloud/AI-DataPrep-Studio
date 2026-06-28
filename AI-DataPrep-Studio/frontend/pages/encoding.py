"""pages/encoding.py - Categorical encoding."""

import streamlit as st
from utils.api import get_dataset_info, encode
from utils.helpers import section_header

STRATEGIES = {
    "Label Encoding": "label",
    "One-Hot Encoding": "onehot",
    "Ordinal Encoding": "ordinal",
}


def render():
    section_header("🔤", "Encoding", "Convert categorical columns to numeric.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    dtypes = info.get("dtypes", {})
    cat_cols = [c for c, t in dtypes.items()
                if "object" in t or "category" in t or "bool" in t]

    if not cat_cols:
        st.success("No categorical columns detected.")
        return

    st.info(f"Detected **{len(cat_cols)}** categorical column(s): {', '.join(cat_cols)}")

    with st.form("enc_form"):
        strategy_label = st.selectbox("Encoding Strategy", list(STRATEGIES.keys()))
        strategy = STRATEGIES[strategy_label]

        selected = st.multiselect(
            "Select columns (leave empty = all categorical)",
            cat_cols,
        )

        submitted = st.form_submit_button("Apply Encoding", use_container_width=True)

    if submitted:
        payload = {
            "strategy": strategy,
            "columns": selected if selected else None,
        }
        with st.spinner("Encoding…"):
            result = encode(payload)

        if result:
            st.success(f"**{strategy_label}** applied to: {result['columns_encoded']}")
            st.metric("Total Columns After Encoding", result["total_columns"])
            with st.expander("New Column List"):
                st.write(result["new_columns"])
