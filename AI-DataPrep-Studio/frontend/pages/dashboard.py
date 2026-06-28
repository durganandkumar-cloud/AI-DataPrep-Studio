"""pages/dashboard.py - Home dashboard with auto-detect and dataset status."""

import streamlit as st
from utils.api import get_dataset_info, get_auto_detect, reset_dataset, get_preview


def render():
    st.markdown("# 🧪 AI DataPrep Studio")
    st.markdown("### *Upload Any Dataset. Clean. Analyze. Train. Download.*")
    st.divider()

    info = get_dataset_info()

    if not info:
        # Welcome state
        col1, col2, col3 = st.columns(3)
        col1.info("**Step 1 → Upload**\nStart by uploading a CSV or Excel file.")
        col2.info("**Step 2 → Preprocess**\nClean, encode, scale, and engineer features.")
        col3.info("**Step 3 → Train & Download**\nTrain a model and export everything.")
        st.divider()
        st.warning("👈 Go to **📂 Upload Dataset** to get started.")
        return

    # ── Dataset KPIs ──────────────────────────────────────────────────────────
    st.markdown("### 📊 Dataset Status")
    total_missing = sum(info.get("missing_values", {}).values())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{info['rows']:,}")
    c2.metric("Columns", info["columns"])
    c3.metric("Missing Cells", total_missing,
              delta=f"{round(total_missing/(info['rows']*info['columns'])*100,1)}%",
              delta_color="inverse")
    c4.metric("Duplicate Rows", info["duplicate_rows"])
    c5.metric("Memory (KB)", info["memory_usage_kb"])

    # ── Auto-detect ───────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 🤖 Auto-Detect ML Task")
    with st.form("autodetect_form"):
        col_names = info.get("column_names", [])
        target = st.selectbox("Hint: Which column is your target? (optional)",
                              ["Auto-detect"] + col_names)
        run = st.form_submit_button("Run Auto-Detect", use_container_width=True)

    if run:
        result = get_auto_detect("" if target == "Auto-detect" else target)
        if result:
            task_colors = {"classification": "🔵", "regression": "🟢", "clustering": "🟡"}
            task = result["suggested_task"]
            icon = task_colors.get(task, "⚪")
            st.success(f"{icon} **Suggested Task:** {task.title()}")
            if result.get("suggested_target"):
                st.info(f"🎯 **Suggested Target Column:** `{result['suggested_target']}`")
            st.caption(result.get("reasoning", ""))

            with st.expander("Dataset Profile"):
                profile = result.get("profile", {})
                p1, p2, p3 = st.columns(3)
                p1.metric("Numeric Cols", len(profile.get("numeric_columns", [])))
                p2.metric("Categorical Cols", len(profile.get("categorical_columns", [])))
                p3.metric("Missing %", f"{profile.get('missing_percent', 0):.1f}%")

    # ── Preview ───────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 👀 Data Preview")
    col_a, col_b = st.columns([3, 1])
    with col_b:
        n_rows = st.number_input("Rows to show", min_value=5, max_value=200, value=10, step=5)
    preview = get_preview(n=n_rows)
    if preview:
        import pandas as pd
        df_preview = pd.DataFrame(preview["rows"])
        st.dataframe(df_preview, use_container_width=True)

    # ── Reset ─────────────────────────────────────────────────────────────────
    st.divider()
    with st.expander("⚠️ Reset Dataset to Original"):
        st.warning("This will undo **all** preprocessing and restore the original uploaded file.")
        if st.button("Reset to Original", type="primary"):
            result = reset_dataset()
            if result:
                st.success(f"Dataset reset. {result['rows']} rows × {result['columns']} columns.")
                st.rerun()

    # ── Workflow guide ────────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### ✨ Recommended Preprocessing Order")
    steps = [
        ("1️⃣", "Missing Values", "Handle nulls before anything else."),
        ("2️⃣", "Encoding", "Convert categoricals to numbers."),
        ("3️⃣", "Outlier Detection", "Remove or cap extreme values."),
        ("4️⃣", "Scaling", "Normalise numeric ranges."),
        ("5️⃣", "Feature Engineering", "Create new features if needed."),
        ("6️⃣", "Feature Selection / PCA", "Reduce dimensionality."),
        ("7️⃣", "Imbalanced Data", "Balance classes if needed."),
        ("8️⃣", "Train Model", "Fit and evaluate a model."),
        ("9️⃣", "Download", "Export CSV, model, and report."),
    ]
    for icon, title, desc in steps:
        st.markdown(f"**{icon} {title}** – {desc}")
