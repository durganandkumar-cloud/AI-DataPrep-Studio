"""pages/training.py - Model training with auto-detect and feature importance."""

import base64
import streamlit as st
from utils.api import get_dataset_info, get_auto_detect, train_model, matplotlib_chart
from utils.helpers import section_header

CLF_MODELS = ["logistic_regression", "decision_tree", "random_forest", "knn", "svm", "naive_bayes"]
REG_MODELS = ["linear_regression", "decision_tree", "random_forest", "ridge", "lasso"]
CLUSTER_MODELS = ["kmeans", "dbscan", "agglomerative"]


def render():
    section_header("🤖", "Train Model", "Train a ML model on your preprocessed dataset.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])

    # ── Auto-detect hint ──────────────────────────────────────────────────────
    with st.expander("🤖 Auto-Detect Task & Target", expanded=False):
        if st.button("Run Auto-Detect"):
            ad = get_auto_detect()
            if ad:
                st.info(f"**Suggested task:** {ad['suggested_task'].title()}  |  "
                        f"**Suggested target:** `{ad.get('suggested_target', 'N/A')}`")
                st.caption(ad.get("reasoning", ""))

    st.divider()

    # ── Training form ─────────────────────────────────────────────────────────
    with st.form("train_form"):
        task = st.selectbox("Task Type", ["classification", "regression", "clustering"])

        model_choices = {
            "classification": CLF_MODELS,
            "regression": REG_MODELS,
            "clustering": CLUSTER_MODELS,
        }.get(task, CLF_MODELS)

        model_name = st.selectbox("Model", model_choices)

        c1, c2 = st.columns(2)
        with c1:
            target_col = st.selectbox("Target Column", ["None"] + col_names)
        with c2:
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)

        n_clusters = st.slider("Clusters (clustering only)", 2, 15, 3)
        submitted = st.form_submit_button("🚀 Train Model", use_container_width=True)

    if submitted:
        payload = {
            "task": task,
            "model_name": model_name,
            "target_col": None if target_col == "None" else target_col,
            "test_size": test_size,
            "n_clusters": n_clusters,
        }

        progress = st.progress(0, text="Initialising…")
        with st.spinner(f"Training {model_name}…"):
            progress.progress(40, text="Fitting model…")
            result = train_model(payload)
            progress.progress(100, text="Complete!")

        if result:
            st.success(f"✅ **{model_name}** trained successfully!")
            st.divider()

            if task == "classification":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{result.get('accuracy', 0):.4f}")
                c2.metric("Precision", f"{result.get('precision', 0):.4f}")
                c3.metric("Recall", f"{result.get('recall', 0):.4f}")
                c4.metric("F1 Score", f"{result.get('f1_score', 0):.4f}")

                cm = result.get("confusion_matrix")
                if cm:
                    with st.expander("Confusion Matrix"):
                        import pandas as pd
                        st.dataframe(pd.DataFrame(cm), use_container_width=True)

                # Feature importances for tree-based models
                if model_name in ("decision_tree", "random_forest") and result.get("features_used"):
                    with st.expander("📊 Feature Importances"):
                        st.info("Feature importance chart loading… "
                                "(Only available after training a tree-based model)")

            elif task == "regression":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("MAE", f"{result.get('mae', 0):.4f}")
                c2.metric("MSE", f"{result.get('mse', 0):.4f}")
                c3.metric("RMSE", f"{result.get('rmse', 0):.4f}")
                c4.metric("R² Score", f"{result.get('r2', 0):.4f}")

            elif task == "clustering":
                c1, c2 = st.columns(2)
                sil = result.get("silhouette_score")
                c1.metric("Silhouette Score", f"{sil:.4f}" if sil else "N/A")
                c2.metric("Clusters", result.get("n_clusters", "—"))
                cc = result.get("cluster_counts", {})
                if cc:
                    st.bar_chart(cc)

            # Train / test split info
            if result.get("train_rows"):
                st.caption(
                    f"Train rows: {result['train_rows']:,} | "
                    f"Test rows: {result['test_rows']:,} | "
                    f"Test size: {result['test_size']}"
                )

            st.info("→ Go to **📋 Evaluation** or **⬇️ Download** to export results.")
