"""pages/training.py - Model training page."""

import streamlit as st
from utils.api import get_dataset_info, train_model
from utils.helpers import section_header

CLF_MODELS = [
    "logistic_regression", "decision_tree", "random_forest",
    "knn", "svm", "naive_bayes",
]
REG_MODELS = [
    "linear_regression", "decision_tree", "random_forest", "ridge", "lasso",
]
CLUSTER_MODELS = ["kmeans", "dbscan", "agglomerative"]


def render():
    section_header("🤖", "Train Model", "Train a ML model on your preprocessed dataset.")

    info = get_dataset_info()
    if not info:
        st.warning("No dataset loaded.")
        return

    col_names = info.get("column_names", [])

    with st.form("train_form"):
        task = st.selectbox("Task Type", ["classification", "regression", "clustering"])

        model_choices = {
            "classification": CLF_MODELS,
            "regression": REG_MODELS,
            "clustering": CLUSTER_MODELS,
        }.get(task, CLF_MODELS)

        model_name = st.selectbox("Model", model_choices)
        target_col = st.selectbox(
            "Target Column (not needed for clustering)",
            ["None"] + col_names,
        )
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        n_clusters = st.slider("Number of Clusters (clustering only)", 2, 10, 3)

        submitted = st.form_submit_button("🚀 Train Model", use_container_width=True)

    if submitted:
        payload = {
            "task": task,
            "model_name": model_name,
            "target_col": None if target_col == "None" else target_col,
            "test_size": test_size,
            "n_clusters": n_clusters,
        }

        with st.spinner(f"Training {model_name}…"):
            progress = st.progress(0, text="Initialising…")
            progress.progress(30, text="Fitting model…")
            result = train_model(payload)
            progress.progress(100, text="Done!")

        if result:
            st.success(f"✅ **{model_name}** trained successfully!")

            if task == "classification":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{result['accuracy']:.4f}")
                c2.metric("Precision", f"{result['precision']:.4f}")
                c3.metric("Recall", f"{result['recall']:.4f}")
                c4.metric("F1 Score", f"{result['f1_score']:.4f}")

                with st.expander("Confusion Matrix"):
                    st.table(result["confusion_matrix"])

            elif task == "regression":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("MAE", f"{result['mae']:.4f}")
                c2.metric("MSE", f"{result['mse']:.4f}")
                c3.metric("RMSE", f"{result['rmse']:.4f}")
                c4.metric("R² Score", f"{result['r2']:.4f}")

            elif task == "clustering":
                c1, c2 = st.columns(2)
                c1.metric("Silhouette Score",
                          f"{result['silhouette_score']:.4f}" if result.get("silhouette_score") else "N/A")
                c2.metric("Clusters", result.get("n_clusters", "—"))
                with st.expander("Cluster Counts"):
                    st.json(result.get("cluster_counts", {}))

            st.info("Go to **📋 Evaluation** or **⬇️ Download** to export results.")
