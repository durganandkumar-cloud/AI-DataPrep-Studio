"""pages/evaluation.py - Model evaluation results."""

import streamlit as st
from utils.api import get_evaluation
from utils.helpers import section_header


def render():
    section_header("📋", "Evaluation", "View model performance metrics.")

    result = get_evaluation()
    if not result:
        st.warning("No evaluation report found. Please train a model first.")
        return

    report = result.get("report", {})
    task = report.get("task", "")
    model = report.get("model", "")

    st.markdown(f"### Model: `{model}` | Task: `{task}`")
    st.divider()

    if task == "classification":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{report['accuracy']:.4f}")
        c2.metric("Precision", f"{report['precision']:.4f}")
        c3.metric("Recall", f"{report['recall']:.4f}")
        c4.metric("F1 Score", f"{report['f1_score']:.4f}")

        st.markdown("#### Confusion Matrix")
        cm = report.get("confusion_matrix", [])
        if cm:
            st.table(cm)

        st.markdown("#### Train / Test Split")
        col1, col2 = st.columns(2)
        col1.metric("Train Rows", report.get("train_rows", "—"))
        col2.metric("Test Rows", report.get("test_rows", "—"))

    elif task == "regression":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{report['mae']:.4f}")
        c2.metric("MSE", f"{report['mse']:.4f}")
        c3.metric("RMSE", f"{report['rmse']:.4f}")
        c4.metric("R² Score", f"{report['r2']:.4f}")

    elif task == "clustering":
        c1, c2 = st.columns(2)
        sil = report.get("silhouette_score")
        c1.metric("Silhouette Score", f"{sil:.4f}" if sil else "N/A")
        c2.metric("Clusters", report.get("n_clusters", "—"))

        st.markdown("#### Cluster Distribution")
        st.bar_chart(report.get("cluster_counts", {}))

    with st.expander("Raw Report JSON"):
        st.json(report)
