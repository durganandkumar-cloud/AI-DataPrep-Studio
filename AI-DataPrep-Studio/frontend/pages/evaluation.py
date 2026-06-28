"""pages/evaluation.py - Model evaluation with charts."""

import base64
import streamlit as st
import plotly.express as px
from utils.api import get_evaluation, matplotlib_chart
from utils.helpers import section_header
import requests
from utils.api import BASE_URL


def render():
    section_header("📋", "Evaluation", "View model performance metrics and charts.")

    result = get_evaluation()
    if not result:
        st.warning("No evaluation report found. Please train a model first.")
        return

    report = result.get("report", {})
    task = report.get("task", "")
    model = report.get("model", "")

    # Header badges
    st.markdown(f"### Model: `{model}` &nbsp;|&nbsp; Task: `{task.upper()}`")
    st.divider()

    # ── Classification ────────────────────────────────────────────────────────
    if task == "classification":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{report['accuracy']:.4f}")
        c2.metric("Precision", f"{report['precision']:.4f}")
        c3.metric("Recall",    f"{report['recall']:.4f}")
        c4.metric("F1 Score",  f"{report['f1_score']:.4f}")

        tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Feature Importances", "Raw Report"])

        with tab1:
            cm = report.get("confusion_matrix", [])
            if cm:
                import pandas as pd
                df_cm = pd.DataFrame(cm)
                fig = px.imshow(df_cm, text_auto=True, color_continuous_scale="Blues",
                                title="Confusion Matrix")
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            try:
                resp = requests.get(f"{BASE_URL}/feature-importances")
                fi = resp.json()
                if fi.get("status") == "success":
                    payload = {
                        "chart_type": "feature_importance",
                        "features": fi["features"],
                        "importances": fi["importances"],
                    }
                    fi_result = matplotlib_chart(payload)
                    if fi_result and "image_b64" in fi_result:
                        img = base64.b64decode(fi_result["image_b64"])
                        st.image(img, use_column_width=True)
                    else:
                        st.info("Feature importances not available for this model.")
                else:
                    st.info("Feature importances not available for this model type.")
            except Exception:
                st.info("Feature importances not available.")

        with tab3:
            st.json(report)

    # ── Regression ────────────────────────────────────────────────────────────
    elif task == "regression":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE",      f"{report['mae']:.4f}")
        c2.metric("MSE",      f"{report['mse']:.4f}")
        c3.metric("RMSE",     f"{report['rmse']:.4f}")
        c4.metric("R² Score", f"{report['r2']:.4f}")

        st.divider()
        st.markdown("##### Model Interpretation")
        r2 = report.get("r2", 0)
        if r2 > 0.9:
            st.success(f"Excellent fit – R² = {r2:.3f}")
        elif r2 > 0.7:
            st.info(f"Good fit – R² = {r2:.3f}")
        elif r2 > 0.5:
            st.warning(f"Moderate fit – R² = {r2:.3f}. Consider more features or a different model.")
        else:
            st.error(f"Poor fit – R² = {r2:.3f}. The model is struggling to explain variance.")

        with st.expander("Raw Report"):
            st.json(report)

    # ── Clustering ────────────────────────────────────────────────────────────
    elif task == "clustering":
        sil = report.get("silhouette_score")
        c1, c2 = st.columns(2)
        c1.metric("Silhouette Score", f"{sil:.4f}" if sil else "N/A")
        c2.metric("Clusters", report.get("n_clusters", "—"))

        cc = report.get("cluster_counts", {})
        if cc:
            st.markdown("#### Cluster Distribution")
            fig = px.bar(x=list(cc.keys()), y=list(cc.values()),
                         labels={"x": "Cluster", "y": "Count"},
                         title="Samples per Cluster",
                         color=list(cc.keys()))
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw Report"):
            st.json(report)

    # ── Train/test info ───────────────────────────────────────────────────────
    if report.get("train_rows"):
        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Train Rows", f"{report['train_rows']:,}")
        col2.metric("Test Rows",  f"{report['test_rows']:,}")
        col3.metric("Test Size",  f"{report.get('test_size', 0)*100:.0f}%")
