"""
AI DataPrep Studio – Streamlit Frontend
Upload Any Dataset. Clean. Analyze. Train. Download.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI DataPrep Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {background: #0f172a;}
    [data-testid="stSidebar"] * {color: #e2e8f0 !important;}
    [data-testid="stSidebar"] .stRadio label {
        padding: 6px 10px; border-radius: 6px;
        transition: background 0.2s;
    }
    [data-testid="stSidebar"] .stRadio label:hover {background: #1e293b;}

    /* Main area */
    .main .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1e293b; border-radius: 10px;
        padding: 12px 16px; border: 1px solid #334155;
    }
    [data-testid="metric-container"] * {color: #e2e8f0 !important;}

    /* Section dividers */
    hr {border-color: #334155 !important;}

    /* Buttons */
    .stButton>button {
        background: #3b82f6; color: white; border: none;
        border-radius: 8px; font-weight: 600;
    }
    .stButton>button:hover {background: #2563eb;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("##  AI DataPrep Studio")
    st.markdown("*Upload. Clean. Train. Download.*")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            " Dashboard",
            " Upload Dataset",
            " Dataset Information",
            " Visualization",
            " Missing Values",
            " Encoding",
            " Scaling",
            " Outlier Detection",
            " Feature Engineering",
            " Feature Selection",
            " PCA",
            " Imbalanced Data",
            " Train Model",
            " Evaluation",
            "⬇️ Download",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Powered by FastAPI + Streamlit")

# ── Route to pages ────────────────────────────────────────────────────────────
if page == " Dashboard":
    from pages.dashboard import render
elif page == " Upload Dataset":
    from pages.upload import render
elif page == " Dataset Information":
    from pages.dataset_info import render
elif page == " Visualization":
    from pages.visualization import render
elif page == " Missing Values":
    from pages.missing_values import render
elif page == " Encoding":
    from pages.encoding import render
elif page == " Scaling":
    from pages.scaling import render
elif page == " Outlier Detection":
    from pages.outliers import render
elif page == " Feature Engineering":
    from pages.feature_engineering import render
elif page == " Feature Selection":
    from pages.feature_selection import render
elif page == " PCA":
    from pages.pca import render
elif page == " Imbalanced Data":
    from pages.imbalanced import render
elif page == " Train Model":
    from pages.training import render
elif page == " Evaluation":
    from pages.evaluation import render
elif page == " Download":
    from pages.download import render

render()
