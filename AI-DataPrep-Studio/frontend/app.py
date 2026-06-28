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
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] {background: #0f172a;}
    [data-testid="stSidebar"] * {color: #e2e8f0 !important;}
    [data-testid="stSidebar"] .stRadio label {
        padding: 6px 10px; border-radius: 6px; transition: background 0.2s;
    }
    [data-testid="stSidebar"] .stRadio label:hover {background: #1e293b;}
    .main .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="metric-container"] {
        background: #1e293b; border-radius: 10px;
        padding: 12px 16px; border: 1px solid #334155;
    }
    [data-testid="metric-container"] * {color: #e2e8f0 !important;}
    hr {border-color: #334155 !important;}
    .stButton>button {
        background: #3b82f6; color: white; border: none;
        border-radius: 8px; font-weight: 600;
    }
    .stButton>button:hover {background: #2563eb;}
    .stTabs [data-baseweb="tab"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧪 AI DataPrep Studio")
    st.markdown("*Upload. Clean. Train. Download.*")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📂 Upload Dataset",
            "📊 Dataset Information",
            "📈 Visualization",
            "🧹 Missing Values",
            "🔤 Encoding",
            "📏 Scaling",
            "📉 Outlier Detection",
            "⚙️ Feature Engineering",
            "🎯 Feature Selection",
            "📉 PCA",
            "⚖️ Imbalanced Data",
            "🤖 Train Model",
            "📋 Evaluation",
            "⬇️ Download",
        ],
        label_visibility="collapsed",
    )

    # Dataset status badge
    try:
        from components.sidebar import dataset_status_sidebar
        dataset_status_sidebar()
    except Exception:
        pass

    st.sidebar.divider()
    st.sidebar.caption("Backend: FastAPI · ML: scikit-learn\nViz: Plotly + Seaborn")

# ── Route to pages ────────────────────────────────────────────────────────────
PAGE_MAP = {
    "🏠 Dashboard":           "pages.dashboard",
    "📂 Upload Dataset":      "pages.upload",
    "📊 Dataset Information": "pages.dataset_info",
    "📈 Visualization":       "pages.visualization",
    "🧹 Missing Values":      "pages.missing_values",
    "🔤 Encoding":            "pages.encoding",
    "📏 Scaling":             "pages.scaling",
    "📉 Outlier Detection":   "pages.outliers",
    "⚙️ Feature Engineering": "pages.feature_engineering",
    "🎯 Feature Selection":   "pages.feature_selection",
    "📉 PCA":                 "pages.pca",
    "⚖️ Imbalanced Data":     "pages.imbalanced",
    "🤖 Train Model":         "pages.training",
    "📋 Evaluation":          "pages.evaluation",
    "⬇️ Download":            "pages.download",
}

import importlib
module = importlib.import_module(PAGE_MAP[page])
module.render()
