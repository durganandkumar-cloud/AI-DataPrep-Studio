# 🧪 AI DataPrep Studio

> **Upload Any Dataset. Clean. Analyze. Train. Download.**

A production-ready, AI-powered Machine Learning Data Preprocessing Web Application built with **FastAPI** (backend) and **Streamlit** (frontend).

---

## ✨ Features

| Module | Capabilities |
|---|---|
| 📂 Upload | CSV, Excel — instant preview |
| 📊 Dataset Info | Shape, dtypes, missing values, duplicates, memory |
| 📈 Visualization | Histogram, Scatter, Box, Heatmap, Pie, Bar, Correlation |
| 🧹 Missing Values | Mean, Median, Mode, FFill, BFill, Constant, Drop |
| 🔤 Encoding | Label, One-Hot, Ordinal |
| 📏 Scaling | Standard, MinMax, Robust, Normalizer |
| 📉 Outliers | IQR, Z-Score, Winsorization |
| ⚙️ Feature Engineering | Log, Sqrt, Box-Cox, Yeo-Johnson, Polynomial |
| 🎯 Feature Selection | Variance, Correlation, KBest, RFE |
| 📉 PCA | Interactive variance plots, optional dataset replacement |
| ⚖️ Imbalanced Data | SMOTE, RandomOver, RandomUnder, ADASYN |
| 🤖 Training | Classification · Regression · Clustering (6/5/3 models) |
| 📋 Evaluation | Accuracy, F1, R², Silhouette, Confusion Matrix |
| ⬇️ Download | CSV, Model `.pkl`, JSON report |

---

## 🗂 Project Structure

```
AI-DataPrep-Studio/
│
├── backend/
│   ├── main.py                  # FastAPI entry point
│   ├── routers/                 # One router per feature
│   │   ├── upload.py
│   │   ├── dataset_info.py
│   │   ├── visualization.py
│   │   ├── missing_values.py
│   │   ├── encoding.py
│   │   ├── scaling.py
│   │   ├── outliers.py
│   │   ├── feature_engineering.py
│   │   ├── feature_selection.py
│   │   ├── pca.py
│   │   ├── imbalanced.py
│   │   ├── training.py
│   │   ├── evaluation.py
│   │   └── download.py
│   ├── utils/
│   │   ├── state.py             # Shared dataset persistence
│   │   └── responses.py        # Standard JSON response helpers
│   └── requirements.txt
│
├── frontend/
│   ├── app.py                   # Streamlit entry point + sidebar nav
│   ├── pages/                   # One page per sidebar item
│   │   ├── dashboard.py
│   │   ├── upload.py
│   │   ├── dataset_info.py
│   │   ├── visualization.py
│   │   ├── missing_values.py
│   │   ├── encoding.py
│   │   ├── scaling.py
│   │   ├── outliers.py
│   │   ├── feature_engineering.py
│   │   ├── feature_selection.py
│   │   ├── pca.py
│   │   ├── imbalanced.py
│   │   ├── training.py
│   │   ├── evaluation.py
│   │   └── download.py
│   ├── utils/
│   │   ├── api.py               # All HTTP calls to backend
│   │   └── helpers.py           # Shared Streamlit UI helpers
│   └── requirements.txt
│
├── uploads/                     # Raw uploaded files
├── processed/                   # Working dataset (current.csv)
├── reports/                     # Evaluation JSON reports
├── models/                      # Trained .pkl files
└── README.md
```

---

## 🚀 Installation

### 1. Clone the repo

```bash
git clone https://github.com/your-username/AI-DataPrep-Studio.git
cd AI-DataPrep-Studio
```

### 2. Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Install Frontend Dependencies

```bash
cd ../frontend
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Open **two terminal windows**.

### Terminal 1 – Start the Backend

```bash
cd backend
uvicorn main:app --reload
```

Backend runs at: `http://localhost:8000`  
Interactive API docs: `http://localhost:8000/docs`

### Terminal 2 – Start the Frontend

```bash
cd frontend
streamlit run app.py
```

Frontend runs at: `http://localhost:8501`

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/upload` | Upload CSV/Excel |
| GET | `/api/dataset-info` | Dataset structure |
| GET | `/api/summary` | Statistical summary |
| GET | `/api/missing-values` | Missing value report |
| POST | `/api/handle-missing` | Impute/drop missing |
| POST | `/api/encoding` | Encode categories |
| POST | `/api/scaling` | Scale numeric features |
| POST | `/api/outliers` | Handle outliers |
| POST | `/api/feature-engineering` | Transform features |
| POST | `/api/feature-selection` | Select features |
| POST | `/api/pca` | Apply PCA |
| POST | `/api/smote` | Balance classes |
| POST | `/api/train` | Train ML model |
| GET | `/api/evaluation` | Get eval report |
| GET | `/api/download/csv` | Download processed CSV |
| GET | `/api/download/model` | Download trained model |
| GET | `/api/download/report` | Download JSON report |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| ML | Scikit-learn, Imbalanced-learn |
| Data | Pandas, NumPy, SciPy |
| Charts | Plotly, Matplotlib, Seaborn |

---

## 🔮 Future Scope

- AutoML model comparison and selection
- Cross-validation support
- Deep learning model integration (Keras/PyTorch)
- Experiment tracking with MLflow
- Cloud storage (S3/GCS) for datasets
- Multi-user session management
- PDF report generation with charts
- REST API authentication (JWT)

---

## 📄 License

MIT License – free to use, modify, and distribute.
