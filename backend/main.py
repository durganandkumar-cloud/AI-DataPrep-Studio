"""
AI DataPrep Studio - FastAPI Backend
Main application entry point
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import (
    upload,
    dataset_info,
    visualization,
    missing_values,
    encoding,
    scaling,
    outliers,
    feature_engineering,
    feature_selection,
    pca,
    imbalanced,
    training,
    evaluation,
    download,
)

# ── Directory setup ──────────────────────────────────────────────────────────
for d in ["../uploads", "../processed", "../reports", "../models"]:
    os.makedirs(os.path.join(os.path.dirname(__file__), d), exist_ok=True)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI DataPrep Studio",
    description="Upload Any Dataset. Clean. Analyze. Train. Download.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(upload.router, prefix="/api", tags=["Upload"])
app.include_router(dataset_info.router, prefix="/api", tags=["Dataset Info"])
app.include_router(visualization.router, prefix="/api", tags=["Visualization"])
app.include_router(missing_values.router, prefix="/api", tags=["Missing Values"])
app.include_router(encoding.router, prefix="/api", tags=["Encoding"])
app.include_router(scaling.router, prefix="/api", tags=["Scaling"])
app.include_router(outliers.router, prefix="/api", tags=["Outliers"])
app.include_router(feature_engineering.router, prefix="/api", tags=["Feature Engineering"])
app.include_router(feature_selection.router, prefix="/api", tags=["Feature Selection"])
app.include_router(pca.router, prefix="/api", tags=["PCA"])
app.include_router(imbalanced.router, prefix="/api", tags=["Imbalanced Data"])
app.include_router(training.router, prefix="/api", tags=["Training"])
app.include_router(evaluation.router, prefix="/api", tags=["Evaluation"])
app.include_router(download.router, prefix="/api", tags=["Download"])


@app.get("/")
def root():
    return {"message": "AI DataPrep Studio API is running 🚀"}


@app.get("/health")
def health():
    return {"status": "ok"}
