"""
AI DataPrep Studio – FastAPI Backend
Entry point: uvicorn main:app --reload
"""

import os
import sys

# Make sure local packages resolve
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import (
    upload, dataset_info, visualization,
    missing_values, encoding, scaling, outliers,
    feature_engineering, feature_selection,
    pca, imbalanced, training, evaluation, download,
)

# ── Directory setup ───────────────────────────────────────────────────────────
_base = os.path.dirname(__file__)
for rel in ["../uploads", "../processed", "../reports", "../models"]:
    os.makedirs(os.path.join(_base, rel), exist_ok=True)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI DataPrep Studio",
    description="Upload Any Dataset. Clean. Analyze. Train. Download.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
prefix = "/api"
app.include_router(upload.router,               prefix=prefix, tags=["Upload"])
app.include_router(dataset_info.router,         prefix=prefix, tags=["Dataset Info"])
app.include_router(visualization.router,        prefix=prefix, tags=["Visualization"])
app.include_router(missing_values.router,       prefix=prefix, tags=["Missing Values"])
app.include_router(encoding.router,             prefix=prefix, tags=["Encoding"])
app.include_router(scaling.router,              prefix=prefix, tags=["Scaling"])
app.include_router(outliers.router,             prefix=prefix, tags=["Outliers"])
app.include_router(feature_engineering.router,  prefix=prefix, tags=["Feature Engineering"])
app.include_router(feature_selection.router,    prefix=prefix, tags=["Feature Selection"])
app.include_router(pca.router,                  prefix=prefix, tags=["PCA"])
app.include_router(imbalanced.router,           prefix=prefix, tags=["Imbalanced Data"])
app.include_router(training.router,             prefix=prefix, tags=["Training"])
app.include_router(evaluation.router,           prefix=prefix, tags=["Evaluation"])
app.include_router(download.router,             prefix=prefix, tags=["Download"])


@app.get("/", tags=["Health"])
def root():
    return {
        "message": "AI DataPrep Studio API 🚀",
        "docs": "/docs",
        "version": "2.0.0",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}
