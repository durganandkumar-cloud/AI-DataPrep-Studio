"""routers/training.py - Model training."""

import json, os
import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional, List
from sklearn.model_selection import train_test_split

# Classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Clustering
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score,
)

from utils.state import load_current, MODEL_PATH, REPORT_PATH
from utils.responses import ok, error

router = APIRouter()

# ── Model registry ────────────────────────────────────────────────────────────

CLF_MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=500),
    "decision_tree": lambda: DecisionTreeClassifier(),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100),
    "knn": lambda: KNeighborsClassifier(),
    "svm": lambda: SVC(probability=True),
    "naive_bayes": lambda: GaussianNB(),
}

REG_MODELS = {
    "linear_regression": lambda: LinearRegression(),
    "decision_tree": lambda: DecisionTreeRegressor(),
    "random_forest": lambda: RandomForestRegressor(n_estimators=100),
    "ridge": lambda: Ridge(),
    "lasso": lambda: Lasso(),
}

CLUSTER_MODELS = {
    "kmeans": lambda n: KMeans(n_clusters=n, random_state=42, n_init=10),
    "dbscan": lambda n: DBSCAN(),
    "agglomerative": lambda n: AgglomerativeClustering(n_clusters=n),
}


class TrainRequest(BaseModel):
    task: str                           # classification | regression | clustering
    model_name: str
    target_col: Optional[str] = None   # not needed for clustering
    test_size: Optional[float] = 0.2
    random_state: Optional[int] = 42
    n_clusters: Optional[int] = 3      # for clustering


@router.post("/train")
def train(req: TrainRequest):
    df = load_current()
    if df is None:
        return error("No dataset loaded.", 404)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    try:
        # ── Clustering ────────────────────────────────────────────────────────
        if req.task == "clustering":
            if req.model_name not in CLUSTER_MODELS:
                return error(f"Unknown clustering model: {req.model_name}")
            X = df[num_cols].fillna(df[num_cols].median())
            model = CLUSTER_MODELS[req.model_name](req.n_clusters)
            labels = model.fit_predict(X)
            sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else None
            report = {
                "task": "clustering",
                "model": req.model_name,
                "n_clusters": req.n_clusters,
                "silhouette_score": sil,
                "cluster_counts": pd.Series(labels).value_counts().to_dict(),
            }
            joblib.dump(model, MODEL_PATH)
            with open(REPORT_PATH, "w") as f:
                json.dump(report, f)
            return ok(report)

        # ── Supervised ───────────────────────────────────────────────────────
        if not req.target_col or req.target_col not in df.columns:
            return error("target_col is required for supervised tasks.")

        feature_cols = [c for c in num_cols if c != req.target_col]
        if not feature_cols:
            return error("No numeric feature columns available.")

        X = df[feature_cols].fillna(df[feature_cols].median())
        y = df[req.target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=req.test_size, random_state=req.random_state
        )

        if req.task == "classification":
            if req.model_name not in CLF_MODELS:
                return error(f"Unknown classification model: {req.model_name}")
            model = CLF_MODELS[req.model_name]()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            avg = "binary" if len(y.unique()) == 2 else "weighted"
            report = {
                "task": "classification",
                "model": req.model_name,
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
                "f1_score": float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "test_size": req.test_size,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }

        elif req.task == "regression":
            if req.model_name not in REG_MODELS:
                return error(f"Unknown regression model: {req.model_name}")
            model = REG_MODELS[req.model_name]()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            report = {
                "task": "regression",
                "model": req.model_name,
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "mse": float(mean_squared_error(y_test, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "r2": float(r2_score(y_test, y_pred)),
                "test_size": req.test_size,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }

        else:
            return error(f"Unknown task: {req.task}")

        joblib.dump(model, MODEL_PATH)
        with open(REPORT_PATH, "w") as f:
            json.dump(report, f)

        return ok(report)

    except Exception as exc:
        return error(str(exc))
