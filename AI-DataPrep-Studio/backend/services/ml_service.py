"""
services/ml_service.py
ML training, evaluation, and model-registry logic.
Routers call into here; completely framework-agnostic.
"""

from __future__ import annotations
import json
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score,
)

# ── Classification ────────────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# ── Regression ────────────────────────────────────────────────────────────────
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# ── Clustering ────────────────────────────────────────────────────────────────
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

# ── Model registries ──────────────────────────────────────────────────────────
CLF_REGISTRY: Dict[str, Any] = {
    "logistic_regression": lambda: LogisticRegression(max_iter=500, solver="lbfgs"),
    "decision_tree":       lambda: DecisionTreeClassifier(random_state=42),
    "random_forest":       lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "knn":                 lambda: KNeighborsClassifier(),
    "svm":                 lambda: SVC(probability=True, random_state=42),
    "naive_bayes":         lambda: GaussianNB(),
}

REG_REGISTRY: Dict[str, Any] = {
    "linear_regression":   lambda: LinearRegression(),
    "decision_tree":       lambda: DecisionTreeRegressor(random_state=42),
    "random_forest":       lambda: RandomForestRegressor(n_estimators=100, random_state=42),
    "ridge":               lambda: Ridge(),
    "lasso":               lambda: Lasso(),
}

CLUSTER_REGISTRY: Dict[str, Any] = {
    "kmeans":        lambda n: KMeans(n_clusters=n, random_state=42, n_init=10),
    "dbscan":        lambda n: DBSCAN(),
    "agglomerative": lambda n: AgglomerativeClustering(n_clusters=n),
}


def list_models(task: str) -> list:
    mapping = {
        "classification": list(CLF_REGISTRY),
        "regression":     list(REG_REGISTRY),
        "clustering":     list(CLUSTER_REGISTRY),
    }
    return mapping.get(task, [])


def train(
    df: pd.DataFrame,
    task: str,
    model_name: str,
    target_col: Optional[str],
    test_size: float,
    random_state: int,
    n_clusters: int,
    model_path: str,
    report_path: str,
) -> Dict[str, Any]:
    """Train a model and persist it + the evaluation report to disk."""

    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    # ── Clustering ────────────────────────────────────────────────────────────
    if task == "clustering":
        if model_name not in CLUSTER_REGISTRY:
            raise ValueError(f"Unknown clustering model '{model_name}'. "
                             f"Available: {list(CLUSTER_REGISTRY)}")
        X = df[num_cols].fillna(df[num_cols].median())
        model = CLUSTER_REGISTRY[model_name](n_clusters)
        labels = model.fit_predict(X)
        sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else None
        report: Dict[str, Any] = {
            "task":             "clustering",
            "model":            model_name,
            "n_clusters":       n_clusters,
            "silhouette_score": sil,
            "cluster_counts":   {str(k): int(v)
                                 for k, v in pd.Series(labels).value_counts().items()},
        }

    else:
        # ── Supervised ────────────────────────────────────────────────────────
        if not target_col or target_col not in df.columns:
            raise ValueError("target_col is required for supervised tasks.")

        feature_cols = [c for c in num_cols if c != target_col]
        if not feature_cols:
            raise ValueError("No numeric feature columns available after excluding target.")

        X = df[feature_cols].fillna(df[feature_cols].median())
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        if task == "classification":
            if model_name not in CLF_REGISTRY:
                raise ValueError(f"Unknown classification model '{model_name}'. "
                                 f"Available: {list(CLF_REGISTRY)}")
            model = CLF_REGISTRY[model_name]()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            avg = "binary" if len(y.unique()) == 2 else "weighted"
            report = {
                "task":             "classification",
                "model":            model_name,
                "accuracy":         float(accuracy_score(y_test, y_pred)),
                "precision":        float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
                "recall":           float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
                "f1_score":         float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "test_size":        test_size,
                "train_rows":       len(X_train),
                "test_rows":        len(X_test),
                "features_used":    feature_cols,
            }

        elif task == "regression":
            if model_name not in REG_REGISTRY:
                raise ValueError(f"Unknown regression model '{model_name}'. "
                                 f"Available: {list(REG_REGISTRY)}")
            model = REG_REGISTRY[model_name]()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            report = {
                "task":          "regression",
                "model":         model_name,
                "mae":           float(mean_absolute_error(y_test, y_pred)),
                "mse":           float(mean_squared_error(y_test, y_pred)),
                "rmse":          float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "r2":            float(r2_score(y_test, y_pred)),
                "test_size":     test_size,
                "train_rows":    len(X_train),
                "test_rows":     len(X_test),
                "features_used": feature_cols,
            }
        else:
            raise ValueError(f"Unknown task '{task}'.")

    # Persist model and report
    joblib.dump(model, model_path)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report
