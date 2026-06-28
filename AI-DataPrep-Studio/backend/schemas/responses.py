"""
schemas/responses.py
Typed response models (used for documentation / OpenAPI schema generation).
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class BaseResponse(BaseModel):
    status: str = "success"


class UploadResponse(BaseResponse):
    filename: str
    rows: int
    columns: int
    column_names: List[str]


class DatasetInfoResponse(BaseResponse):
    rows: int
    columns: int
    shape: List[int]
    column_names: List[str]
    dtypes: Dict[str, str]
    missing_values: Dict[str, int]
    duplicate_rows: int
    memory_usage_kb: float
    unique_values: Dict[str, int]


class MissingValueHandleResponse(BaseResponse):
    strategy: str
    columns_affected: List[str]
    missing_before: int
    missing_after: int
    rows: int
    columns: int


class TrainResponse(BaseResponse):
    task: str
    model: str
    # Classification
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    # Regression
    mae: Optional[float] = None
    mse: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    # Clustering
    silhouette_score: Optional[float] = None
    n_clusters: Optional[int] = None
    cluster_counts: Optional[Dict[str, int]] = None
    # Common
    train_rows: Optional[int] = None
    test_rows: Optional[int] = None
    test_size: Optional[float] = None


class EvaluationResponse(BaseResponse):
    report: Dict[str, Any]


class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str


# Generic success response (used as a convenience alias)
class StandardResponse(BaseModel):
    status: str = "success"
    data: Optional[Dict[str, Any]] = None
