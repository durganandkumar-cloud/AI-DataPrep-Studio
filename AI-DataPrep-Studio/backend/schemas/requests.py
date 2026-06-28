"""
schemas/requests.py
Centralised Pydantic v2 request models used across routers.
Import from here to keep a single source of truth.
"""

from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


# ── Missing Values ────────────────────────────────────────────────────────────

class MissingValueRequest(BaseModel):
    strategy: str = Field(
        ...,
        description="mean | median | mode | ffill | bfill | constant | drop_rows | drop_cols",
    )
    columns: Optional[List[str]] = Field(None, description="Target columns; None = all with missing")
    fill_value: Optional[str] = Field(None, description="Constant fill value")

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"mean", "median", "mode", "ffill", "bfill", "constant", "drop_rows", "drop_cols"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Encoding ──────────────────────────────────────────────────────────────────

class EncodingRequest(BaseModel):
    strategy: str = Field(..., description="label | onehot | ordinal")
    columns: Optional[List[str]] = None

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"label", "onehot", "ordinal"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Scaling ───────────────────────────────────────────────────────────────────

class ScalingRequest(BaseModel):
    strategy: str = Field(..., description="standard | minmax | robust | normalizer")
    columns: Optional[List[str]] = None

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"standard", "minmax", "robust", "normalizer"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Outliers ──────────────────────────────────────────────────────────────────

class OutlierRequest(BaseModel):
    strategy: str = Field(..., description="iqr | zscore | winsorize")
    columns: Optional[List[str]] = None
    threshold: float = Field(3.0, ge=1.0, le=10.0)
    limits: Optional[List[float]] = Field(None, description="[lower, upper] for winsorize")

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"iqr", "zscore", "winsorize"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Feature Engineering ───────────────────────────────────────────────────────

class FeatureEngineeringRequest(BaseModel):
    strategy: str = Field(..., description="log | sqrt | boxcox | yeojohnson | polynomial")
    columns: Optional[List[str]] = None
    degree: int = Field(2, ge=2, le=5)

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"log", "sqrt", "boxcox", "yeojohnson", "polynomial"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Feature Selection ─────────────────────────────────────────────────────────

class FeatureSelectionRequest(BaseModel):
    strategy: str = Field(..., description="correlation | rfe | variance | kbest")
    target_col: Optional[str] = None
    k: int = Field(10, ge=1)
    threshold: float = Field(0.0, ge=0.0)
    task: str = Field("classification", description="classification | regression")
    corr_threshold: float = Field(0.9, ge=0.0, le=1.0)

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"correlation", "rfe", "variance", "kbest"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── PCA ───────────────────────────────────────────────────────────────────────

class PCARequest(BaseModel):
    n_components: Optional[int] = Field(None, ge=1)
    apply: bool = False


# ── Imbalanced ────────────────────────────────────────────────────────────────

class ImbalancedRequest(BaseModel):
    strategy: str = Field(..., description="smote | oversample | undersample | adasyn")
    target_col: str
    random_state: int = 42

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"smote", "oversample", "undersample", "adasyn"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


# ── Training ──────────────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    task: str = Field(..., description="classification | regression | clustering")
    model_name: str
    target_col: Optional[str] = None
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    random_state: int = 42
    n_clusters: int = Field(3, ge=2, le=20)

    @field_validator("task")
    @classmethod
    def validate_task(cls, v: str) -> str:
        allowed = {"classification", "regression", "clustering"}
        if v not in allowed:
            raise ValueError(f"task must be one of {allowed}")
        return v


# ── Visualisation ─────────────────────────────────────────────────────────────

class VizRequest(BaseModel):
    chart_type: str
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None
    nbins: int = Field(30, ge=5, le=200)
