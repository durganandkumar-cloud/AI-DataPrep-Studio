"""frontend/utils/api.py - Centralised API calls to the FastAPI backend."""

import requests
import streamlit as st
from typing import Optional

BASE_URL = "http://localhost:8000/api"


def _handle(resp: requests.Response) -> Optional[dict]:
    try:
        data = resp.json()
    except Exception:
        st.error(f"Server returned non-JSON response (status {resp.status_code}).")
        return None

    if resp.status_code >= 400 or data.get("status") == "error":
        st.error(f"API Error: {data.get('detail', data)}")
        return None
    return data


# ── Upload ────────────────────────────────────────────────────────────────────

def upload_file(file_bytes: bytes, filename: str) -> Optional[dict]:
    resp = requests.post(
        f"{BASE_URL}/upload",
        files={"file": (filename, file_bytes)},
    )
    return _handle(resp)


# ── Dataset info ──────────────────────────────────────────────────────────────

def get_dataset_info() -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/dataset-info"))


def get_summary() -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/summary"))


def get_missing_values() -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/missing-values"))


# ── Preprocessing ─────────────────────────────────────────────────────────────

def handle_missing(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/handle-missing", json=payload))


def encode(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/encoding", json=payload))


def scale(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/scaling", json=payload))


def handle_outliers(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/outliers", json=payload))


def feature_engineering(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/feature-engineering", json=payload))


def feature_selection(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/feature-selection", json=payload))


def apply_pca(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/pca", json=payload))


def handle_imbalanced(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/smote", json=payload))


# ── Visualisation ─────────────────────────────────────────────────────────────

def visualize(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/visualization", json=payload))


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_model(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/train", json=payload))


def get_evaluation() -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/evaluation"))


# ── Downloads (return raw bytes) ──────────────────────────────────────────────

def download_csv() -> Optional[bytes]:
    r = requests.get(f"{BASE_URL}/download/csv")
    return r.content if r.status_code == 200 else None


def download_model() -> Optional[bytes]:
    r = requests.get(f"{BASE_URL}/download/model")
    return r.content if r.status_code == 200 else None


def download_report() -> Optional[bytes]:
    r = requests.get(f"{BASE_URL}/download/report")
    return r.content if r.status_code == 200 else None


def get_auto_detect(target_col: str = "") -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/auto-detect", params={"target_col": target_col}))


def reset_dataset() -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/reset"))


def get_preview(n: int = 20) -> Optional[dict]:
    return _handle(requests.get(f"{BASE_URL}/preview", params={"n": n}))


def matplotlib_chart(payload: dict) -> Optional[dict]:
    return _handle(requests.post(f"{BASE_URL}/visualization/matplotlib", json=payload))
