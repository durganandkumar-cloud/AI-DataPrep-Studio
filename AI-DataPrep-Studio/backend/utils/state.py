"""
utils/state.py
Lightweight in-process session store for the current dataset and model.
"""

import os
import pandas as pd
from typing import Optional, Any

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "..", "uploads")
PROCESSED_DIR = os.path.join(BASE_DIR, "..", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "..", "reports")
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

CURRENT_CSV = os.path.join(PROCESSED_DIR, "current.csv")
ORIGINAL_CSV = os.path.join(UPLOAD_DIR, "original.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "trained_model.pkl")
REPORT_PATH = os.path.join(REPORTS_DIR, "evaluation_report.json")

for d in [UPLOAD_DIR, PROCESSED_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def save_current(df: pd.DataFrame) -> None:
    """Persist the working dataframe to disk."""
    df.to_csv(CURRENT_CSV, index=False)


def load_current() -> Optional[pd.DataFrame]:
    """Load the working dataframe from disk. Returns None if not found."""
    if os.path.exists(CURRENT_CSV):
        return pd.read_csv(CURRENT_CSV)
    return None


def load_original() -> Optional[pd.DataFrame]:
    """Load the original uploaded dataframe."""
    if os.path.exists(ORIGINAL_CSV):
        return pd.read_csv(ORIGINAL_CSV)
    return None


def reset() -> None:
    """Reset to the original dataset."""
    if os.path.exists(ORIGINAL_CSV):
        import shutil
        shutil.copy(ORIGINAL_CSV, CURRENT_CSV)
