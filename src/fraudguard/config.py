"""Frozen experiment settings from the chronological XGBoost baseline.

These values are the configuration recorded in
``notebooks/02_baseline_model.ipynb``. Training recomputes
``scale_pos_weight`` from the chronological training window. It does not
search for a new threshold.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgb_chronological.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET_COLUMN = "Class"

DECISION_THRESHOLD = 0.80

# Same recipe as the chronological baseline. scale_pos_weight is not stored
# here because it is derived from the training window at fit time.
MODEL_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}
