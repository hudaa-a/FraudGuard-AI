"""Train the frozen chronological XGBoost baseline and save it.

The threshold stays at 0.80. This script does not compare cutoffs or
hyperparameters. Validation metrics are printed before the test window is
scored, and the test window is scored once.
"""

import json

import joblib
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraudguard.config import (
    DECISION_THRESHOLD,
    METADATA_PATH,
    MODEL_PARAMS,
    MODEL_PATH,
)
from fraudguard.data import (
    chronological_split,
    deduplicate,
    features_and_target,
    load_raw_transactions,
)


def _classification_counts(y_true, y_score, threshold: float) -> dict:
    predictions = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "threshold": threshold,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def train() -> dict:
    """Fit the chronological baseline and write the model plus metadata."""
    raw = load_raw_transactions()
    unique = deduplicate(raw)
    train_df, val_df, test_df = chronological_split(unique)

    x_train, y_train = features_and_target(train_df)
    x_val, y_val = features_and_target(val_df)
    x_test, y_test = features_and_target(test_df)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    model = XGBClassifier(**MODEL_PARAMS, scale_pos_weight=scale_pos_weight)
    model.fit(x_train, y_train)

    val_scores = model.predict_proba(x_val)[:, 1]
    validation_metrics = _classification_counts(
        y_val, val_scores, DECISION_THRESHOLD
    )

    # The test window is scored after the threshold is already fixed.
    test_scores = model.predict_proba(x_test)[:, 1]
    test_metrics = _classification_counts(
        y_test, test_scores, DECISION_THRESHOLD
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model": "XGBoost",
        "split_strategy": "chronological",
        "split_ratio": "60/20/20",
        "decision_threshold": DECISION_THRESHOLD,
        "scale_pos_weight": scale_pos_weight,
        "params": MODEL_PARAMS,
        "rows": {
            "raw": int(len(raw)),
            "deduplicated": int(len(unique)),
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "fraud_cases": {
            "train": positive_count,
            "validation": int(y_val.sum()),
            "test": int(y_test.sum()),
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "feature_columns": list(model.feature_names_in_),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    metadata = train()
    print(json.dumps(metadata, indent=2))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
