"""HTTP API for one-transaction scoring and SHAP explanation.

The model file is produced by ``python -m fraudguard.train``. This service
does not train and does not choose a threshold.
"""

from contextlib import asynccontextmanager

import json

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, create_model

from fraudguard.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
)
from fraudguard.explain import explain_transaction

Transaction = create_model(
    "Transaction",
    **{column: (float, ...) for column in FEATURE_COLUMNS},
)


class ScoreResponse(BaseModel):
    fraud_score: float
    threshold: float
    decision: str
    explanation: str
    top_contributions: list[dict]
    toward_fraud: list[dict]
    away_from_fraud: list[dict]


def _records(frame: pd.DataFrame) -> list[dict]:
    rows = frame.copy()
    for column in ("Feature_Value", "SHAP_Value", "Absolute_SHAP"):
        if column in rows.columns:
            rows[column] = rows[column].astype(float)
    return rows.to_dict(orient="records")


def _load_artifacts():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    return model, explainer


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.explainer = _load_artifacts()
    yield


app = FastAPI(
    title="FraudGuard AI",
    version="0.1.0",
    summary="Score one credit-card transaction and explain the score.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    loaded = app.state.model is not None
    return {
        "status": "ok" if loaded else "model_missing",
        "model_loaded": loaded,
        "threshold": DECISION_THRESHOLD,
    }


@app.get("/metadata")
def metadata() -> dict:
    """Return the frozen training record if ``train`` has been run."""
    if not METADATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No metadata file. Train the chronological baseline first.",
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@app.post("/predict", response_model=ScoreResponse)
def predict(transaction: Transaction) -> ScoreResponse:
    if app.state.model is None or app.state.explainer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run python -m fraudguard.train first.",
        )

    frame = pd.DataFrame([transaction.model_dump()])
    try:
        result = explain_transaction(
            transaction=frame,
            model=app.state.model,
            explainer=app.state.explainer,
            threshold=DECISION_THRESHOLD,
            top_n=5,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ScoreResponse(
        fraud_score=result["fraud_score"],
        threshold=result["threshold"],
        decision=result["decision"],
        explanation=result["explanation"],
        top_contributions=_records(result["top_contributions"]),
        toward_fraud=_records(result["toward_fraud"]),
        away_from_fraud=_records(result["away_from_fraud"]),
    )


def main() -> None:
    import uvicorn

    uvicorn.run("fraudguard.api:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
