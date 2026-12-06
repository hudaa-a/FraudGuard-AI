"""Score one transaction and describe the XGBoost log-odds contributions."""

import numpy as np
import pandas as pd

from fraudguard.config import DECISION_THRESHOLD


def explain_transaction(
    transaction,
    model,
    explainer,
    threshold: float = DECISION_THRESHOLD,
    top_n: int = 5,
) -> dict:
    """Predict fraud for one transaction and explain the prediction with SHAP.

    Parameters
    ----------
    transaction : pandas.DataFrame
        A single transaction with the same feature columns used in training.
    model : fitted XGBoost model
    explainer : fitted SHAP TreeExplainer
    threshold : float
        Fraud decision threshold applied to the predicted probability.
    top_n : int
        Number of strongest feature contributions to return.

    Returns
    -------
    dict
        Predicted probability, decision, feature contributions, and a short
        text explanation.

    The probability and the SHAP values are different scales. ``fraud_score``
    is ``P(fraud)``. SHAP values from the default tree explainer are
    contributions to the model's raw log-odds, not to that probability.
    A positive contribution pushes the log-odds toward fraud. It does not
    recover the original meaning of a PCA feature.
    """
    if not isinstance(transaction, pd.DataFrame):
        raise TypeError("transaction must be a pandas DataFrame.")

    if len(transaction) != 1:
        raise ValueError("Provide exactly one transaction.")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    expected_features = list(model.feature_names_in_)
    missing = [column for column in expected_features if column not in transaction.columns]
    extra = [column for column in transaction.columns if column not in expected_features]

    if missing or extra:
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; unexpected: {extra}"
        )

    transaction = transaction[expected_features]

    if transaction.isna().any().any():
        raise ValueError("Transaction contains missing feature values.")

    if not np.isfinite(transaction.to_numpy(dtype=float)).all():
        raise ValueError("Transaction contains infinite or non-numeric values.")

    fraud_score = float(model.predict_proba(transaction)[0, 1])
    decision = "Fraud alert" if fraud_score >= threshold else "Not flagged"

    shap_result = explainer(transaction)
    shap_values = np.asarray(shap_result.values)[0]

    contributions = pd.DataFrame(
        {
            "Feature": expected_features,
            "Feature_Value": transaction.iloc[0].to_numpy(),
            "SHAP_Value": shap_values,
        }
    )
    # Sign of the log-odds contribution. The alert itself uses the probability.
    contributions["Direction"] = np.where(
        contributions["SHAP_Value"] > 0,
        "Toward fraud",
        np.where(
            contributions["SHAP_Value"] < 0,
            "Away from fraud",
            "No contribution",
        ),
    )
    contributions["Absolute_SHAP"] = contributions["SHAP_Value"].abs()
    contributions = contributions.sort_values(
        "Absolute_SHAP", ascending=False
    ).reset_index(drop=True)

    strongest = contributions.head(top_n).copy()
    toward_fraud = (
        contributions[contributions["SHAP_Value"] > 0]
        .sort_values("SHAP_Value", ascending=False)
        .head(top_n)
    )
    away_from_fraud = (
        contributions[contributions["SHAP_Value"] < 0]
        .sort_values("SHAP_Value")
        .head(top_n)
    )

    explanation = (
        f"The model assigned a fraud score of {fraud_score:.4f}. "
        f"At threshold {threshold:.2f}, the decision is: {decision.lower()}. "
    )
    if not toward_fraud.empty:
        names = ", ".join(toward_fraud["Feature"].head(3))
        explanation += f"Strongest features pushing toward fraud: {names}. "
    if not away_from_fraud.empty:
        names = ", ".join(away_from_fraud["Feature"].head(3))
        explanation += f"Strongest features pushing away from fraud: {names}."

    return {
        "fraud_score": fraud_score,
        "threshold": threshold,
        "decision": decision,
        "top_contributions": strongest,
        "toward_fraud": toward_fraud,
        "away_from_fraud": away_from_fraud,
        "all_contributions": contributions,
        "explanation": explanation,
    }
