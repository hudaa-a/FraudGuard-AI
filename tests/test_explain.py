import pandas as pd
import pytest

from fraudguard.explain import explain_transaction


class _Model:
    feature_names_in_ = ["Time", "Amount"]

    def predict_proba(self, frame):
        raise AssertionError("validation should fail before prediction")


def test_rejects_a_frame_with_the_wrong_number_of_rows():
    frame = pd.DataFrame([{"Time": 1.0, "Amount": 2.0}, {"Time": 3.0, "Amount": 4.0}])
    with pytest.raises(ValueError, match="exactly one"):
        explain_transaction(frame, model=_Model(), explainer=None)


def test_rejects_a_threshold_outside_the_unit_interval():
    frame = pd.DataFrame([{"Time": 1.0, "Amount": 2.0}])
    with pytest.raises(ValueError, match="threshold"):
        explain_transaction(frame, model=_Model(), explainer=None, threshold=1.5)


def test_rejects_missing_and_unexpected_columns():
    frame = pd.DataFrame([{"Time": 1.0, "V1": 0.2}])
    with pytest.raises(ValueError, match="Feature mismatch"):
        explain_transaction(frame, model=_Model(), explainer=None)


def test_rejects_non_tabular_input():
    with pytest.raises(TypeError, match="DataFrame"):
        explain_transaction({"Time": 1.0}, model=_Model(), explainer=None)
