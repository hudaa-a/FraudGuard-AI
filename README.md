# FraudGuard AI

FraudGuard AI scores credit-card transactions from the public ULB fraud dataset and explains each score with SHAP. The study is in the notebooks. The Python package reproduces the chronological XGBoost baseline that the notebooks selected, then serves it through a small API.

The model estimates whether a transaction resembles the fraud label in this historical file. It does not prove that a payment is fraudulent, and the PCA features `V1`–`V28` do not reveal the original card fields.

## Result to cite

The recorded evaluation is the chronological experiment in [`notebooks/02_baseline_model.ipynb`](notebooks/02_baseline_model.ipynb). Exact duplicate rows were removed first (283,726 transactions, 473 fraud cases). The remaining rows were sorted by `Time` and cut 60% / 20% / 20%:

| Window | Transactions | Fraud cases |
| --- | ---: | ---: |
| Train | 170,235 | 342 |
| Validation | 56,745 | 57 |
| Test | 56,746 | 74 |

The model is XGBoost with 300 trees, depth 4, learning rate 0.05, row and column subsamples of 0.8, and `scale_pos_weight` computed from the training window only (496.76). The threshold 0.80 was chosen on validation and then applied once to the latest window.

`python -m fraudguard.train` refits this configuration and, on this dataset, reproduced the test counts below. At that threshold the reserved test window produced:

| | |
| --- | ---: |
| True positives | 56 |
| False positives | 8 |
| True negatives | 56,664 |
| False negatives | 18 |
| Precision | 0.8750 |
| Recall | 0.7568 |
| F1-score | 0.8116 |
| Average Precision | 0.7923 |
| ROC-AUC | 0.9766 |

Earlier random-split models are kept in the notebook as benchmarks. Their test labels were reused while thresholds were inspected, so those numbers are not a second final test. Accuracy is not the headline metric: fewer than 0.2% of rows are fraud.

## Repository layout

```text
notebooks/          exploratory analysis and the model study
src/fraudguard/     load, split, train, explain, and the API
data/raw/           creditcard.csv, not committed
models/             trained file, not committed
tests/              split rules and explanation checks
```

## Run it locally

Python 3.12 is the version used for the notebooks. From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Download the [ULB credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and save it as `data/raw/creditcard.csv`. Details are in [`data/README.md`](data/README.md).

Train the frozen baseline. This writes `models/xgb_chronological.joblib` and `models/metadata.json`. It does not search for a new threshold.

```bash
python -m fraudguard.train
```

Start the API:

```bash
python -m fraudguard.api
```

`GET /health` reports whether the model file was loaded. `POST /predict` accepts one transaction with `Time`, `V1` through `V28`, and `Amount`. The response includes the fraud probability, the 0.80 decision, and the strongest SHAP contributions. Those contributions are on the model's log-odds scale.

```bash
python -m pytest
```

## Docker

The image serves the API. It does not contain the dataset or the trained model. Train on the host first, then mount `models/`:

```bash
docker build -t fraudguard .
docker run --rm -p 8000:8000 -v "%cd%/models:/app/models" fraudguard
```

## What the notebooks contain

[`notebooks/01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb) loads the raw 284,807 × 31 table, measures the class imbalance and the 1,081 extra duplicate rows, compares `Amount` and the PCA features, and builds the first stratified random split.

[`notebooks/02_baseline_model.ipynb`](notebooks/02_baseline_model.ipynb) compares scaled and class-weighted logistic regression with XGBoost, then moves to the chronological split, the validation threshold table, the one reserved test score, gain importance, and SHAP.

## Limitations

- `V1`–`V28` are anonymized. A large SHAP value is a statement about this model, not a business cause.
- The two-day file is not a current production stream. A later period can behave differently, which is why the time split matters.
- Deduplication keeps one exact copy. It does not prove that every repeated row was a file error.
- The validation table also shows threshold 0.90 with the same recall and a higher F1. The reported test uses the recorded choice, 0.80. Do not retune that choice on the test window.
- The service explains one row at a time. It is not a transaction-monitoring platform.
