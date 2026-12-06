"""Load the credit-card table and reproduce the chronological split."""

from pathlib import Path

import pandas as pd

from fraudguard.config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def resolve_data_path(path: Path | None = None) -> Path:
    """Return the CSV path, accepting either the project root or ``notebooks/`` as cwd."""
    if path is not None:
        return path

    candidate = DATA_PATH
    if candidate.exists():
        return candidate

    cwd = Path.cwd()
    for root in (cwd, cwd.parent):
        alternative = root / "data" / "raw" / "creditcard.csv"
        if alternative.exists():
            return alternative
    return candidate


def load_raw_transactions(path: Path | None = None) -> pd.DataFrame:
    """Load the raw Kaggle/ULB file. Rows are not filtered."""
    csv_path = resolve_data_path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download the ULB credit-card file and save it as data/raw/creditcard.csv. "
            "See data/README.md."
        )
    return pd.read_csv(csv_path)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first exact copy of each row.

    This matches the modeling table in the notebooks. Dropping a repeated
    row is a choice; it does not prove the extra copy was an error.
    """
    return df.drop_duplicates().copy()


def chronological_split(
    df_unique: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a deduplicated table into past, next, and latest windows.

    Rows are sorted by ``Time`` (elapsed seconds). The cuts are 60% and 80%
    of row position, using integer truncation. The split is not stratified.
    """
    ordered = df_unique.sort_values("Time").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * 0.60)
    val_end = int(n_rows * 0.80)
    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the Class label, preserving column order."""
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing or TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Unexpected columns. Missing features: {missing}; "
            f"target present: {TARGET_COLUMN in df.columns}."
        )
    return df.loc[:, FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()
