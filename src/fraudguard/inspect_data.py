
from pathlib import Path

import pandas as pd


# Locate the project and dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"


def main():
    print("=" * 60)
    print("FRAUDGUARD AI — DATA INSPECTION")
    print("=" * 60)

    # Load the raw dataset
    df = pd.read_csv(DATA_PATH)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print(f"Number of transactions: {df.shape[0]:,}")
    print(f"Number of columns: {df.shape[1]}")

    # 2. Column names
    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    # 3. Sample transactions
    print("\n3. FIRST FIVE TRANSACTIONS")
    print(df.head().to_string())

    # 4. Data types and memory usage
    print("\n4. DATA TYPES AND MEMORY USAGE")
    df.info()

    # 5. Missing values
    print("\n5. MISSING VALUES")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values detected.")
    else:
        print(missing.to_string())

    # 6. Duplicate rows
    print("\n6. DUPLICATE ROWS")
    print(f"Number of duplicate rows: {df.duplicated().sum():,}")

    # 7. Target distribution
    print("\n7. TARGET DISTRIBUTION")
    if "Class" in df.columns:
        counts = df["Class"].value_counts().sort_index()
        percentages = df["Class"].value_counts(
            normalize=True
        ).sort_index() * 100

        distribution = pd.DataFrame({
            "Count": counts,
            "Percentage": percentages.round(4),
        })

        print(distribution.to_string())
    else:
        print("Warning: target column 'Class' was not found.")

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
