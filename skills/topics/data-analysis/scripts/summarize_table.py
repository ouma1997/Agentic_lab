"""First look at a data table: shape, columns, types, missing values, per-column summaries.

Usage: python summarize_table.py table.(csv|tsv|xlsx|json) [--sheet NAME]
"""

import argparse
from pathlib import Path

import pandas as pd


def load(path: Path, sheet: str | None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=sheet or 0)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path, sep="\t" if suffix in (".tsv", ".txt") else ",")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("table")
    parser.add_argument("--sheet")
    args = parser.parse_args()
    df = load(Path(args.table), args.sheet)
    print(f"{args.table}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns (type, missing, unique):")
    for col in df.columns:
        print(f"- {col}: {df[col].dtype}, {int(df[col].isna().sum())} missing, {df[col].nunique()} unique")
    numeric = df.select_dtypes("number")
    if not numeric.empty:
        print("\nNumeric summary:")
        print(numeric.describe().T.round(4).to_string())
    categorical = df.select_dtypes(exclude="number")
    for col in categorical.columns[:10]:
        counts = df[col].value_counts().head(8)
        print(f"\nTop values of {col}:\n" + counts.to_string())
    print("\nFirst rows:")
    print(df.head(5).to_string())


if __name__ == "__main__":
    main()
