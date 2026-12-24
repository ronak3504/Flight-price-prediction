"""Load, validate and group the training data."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES, NULLABLE, TARGET


class DataError(ValueError):
    """The training data is missing or does not match the expected schema."""


def load_training_data(path: Path) -> pd.DataFrame:
    """Read the CSV, validate it and drop exact duplicate rows."""
    path = Path(path)
    if not path.is_file():
        raise DataError(
            f"Training data not found at {path}. "
            "Add the CSV there (see data/README.md) or pass --data."
        )
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not read {path} as a CSV file: {exc}") from exc
    return clean_training_data(df)


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    columns = [*FEATURES, TARGET]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataError(f"Missing required columns: {missing}")
    df = df[columns].copy()
    if df.empty:
        raise DataError("The training data has no rows.")

    for col in ["duration", "days_left", TARGET]:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError) as exc:
            raise DataError(f"Column '{col}' contains non-numeric values.") from exc
        if np.isinf(df[col]).any():
            raise DataError(f"Column '{col}' contains infinite values.")

    required = [c for c in columns if c not in NULLABLE]
    nulls = df[required].isna().sum()
    if nulls.any():
        raise DataError(f"Unexpected missing values: {nulls[nulls > 0].to_dict()}")
    if (df[TARGET] <= 0).any():
        raise DataError("Prices must be positive.")
    if (df["duration"] <= 0).any():
        raise DataError("Durations must be positive.")
    if (df["days_left"] < 0).any():
        raise DataError("days_left cannot be negative.")

    return df.drop_duplicates().reset_index(drop=True)


def near_duplicate_groups(df: pd.DataFrame) -> np.ndarray:
    """Give rows describing the same flight the same group id.

    Airline and duration are ignored because they are randomly missing: two copies of
    one flight can differ only in what was masked. Splitting by these groups stops a
    copy from landing in both the training and validation sets.
    """
    key = [c for c in FEATURES if c not in NULLABLE]
    return df.groupby(key, sort=False).ngroup().to_numpy()
