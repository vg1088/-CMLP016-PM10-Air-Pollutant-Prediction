"""Load air quality dataset from the data folder."""

from pathlib import Path

import pandas as pd

from src.config import DATASET_PATH


def load_raw_dataset(data_path: Path | None = None) -> pd.DataFrame:
    """
    Load the Kaggle air quality CSV from the data directory.

    Raises:
        FileNotFoundError: If the dataset file is missing.
    """
    path = data_path or DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Download from Kaggle (see data/README.md or HOW_TO_RUN.md)."
        )
    df = pd.read_csv(path)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Return basic dataset statistics for logging."""
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_total": int(df.isna().sum().sum()),
    }
