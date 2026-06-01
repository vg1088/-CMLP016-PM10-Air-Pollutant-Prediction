"""Data cleaning, feature selection, and train/test splitting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config


def _encode_aqi_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Convert AQI_Bucket categorical column to numeric codes if present."""
    if "AQI_Bucket" not in df.columns:
        return df
    out = df.copy()
    out["AQI_Bucket"] = out["AQI_Bucket"].astype("category").cat.codes
    return out


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle missing values, and keep valid PM10 rows."""
    out = df.copy()
    out = out.drop_duplicates()
    out = _encode_aqi_bucket(out)

    if config.TARGET_COLUMN not in out.columns:
        raise ValueError(
            f"Target column '{config.TARGET_COLUMN}' not found. "
            f"Available: {list(out.columns)}"
        )

    # Drop rows without target
    out = out.dropna(subset=[config.TARGET_COLUMN])
    out[config.TARGET_COLUMN] = pd.to_numeric(out[config.TARGET_COLUMN], errors="coerce")
    out = out.dropna(subset=[config.TARGET_COLUMN])

    return out


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build feature matrix X and target y from configured columns."""
    engineered = ["Year", "Month", "DayOfWeek", "PM25_PM10_ratio", "NO2_NO_ratio"]
    feature_candidates = list(config.FEATURE_COLUMNS) + engineered
    available = [c for c in feature_candidates if c in df.columns]
    if not available:
        # Fallback: use numeric columns except target and metadata
        exclude = {
            config.TARGET_COLUMN,
            "City",
            "Date",
            "StationId",
            "CityId",
            "State",
            "Address",
            "Prominent Pollutant",
        }
        available = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in exclude
        ]

    X = df[available].copy()
    y = df[config.TARGET_COLUMN].copy()

    # Impute remaining feature missing values with column median
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].astype("category").cat.codes
        median_val = X[col].median()
        X[col] = X[col].fillna(median_val)

    return X, y


def split_and_scale(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Split data and fit scaler on training features only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler
