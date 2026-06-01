"""Feature engineering for PM10 prediction."""

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features from date and pollutant ratios when columns exist.

    Keeps original columns; new columns are appended for modeling.
    """
    out = df.copy()

    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
        out["Year"] = out["Date"].dt.year
        out["Month"] = out["Date"].dt.month
        out["DayOfWeek"] = out["Date"].dt.dayofweek

    if "PM2.5" in out.columns and "PM10" in out.columns:
        pm25 = pd.to_numeric(out["PM2.5"], errors="coerce")
        pm10 = pd.to_numeric(out["PM10"], errors="coerce")
        out["PM25_PM10_ratio"] = pm25 / (pm10 + 1e-6)

    if "NO2" in out.columns and "NO" in out.columns:
        no2 = pd.to_numeric(out["NO2"], errors="coerce")
        no = pd.to_numeric(out["NO"], errors="coerce")
        out["NO2_NO_ratio"] = no2 / (no + 1e-6)

    return out
