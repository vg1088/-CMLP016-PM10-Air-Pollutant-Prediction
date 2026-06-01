"""Exploratory data analysis plots saved to results/figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config


def plot_missing_values(df: pd.DataFrame, save_path: Path | None = None) -> Path | None:
    """Bar chart of missing value counts per column."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        return None

    save_path = save_path or (config.FIGURES_DIR / "missing_values.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    missing.plot(kind="barh", ax=ax)
    ax.set_xlabel("Missing count")
    ax.set_title("Missing Values by Column")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    save_path: Path | None = None,
) -> Path | None:
    """Correlation heatmap for numeric pollutant features."""
    numeric = df.select_dtypes(include="number")
    if columns:
        cols = [c for c in columns if c in numeric.columns]
        numeric = numeric[cols] if cols else numeric

    if numeric.shape[1] < 2:
        return None

    save_path = save_path or (config.FIGURES_DIR / "correlation_heatmap.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_pm10_trend(df: pd.DataFrame, save_path: Path | None = None) -> Path | None:
    """Time series of mean PM10 by date when Date column exists."""
    if "Date" not in df.columns or config.TARGET_COLUMN not in df.columns:
        return None

    save_path = save_path or (config.FIGURES_DIR / "pm10_trend_over_time.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tmp = df.copy()
    tmp["Date"] = pd.to_datetime(tmp["Date"], errors="coerce")
    tmp = tmp.dropna(subset=["Date", config.TARGET_COLUMN])
    daily = tmp.groupby("Date")[config.TARGET_COLUMN].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily["Date"], daily[config.TARGET_COLUMN], linewidth=1)
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean PM10")
    ax.set_title("Average PM10 Over Time")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
