"""Model evaluation metrics and visualization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R²."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def save_metrics_report(metrics: dict, path: Path | None = None) -> Path:
    """Write evaluation metrics to a text report."""
    path = path or config.METRICS_REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "PM10 SVR Model — Evaluation Metrics",
        "=" * 40,
        f"MAE:  {metrics['MAE']:.4f}",
        f"RMSE: {metrics['RMSE']:.4f}",
        f"R²:   {metrics['R2']:.4f}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_predictions_csv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path | None = None,
) -> Path:
    """Save actual vs predicted values for analysis."""
    path = path or config.PREDICTIONS_CSV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"actual_PM10": y_true, "predicted_PM10": y_pred})
    df["residual"] = df["actual_PM10"] - df["predicted_PM10"]
    df.to_csv(path, index=False)
    return path


def plot_predicted_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path | None = None,
) -> Path:
    """Scatter plot of predicted vs actual PM10."""
    save_path = save_path or (config.FIGURES_DIR / "predicted_vs_actual.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, edgecolors="none")
    lims = [
        min(y_true.min(), y_pred.min()),
        max(y_true.max(), y_pred.max()),
    ]
    ax.plot(lims, lims, "r--", lw=2, label="Perfect prediction")
    ax.set_xlabel("Actual PM10")
    ax.set_ylabel("Predicted PM10")
    ax.set_title("PM10: Predicted vs Actual")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path | None = None,
) -> Path:
    """Histogram of prediction residuals."""
    save_path = save_path or (config.FIGURES_DIR / "residuals_distribution.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, ax=ax)
    ax.set_xlabel("Residual (Actual − Predicted)")
    ax.set_title("PM10 Prediction Residuals")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_pm10_distribution(
    y: np.ndarray,
    save_path: Path | None = None,
) -> Path:
    """Distribution of PM10 target values in the test set."""
    save_path = save_path or (config.FIGURES_DIR / "pm10_test_distribution.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(y, kde=True, ax=ax)
    ax.set_xlabel("PM10 concentration")
    ax.set_title("Test Set PM10 Distribution")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
