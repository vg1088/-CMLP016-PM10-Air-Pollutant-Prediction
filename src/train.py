"""Model training and hyperparameter tuning."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV

from src import config
from src.model import build_svr_estimator


def train_with_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: dict | None = None,
    cv: int = config.CV_FOLDS,
) -> GridSearchCV:
    """Train SVR with cross-validated hyperparameter search."""
    estimator = build_svr_estimator()
    grid = param_grid or {
        "C": [1.0, 10.0, 100.0],
        "epsilon": [0.01, 0.1, 0.5],
        "gamma": ["scale", "auto"],
    }

    search = GridSearchCV(
        estimator,
        grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


def save_artifacts(
    model,
    scaler,
    model_path: Path | None = None,
    scaler_path: Path | None = None,
) -> None:
    """Persist trained model and feature scaler."""
    model_path = model_path or config.MODEL_PATH
    scaler_path = scaler_path or config.SCALER_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)


def load_artifacts(
    model_path: Path | None = None,
    scaler_path: Path | None = None,
):
    """Load trained model and scaler from disk."""
    model_path = model_path or config.MODEL_PATH
    scaler_path = scaler_path or config.SCALER_PATH
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler
