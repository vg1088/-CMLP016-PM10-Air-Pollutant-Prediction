#!/usr/bin/env python3
"""
PM10 Air Pollutant Prediction — main entry point.

Runs: load data → preprocess → EDA → train SVR → evaluate → save artifacts.
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on path when running as script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_loader import dataset_summary, load_raw_dataset
from src.eda import plot_correlation_heatmap, plot_missing_values, plot_pm10_trend
from src.evaluate import (
    compute_metrics,
    plot_pm10_distribution,
    plot_predicted_vs_actual,
    plot_residuals,
    save_metrics_report,
    save_predictions_csv,
)
from src.features import engineer_features
from src.preprocessing import clean_dataset, select_features, split_and_scale
from src.train import save_artifacts, train_with_grid_search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate PM10 prediction model (SVR)."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=config.DATASET_PATH,
        help="Path to air quality CSV in data/",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Use default SVR parameters (faster, no grid search)",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip exploratory plots",
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> int:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s", args.data_path)
    df = load_raw_dataset(args.data_path)
    summary = dataset_summary(df)
    logger.info(
        "Loaded %d rows, %d columns (%d missing cells)",
        summary["rows"],
        summary["columns"],
        summary["missing_total"],
    )

    df = engineer_features(df)
    df = clean_dataset(df)
    logger.info("After cleaning: %d rows", len(df))

    if not args.skip_eda:
        logger.info("Generating EDA figures in %s", config.FIGURES_DIR)
        plot_missing_values(df)
        plot_correlation_heatmap(df)
        plot_pm10_trend(df)

    X, y = select_features(df)
    logger.info("Using %d features: %s", X.shape[1], list(X.columns))

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    if args.skip_tuning:
        from src.model import build_svr_estimator

        logger.info("Training SVR with default hyperparameters")
        model = build_svr_estimator()
        model.fit(X_train, y_train)
        best_params = model.get_params()
    else:
        logger.info("Training SVR with grid search (this may take a few minutes)")
        search = train_with_grid_search(X_train, y_train)
        model = search.best_estimator_
        best_params = search.best_params_
        logger.info("Best hyperparameters: %s", best_params)

    save_artifacts(model, scaler)
    logger.info("Saved model to %s", config.MODEL_PATH)

    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    logger.info(
        "Test metrics — MAE: %.4f, RMSE: %.4f, R²: %.4f",
        metrics["MAE"],
        metrics["RMSE"],
        metrics["R2"],
    )

    report_path = save_metrics_report(metrics)
    pred_path = save_predictions_csv(y_test, y_pred)
    plot_predicted_vs_actual(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_pm10_distribution(y_test)

    logger.info("Evaluation report: %s", report_path)
    logger.info("Predictions CSV: %s", pred_path)
    logger.info("Figures saved under %s", config.FIGURES_DIR)
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run_pipeline(args)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
