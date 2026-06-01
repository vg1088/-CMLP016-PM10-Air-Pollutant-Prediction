"""Project paths and model hyperparameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_FILENAME = "city_day.csv"
DATASET_PATH = DATA_DIR / DATASET_FILENAME

TARGET_COLUMN = "PM10"

# Pollutant and environmental columns used when present in the dataset
FEATURE_COLUMNS = [
    "PM2.5",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
    "AQI",
    "AQI_Bucket",
]

TEST_SIZE = 0.2
RANDOM_STATE = 42

# SVR defaults (tuned further in training)
SVR_KERNEL = "rbf"
SVR_C = 10.0
SVR_EPSILON = 0.1
SVR_GAMMA = "scale"

# Grid search for hyperparameter tuning (subset for reasonable runtime)
PARAM_GRID = {
    "svr__C": [1.0, 10.0, 100.0],
    "svr__epsilon": [0.01, 0.1, 0.5],
    "svr__gamma": ["scale", "auto"],
}

CV_FOLDS = 3

MODEL_FILENAME = "pm10_svr_model.joblib"
SCALER_FILENAME = "feature_scaler.joblib"
MODEL_PATH = MODELS_DIR / MODEL_FILENAME
SCALER_PATH = MODELS_DIR / SCALER_FILENAME

METRICS_REPORT_PATH = REPORTS_DIR / "evaluation_metrics.txt"
PREDICTIONS_CSV_PATH = REPORTS_DIR / "predictions.csv"
