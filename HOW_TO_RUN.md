# How to Run the PM10 Prediction Project

This guide explains how to set up the environment, obtain the dataset, and run the full machine learning pipeline.

---

## 1. Prerequisites

- **Python 3.10+**
- **pip** (or a virtual environment manager)
- **Kaggle account** (for downloading the real dataset)

---

## 2. Clone and enter the project

```bash
git clone <repository-url>
cd <project-folder>
```

The project root contains `main.py`, `requirements.txt`, and the folders `data/`, `results/`, `models/`, and `src/`.

---

## 3. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows
```

---

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Download the dataset

### Option A — Kaggle API (production)

1. Create an API token at https://www.kaggle.com/settings → **Create New Token**.
2. Place `kaggle.json` in `~/.kaggle/` and set permissions:

   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

3. Run the download script:

   ```bash
   python scripts/download_kaggle_dataset.py
   ```

   Files are extracted into `data/`. The pipeline expects `data/city_day.csv`.

### Option B — Manual download

1. Open https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
2. Download and unzip the archive.
3. Copy `city_day.csv` into the `data/` folder.

### Option C — Sample data (testing only)

If you only want to verify the pipeline without Kaggle:

```bash
python3 scripts/generate_sample_data.py
```

---

## 6. Run the project

From the project root:

```bash
python3 main.py
```

### Useful flags

| Flag | Description |
|------|-------------|
| `--skip-tuning` | Train with default SVR parameters (faster) |
| `--skip-eda` | Skip exploratory plots |
| `--data-path PATH` | Use a different CSV file |

**Example — quick run:**

```bash
python3 main.py --skip-tuning
```

---

## 7. Outputs

After a successful run:

| Location | Contents |
|----------|----------|
| `models/pm10_svr_model.joblib` | Trained SVR model |
| `models/feature_scaler.joblib` | Fitted feature scaler |
| `results/reports/evaluation_metrics.txt` | MAE, RMSE, R² |
| `results/reports/predictions.csv` | Actual vs predicted PM10 |
| `results/figures/` | EDA and evaluation plots (PNG) |

---

## 8. Troubleshooting

| Issue | Solution |
|-------|----------|
| `Dataset not found` | Ensure `data/city_day.csv` exists (see step 5) |
| Kaggle authentication error | Check `~/.kaggle/kaggle.json` and API token |
| Slow training | Use `python3 main.py --skip-tuning` |
| Missing PM10 column | Confirm you are using `city_day.csv` or `station_day.csv` and update `DATASET_FILENAME` in `src/config.py` if needed |

---

## 9. Project layout reference

```text
├── data/              # Dataset storage (from Kaggle)
├── results/
│   ├── figures/       # Plots and visualizations
│   └── reports/       # Metrics and prediction CSV
├── models/            # Saved model and scaler
├── src/               # Preprocessing, training, evaluation code
├── scripts/           # Download and sample data utilities
├── notebooks/         # Optional Jupyter notebooks
├── main.py            # Main execution entry point
├── requirements.txt
├── README.md
└── HOW_TO_RUN.md      # This file
```

For project objectives and milestones, see `README.md`.
