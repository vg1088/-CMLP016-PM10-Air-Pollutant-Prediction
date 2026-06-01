# Methodology — PM10 Prediction with SVR

## Problem

Predict **PM10** (particulate matter ≤10µm) concentration from related air quality and environmental measurements to support pollution monitoring and forecasting.

## Data source

[Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) — daily city-level readings (`city_day.csv`).

## Pipeline

1. **Load** — Read CSV from `data/`.
2. **Feature engineering** — Date parts, pollutant ratios.
3. **Clean** — Drop duplicates, remove rows without PM10, impute feature medians.
4. **EDA** — Missing values, correlations, PM10 trends (saved to `results/figures/`).
5. **Split & scale** — 80/20 train/test split; `StandardScaler` fit on training data only.
6. **Train** — Support Vector Regression (RBF kernel) with optional `GridSearchCV` for `C`, `epsilon`, and `gamma`.
7. **Evaluate** — MAE, RMSE, R²; predicted vs actual plots; residual analysis.

## Model choice

**Support Vector Regression (SVR)** handles non-linear relationships between pollutants and PM10 via the RBF kernel, which suits multivariate environmental data with moderate sample sizes.

## Limitations

- Historical tabular data only; no real-time sensor integration.
- Missing values imputed with medians may bias sparse regions.
- SVR training cost grows with sample size; subsampling may be needed on full national datasets.

## Future work

See **Future Improvements** in `README.md`.
