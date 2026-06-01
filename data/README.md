# Data folder

Place the Kaggle **Air Quality Data in India** dataset files here.

**Dataset:** https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

## Download options

### Option 1 — Script (recommended)

From the project root, after configuring the [Kaggle API](https://www.kaggle.com/docs/api):

```bash
python scripts/download_kaggle_dataset.py
```

### Option 2 — Manual

1. Download the dataset from Kaggle.
2. Extract the archive.
3. Copy `city_day.csv` (or `station_day.csv`) into this folder.

The pipeline uses `city_day.csv` by default (see `src/config.py`).
