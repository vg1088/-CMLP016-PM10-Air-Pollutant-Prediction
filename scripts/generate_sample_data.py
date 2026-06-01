#!/usr/bin/env python3
"""
Generate a small synthetic city_day.csv for local testing without Kaggle.

Not for production — use the real Kaggle dataset for model development.
"""

import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "data" / "city_day.csv"

RNG = np.random.default_rng(42)
N = 2000


def main() -> None:
    dates = pd.date_range("2015-01-01", periods=N, freq="D")
    pm10 = RNG.uniform(30, 350, size=N)
    pm25 = pm10 * RNG.uniform(0.3, 0.8, size=N)

    df = pd.DataFrame(
        {
            "City": RNG.choice(["Delhi", "Mumbai", "Kolkata", "Chennai"], N),
            "Date": dates.strftime("%Y-%m-%d"),
            "PM2.5": pm25,
            "PM10": pm10,
            "NO": RNG.uniform(0, 80, N),
            "NO2": RNG.uniform(0, 100, N),
            "NOx": RNG.uniform(0, 150, N),
            "NH3": RNG.uniform(0, 50, N),
            "CO": RNG.uniform(0, 5, N),
            "SO2": RNG.uniform(0, 40, N),
            "O3": RNG.uniform(0, 80, N),
            "Benzene": RNG.uniform(0, 10, N),
            "Toluene": RNG.uniform(0, 8, N),
            "Xylene": RNG.uniform(0, 6, N),
            "AQI": RNG.integers(50, 400, N),
            "AQI_Bucket": RNG.choice(
                ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"], N
            ),
        }
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote sample dataset ({N} rows) to {OUTPUT}")


if __name__ == "__main__":
    main()
