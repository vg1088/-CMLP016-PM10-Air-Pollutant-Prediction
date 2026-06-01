#!/usr/bin/env python3
"""Download Air Quality Data in India from Kaggle into data/."""

import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_SLUG = "rohanrao/air-quality-data-in-india"
TARGET_FILE = "city_day.csv"


def download_with_kaggle_api() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET_SLUG,
            "-p",
            str(DATA_DIR),
            "--unzip",
        ],
        check=True,
    )


def extract_if_zip() -> None:
    zip_path = DATA_DIR / "air-quality-data-in-india.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)


def main() -> int:
    try:
        download_with_kaggle_api()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(
            "Kaggle download failed. Ensure kaggle is installed and "
            "~/.kaggle/kaggle.json is configured.\n"
            f"Error: {exc}",
            file=sys.stderr,
        )
        return 1

    extract_if_zip()
    target = DATA_DIR / TARGET_FILE
    if target.exists():
        print(f"Dataset ready: {target}")
        return 0

    print(
        f"Download finished but {TARGET_FILE} not found in {DATA_DIR}. "
        "Check extracted files and update src/config.py if needed.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
