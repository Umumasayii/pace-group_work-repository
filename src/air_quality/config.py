"""Project paths, in one place.

Data, models and notebooks live under src/, next to this package:

    src/
    ├── air_quality/   <- this package
    ├── data/
    ├── models/
    ├── notebooks/
    └── tests/

SRC_DIR is found from this file's location (src/air_quality/config.py -> one
level up). Set the AIR_QUALITY_HOME environment variable to use data and
models from another folder, e.g. in a deployment.
"""
import os
from pathlib import Path

SRC_DIR = Path(os.environ.get("AIR_QUALITY_HOME", Path(__file__).resolve().parents[1]))

DATA_DIR = SRC_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "kigali_districts_air_quality_2018_2026.csv"  # Kigali, Google Earth Engine
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = SRC_DIR / "models"
MODEL_NAME = "air_quality_high_risk_model"          # PyCaret adds ".pkl" when saving
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
EVALUATION_PATH = MODELS_DIR / "evaluation.json"     # written by air_quality.evaluate
COMPARISON_PATH = MODELS_DIR / "model_comparison.json"  # written by air_quality.compare
