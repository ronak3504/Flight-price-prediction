"""Paths and column definitions shared by training, inference and the app."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"

SEED = 42
TARGET = "price"

# Columns the model learns from.
CATEGORICAL = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "stops",
    "flight_class",
]
NUMERIC = ["duration", "days_left"]

# `flight` is only used to fill in missing airlines and durations.
FEATURES = ["flight", *CATEGORICAL, *NUMERIC]

# About 20% of these values are missing in the source data; others must be present.
NULLABLE = ["airline", "duration"]

TIME_ORDER = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOPS_ORDER = ["zero", "one", "two_or_more"]
