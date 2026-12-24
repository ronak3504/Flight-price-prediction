"""Load the trained model and predict the price of one flight.

Usage: python -m flight_price.predict --help
"""

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import CATEGORICAL, FEATURES, METADATA_FILE, MODEL_DIR, MODEL_FILE


class ModelNotFoundError(FileNotFoundError):
    """No trained model has been saved yet."""


class ModelLoadError(RuntimeError):
    """The saved model exists but cannot be used."""


class InvalidFlightError(ValueError):
    """The requested flight is not something the model can price."""


@dataclass(frozen=True)
class Flight:
    airline: str
    source_city: str
    destination_city: str
    departure_time: str
    arrival_time: str
    stops: str
    flight_class: str
    days_left: int
    duration: float | None = None  # hours; estimated from similar flights if omitted


@dataclass(frozen=True)
class Prediction:
    price: float
    typical_error: float | None  # holdout MAE for this travel class
    warnings: list[str]


class PricePredictor:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.inputs = metadata["inputs"]

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR) -> "PricePredictor":
        """Load saved artifacts. joblib files can run code, so only load ones you trust."""
        model_path, meta_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / METADATA_FILE
        absent = [p.name for p in (model_path, meta_path) if not p.is_file()]
        if absent:
            raise ModelNotFoundError(
                f"Missing {', '.join(absent)} in {model_dir}. "
                "Add data/train.csv, then run: python -m flight_price.train"
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            trained_with = metadata["sklearn_version"]
            if trained_with != sklearn.__version__:
                raise ModelLoadError(
                    f"The model was trained with scikit-learn {trained_with}, but "
                    f"{sklearn.__version__} is installed. Retrain the model."
                )
            return cls(joblib.load(model_path), metadata)
        except ModelLoadError:
            raise
        except Exception as exc:  # a damaged pickle can raise almost anything
            raise ModelLoadError(f"Could not load the saved model: {exc}. Retrain it.") from exc

    def validate(self, flight: Flight) -> list[str]:
        """Raise on impossible input; return warnings for input unlike the training data."""
        for col in CATEGORICAL:
            value, options = getattr(flight, col), self.inputs["options"][col]
            if value not in options:
                raise InvalidFlightError(f"Unknown {col} '{value}'. Choose from: {', '.join(options)}")
        if flight.source_city == flight.destination_city:
            raise InvalidFlightError("Source and destination must be different cities.")
        if not math.isfinite(flight.days_left) or flight.days_left < 0:
            raise InvalidFlightError("Days until departure cannot be negative.")
        if flight.duration is not None and not (math.isfinite(flight.duration) and flight.duration > 0):
            raise InvalidFlightError("Duration must be a positive number of hours.")

        warnings = []
        if [flight.airline, flight.flight_class] not in self.inputs["airline_classes"]:
            warnings.append(f"No {flight.flight_class} fares for {flight.airline} in the training data.")
        if [flight.source_city, flight.destination_city, flight.stops] not in self.inputs["route_stops"]:
            warnings.append("This route with this number of stops is not in the training data.")
        for name, value in (("days_left", flight.days_left), ("duration", flight.duration)):
            low, high = self.inputs[name]
            if value is not None and not low <= value <= high:
                warnings.append(f"{name} is outside the training range ({low:g} to {high:g}).")
        return warnings

    def predict(self, flight: Flight) -> Prediction:
        warnings = self.validate(flight)
        row = pd.DataFrame([{**asdict(flight), "flight": None}])[FEATURES]
        row["duration"] = row["duration"].astype(float)
        price = float(np.maximum(self.model.predict(row)[0], self.metadata["min_price"]))
        by_class = self.metadata["metrics"]["holdout_by_class"]
        return Prediction(price, by_class.get(flight.flight_class, {}).get("mae"), warnings)


def main() -> int:
    p = argparse.ArgumentParser(description="Predict the price of one flight.")
    for col in CATEGORICAL:
        p.add_argument("--" + col.replace("_", "-"), required=True)
    p.add_argument("--days-left", type=int, required=True)
    p.add_argument("--duration", type=float, help="hours; estimated if omitted")
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = vars(p.parse_args())
    try:
        predictor = PricePredictor.load(args.pop("model_dir"))
        result = predictor.predict(Flight(**args))
    except (ModelNotFoundError, ModelLoadError, InvalidFlightError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
