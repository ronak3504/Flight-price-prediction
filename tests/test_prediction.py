import json
import shutil
from dataclasses import replace

import pytest

from flight_price.predict import (
    Flight, InvalidFlightError, ModelLoadError, ModelNotFoundError, PricePredictor,
)

FLIGHT = Flight(
    airline="Oceanic Airlines", source_city="Gotham", destination_city="Metropolis",
    departure_time="Morning", arrival_time="Evening", stops="one",
    flight_class="Economy", days_left=10,
)


@pytest.fixture(scope="module")
def predictor(trained):
    return PricePredictor.load(trained[0] / "models")


def test_prediction_is_sensible(predictor):
    economy = predictor.predict(FLIGHT)
    business = predictor.predict(replace(FLIGHT, flight_class="Business", duration=6.0))
    assert 0 < economy.price < business.price
    assert economy.typical_error > 0
    assert economy.warnings == []


@pytest.mark.parametrize(
    "change",
    [
        {"airline": "Nope Air"}, {"destination_city": "Gotham"}, {"days_left": -1},
        {"duration": 0.0}, {"duration": float("nan")},
    ],
)
def test_invalid_flights_are_rejected(predictor, change):
    with pytest.raises(InvalidFlightError):
        predictor.predict(replace(FLIGHT, **change))


def test_out_of_range_input_warns(predictor):
    assert "days_left" in predictor.predict(replace(FLIGHT, days_left=300)).warnings[0]


def test_missing_model(tmp_path):
    with pytest.raises(ModelNotFoundError, match="flight_price.train"):
        PricePredictor.load(tmp_path)


def test_damaged_or_mismatched_model(trained, tmp_path):
    shutil.copytree(trained[0] / "models", tmp_path / "m")
    (tmp_path / "m" / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="Could not load"):
        PricePredictor.load(tmp_path / "m")
    meta = tmp_path / "m" / "metadata.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "sklearn_version": "0.1"}))
    with pytest.raises(ModelLoadError, match="0.1"):
        PricePredictor.load(tmp_path / "m")
