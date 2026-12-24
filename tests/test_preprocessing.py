import numpy as np
import pandas as pd
import pytest

from flight_price.config import FEATURES
from flight_price.data import (
    DataError, clean_training_data, load_training_data, near_duplicate_groups,
)
from flight_price.features import UNKNOWN, FlightImputer


def test_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(DataError, match="data/README.md"):
        load_training_data(tmp_path / "train.csv")


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("price", 0, "positive"),
        ("days_left", -1, "negative"),
        ("stops", None, "missing values"),
        ("duration", float("inf"), "infinite"),
    ],
)
def test_bad_values_are_rejected(flights, column, value, message):
    flights[column] = value
    with pytest.raises(DataError, match=message):
        clean_training_data(flights)


def test_missing_column_and_text_price_are_rejected(flights):
    with pytest.raises(DataError, match="price"):
        clean_training_data(flights.drop(columns="price"))
    with pytest.raises(DataError, match="non-numeric"):
        clean_training_data(flights.assign(price="cheap"))


def test_exact_duplicates_are_dropped_ignoring_id(flights):
    copies = flights.assign(id=flights["id"] + 10_000)
    assert len(clean_training_data(pd.concat([flights, copies]))) == len(
        clean_training_data(flights)
    )


def test_masked_copies_share_a_group(flights):
    row = flights.dropna().iloc[[0]]
    masked = row.assign(airline=None, duration=np.nan)
    other = row.assign(days_left=row["days_left"] + 1)
    a, b, c = near_duplicate_groups(pd.concat([row, masked, other]))
    assert a == b != c


def test_imputer_fills_from_flight_then_route(flights):
    train = pd.concat([flights.dropna().iloc[[0]]] * 2, ignore_index=True)[FEATURES]
    train["duration"] = [3.0, 9.0]
    train["flight"] = ["6E 1", "6E 2"]
    train["airline"] = "Oceanic Airlines"
    query = pd.concat([train.iloc[[0]]] * 3)  # repeated index on purpose
    query["flight"] = ["6E 1", "6E 999", "ZZ 1"]
    query["airline"], query["duration"] = None, np.nan
    out = FlightImputer().fit(train).transform(query)
    assert out["duration"].tolist() == [3.0, 6.0, 6.0]
    assert out["airline"].tolist() == ["Oceanic Airlines", "Oceanic Airlines", UNKNOWN]


def test_imputer_keeps_known_values_and_input(flights):
    X = flights[FEATURES]
    before = X.copy()
    out = FlightImputer().fit(X).transform(X)
    pd.testing.assert_frame_equal(X, before)
    known = X["duration"].notna()
    assert (out.loc[known, "duration"] == X.loc[known, "duration"]).all()
    assert out[["airline", "duration"]].notna().all().all()
