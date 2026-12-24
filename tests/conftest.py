"""Synthetic data with the same schema as the real dataset, so tests need no download."""

import numpy as np
import pandas as pd
import pytest

from flight_price.config import STOPS_ORDER, TIME_ORDER
from flight_price.train import train

AIRLINES = {"6E": "Oceanic Airlines", "AI": "Wayfarer Aviation", "QP": "Sandpiper Air"}
CITIES = ["Gotham", "Metropolis", "Springfield"]


def make_flights(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prefix = rng.choice(list(AIRLINES), n)
    source = rng.integers(0, 3, n)
    stops = rng.integers(0, 3, n)
    business = rng.random(n) < 0.4
    duration = 2.0 + 4.0 * stops + source
    days_left = rng.integers(1, 50, n)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "flight": [f"{p} {k}" for p, k in zip(prefix, rng.integers(100, 130, n))],
            "airline": [AIRLINES[p] for p in prefix],
            "source_city": np.take(CITIES, source),
            "destination_city": np.take(CITIES, (source + rng.integers(1, 3, n)) % 3),
            "departure_time": rng.choice(TIME_ORDER, n),
            "arrival_time": rng.choice(TIME_ORDER, n),
            "stops": np.take(STOPS_ORDER, stops),
            "flight_class": np.where(business, "Business", "Economy"),
            "duration": duration,
            "days_left": days_left,
            "price": (5000 + 600 * duration - 20 * days_left) * np.where(business, 5, 1)
            + rng.normal(0, 200, n),
        }
    )
    df.loc[rng.random(n) < 0.2, "airline"] = None
    df.loc[rng.random(n) < 0.2, "duration"] = np.nan
    return df


@pytest.fixture
def flights():
    return make_flights()


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run the real training entry point once, with tiny models."""
    root = tmp_path_factory.mktemp("run")
    make_flights().to_csv(root / "train.csv", index=False)
    metadata = train(root / "train.csv", root / "models", root / "reports", folds=2, scale=0.02)
    return root, metadata
