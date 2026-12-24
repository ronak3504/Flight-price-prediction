"""Preprocessing. Everything here is fitted inside each training fold."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .config import CATEGORICAL, NUMERIC

UNKNOWN = "Unknown"


def _prefix(flight: pd.Series) -> pd.Series:
    """'6E 285' -> '6E'."""
    return flight.astype("string").str.split().str[0].astype(object)


class FlightImputer(TransformerMixin, BaseEstimator):
    """Fill airline from the flight-number prefix, and duration from similar flights.

    Duration falls back from same flight and route, to route and stops, to stops, to
    the overall median. All lookup tables are learned in `fit`.
    """

    _DURATION_KEYS = [
        ["flight", "source_city", "destination_city", "stops"],
        ["source_city", "destination_city", "stops"],
        ["stops"],
    ]

    def fit(self, X, y=None):
        known = X.dropna(subset=["airline"])
        self.airline_by_prefix_ = (
            known["airline"].groupby(_prefix(known["flight"])).agg(lambda s: s.mode()[0]).to_dict()
        )
        timed = X.dropna(subset=["duration"])
        if timed.empty:
            raise ValueError("Cannot impute duration: every value is missing.")
        self.duration_tables_ = [
            timed.groupby(key, as_index=False)["duration"].median() for key in self._DURATION_KEYS
        ]
        self.duration_default_ = float(timed["duration"].median())
        return self

    def transform(self, X):
        check_is_fitted(self, "duration_default_")
        X = X.copy()
        X["airline"] = (
            X["airline"]
            .astype(object)
            .fillna(_prefix(X["flight"]).map(self.airline_by_prefix_))
            .fillna(UNKNOWN)
        )
        duration = X["duration"].astype(float)
        for key, table in zip(self._DURATION_KEYS, self.duration_tables_):
            if not duration.isna().any():
                break
            found = X[key].astype(object).merge(table.astype({k: object for k in key}), on=key, how="left")
            duration = duration.fillna(pd.Series(found["duration"].to_numpy(), index=X.index))
        X["duration"] = duration.fillna(self.duration_default_)
        return X


def ordinal_encoder() -> ColumnTransformer:
    """Integer codes for tree models; categories come first in the output."""
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("cat", encoder, CATEGORICAL), ("num", "passthrough", NUMERIC)])


def native_categories() -> ColumnTransformer:
    """Keep category strings as they are, for CatBoost."""
    return ColumnTransformer(
        [("cat", "passthrough", CATEGORICAL), ("num", "passthrough", NUMERIC)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def polynomial_encoder() -> Pipeline:
    """One-hot plus scaling, then all pairwise interactions, for linear models."""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    columns = ColumnTransformer([("cat", encoder, CATEGORICAL), ("num", StandardScaler(), NUMERIC)])
    return Pipeline([("columns", columns), ("poly", PolynomialFeatures(2, include_bias=False))])
