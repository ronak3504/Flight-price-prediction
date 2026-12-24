"""Candidate models.

Random Forest, XGBoost and CatBoost start from the best settings in
reports/historical/tuning/; Ridge and HistGradientBoosting from the historical notebook.
"""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import CATEGORICAL, SEED
from .features import FlightImputer, native_categories, ordinal_encoder, polynomial_encoder

ENSEMBLE = "average_ensemble"
BASELINE = "baseline_median"


class CategoricalCatBoost(CatBoostRegressor):
    """CatBoost with the project's categorical columns.

    They are passed to `fit` because scikit-learn cannot clone a CatBoost model that
    received `cat_features` in its constructor.
    """

    def fit(self, X, y):
        return super().fit(X, y, cat_features=CATEGORICAL)


def _pipeline(encoder, model) -> Pipeline:
    return Pipeline([("impute", FlightImputer()), ("encode", encoder), ("model", model)])


def _log_target(model) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)


def build_models(scale: float = 1.0) -> dict[str, BaseEstimator]:
    """Return unfitted candidates. `scale` shrinks the number of trees for quick runs."""

    def trees(n: int) -> int:
        return max(5, round(n * scale))

    forest = _log_target(
        _pipeline(
            ordinal_encoder(),
            RandomForestRegressor(
                n_estimators=trees(200), max_depth=20, max_features=0.7,
                min_samples_leaf=1, n_jobs=-1, random_state=SEED,
            ),
        )
    )
    xgboost = _log_target(
        _pipeline(
            ordinal_encoder(),
            XGBRegressor(
                n_estimators=trees(940), learning_rate=0.0543, max_depth=9,
                min_child_weight=10, subsample=0.771, colsample_bytree=0.521,
                gamma=0.0299, reg_alpha=0.00481, reg_lambda=0.159,
                n_jobs=-1, random_state=SEED,
            ),
        )
    )
    catboost = _log_target(
        _pipeline(
            native_categories(),
            CategoricalCatBoost(
                iterations=trees(1000), learning_rate=0.1387, depth=6, l2_leaf_reg=1.184,
                random_strength=0.2295, bagging_temperature=1.732, border_count=254,
                random_seed=SEED, verbose=False, allow_writing_files=False,
            ),
        )
    )
    boosting = _pipeline(
        ordinal_encoder(),
        HistGradientBoostingRegressor(
            max_iter=trees(400), learning_rate=0.05, max_depth=6, min_samples_leaf=20,
            l2_regularization=1.0, categorical_features=list(range(len(CATEGORICAL))),
            random_state=SEED,
        ),
    )
    return {
        BASELINE: _pipeline(ordinal_encoder(), DummyRegressor(strategy="median")),
        "poly_ridge": _pipeline(polynomial_encoder(), Ridge(alpha=3)),
        "hist_gradient_boosting": boosting,
        "random_forest": forest,
        "xgboost": xgboost,
        "catboost": catboost,
        ENSEMBLE: VotingRegressor(
            [("random_forest", forest), ("xgboost", xgboost), ("catboost", catboost)]
        ),
    }
