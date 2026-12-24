import json

import pandas as pd
import pytest

from flight_price import train as training
from flight_price.data import near_duplicate_groups
from flight_price.models import ENSEMBLE, build_models


def test_training_writes_artifacts_and_reports(trained):
    root, metadata = trained
    assert (root / "models" / "model.joblib").is_file()
    assert json.loads((root / "models" / "metadata.json").read_text()) == metadata
    metrics = json.loads((root / "reports" / "metrics.json").read_text())
    assert set(metrics["holdout"]) == {"r2", "rmse", "mae"}
    comparison = pd.read_csv(root / "reports" / "model_comparison.csv", index_col="model")
    assert set(comparison.index) == set(build_models())


def test_near_duplicates_never_cross_a_grouped_split(flights, tmp_path, monkeypatch):
    """Record every split made during training and check that groups stay together."""
    masked = flights.assign(airline=None, duration=float("nan"))
    pd.concat([flights, masked]).to_csv(tmp_path / "train.csv", index=False)
    seen = []

    def spy(model, X_train, y_train, X_eval):
        both = pd.concat([X_train, X_eval])
        groups = near_duplicate_groups(both)
        seen.append(set(groups[: len(X_train)]) & set(groups[len(X_train):]))
        return pd.Series(y_train.mean(), index=X_eval.index).to_numpy()

    monkeypatch.setattr(training, "fit_predict", spy)
    training.train(tmp_path / "train.csv", tmp_path / "m", tmp_path / "r", folds=2, scale=0.02)
    # Order: grouped CV for every model, 2 random folds for comparison, then the holdout.
    grouped = seen[: 2 * len(build_models())] + seen[-1:]
    assert len(seen) == len(grouped) + 2
    assert not any(grouped)
    assert any(seen[-3:-1]), "random folds should split some near-duplicates"


@pytest.mark.parametrize(
    ("ensemble_r2", "expected"),
    [([0.93, 0.92, 0.94], ENSEMBLE), ([0.95, 0.88, 0.901], "xgboost")],
)
def test_ensemble_must_clearly_win(ensemble_r2, expected):
    folds = {"xgboost": [0.91, 0.90, 0.92], "catboost": [0.8, 0.8, 0.8], ENSEMBLE: ensemble_r2}
    assert training.select_model({k: pd.DataFrame({"r2": v}) for k, v in folds.items()}) == expected
