"""Compare models, evaluate the winner on a holdout set and save it.

Usage: python -m flight_price.train
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold

from .config import (
    CATEGORICAL, DATA_PATH, FEATURES, METADATA_FILE, MODEL_DIR, MODEL_FILE,
    REPORTS_DIR, SEED, STOPS_ORDER, TARGET, TIME_ORDER,
)
from .data import DataError, load_training_data, near_duplicate_groups
from .features import FlightImputer
from .models import BASELINE, ENSEMBLE, build_models

HOLDOUT_FRACTION = 0.2


def score(y_true, y_pred) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def fit_predict(model, X_train, y_train, X_eval) -> np.ndarray:
    """Fit a fresh copy and predict, never going below the cheapest training price."""
    fitted = clone(model).fit(X_train, y_train)
    return np.maximum(fitted.predict(X_eval), y_train.min())


def cross_validate(model, X, y, splits) -> pd.DataFrame:
    """One row of metrics per fold."""
    return pd.DataFrame(
        [
            score(y.iloc[va], fit_predict(model, X.iloc[tr], y.iloc[tr], X.iloc[va]))
            for tr, va in splits
        ]
    )


def select_model(folds: dict[str, pd.DataFrame]) -> str:
    """Pick the best single model by mean R2.

    The ensemble is larger and slower, so it is chosen only when its mean advantage over
    the best single model exceeds one standard error of the per-fold differences.
    """
    singles = {k: v for k, v in folds.items() if k not in (ENSEMBLE, BASELINE)}
    best = max(singles, key=lambda name: singles[name]["r2"].mean())
    if ENSEMBLE in folds:
        gain = folds[ENSEMBLE]["r2"] - folds[best]["r2"]
        if gain.mean() > gain.std(ddof=1) / np.sqrt(len(gain)):
            return ENSEMBLE
    return best


def _ordered(values, order) -> list[str]:
    values = {str(v) for v in values}
    return [v for v in order if v in values] + sorted(values - set(order))


def describe_inputs(X: pd.DataFrame) -> dict:
    """Record valid options and seen combinations so inference can check its inputs."""
    filled = FlightImputer().fit(X).transform(X)
    orders = {"departure_time": TIME_ORDER, "arrival_time": TIME_ORDER, "stops": STOPS_ORDER}

    def combos(columns):
        return filled[columns].drop_duplicates().sort_values(columns).to_numpy().tolist()

    return {
        "options": {c: _ordered(filled[c].unique(), orders.get(c, [])) for c in CATEGORICAL},
        "airline_classes": combos(["airline", "flight_class"]),
        "route_stops": combos(["source_city", "destination_city", "stops"]),
        "days_left": [int(X["days_left"].min()), int(X["days_left"].max())],
        "duration": [float(X["duration"].min()), float(X["duration"].max())],
    }


def train(
    data_path: Path = DATA_PATH,
    model_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORTS_DIR,
    folds: int = 5,
    scale: float = 1.0,
) -> dict:
    df = load_training_data(data_path)
    X, y, groups = df[FEATURES], df[TARGET], near_duplicate_groups(df)
    if len(np.unique(groups)) < 5 * folds:
        raise DataError(f"Too few distinct flights ({len(np.unique(groups))}) for {folds}-fold CV.")
    print(f"{len(df)} rows, {len(np.unique(groups))} distinct flights")

    # The holdout is set aside first and only used once, for the selected model.
    dev, hold = next(
        GroupShuffleSplit(1, test_size=HOLDOUT_FRACTION, random_state=SEED).split(X, y, groups)
    )
    X_dev, y_dev, X_hold, y_hold = X.iloc[dev], y.iloc[dev], X.iloc[hold], y.iloc[hold]
    splits = list(
        GroupKFold(folds, shuffle=True, random_state=SEED).split(X_dev, y_dev, groups[dev])
    )

    models = build_models(scale)
    fold_scores = {}
    for name, model in models.items():
        fold_scores[name] = cross_validate(model, X_dev, y_dev, splits)
        r = fold_scores[name]
        print(f"{name:<24} CV R2 {r['r2'].mean():.4f} +/- {r['r2'].std():.4f}  "
              f"RMSE {r['rmse'].mean():,.0f}  MAE {r['mae'].mean():,.0f}", flush=True)
    chosen = select_model(fold_scores)

    # How much would random folds, which can split near-duplicates, flatter the model?
    random_splits = KFold(folds, shuffle=True, random_state=SEED).split(X_dev)
    random_r2 = cross_validate(models[chosen], X_dev, y_dev, random_splits)["r2"].mean()

    pred = fit_predict(models[chosen], X_dev, y_dev, X_hold)
    by_class = {}
    for cls in sorted(X_hold["flight_class"].unique()):
        mask = (X_hold["flight_class"] == cls).to_numpy()
        by_class[str(cls)] = {
            "rows": int(mask.sum()),
            "mae": float(mean_absolute_error(y_hold[mask], pred[mask])),
        }
    metrics = {
        "model": chosen,
        "rows": len(df),
        "near_duplicate_rows": int(len(df) - len(np.unique(groups))),
        "holdout_rows": len(hold),
        "cv_folds": folds,
        "tree_scale": scale,
        "cv_r2_grouped": float(fold_scores[chosen]["r2"].mean()),
        "cv_r2_random": float(random_r2),
        "holdout": score(y_hold, pred),
        "holdout_by_class": by_class,
    }
    print(f"\nSelected {chosen}. Holdout: " +
          ", ".join(f"{k} {v:,.4f}" for k, v in metrics["holdout"].items()))

    # The deployed model learns from every row; its quality is estimated by the holdout above.
    final = clone(models[chosen]).fit(X, y)
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "min_price": float(y.min()),
        "metrics": metrics,
        "inputs": describe_inputs(X),
    }

    model_dir, reports_dir = Path(model_dir), Path(reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_dir / MODEL_FILE, compress=3)
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    comparison = pd.DataFrame(
        {
            name: {f"cv_{m}_{s}": getattr(r[m], s)() for m in r for s in ("mean", "std")}
            for name, r in fold_scores.items()
        }
    ).T.sort_values("cv_r2_mean", ascending=False)
    comparison.to_csv(reports_dir / "model_comparison.csv", index_label="model")
    size = (model_dir / MODEL_FILE).stat().st_size / 1e6
    print(f"Saved {model_dir / MODEL_FILE} ({size:.1f} MB) and reports in {reports_dir}")
    return metadata


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply tree counts, e.g. 0.05 for a quick smoke run")
    a = p.parse_args()
    if a.folds < 2 or a.scale <= 0:
        p.error("--folds must be at least 2 and --scale must be positive")
    try:
        train(a.data, a.model_dir, a.reports_dir, a.folds, a.scale)
    except DataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
