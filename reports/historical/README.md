# Historical results

These results come from earlier experiments, **not from the current code**. They are kept
for reference and must not be quoted as the performance of the model in this repository.

- `model_summary.csv` and `tuning/`: scores and hyperparameter searches from an earlier
  pipeline whose code no longer exists, so they cannot be reproduced exactly.
- `notebook_cv_results.csv` and `notebook_learning_curve.csv`: copied from the saved outputs
  of `notebooks/02_historical_experiments.ipynb`.
- `figures/`: exploratory charts from the same period.

Why new scores will differ:

- The notebook used random folds, so near-identical flights could fall on both sides of a
  split. Current training keeps them together.
- Each `cv_r2` in `model_summary.csv` is the best tuning trial, scored on the folds used to
  choose it, which is slightly optimistic.
- The earlier pipeline used features, such as target encoding, that the current one does not.
