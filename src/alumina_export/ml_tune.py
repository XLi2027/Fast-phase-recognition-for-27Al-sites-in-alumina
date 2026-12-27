import json
import math

import numpy as np
from sklearn.model_selection import GridSearchCV

from alumina_export.ml_model import (
    METRIC_COLUMNS, check_paths, make_model, read_dataset, save_model, splits, write_csv,
)

ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100]
MODEL_GRIDS = {
    "ridge": {"alpha": ALPHAS},
    "extra-trees": {
        "max_depth": [40, 60, 80, 100, None],
        "n_estimators": [40, 60, 80, 100, 120],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 3, 5],
    },
    "svr": {"C": ALPHAS, "kernel": ["linear", "poly", "rbf"], "epsilon": [0.1, 0.2, 0.3]},
    "random-forest": {
        "max_depth": [10, 15, 20, 25, 30, 40],
        "n_estimators": [20, 40, 60, 80, 100, 150],
        "min_samples_split": [2, 3, 4, 5, 6],
        "min_samples_leaf": [1, 2, 3, 4, 5],
    },
}
SCORING = {"R2": "r2", "MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error"}


def _grid(settings, model, estimator):
    if not settings:
        if model not in MODEL_GRIDS:
            raise ValueError(f"use --grid to supply a parameter grid for {model}")
        return MODEL_GRIDS[model]

    grid = {}
    for setting in settings:
        name, separator, raw = setting.partition("=")
        if not separator or name not in estimator.get_params() or name in grid:
            raise ValueError(f"invalid or repeated grid parameter {name!r} for {model}")
        try:
            values = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError(f"grid parameter {name!r} needs a JSON array") from error
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid parameter {name!r} needs a nonempty JSON array")
        grid[name] = values
    return grid


def tune(args):
    check_paths([args.input], [args.output, args.save_model])
    args.target = args.target or ("cqt_abs" if args.model in ("extra-trees", "random-forest") else "eta")
    args.scaler = args.scaler or ("none" if args.model == "ridge" else "standard")
    if args.jobs == 0:
        raise ValueError("--jobs must be nonzero")
    data = read_dataset(args.input, [args.target])
    test_size = args.test_count if args.test_count is not None else args.test_size
    folds = splits(data, args, repeats=args.repeats, test_size=test_size)
    pipeline = make_model(args)
    step, estimator = pipeline.steps[-1]
    grid = _grid(args.grid, args.model, estimator)
    target = data.targets[args.target]
    target_range = np.ptp(target.to_numpy())
    ranking_key = "MSE" if args.refit_metric == "RMSE" else args.refit_metric
    search = GridSearchCV(
        pipeline, {f"{step}__{name}": values for name, values in grid.items()},
        scoring=SCORING, refit=ranking_key, cv=folds, n_jobs=args.jobs, error_score="raise",
    )
    search.fit(data.features, target)

    results = search.cv_results_
    order = np.argsort(results[f"rank_test_{ranking_key}"], kind="stable")
    rows = []
    for index in order:
        r2 = results["mean_test_R2"][index]
        mae = -results["mean_test_MAE"][index]
        mse = -results["mean_test_MSE"][index]
        parameters = {name: results["params"][index][f"{step}__{name}"] for name in grid}
        rows.append((
            int(results[f"rank_test_{ranking_key}"][index]), bool(index == search.best_index_),
            args.model, args.target, args.refit_metric, json.dumps(parameters, sort_keys=True),
            r2, mae, mse, math.sqrt(mse), mae / target_range if target_range else None,
            results["std_test_R2"][index], results["std_test_MAE"][index],
            results["std_test_MSE"][index], args.split, test_size, args.repeats, args.seed,
        ))
    write_csv(args.output, (
        "rank", "selected", "model", "target", "selection_metric", "parameters", *METRIC_COLUMNS,
        "std_R2", "std_MAE", "std_MSE", "split", "test_size", "repeats", "seed",
    ), rows)

    best = {name: search.best_params_[f"{step}__{name}"] for name in grid}
    save_model(
        args.save_model, search.best_estimator_, data.features.columns, args.target,
        model=args.model, parameters=best, selection_metric=args.refit_metric,
    )
    print(f"Selected {args.model} for {args.target}: {json.dumps(best, sort_keys=True)}")
    print(f"Wrote {len(rows)} candidates to {args.output} and saved the refitted model to {args.save_model}")
