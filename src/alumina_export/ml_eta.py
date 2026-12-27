"""Compare and train SOAP-based classifiers for ordered eta bins."""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from alumina_export._output import atomic_output_path, atomic_text_output
from alumina_export.ml import COORD_ENVIRONMENTS
from alumina_export.ml_model import check_paths, feature_columns, table_columns, write_csv
from alumina_export.ml_tune import _grid

CLASSIFIERS = {
    "random-forest": (RandomForestClassifier, {"class_weight": "balanced", "n_jobs": 1}),
    "svm": (SVC, {"class_weight": "balanced"}),
    "logistic-regression": (LogisticRegression, {"class_weight": "balanced", "max_iter": 2000}),
    "mlp": (MLPClassifier, {"max_iter": 500}),
    "decision-tree": (DecisionTreeClassifier, {"class_weight": "balanced"}),
}
GRIDS = {
    "lightgbm": {"n_estimators": [100, 200, 300], "max_depth": [-1, 5, 10, 15],
                 "learning_rate": [0.1, 0.05, 0.01]},
    "random-forest": {"n_estimators": [100, 200, 300], "max_depth": [None, 15, 30],
                      "min_samples_split": [2, 5, 10]},
    "svm": {"C": [1.0, 0.1, 10], "gamma": ["scale", "auto"]},
    "logistic-regression": {"C": [1.0, 0.01, 0.1, 10, 100]},
    "xgboost": {"n_estimators": [100, 150, 200], "max_depth": [6, 3, 9],
                "learning_rate": [0.1, 0.05, 0.5]},
    "mlp": {"hidden_layer_sizes": [(64,), (32,), (128,), (64, 32), (128, 64), (128, 64, 32)],
            "activation": ["relu", "tanh"], "solver": ["adam", "sgd", "lbfgs"]},
    "decision-tree": {"max_depth": [None, 10, 20], "min_samples_split": [2, 4, 6],
                      "min_samples_leaf": [1, 2, 5]},
}
NON_FEATURES = {
    "file_name", "atom_num", "ori_shift", "adj_shift", "cq", "cq_times", "cq_abs", "cqt_abs", "eta",
    "eta_bin", "coord_env", "source_file", "stratify_key",
}


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Fit XGBoost with contiguous labels even when a coordination group omits a bin."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, features, target):
        self.classes_, codes = np.unique(target, return_inverse=True)
        self.estimator_ = clone(self.estimator).fit(features, codes)
        return self

    def predict(self, features):
        return self.classes_[self.estimator_.predict(features).astype(int)]

    def predict_proba(self, features):
        return self.estimator_.predict_proba(features)


def _pipeline(args):
    if args.model == "lightgbm":
        from lightgbm import LGBMClassifier

        factory = LGBMClassifier
        defaults = {"class_weight": "balanced", "verbosity": -1, "n_jobs": 1}
    elif args.model == "xgboost":
        from xgboost import XGBClassifier

        factory = XGBClassifier
        defaults = {"n_jobs": 1}
    else:
        factory, defaults = CLASSIFIERS[args.model]

    estimator = factory()
    allowed = estimator.get_params()
    params = defaults.copy()
    if "random_state" in allowed:
        params["random_state"] = args.seed
    for setting in args.model_param:
        name, separator, value = setting.partition("=")
        if not separator or name not in allowed or not value:
            raise ValueError(f"invalid model parameter {setting!r} for {args.model}")
        try:
            params[name] = json.loads(value)
        except json.JSONDecodeError:
            params[name] = value
    estimator.set_params(**params)

    raw = args.pca_n_components
    if raw.lower() == "none":
        components = None
    else:
        components = int(raw) if raw.isdecimal() else float(raw)
        if not (isinstance(components, int) and components >= 1 or 0 < components < 1):
            raise ValueError("--pca-n-components requires a positive integer, a fraction in (0, 1), or none")
    pipeline = Pipeline([
        ("scaler", StandardScaler() if args.scaler == "standard" else "passthrough"),
        ("pca", PCA(n_components=components) if components is not None else "passthrough"),
        ("classifier", LabelEncodedClassifier(estimator) if args.model == "xgboost" else estimator),
    ])
    return pipeline, estimator, params, components


def _paths(args):
    for option, edges in (("--eta-bins", args.eta_bins), ("--coord-bins", args.coord_bins)):
        if len(edges) < 2 or not np.isfinite(edges).all() or any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError(f"{option} requires strictly increasing finite edges")
    if args.soap_start_col is not None and args.soap_start_col < 0:
        raise ValueError("--soap-start-col must be nonnegative")
    if args.input is not None:
        if args.pattern:
            raise ValueError("--pattern applies to --input-dir")
        return [args.input]
    patterns = [args.pattern] if args.pattern else ["soap_search*.csv", "soap_nmr*.csv"]
    paths = sorted({path for pattern in patterns for path in args.input_dir.glob(pattern) if path.is_file()})
    if not paths:
        raise FileNotFoundError(f"{args.input_dir}: no SOAP CSVs match {', '.join(patterns)}")
    return paths


def _read_table(path, args, labels):
    columns = table_columns(path)
    required = ["eta", "adj_shift"]
    if not set(required).issubset(columns):
        raise ValueError(f"{path}: expected eta and adj_shift columns")
    if args.soap_start_col is None:
        features = feature_columns(columns)
    else:
        candidates = [col for col in columns[args.soap_start_col:] if col not in NON_FEATURES]
        legacy = pd.read_csv(path, header=0, names=columns, usecols=candidates)
        features = list(legacy.select_dtypes(include="number").columns)
        if not features:
            raise ValueError(f"{path}: no numeric SOAP features from --soap-start-col")
    numeric = required + features
    try:
        data = pd.read_csv(path, header=0, names=columns, usecols=numeric, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    data = data.loc[np.isfinite(data[numeric].to_numpy()).all(axis=1)].copy()
    data["eta_bin"] = pd.cut(data["eta"], args.eta_bins, labels=labels, right=False)
    data.loc[data["eta"].eq(args.eta_bins[-1]), "eta_bin"] = labels[-1]
    data["coord_env"] = pd.cut(
        data["adj_shift"], [-np.inf, *args.coord_bins, np.inf], labels=COORD_ENVIRONMENTS, right=False,
    )
    data = data.dropna(subset=["eta_bin"]).astype({"eta_bin": int, "coord_env": str})
    return data, features


def _stratify(data, test_size):
    n_test = math.ceil(len(data) * test_size)
    joint = data.groupby(["coord_env", "eta_bin"]).ngroup()
    for key in (joint, data["eta_bin"]):
        counts = key.value_counts()
        if len(counts) <= min(n_test, len(data) - n_test) and counts.min() >= 2:
            return key
    return None


def _fit_search(pipeline, grid, features, target, args):
    counts = target.value_counts()
    folds = min(args.cv_splits, counts.min())
    if len(counts) < 2 or folds < 2:
        dummy = DummyClassifier(strategy="most_frequent").fit(features, target)
        return dummy, "DummyClassifier_due_to_insufficient_classes", {}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=args.jobs, error_score="raise")
    search.fit(features, target)
    best = {key.split("__")[-1]: value for key, value in search.best_params_.items()}
    return search.best_estimator_, "GridSearchCV", best


def _evaluate(path, data, features, labels, pipeline, grid, args):
    if len(data) < 2:
        raise ValueError(f"{path}: eta search requires at least two usable rows")
    train, test = train_test_split(
        data, test_size=args.test_size, random_state=args.seed, stratify=_stratify(data, args.test_size),
    )
    results, predictions, distributions, confusions = [], [], [], []
    for (env, label), count in data.groupby(["coord_env", "eta_bin"]).size().items():
        distributions.append((path.name, env, label, int(count)))

    def record(strategy, subset, test_rows, predicted, method, best, n_train):
        actual = test_rows["eta_bin"].to_numpy()
        key = (path.name, strategy, subset)
        results.append((
            *key, n_train, method, json.dumps(best, sort_keys=True), len(actual),
            accuracy_score(actual, predicted), f1_score(actual, predicted, labels=labels, average="macro",
                                                       zero_division=0),
            np.mean(np.abs(predicted - actual) <= 1), matthews_corrcoef(actual, predicted),
        ))
        matrix = confusion_matrix(actual, predicted, labels=labels)
        for i, j in np.ndindex(matrix.shape):
            confusions.append((*key, labels[i], labels[j], int(matrix[i, j])))

    model, method, best = _fit_search(pipeline, grid, train[features], train["eta_bin"], args)
    global_pred = pd.Series(model.predict(test[features]), index=test.index)
    local_pred = global_pred.copy()
    record("global_model", "all_coord_envs", test, global_pred.to_numpy(), method, best, len(train))
    local_info = {}
    for env in COORD_ENVIRONMENTS:
        local_test = test.loc[test["coord_env"] == env]
        if local_test.empty:
            continue
        local_train = train.loc[train["coord_env"] == env]
        record("global_model", env, local_test, global_pred.loc[local_test.index].to_numpy(), method, best, len(train))
        local_method, local_best = "fallback_to_global_no_train_samples", {}
        if not local_train.empty:
            local_model, local_method, local_best = _fit_search(
                pipeline, grid, local_train[features], local_train["eta_bin"], args,
            )
            local_pred.loc[local_test.index] = local_model.predict(local_test[features])
        local_info[env] = {"train_method": local_method, "best_params": local_best, "n_train": len(local_train)}
        record("coord_env_specific_model", env, local_test, local_pred.loc[local_test.index].to_numpy(),
               local_method, local_best, len(local_train))

    record("coord_env_specific_model", "all_coord_envs_merged", test, local_pred.to_numpy(),
           "merged_coord_env_models", local_info, len(train))
    for row in test.itertuples():
        global_label, local_label = int(global_pred[row.Index]), int(local_pred[row.Index])
        predictions.append((
            path.name, row.Index, row.coord_env, row.adj_shift, row.eta, row.eta_bin, global_label, local_label,
            abs(global_label - row.eta_bin), abs(local_label - row.eta_bin),
        ))
    return results, predictions, distributions, confusions


def search(args):
    paths = _paths(args)
    if not 0 < args.test_size < 1 or args.cv_splits < 2 or args.jobs == 0:
        raise ValueError("--test-size must be in (0, 1), --cv-splits at least 2, and --jobs nonzero")
    if not args.output_prefix or Path(args.output_prefix).name != args.output_prefix:
        raise ValueError("--output-prefix must be a filename prefix")
    reports = [
        ("results", ("file", "strategy", "subset", "n_train", "train_method", "best_params", "n_test",
                     "accuracy", "f1_macro", "adjacent_accuracy", "mcc", "model", "model_params", "scaler",
                     "pca_n_components", "eta_bins", "coord_bins")),
        ("predictions", ("file", "original_index", "coord_env", "adj_shift", "eta", "eta_bin_true",
                         "eta_bin_pred_global", "eta_bin_pred_coord_env_specific", "global_abs_bin_error",
                         "coord_env_specific_abs_bin_error")),
        ("class_distribution", ("file", "coord_env", "eta_bin", "count")),
        ("confusion_matrices", ("file", "strategy", "subset", "true_label", "pred_label", "count")),
    ]
    outputs = [args.output_dir / f"{args.output_prefix}_{suffix}.csv" for suffix, _ in reports]
    check_paths(paths, outputs)

    pipeline, estimator, params, components = _pipeline(args)
    if args.grid:
        grid = _grid(args.grid, args.model, estimator)
    else:
        grid = {name: values[:1] if args.quick else values
                for name, values in GRIDS[args.model].items() if name not in params}
    prefix = "classifier__estimator__" if args.model == "xgboost" else "classifier__"
    grid = {f"{prefix}{name}": values for name, values in grid.items()}
    config = (
        args.model, json.dumps(params, sort_keys=True), args.scaler, json.dumps(components),
        json.dumps(args.eta_bins), json.dumps(args.coord_bins),
    )
    labels = list(range(len(args.eta_bins) - 1))
    report_rows = [[], [], [], []]
    for path in paths:
        data, features = _read_table(path, args, labels)
        results, *details = _evaluate(path, data, features, labels, pipeline, grid, args)
        report_rows[0].extend((*row, *config) for row in results)
        for rows, detail in zip(report_rows[1:], details, strict=True):
            rows.extend(detail)
        print(f"Evaluated {path.name}: {len(data)} usable rows, {len(features)} SOAP features")
    for path, (_, header), rows in zip(outputs, reports, report_rows, strict=True):
        write_csv(path, header, rows)
        print(f"Wrote {path}")


def train(args):
    paths = _paths(args)
    output = args.output_model or Path("output/ml") / f"final_eta_bin_model_{args.coord_env}.joblib"
    summary = output.with_name(f"{output.stem}_summary.json")
    check_paths(paths, [output, summary])
    model, _, params, components = _pipeline(args)

    labels = list(range(len(args.eta_bins) - 1))
    tables = []
    features = None
    for path in paths:
        data, source_features = _read_table(path, args, labels)
        if features is None:
            features = source_features
        elif set(features) != set(source_features):
            raise ValueError(f"{path}: SOAP feature columns differ from {paths[0].name}; use matching SOAP datasets")
        tables.append(data)
    data = pd.concat(tables, ignore_index=True)
    if args.coord_env != "all":
        data = data.loc[data["coord_env"] == args.coord_env]
    if data.empty:
        raise ValueError(f"no usable rows for coordination environment {args.coord_env}")

    target = data["eta_bin"]
    method = "fit_all_data"
    if target.nunique() == 1:
        model = DummyClassifier(strategy="most_frequent")
        method = "DummyClassifier_due_to_single_class"
    model.fit(data[features], target)
    metadata = {
        "feature_cols": features, "target_col": "eta_bin", "eta_col": "eta", "shift_col": "adj_shift",
        "eta_bins": args.eta_bins, "eta_labels": labels, "eta_upper_inclusive": True,
        "coord_bins": [None, *args.coord_bins, None], "coord_labels": list(COORD_ENVIRONMENTS),
        "coord_env": args.coord_env, "n_train": len(data), "n_features": len(features),
        "class_counts": target.value_counts().sort_index().to_dict(),
        "coord_counts_in_training_data": data["coord_env"].value_counts().sort_index().to_dict(),
        "source_files": [path.name for path in paths], "train_method": method,
        "model_name": args.model, "model_params": params, "scaler": args.scaler, "pca_n_components": components,
    }
    with atomic_output_path(output) as temporary:
        joblib.dump({"model": model, **metadata}, temporary, compress=3)
    with atomic_text_output(summary) as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Fitted {len(data)} rows for {args.coord_env} ({method}); saved {output} and {summary}")
