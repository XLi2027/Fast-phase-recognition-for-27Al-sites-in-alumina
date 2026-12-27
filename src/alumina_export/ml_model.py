import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from alumina_export._output import atomic_output_path, atomic_text_output

IDENTIFIERS = ("file_name", "atom_num")
METRIC_COLUMNS = ("R2", "MAE", "MSE", "RMSE", "NMAE")
DEFAULT_TARGETS = ("adj_shift", "cqt_abs", "eta")
MODELS = {
    "ridge": Ridge,
    "linear": LinearRegression,
    "kernel-ridge": KernelRidge,
    "extra-trees": ExtraTreesRegressor,
    "random-forest": RandomForestRegressor,
    "decision-tree": DecisionTreeRegressor,
    "gaussian-process": GaussianProcessRegressor,
    "svr": SVR,
    "knn": KNeighborsRegressor,
    "lasso": Lasso,
    "lasso-cv": LassoCV,
}
SOAP_NAME = re.compile(
    r"soap_search\d+-(?P<legacy_r>\d+(?:\.\d+)?)-(?P<legacy_n>\d+)-(?P<legacy_l>\d+)"
    r"|soap_nmr_r(?P<r>\d+(?:\.\d+)?(?:e[+-]?\d+)?)_n(?P<n>\d+)_l(?P<l>\d+)"
    r"(?:_m(?P<m>[^_]+)_c(?P<c>[^_]+))?"
)


def table_columns(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = [name.strip() for name in next(csv.reader(stream, strict=True), [])]
    if not columns or any(not name for name in columns) or len(set(columns)) != len(columns):
        raise ValueError(f"{path}: expected a header with unique, nonempty column names")
    return columns


def feature_columns(columns: list[str]) -> list[str]:
    features = sorted((name for name in columns if name.isdecimal()), key=int)
    if not features:
        raise ValueError("expected SOAP feature columns with integer names")
    return features


@dataclass
class Dataset:
    features: pd.DataFrame
    targets: pd.DataFrame
    identifiers: pd.DataFrame

    def groups(self):
        if "file_name" not in self.identifiers:
            raise ValueError("material splitting requires a nonempty file_name for every row")
        groups = self.identifiers["file_name"].map(
            lambda value: PureWindowsPath(value.strip()).name
        )
        if groups.eq("").any():
            raise ValueError("material splitting requires a nonempty file_name for every row")
        return groups.to_numpy()


def read_dataset(path: Path, targets, expected_features=None) -> Dataset:
    columns = table_columns(path)
    features = feature_columns(columns)
    if expected_features is not None and features != expected_features:
        raise ValueError(f"{path}: SOAP feature columns differ from the training CSV")
    missing = set(targets).difference(columns)
    if missing or set(targets).intersection([*features, *IDENTIFIERS]):
        raise ValueError(f"{path}: expected target columns {', '.join(targets)}")
    identifiers = [name for name in IDENTIFIERS if name in columns]
    numeric = features + list(targets)
    types = dict.fromkeys(numeric, float) | dict.fromkeys(identifiers, str)
    try:
        frame = pd.read_csv(
            path, header=0, names=columns, usecols=list(types), dtype=types, keep_default_na=False,
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if frame.empty or not np.isfinite(frame[numeric].to_numpy()).all():
        raise ValueError(f"{path}: expected data rows with finite numeric features and targets")
    return Dataset(frame[features], frame[list(targets)], frame[identifiers])


def check_paths(inputs, outputs) -> None:
    input_paths = {path.resolve() for path in inputs}
    output_paths = [path.resolve() for path in outputs if path is not None]
    if input_paths.intersection(output_paths) or len(set(output_paths)) != len(output_paths):
        raise ValueError("input and output paths must be distinct")


def write_csv(path, columns, rows) -> None:
    with atomic_text_output(path, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def make_model(args):
    if args.model not in MODELS:
        raise ValueError(f"unknown model {args.model!r}; choose from {', '.join(MODELS)}")
    defaults = {
        "extra-trees": {"n_estimators": 100, "min_samples_split": 6},
        "kernel-ridge": {"kernel": "polynomial", "degree": 2, "alpha": 0.1},
        "ridge": {"alpha": 0.1 if args.command == "search" else 1.0},
    }
    model = MODELS[args.model](**defaults.get(args.model, {}))
    if "random_state" in model.get_params():
        model.set_params(random_state=args.seed)
    settings = {}
    for setting in args.model_param:
        name, separator, value = setting.partition("=")
        if not separator or name not in model.get_params():
            raise ValueError(f"invalid model parameter {setting!r} for {args.model}")
        try:
            settings[name] = json.loads(value)
        except json.JSONDecodeError:
            settings[name] = value
    model.set_params(**settings)
    if args.scaler == "none":
        return make_pipeline(model)
    scaler = StandardScaler() if args.scaler == "standard" else MinMaxScaler()
    return make_pipeline(scaler, model)


def splits(dataset, args, *, repeats, test_size):
    valid_size = test_size >= 1 if isinstance(test_size, int) else 0 < test_size < 1
    if repeats < 1 or not valid_size:
        raise ValueError("repeats must be positive and test size must be a fraction or a positive count")
    splitter = GroupShuffleSplit if args.split == "material" else ShuffleSplit
    groups = dataset.groups() if args.split == "material" else None
    folds = list(splitter(n_splits=repeats, test_size=test_size, random_state=args.seed).split(
        dataset.features, groups=groups
    ))
    if any(len(train) < 2 or len(test) < 2 for train, test in folds):
        raise ValueError("evaluation needs at least two training rows and two test rows per split")
    return folds


def metrics(actual, predicted, target_range):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    return (
        r2_score(actual, predicted), mae, mse, math.sqrt(mse),
        mae / target_range if target_range else None,
    )


def mean_metrics(scores, target_range):
    averages = np.mean([score[:3] for score in scores], axis=0)
    return (*averages, math.sqrt(averages[2]), averages[1] / target_range if target_range else None)


def save_model(path, pipeline, features, target, **metadata):
    with atomic_output_path(path) as temporary_path:
        joblib.dump({
            "pipeline": pipeline, "features": list(features), "target": target, **metadata,
        }, temporary_path, compress=3)


def train(args):
    check_paths([path for path in (args.input, args.test_input) if path], [
        args.output, args.metrics_output, args.save_model,
    ])
    data = read_dataset(args.input, [args.target])
    if args.test_input is None:
        (train_rows, test_rows), = splits(data, args, repeats=1, test_size=args.test_size)
        test = data
    else:
        if args.test_input.resolve() == args.input.resolve():
            raise ValueError("the external test CSV must differ from the training CSV")
        test = read_dataset(args.test_input, [args.target], list(data.features.columns))
        train_rows, test_rows = np.arange(len(data.features)), np.arange(len(test.features))
        if len(train_rows) < 2 or len(test_rows) < 2:
            raise ValueError("evaluation needs at least two training rows and two test rows")
        if args.split == "material" and set(data.groups()).intersection(test.groups()):
            raise ValueError("training and external test CSVs share materials")

    pipeline = make_model(args)
    y_train = data.targets[args.target].iloc[train_rows]
    pipeline.fit(data.features.iloc[train_rows], y_train)
    target_range = np.ptp(np.concatenate((y_train, test.targets[args.target].iloc[test_rows])))
    predictions = []
    scores = []
    for subset, dataset, indices in (("train", data, train_rows), ("test", test, test_rows)):
        actual = dataset.targets[args.target].iloc[indices]
        predicted = pipeline.predict(dataset.features.iloc[indices])
        scores.append((subset, args.target, args.model, len(indices), *metrics(actual, predicted, target_range)))
        identifiers = dataset.identifiers.reindex(columns=IDENTIFIERS, fill_value="").iloc[indices]
        for index, names, truth, estimate in zip(
            indices, identifiers.itertuples(index=False, name=None), actual, predicted, strict=True
        ):
            predictions.append((
                subset, index + 1, *names, args.target, truth, estimate, estimate - truth,
            ))

    write_csv(
        args.output,
        ("split", "row_number", *IDENTIFIERS, "target", "actual", "predicted", "residual"),
        predictions,
    )
    write_csv(args.metrics_output, ("split", "target", "model", "n_samples", *METRIC_COLUMNS), scores)
    if args.save_model:
        save_model(args.save_model, pipeline, data.features.columns, args.target)
        print(f"Saved model to {args.save_model}")
    print(f"Wrote predictions to {args.output} and metrics to {args.metrics_output}")


def soap_datasets(input_dir):
    for path in sorted(input_dir.glob("*.csv")):
        match = SOAP_NAME.fullmatch(path.stem)
        if match:
            values = match.groupdict()
            radius = float(values["r"] or values["legacy_r"])
            radial = int(values["n"] or values["legacy_n"])
            angular = int(values["l"] or values["legacy_l"])
            yield path, radius, radial, angular, values["m"], values["c"]


def site_keys(dataset):
    identifiers = dataset.identifiers
    if "atom_num" not in identifiers or identifiers["atom_num"].str.strip().eq("").any():
        raise ValueError("SOAP search requires file_name and atom_num for every site")
    keys = pd.MultiIndex.from_arrays((dataset.groups(), identifiers["atom_num"].str.strip()))
    if not keys.is_unique:
        raise ValueError("SOAP search requires unique material and atom_num pairs")
    return keys


def search(args):
    datasets = sorted(soap_datasets(args.input_dir), key=lambda entry: (*entry[1:4], entry[0]))
    if not datasets:
        raise ValueError(f"{args.input_dir}: no SOAP-NMR sweep CSV files found")
    check_paths([entry[0] for entry in datasets], [args.output])
    targets = list(dict.fromkeys(args.targets))
    pipeline = make_model(args)
    results = {target: [] for target in targets}
    reference_keys = None
    for path, radius, radial, angular, weight_m, weight_c in datasets:
        data = read_dataset(path, targets)
        keys = site_keys(data)
        if reference_keys is None:
            reference_keys = keys
            reference_targets = data.targets.to_numpy()
            folds = splits(data, args, repeats=args.repeats, test_size=args.test_size)
            order = np.arange(len(keys))
        else:
            order = keys.get_indexer(reference_keys)
            if len(keys) != len(reference_keys) or np.any(order < 0):
                raise ValueError(f"{path}: sites differ from the first SOAP dataset")
            if not np.array_equal(data.targets.to_numpy()[order], reference_targets):
                raise ValueError(f"{path}: target values differ from the first SOAP dataset")

        features = data.features.iloc[order]
        parameter_id = f"parameters-{radius:g}-{radial}-{angular}"
        for target in targets:
            actual = data.targets[target].to_numpy()[order]
            target_range = np.ptp(actual)
            scores = []
            for train_rows, test_rows in folds:
                fitted = clone(pipeline).fit(features.iloc[train_rows], actual[train_rows])
                predicted = fitted.predict(features.iloc[test_rows])
                scores.append(metrics(actual[test_rows], predicted, target_range))
            results[target].append((
                parameter_id, target, *mean_metrics(scores, target_range), radius, radial, angular,
                weight_m, weight_c, path.name, args.model, args.split, args.repeats, len(actual),
            ))
        print(f"Evaluated {path.name}", flush=True)

    ranked = [
        (*row, rank)
        for rows in results.values()
        for rank, row in enumerate(sorted(rows, key=lambda entry: (-entry[2], entry[3])), start=1)
    ]
    write_csv(
        args.output,
        ("file_name", "target", *METRIC_COLUMNS, "r_cut", "n_max", "l_max", "weight_m", "weight_c",
         "dataset", "model", "split", "repeats", "n_samples", "rank"),
        ranked,
    )
    print(f"Wrote {len(ranked)} scores to {args.output}")
