import math
from pathlib import PureWindowsPath

import numpy as np
import pandas as pd
from sklearn.base import clone

from alumina_export.ml_model import (
    IDENTIFIERS, METRIC_COLUMNS, check_paths, make_model, metrics, read_dataset, site_keys,
    soap_datasets, splits, table_columns, write_csv,
)

EFG_COLUMNS = ("v_xx_abs", "v_yy_abs", "v_zz_abs")


def _read_efg(path):
    columns = table_columns(path)
    required = {"file_name", *EFG_COLUMNS}
    if not required.issubset(columns):
        raise ValueError(f"{path}: expected columns {', '.join(sorted(required))}")
    identifiers = [name for name in IDENTIFIERS if name in columns]
    types = dict.fromkeys(identifiers, str) | dict.fromkeys(EFG_COLUMNS, float)
    frame = pd.read_csv(
        path, header=0, names=columns, usecols=list(types), dtype=types, keep_default_na=False,
    )
    frame["file_name"] = frame["file_name"].map(lambda name: PureWindowsPath(name.strip()).name)
    values = frame[list(EFG_COLUMNS)].to_numpy()
    if frame.empty or frame["file_name"].eq("").any() or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected material IDs and finite EFG magnitudes")
    if (values < 0).any():
        raise ValueError(f"{path}: EFG magnitudes must be nonnegative")
    return frame


def _efg_targets(efg, keys, path):
    groups = efg["file_name"]
    materials = keys.get_level_values(0)
    if "atom_num" in efg:
        atoms = efg["atom_num"].str.strip()
        efg_keys = pd.MultiIndex.from_arrays((groups, atoms))
        if atoms.eq("").any() or not efg_keys.is_unique:
            raise ValueError(f"{path}: expected a unique material and atom_num for each EFG site")
        lookup = keys
    else:
        soap_sites = pd.DataFrame({
            "material": materials, "atom": keys.get_level_values(1).astype(int),
        })
        efg_counts = groups.value_counts()
        for material, count in soap_sites["material"].value_counts().items():
            if efg_counts.get(material, 0) != count:
                raise ValueError(
                    f"{path}: {material} has {efg_counts.get(material, 0)} EFG rows and {count} "
                    "SOAP sites; supply matching data or add atom_num to the EFG table"
                )
        ordered = soap_sites.sort_values(["material", "atom"])
        ordinal = ordered.groupby("material").cumcount().reindex(soap_sites.index)
        lookup = pd.MultiIndex.from_arrays((materials, ordinal))
        efg_keys = pd.MultiIndex.from_arrays((groups, groups.groupby(groups).cumcount()))

    positions = efg_keys.get_indexer(lookup)
    if (positions < 0).any():
        key = keys[np.flatnonzero(positions < 0)[0]]
        raise ValueError(f"{path}: EFG data missing for {key[0]}, atom {key[1]}")
    return efg.iloc[positions][list(EFG_COLUMNS)].to_numpy()


def _predict(data, zz_features, keys, efg, args):
    efg_values = _efg_targets(efg, keys, args.efg_input)
    (train_rows, test_rows), = splits(data, args, repeats=1, test_size=args.test_size)
    actual_xx, actual_yy, actual_zz = efg_values.T
    model = make_model(args)
    xx = clone(model).fit(data.features.iloc[train_rows], actual_xx[train_rows])
    zz = clone(model).fit(zz_features.iloc[train_rows], actual_zz[train_rows])
    predicted_xx = xx.predict(data.features.iloc[test_rows])
    predicted_zz = zz.predict(zz_features.iloc[test_rows])
    predicted_yy = predicted_zz - predicted_xx
    estimated_eta = np.divide(
        predicted_xx - predicted_yy, predicted_zz,
        out=np.full_like(predicted_zz, np.nan), where=predicted_zz != 0,
    )
    if args.eta_fallback is not None:
        valid = (estimated_eta > 0) & (estimated_eta < 1)
        estimated_eta = np.where(valid, estimated_eta, args.eta_fallback)
    quantities = {
        "eta": (data.targets["eta"].to_numpy(), estimated_eta),
        "v_xx_abs": (actual_xx, predicted_xx),
        "v_zz_abs": (actual_zz, predicted_zz),
        "v_yy_abs": (actual_yy, predicted_yy),
    }
    return test_rows, quantities


def _evaluate(path, zz_input, efg, args, scores, predictions):
    data = read_dataset(path, ["eta"])
    keys = site_keys(data)
    zz_features = data.features
    if zz_input is not None:
        zz_data = read_dataset(zz_input, ["eta"])
        zz_keys = site_keys(zz_data)
        positions = zz_keys.get_indexer(keys)
        if len(zz_keys) != len(keys) or (positions < 0).any():
            raise ValueError(f"{zz_input}: sites differ from {path}")
        if not np.array_equal(data.targets.to_numpy(), zz_data.targets.to_numpy()[positions]):
            raise ValueError(f"{zz_input}: eta labels differ from {path}")
        zz_features = zz_data.features.iloc[positions]

    test_rows, quantities = _predict(data, zz_features, keys, efg, args)
    for target, (actual, predicted) in quantities.items():
        valid = np.isfinite(predicted)
        count = int(valid.sum())
        values = metrics(actual[test_rows][valid], predicted[valid], np.ptp(actual)) if count >= 2 else (None,) * 5
        scores.append((
            path.name, (zz_input or path).name, target, args.model, len(test_rows), count,
            *values, args.split, args.seed,
        ))
        if predictions is not None:
            for index, estimate, usable in zip(test_rows, predicted, valid, strict=True):
                material, atom = keys[index]
                truth = actual[index]
                predictions.append((
                    "test", index + 1, material, atom, target, truth,
                    estimate if usable else None, estimate - truth if usable else None,
                    path.name, (zz_input or path).name,
                ))


def efg_eta(args):
    if args.input_dir is not None and args.zz_input is not None:
        raise ValueError("--zz-input requires a single SOAP input")
    if args.eta_fallback is not None and not (
        math.isfinite(args.eta_fallback) and 0 <= args.eta_fallback <= 1
    ):
        raise ValueError("--eta-fallback must be between zero and one")

    datasets = [args.input] if args.input_dir is None else [
        entry[0] for entry in soap_datasets(args.input_dir)
    ]
    if not datasets:
        raise ValueError(f"{args.input_dir}: no SOAP-NMR sweep CSV files found")
    inputs = [*datasets, args.efg_input]
    if args.zz_input is not None:
        inputs.append(args.zz_input)
    check_paths(inputs, [args.output, args.predictions_output])
    efg = _read_efg(args.efg_input)
    scores = []
    predictions = [] if args.predictions_output is not None else None
    for path in datasets:
        _evaluate(path, args.zz_input, efg, args, scores, predictions)
        print(f"Evaluated EFG-derived eta for {path.name}", flush=True)
    write_csv(args.output, (
        "xx_dataset", "zz_dataset", "target", "model", "n_test", "n_scored",
        *METRIC_COLUMNS, "split", "seed",
    ), scores)
    if predictions is not None:
        write_csv(args.predictions_output, (
            "split", "row_number", *IDENTIFIERS, "target", "actual", "predicted", "residual",
            "xx_dataset", "zz_dataset",
        ), predictions)
    print(f"Wrote {len(scores)} scores to {args.output}")
