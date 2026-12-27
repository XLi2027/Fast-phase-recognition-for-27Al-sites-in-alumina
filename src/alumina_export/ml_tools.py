import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler, StandardScaler, normalize as l2_normalize

from alumina_export._output import atomic_output_path
from alumina_export.ml_model import (
    METRIC_COLUMNS, check_paths, feature_columns, make_model, mean_metrics, metrics,
    read_dataset, splits, table_columns, write_csv,
)


def normalize(args):
    check_paths([args.input], [args.output])
    columns = table_columns(args.input)
    features = feature_columns(columns)
    frame = pd.read_csv(args.input, header=0, names=columns, dtype=str, keep_default_na=False)
    values = frame[features].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{args.input}: expected data rows with finite SOAP features")

    if args.method == "threshold":
        if not math.isfinite(args.threshold):
            raise ValueError("threshold must be finite")
        processed = np.where(values < args.threshold, 0, values)
    elif args.method == "l2":
        processed = l2_normalize(values)
    else:
        scaler = StandardScaler() if args.method == "standard" else MinMaxScaler()
        processed = scaler.fit_transform(values)
    frame[features] = processed
    write_csv(args.output, columns, frame[columns].itertuples(index=False, name=None))
    print(f"Wrote {len(frame)} rows to {args.output}")


def data_size(args):
    check_paths([args.input], [args.output])
    if args.repeats < 1 or any(not 0 < fraction <= 1 for fraction in args.fractions):
        raise ValueError("repeats must be positive and training fractions must be in (0, 1]")
    dataset = read_dataset(args.input, [args.target])
    (pool, test), = splits(dataset, args, repeats=1, test_size=args.test_size)
    groups = dataset.groups()[pool] if args.split == "material" else pool
    units = np.unique(groups)
    random = np.random.default_rng(args.seed)
    orders = [random.permutation(units) for _ in range(args.repeats)]
    y = dataset.targets[args.target].to_numpy()
    target_range = np.ptp(y)
    pipeline = make_model(args)
    results = []
    for fraction in sorted(set(args.fractions)):
        count = max(1, math.floor(fraction * len(units)))
        scores = []
        sample_counts = []
        for order in orders:
            selected = pool[np.isin(groups, order[:count])]
            fitted = clone(pipeline).fit(dataset.features.iloc[selected], y[selected])
            prediction = fitted.predict(dataset.features.iloc[test])
            scores.append(metrics(y[test], prediction, target_range))
            sample_counts.append(len(selected))
        results.append((
            fraction, float(np.mean(sample_counts)), len(test), args.repeats, args.target,
            args.model, args.split, *mean_metrics(scores, target_range),
        ))
    write_csv(
        args.output,
        ("train_fraction", "mean_train_rows", "test_rows", "repeats", "target", "model",
         "split", *METRIC_COLUMNS),
        results,
    )
    print(f"Wrote {len(results)} training-size results to {args.output}")


def plot(args):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    check_paths([args.input], [args.output])
    if args.limit is not None and args.limit < 1:
        raise ValueError("plot limit must be positive")
    frame = pd.read_csv(args.input)
    required = {"split", "actual", "predicted", "target"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{args.input}: expected a prediction CSV from alumina-ml train")
    selected = frame.loc[frame["split"] == args.split]
    if args.target is not None:
        selected = selected.loc[selected["target"] == args.target]
    if args.dataset is not None:
        if "xx_dataset" not in selected:
            raise ValueError("--dataset requires an EFG prediction CSV")
        selected = selected.loc[selected["xx_dataset"] == args.dataset]
    if "xx_dataset" in selected:
        selected = selected.dropna(subset=["predicted"])
    limit = args.limit if args.limit is not None else (100 if args.kind == "sites" else None)
    selected = selected.iloc[:limit]
    if selected.empty or selected["target"].nunique() != 1:
        raise ValueError(f"{args.input}: expected predictions for one target and split {args.split!r}")
    actual = selected["actual"].to_numpy(dtype=float)
    predicted = selected["predicted"].to_numpy(dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError(f"{args.input}: predictions must be finite")
    target = selected["target"].iloc[0]
    label = {
        "adj_shift": "Chemical shift (ppm)",
        "ori_shift": "Raw chemical shift (ppm)",
        "eta": "Asymmetry parameter",
        "cq": "Quadrupolar coupling (MHz)",
        "cqt_abs": "Scaled |Cq| (MHz)",
        "v_xx_abs": "|Vxx| (V/Å²)",
        "v_yy_abs": "|Vyy| (V/Å²)",
        "v_zz_abs": "|Vzz| (V/Å²)",
    }.get(target, target)

    figure = Figure(figsize=(7, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    if args.kind == "parity":
        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())
        padding = 0.05 * (high - low) if high > low else 0.5
        extent = [low - padding, high + padding]
        axes.plot(extent, extent, color="0.45", linestyle="--", linewidth=1, label="Ideal")
        axes.scatter(actual, predicted, s=19, alpha=0.65, color="#155b8a", label="Sites")
        axes.set(xlabel=f"Actual · {label}", ylabel=f"Predicted · {label}", xlim=extent, ylim=extent)
        axes.set_aspect("equal", adjustable="box")
    else:
        sites = np.arange(1, len(selected) + 1)
        axes.scatter(sites, actual, s=20, color="#aa3d35", label="Actual")
        axes.scatter(sites, predicted, s=25, facecolors="none", edgecolors="#155b8a", label="Predicted")
        axes.set(xlabel="Site index", ylabel=label)
    axes.legend(frameon=False)
    axes.grid(alpha=0.18)
    with atomic_output_path(args.output) as temporary_path:
        figure.savefig(temporary_path, dpi=200)
    print(f"Saved plot to {args.output}")
