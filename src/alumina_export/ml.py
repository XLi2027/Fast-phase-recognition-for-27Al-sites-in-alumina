import argparse
import csv
import sys
from pathlib import Path

SOAP_INPUT = Path("output/soap_nmr.csv")
PREDICTIONS = Path("output/ml/predictions.csv")
CLASSIFIERS = ("lightgbm", "random-forest", "svm", "logistic-regression", "xgboost", "mlp", "decision-tree")
COORD_ENVIRONMENTS = ("Al_VI", "Al_V", "Al_IV")


def _input_output(parser, input_path, output_path):
    parser.add_argument("-i", "--input", type=Path, default=input_path, help="input CSV (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, default=output_path, help="output file (default: %(default)s)")


def _model_parameters(parser):
    parser.add_argument(
        "--model-param", action="append", default=[], metavar="NAME=VALUE",
        help="override an estimator parameter; repeat for multiple settings",
    )


def _evaluation(parser, *, model, scaler, test_size):
    parser.add_argument("--model", default=model, help="regressor (default: %(default)s)")
    _model_parameters(parser)
    parser.add_argument("--scaler", choices=("standard", "minmax", "none"), default=scaler)
    parser.add_argument("--split", choices=("row", "material"), default="row", help="unit of sample splitting")
    parser.add_argument("--test-size", type=float, default=test_size, help="held-out fraction (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: %(default)s)")


def _eta_classification(parser):
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("-i", "--input", type=Path, help="single SOAP CSV")
    sources.add_argument("--input-dir", "--base-dir", type=Path, default=Path("output/soap_sweep"))
    parser.add_argument("--pattern", help="filename glob within the input directory")
    parser.add_argument("--soap-start-col", type=int, help="zero-based start column for position-based SOAP features")
    parser.add_argument("--eta-bins", nargs="+", type=float, default=[0., 0.25, 0.48, 1.], metavar="EDGE")
    parser.add_argument("--coord-bins", nargs=2, type=float, default=[23., 54.], metavar=("LOW", "HIGH"))
    parser.add_argument("--model", choices=CLASSIFIERS, default="lightgbm")
    _model_parameters(parser)
    parser.add_argument("--scaler", choices=("standard", "none"), default="standard")
    parser.add_argument("--pca-n-components", default="0.95", metavar="COUNT|FRACTION|none",
                        help="PCA components or retained variance (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: %(default)s)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alumina-ml", description="Train and evaluate SOAP-based models.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train one model and export predictions and metrics")
    _input_output(train, SOAP_INPUT, PREDICTIONS)
    _evaluation(train, model="extra-trees", scaler="standard", test_size=0.2)
    train.add_argument("--target", default="eta", help="numeric target column (default: %(default)s)")
    train.add_argument("--test-input", type=Path, help="external test CSV")
    train.add_argument(
        "--metrics-output", type=Path, default=Path("output/ml/metrics.csv"),
        help="metrics CSV (default: %(default)s)",
    )
    train.add_argument("--save-model", type=Path, help="optional path for the fitted joblib model")

    search = commands.add_parser("search", help="rank SOAP configurations across a directory of datasets")
    _evaluation(search, model="ridge", scaler="standard", test_size=0.2)
    search.add_argument(
        "-i", "--input-dir", type=Path, default=Path("output/soap_sweep"),
        help="SOAP-NMR sweep directory (default: %(default)s)",
    )
    search.add_argument(
        "-o", "--output", type=Path, default=Path("output/ml/soap_search.csv"),
        help="ranked scores CSV (default: %(default)s)",
    )
    search.add_argument("--targets", nargs="+", default=["adj_shift", "cqt_abs", "eta"])
    search.add_argument("--repeats", type=int, default=5, help="number of repeated holdouts (default: %(default)s)")

    tune = commands.add_parser("tune", help="search estimator hyperparameters and save the best fitted model")
    _input_output(tune, SOAP_INPUT, Path("output/ml/model_search.csv"))
    _evaluation(tune, model="ridge", scaler=None, test_size=0.2)
    tune.set_defaults(seed=0)
    tune.add_argument("--target", help="target column (default: cqt_abs for tree ensembles, eta otherwise)")
    tune.add_argument(
        "--grid", action="append", default=[], metavar="NAME=JSON_ARRAY",
        help="replace the preset grid with one or more parameter arrays",
    )
    tune.add_argument("--refit-metric", choices=("R2", "MAE", "MSE", "RMSE"), default="R2")
    tune.add_argument("--repeats", type=int, default=5, help="number of repeated holdouts (default: %(default)s)")
    tune.add_argument("--test-count", type=int, help="absolute held-out count of rows or material groups")
    tune.add_argument("--jobs", type=int, default=1, help="parallel search jobs (default: %(default)s)")
    tune.add_argument(
        "--save-model", type=Path, default=Path("output/ml/tuned_model.joblib"),
        help="refitted model path (default: %(default)s)",
    )

    efg_eta = commands.add_parser("efg-eta", help="evaluate eta derived from predicted EFG components")
    sources = efg_eta.add_mutually_exclusive_group()
    sources.add_argument(
        "-i", "--input", type=Path, default=SOAP_INPUT, help="SOAP-NMR CSV (default: %(default)s)"
    )
    sources.add_argument("--input-dir", type=Path, help="evaluate each SOAP-NMR sweep CSV in a directory")
    efg_eta.add_argument("--zz-input", type=Path, help="separate SOAP-NMR CSV for predicting |Vzz|")
    efg_eta.add_argument(
        "--efg-input", type=Path, default=Path("output/efg.csv"),
        help="EFG target CSV (default: %(default)s)",
    )
    efg_eta.add_argument(
        "-o", "--output", type=Path, default=Path("output/ml/efg_eta.csv"),
        help="score CSV (default: %(default)s)",
    )
    efg_eta.add_argument("--predictions-output", type=Path, help="optional per-site prediction CSV")
    efg_eta.add_argument(
        "--eta-fallback", type=float,
        help="replace undefined eta and values outside the open interval (0, 1)",
    )
    _evaluation(efg_eta, model="linear", scaler="standard", test_size=0.2)

    eta_search = commands.add_parser("eta-search", help="compare global and coordination-specific eta classifiers")
    _eta_classification(eta_search)
    eta_search.add_argument("--test-size", type=float, default=0.2)
    eta_search.add_argument("--cv-splits", type=int, default=3)
    eta_search.add_argument("--grid", action="append", default=[], metavar="NAME=JSON_ARRAY")
    eta_search.add_argument("--quick", action="store_true", help="try only the first value of each preset grid")
    eta_search.add_argument("--jobs", type=int, default=1, help="number of parallel grid search jobs")
    eta_search.add_argument("-o", "--output-dir", type=Path, default=Path("output/ml"))
    eta_search.add_argument("--output-prefix", default="coord_env_eta_binning")

    eta_train = commands.add_parser("eta-train", help="fit and save an eta classifier on all selected rows")
    _eta_classification(eta_train)
    eta_train.add_argument("--coord-env", choices=(*COORD_ENVIRONMENTS, "all"), default="Al_IV")
    eta_train.add_argument("-o", "--output-model", "--save-model", type=Path)

    normalize = commands.add_parser("normalize", help="standalone SOAP feature transformation")
    _input_output(normalize, SOAP_INPUT, Path("output/ml/soap_normalized.csv"))
    normalize.add_argument("--method", choices=("standard", "minmax", "l2", "threshold"), default="standard")
    normalize.add_argument("--threshold", type=float, default=100, help="zero features below this value in threshold mode")

    data_size = commands.add_parser("data-size", help="test different training sizes against a fixed test set")
    _input_output(data_size, SOAP_INPUT, Path("output/ml/data_size.csv"))
    _evaluation(data_size, model="ridge", scaler="none", test_size=0.1)
    data_size.add_argument("--target", default="eta", help="numeric target column (default: %(default)s)")
    data_size.add_argument("--fractions", nargs="+", type=float, default=[size / 10 for size in range(2, 10)])
    data_size.add_argument("--repeats", type=int, default=5, help="training subsets per fraction (default: %(default)s)")

    plot = commands.add_parser("plot", help="draw a parity or site plot from a prediction CSV")
    _input_output(plot, PREDICTIONS, Path("output/ml/predictions.png"))
    plot.add_argument("--kind", choices=("parity", "sites"), default="parity")
    plot.add_argument("--split", choices=("train", "test"), default="test")
    plot.add_argument("--target", help="target column name for a multi-target prediction CSV")
    plot.add_argument("--dataset", help="SOAP filename to plot from an EFG sweep prediction CSV")
    plot.add_argument("--limit", type=int, help="maximum rows plotted (default: 100 for sites, all for parity)")

    args = parser.parse_args(argv)
    try:
        if args.command in ("train", "search"):
            from alumina_export import ml_model

            handler = ml_model.train if args.command == "train" else ml_model.search
        elif args.command == "tune":
            from alumina_export.ml_tune import tune as handler
        elif args.command == "efg-eta":
            from alumina_export.ml_efg import efg_eta as handler
        elif args.command in ("eta-search", "eta-train"):
            from alumina_export import ml_eta

            handler = ml_eta.search if args.command == "eta-search" else ml_eta.train
        else:
            from alumina_export import ml_tools

            handler = {"normalize": ml_tools.normalize, "data-size": ml_tools.data_size, "plot": ml_tools.plot}[args.command]
        handler(args)
    except ModuleNotFoundError as error:
        extra = "ml,xgboost" if error.name == "xgboost" else "ml"
        print(f"Install the ML dependencies with python -m pip install '.[{extra}]'. ({error})", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, csv.Error) as error:
        print(f"alumina-ml {args.command}: {error}", file=sys.stderr)
        return 1
    return 0
