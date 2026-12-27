import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from alumina_export.ml import main


@unittest.skipUnless(find_spec("sklearn"), "ML dependencies are optional")
class MLTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rows = [
            (f"mp-{index // 3}", index % 3 + 1, index / 2, index)
            for index in range(24)
        ]

    def write_table(self, name, rows, feature="0"):
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("file_name", "atom_num", "eta", feature))
            writer.writerows(rows)
        return path

    def read_table(self, path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_search_uses_same_sites_for_differently_ordered_files(self):
        self.write_table("soap_search1-2-1-1.csv", self.rows)
        self.write_table("soap_nmr_r2_n2_l1.csv", reversed(self.rows))
        report = self.root / "search.csv"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "search", "-i", str(self.root), "-o", str(report),
                "--targets", "eta", "--repeats", "2", "--split", "material",
            ]), 0)
        first, second = self.read_table(report)
        self.assertEqual((first["rank"], second["rank"]), ("1", "2"))
        for metric in ("R2", "MAE", "MSE", "RMSE", "NMAE"):
            self.assertEqual(first[metric], second[metric])

    def test_saved_model_scaler_uses_only_training_rows(self):
        import joblib

        table = self.write_table("input.csv", self.rows)
        predictions = self.root / "predictions.csv"
        metrics = self.root / "metrics.csv"
        model = self.root / "model.joblib"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "train", "-i", str(table), "-o", str(predictions), "--metrics-output",
                str(metrics), "--save-model", str(model), "--model", "ridge",
                "--split", "material",
            ]), 0)
        rows = self.read_table(predictions)
        train = [row for row in rows if row["split"] == "train"]
        test = [row for row in rows if row["split"] == "test"]
        self.assertTrue({row["file_name"] for row in train}.isdisjoint(
            row["file_name"] for row in test
        ))
        stored = joblib.load(model)
        self.assertEqual(stored["features"], ["0"])
        train_average = sum(int(row["row_number"]) - 1 for row in train) / len(train)
        self.assertEqual(stored["pipeline"].named_steps["standardscaler"].mean_[0], train_average)
        self.assertEqual([row["split"] for row in self.read_table(metrics)], ["train", "test"])

    def test_tune_saves_refitted_model_for_selected_candidate(self):
        import joblib

        table = self.write_table("input.csv", self.rows, feature="0\r")
        report = self.root / "search.csv"
        model = self.root / "tuned.joblib"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "tune", "-i", str(table), "-o", str(report), "--save-model", str(model),
                "--grid", "alpha=[0.01,100]", "--refit-metric", "MAE", "--repeats", "2",
            ]), 0)
        first, second = self.read_table(report)
        self.assertEqual(first["selected"], "True")
        self.assertLess(float(first["MAE"]), float(second["MAE"]))
        stored = joblib.load(model)
        self.assertEqual(stored["features"], ["0"])
        self.assertEqual(stored["parameters"], json.loads(first["parameters"]))
        self.assertEqual(stored["pipeline"].named_steps["ridge"].alpha, 0.01)

    def test_eta_search_parameters_can_be_used_to_fit_and_reload_a_full_coordination_model(self):
        import joblib
        import pandas as pd

        table = self.root / "soap_search1-2-1-1.csv"
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("eta", "adj_shift", "10", "0"))
            for shift in (10, 23, 54):
                for eta in (0, 0.3, 0.7, 1.0):
                    writer.writerows((eta, shift, index, eta) for index in range(6))
            writer.writerow((1.1, 54, 0, 1.1))
            writer.writerow((0.7, 54, "", 0.7))

        shared = ["--model", "decision-tree", "--eta-bins", "0", "0.3", "0.7", "1",
                  "--pca-n-components", "none"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "eta-search", "--input-dir", str(self.root), "--output-dir", str(self.root),
                "--grid", "max_depth=[1,3]", *shared,
            ]), 0)
        reports = self.read_table(self.root / "coord_env_eta_binning_results.csv")
        selected = next(row for row in reports if
                        row["strategy"] == "coord_env_specific_model" and row["subset"] == "Al_IV")
        self.assertEqual(selected["train_method"], "GridSearchCV")
        best = json.loads(selected["best_params"])
        self.assertIn(best["max_depth"], (1, 3))
        distribution = self.read_table(self.root / "coord_env_eta_binning_class_distribution.csv")
        self.assertEqual(
            [(row["eta_bin"], row["count"]) for row in distribution if row["coord_env"] == "Al_IV"],
            [("0", "6"), ("1", "6"), ("2", "12")],
        )
        predictions = self.read_table(self.root / "coord_env_eta_binning_predictions.csv")
        self.assertEqual(len(predictions), 15)
        confusion = self.read_table(self.root / "coord_env_eta_binning_confusion_matrices.csv")
        self.assertEqual(sum(int(row["count"]) for row in confusion if row["subset"] == "all_coord_envs_merged"), 15)

        output = self.root / "eta.joblib"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "eta-train", "-i", str(table), "-o", str(output), "--coord-env", "Al_IV",
                "--model-param", f"max_depth={best['max_depth']}", *shared,
            ]), 0)
        bundle = joblib.load(output)
        self.assertEqual(bundle["n_train"], 24)
        self.assertEqual(bundle["feature_cols"], ["0", "10"])
        self.assertEqual(bundle["model"].named_steps["classifier"].max_depth, best["max_depth"])
        self.assertEqual(bundle["model"].predict(pd.read_csv(table).iloc[:1][bundle["feature_cols"]]).tolist(), [0])
        summary = json.loads((self.root / "eta_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["eta_bins"], [0, 0.3, 0.7, 1])
        self.assertEqual(summary["class_counts"], {"0": 6, "1": 6, "2": 12})

    def test_efg_pairs_sites_across_reordered_soap_tables(self):
        table = self.write_table("xx.csv", self.rows)
        other = self.write_table("zz.csv", reversed(self.rows))
        efg = self.root / "efg.csv"
        with efg.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("file_name", "v_xx_abs", "v_yy_abs", "v_zz_abs"))
            writer.writerows(
                (f"D:\\archive\\{material}", value + 2, 1, value + 3)
                for material, _, _, value in self.rows
            )
        report = self.root / "scores.csv"
        predictions = self.root / "predictions.csv"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "efg-eta", "-i", str(table), "--zz-input", str(other), "--efg-input", str(efg),
                "-o", str(report), "--predictions-output", str(predictions),
            ]), 0)
        scores = {row["target"]: row for row in self.read_table(report)}
        self.assertEqual(set(scores), {"eta", "v_xx_abs", "v_yy_abs", "v_zz_abs"})
        for component in ("v_xx_abs", "v_yy_abs", "v_zz_abs"):
            self.assertAlmostEqual(float(scores[component]["RMSE"]), 0.0)
        for row in self.read_table(predictions):
            if row["target"] == "eta":
                index = int(row["row_number"]) - 1
                self.assertAlmostEqual(float(row["predicted"]), (index + 1) / (index + 3))
