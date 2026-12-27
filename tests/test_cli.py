import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from alumina_export.cli import MPRestError, main


class ExportTests(unittest.TestCase):
    def test_queries_binary_system_and_exports_records(self):
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"MP_API_KEY": " test-key "}
        ), patch("alumina_export.cli.MPRester", autospec=True) as client:
            search = client.return_value.__enter__.return_value.materials.summary.search
            search.return_value = [
                SimpleNamespace(formula_pretty="Al2O3", material_id="mp-1143"),
                SimpleNamespace(formula_pretty="AlO", material_id="mp-12345"),
            ]
            output = Path(directory) / "nested" / "results.json"

            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["--output", str(output)]), 0)

            client.assert_called_once_with(api_key="test-key", mute_progress_bars=True)
            search.assert_called_once_with(
                chemsys="Al-O", fields=["material_id", "formula_pretty"]
            )
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")),
                [
                    {"pretty_formula": "Al2O3", "material_id": "mp-1143"},
                    {"pretty_formula": "AlO", "material_id": "mp-12345"},
                ],
            )
            self.assertIn("Exported 2 records", stdout.getvalue())

    def test_empty_response_replaces_existing_output(self):
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"MP_API_KEY": "test-key"}
        ), patch("alumina_export.cli.fetch_records", return_value=[]):
            output = Path(directory) / "results.json"
            output.write_text("old data", encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["-o", str(output)]), 0)

            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [])
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_missing_key_fails_before_query(self):
        with patch.dict("os.environ", {"MP_API_KEY": " "}), patch(
            "alumina_export.cli.fetch_records"
        ) as fetch, redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as error:
                main([])

        self.assertEqual(error.exception.code, 2)
        self.assertIn("MP_API_KEY", stderr.getvalue())
        fetch.assert_not_called()

    def test_query_error_keeps_existing_output(self):
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"MP_API_KEY": "test-key"}
        ), patch("alumina_export.cli.fetch_records", side_effect=MPRestError("failed")):
            output = Path(directory) / "results.json"
            output.write_text("old data", encoding="utf-8")

            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(main(["-o", str(output)]), 1)

            self.assertIn("Materials Project query failed", stderr.getvalue())
            self.assertEqual(output.read_text(encoding="utf-8"), "old data")
