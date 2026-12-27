import csv
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from alumina_export.vasp import efg_main, nmr_main


class VaspExportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.material = self.root / "input" / "mp-1"
        self.efg_path = self.material / "EFG" / "OUTCAR"
        self.efg_path.parent.mkdir(parents=True)
        self.output = self.root / "output" / "results.csv"
        self.args = ["--input-dir", str(self.material.parent), "--output", str(self.output)]

        metadata = "VRHFIN =O:\nVRHFIN = Al:\nPOSCAR: sample\nions per type = 1 1\n"
        self.efg_path.write_text(
            metadata
            + "Electric field gradients after diagonalization (V/A^2)\n"
            + "(convention: |V_zz| > |V_xx| > |V_yy|)\n"
            + "---------\n  ion V_xx V_yy V_zz asymmetry\n---------\n"
            + "1 -1 -2 3 0.3\n2 -4 -5 9 0.1\n---------\n"
            + "NMR quadrupolar parameters\n"
            + "---------\n  ion Cq(MHz) eta Q (mb)\n---------\n"
            + "1 -0.02 0.3 1\n2 0.03 0.1 1\n---------\n",
            encoding="utf-8",
        )
        (self.material / "OUTCAR").write_text(
            metadata
            + "CSA tensor\nEXCLUDING G=0 CONTRIBUTION INCLUDING G=0 CONTRIBUTION\n"
            + "(absolute, valence only)\n1 202 0 0 200 0 0\n\n"
            + "(absolute, valence and core)\n"
            + "2 -501 0 0 -500 0 0\n1 -121 0 0 -120 0 0\n---------\n",
            encoding="utf-8",
        )

    def read_output(self):
        with self.output.open(newline="", encoding="utf-8") as stream:
            return list(csv.reader(stream))

    def test_efg_preserves_columns_and_selects_al_by_atom_number(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(efg_main(self.args), 0)

        self.assertEqual(
            self.read_output(),
            [
                ["file_name", "v_xx", "v_xx_abs", "v_yy", "v_yy_abs", "v_zz", "v_zz_abs"],
                ["mp-1", "-4.0", "4.0", "-5.0", "5.0", "9.0", "9.0"],
            ],
        )

    def test_nmr_joins_by_atom_number_and_honors_options(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                nmr_main(self.args + ["--all-atoms", "--shift-reference", "550", "--cq-factor", "100"]),
                0,
            )

        self.assertEqual(
            self.read_output(),
            [
                ["file_name", "atom_num", "ori_shift", "adj_shift", "cq", "cq_times", "cq_abs", "cqt_abs", "eta"],
                ["mp-1", "1", "-120.0", "430.0", "-0.02", "-2.0", "0.02", "2.0", "0.3"],
                ["mp-1", "2", "-500.0", "50.0", "0.03", "3.0", "0.03", "3.0", "0.1"],
            ],
        )

    def test_incomplete_table_keeps_existing_csv(self):
        contents = self.efg_path.read_text(encoding="utf-8")
        self.efg_path.write_text(contents.replace("2 -4 -5 9 0.1\n", ""), encoding="utf-8")
        self.output.parent.mkdir()
        self.output.write_text("previous result", encoding="utf-8")

        with redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(efg_main(self.args), 1)

        self.assertIn("atom numbers", stderr.getvalue())
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous result")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
