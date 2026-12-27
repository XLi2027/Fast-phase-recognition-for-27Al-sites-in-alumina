import csv
import io
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from alumina_export.soap import main


@unittest.skipUnless(find_spec("dscribe"), "SOAP dependencies are optional")
class SoapTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.table = root / "parameters.csv"
        self.output = root / "output" / "soap.csv"
        self.structures = root / "structures"
        poscar = self.structures / "mp-1" / "POSCAR"
        poscar.parent.mkdir(parents=True)
        poscar.write_text(
            "Al2 O\n1.0\n8 0 0\n0 8 0\n0 0 8\nAl O\n2 1\n"
            "Direct\n0 0 0\n0.6 0.6 0.6\n0.13 0 0\n", encoding="utf-8"
        )
        self.input_args = ["-i", str(self.table), "--structure-dir", str(self.structures)]

    def read_output(self, path):
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.reader(stream))

    def test_nmr_joins_reordered_atoms_and_normalizes_features(self):
        self.table.write_text(
            "file_name,atom_num,eta\nD:\\old\\mp-1,2,0.2\nmp-1,1,0.1\nmp-1,2,0.3\n",
            encoding="utf-8",
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["single", *self.input_args, "-o", str(self.output), "--normalize"]), 0
            )

        header, *rows = self.read_output(self.output)
        vectors = [list(map(float, row[3:])) for row in rows]
        self.assertEqual(header[3:], [str(index) for index in range(50)])
        self.assertEqual([row[1] for row in rows], ["2", "1", "2"])
        self.assertEqual(vectors[0], vectors[2])
        self.assertNotEqual(vectors[0], vectors[1])
        for vector in vectors:
            self.assertAlmostEqual(math.hypot(*vector), 1)

    def test_efg_sweep_uses_al_row_order_and_writes_each_combination(self):
        self.table.write_text("file_name,v_xx\nmp-1,-1\nmp-1,-2\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                main([
                    "sweep", "--kind", "efg", *self.input_args, "-o", str(self.output.parent),
                    "--r-cut", "2", "--n-max", "1", "2", "--l-max", "0", "1",
                ]),
                0,
            )
        self.assertEqual(
            {path.name for path in self.output.parent.iterdir()},
            {f"soap_efg_r2_n{n_max}_l{l_max}.csv" for n_max in (1, 2) for l_max in (0, 1)},
        )
        header, *rows = self.read_output(self.output.parent / "soap_efg_r2_n1_l0.csv")
        self.assertEqual(header, ["file_name", "v_xx", "0", "1", "2"])
        self.assertEqual([row[:2] for row in rows], [["mp-1", "-1"], ["mp-1", "-2"]])
        self.assertNotEqual(rows[0][2:], rows[1][2:])

    def test_non_al_atom_leaves_existing_output_intact(self):
        self.table.write_text("file_name,atom_num\nmp-1,3\n", encoding="utf-8")
        self.output.parent.mkdir()
        self.output.write_text("existing result", encoding="utf-8")
        with redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(main(["single", *self.input_args, "-o", str(self.output)]), 1)
        self.assertIn("is not an Al site", stderr.getvalue())
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing result")
