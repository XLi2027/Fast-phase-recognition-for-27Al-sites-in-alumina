from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from alumina_export._output import atomic_text_output
from alumina_export.vasp import DEFAULT_INPUT

if TYPE_CHECKING:
    from ase import Atoms


def _load_dataset(
    table: Path, structure_dir: Path, kind: str
) -> tuple[list[str], list[tuple[str, int, list[str]]], dict[str, Atoms]]:
    from ase.io import ParseError, read

    rows = []
    material_rows = defaultdict(list)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        required = {"file_name", "atom_num"} if kind == "nmr" else {"file_name"}
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError(f"{table}: expected unique columns including {', '.join(sorted(required))}")
        material_column = header.index("file_name")
        atom_column = header.index("atom_num") if "atom_num" in header else None

        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{table}:{reader.line_num}: row length does not match the header")
            material = PureWindowsPath(row[material_column].strip()).name
            if not re.fullmatch(r"mp-\d+", material):
                raise ValueError(f"{table}:{reader.line_num}: invalid material ID {row[material_column]!r}")
            material_rows[material].append(len(rows))
            rows.append((material, row, reader.line_num))

    if not rows:
        raise ValueError(f"{table}: no data rows")

    structures: dict[str, Atoms] = {}
    row_centers = [0] * len(rows)
    for material, positions in material_rows.items():
        poscar = structure_dir / material / "POSCAR"
        try:
            structure = read(poscar, format="vasp")
        except (OSError, ValueError, IndexError, RuntimeError, ParseError) as error:
            raise ValueError(f"{poscar}: {error}") from error
        structures[material] = structure
        aluminum = [index for index, atom in enumerate(structure) if atom.symbol == "Al"]
        if not aluminum:
            raise ValueError(f"{poscar}: no Al atoms found")

        if atom_column is None:
            if len(positions) != len(aluminum):
                raise ValueError(
                    f"{table}: {material} has {len(positions)} rows for {len(aluminum)} Al atoms; "
                    "provide atom_num to identify the sites"
                )
            for position, center in zip(positions, aluminum, strict=True):
                row_centers[position] = center
            continue

        aluminum_set = set(aluminum)
        for position in positions:
            _, row, line = rows[position]
            try:
                center = int(row[atom_column]) - 1
            except ValueError as error:
                raise ValueError(f"{table}:{line}: invalid atom_num {row[atom_column]!r}") from error
            if center not in aluminum_set:
                raise ValueError(f"{table}:{line}: atom_num {center + 1} is not an Al site in {poscar}")
            row_centers[position] = center

    assignments = [
        (material, center, row)
        for (material, row, _), center in zip(rows, row_centers, strict=True)
    ]
    return header, assignments, structures


def _write_soap(
    output: Path,
    header: list[str],
    assignments: list[tuple[str, int, list[str]]],
    structures: dict[str, Atoms],
    parameters: tuple[float, int, int, float | None],
    normalize: bool,
    weight_c: float,
) -> None:
    import numpy as np
    from dscribe.descriptors import SOAP

    r_cut, n_max, l_max, weight_m = parameters
    weighting = None
    if weight_m is not None:
        weighting = {"function": "poly", "r0": r_cut, "c": weight_c, "m": weight_m}
    calculator = SOAP(
        r_cut=r_cut, n_max=n_max, l_max=l_max, species=["Al", "O"], periodic=True,
        weighting=weighting,
    )
    feature_columns = [str(index) for index in range(calculator.get_number_of_features())]
    if set(header).intersection(feature_columns):
        raise ValueError("the input already contains columns named like SOAP features")

    centers_by_material = defaultdict(set)
    remaining = Counter()
    for material, center, _ in assignments:
        centers_by_material[material].add(center)
        remaining[material] += 1

    vectors_by_material = {}
    with atomic_text_output(output, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*header, *feature_columns])
        for material, center, row in assignments:
            if material not in vectors_by_material:
                centers = sorted(centers_by_material[material])
                try:
                    vectors = calculator.create(structures[material], centers=centers)
                    if normalize:
                        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                        np.divide(vectors, norms, out=vectors, where=norms != 0)
                except (ValueError, RuntimeError) as error:
                    raise ValueError(f"{material}: {error}") from error
                vectors_by_material[material] = dict(zip(centers, vectors, strict=True))
            writer.writerow([*row, *vectors_by_material[material][center]])
            remaining[material] -= 1
            if remaining[material] == 0:
                del vectors_by_material[material]


def _add_arguments(parser: argparse.ArgumentParser, *, sweep: bool) -> None:
    parser.add_argument("--kind", choices=("nmr", "efg"), default="nmr", help="input table type")
    parser.add_argument(
        "-i", "--input", type=Path, help="input CSV (default: output/nmr.csv or output/efg.csv)"
    )
    parser.add_argument(
        "--structure-dir", type=Path, default=DEFAULT_INPUT,
        help="directory containing mp-*/POSCAR (default: %(default)s)",
    )
    parser.add_argument(
        "--normalize", action=argparse.BooleanOptionalAction, default=False,
        help="apply L2 normalization per atom (default: off)",
    )
    parameter_options = {"nargs": "+"} if sweep else {}
    parser.add_argument("--r-cut", type=float, help="SOAP cutoff radius in angstroms", **parameter_options)
    parser.add_argument("--n-max", type=int, help="SOAP radial basis size", **parameter_options)
    parser.add_argument("--l-max", type=int, help="SOAP maximum angular degree", **parameter_options)
    parser.add_argument(
        "--weight-m", type=float, help="polynomial weighting exponent (default: no weighting)",
        **parameter_options,
    )
    parser.add_argument("--weight-c", type=float, default=1.0, help="polynomial scale (default: 1)")


def _run(
    args: argparse.Namespace, outputs: list[tuple[Path, tuple[float, int, int, float | None]]]
) -> int:
    table = args.input or Path("output") / f"{args.kind}.csv"
    try:
        for output, (r_cut, n_max, l_max, weight_m) in outputs:
            if not math.isfinite(r_cut) or r_cut <= 1 or n_max < 1 or not 0 <= l_max <= 20:
                raise ValueError("SOAP requires finite r-cut > 1, n-max >= 1 and 0 <= l-max <= 20")
            if weight_m is not None and any(
                not math.isfinite(value) or value < 0 for value in (args.weight_c, weight_m)
            ):
                raise ValueError("SOAP weighting requires finite nonnegative weight-c and weight-m")
            if output.resolve() == table.resolve():
                raise ValueError(f"{output}: output path must differ from the input CSV")
        header, assignments, structures = _load_dataset(table, args.structure_dir, args.kind)
        for output, parameters in outputs:
            _write_soap(output, header, assignments, structures, parameters, args.normalize, args.weight_c)
            print(f"Exported {len(assignments)} rows to {output}", flush=True)
    except ModuleNotFoundError as error:
        print(f"SOAP dependencies are missing. Run python -m pip install '.[soap]'. ({error})", file=sys.stderr)
        return 1
    except (OSError, ValueError, csv.Error) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alumina-soap", description="Append SOAP features to a CSV.")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("single", help="compute a single set of SOAP parameters")
    _add_arguments(single, sweep=False)
    single.add_argument(
        "-o", "--output", type=Path,
        help="output CSV (default: output/soap_nmr.csv or output/soap_efg.csv)",
    )
    sweep = commands.add_parser("sweep", help="generate one CSV per SOAP parameter combination")
    _add_arguments(sweep, sweep=True)
    sweep.add_argument(
        "-o", "--output-dir", type=Path, default=Path("output/soap_sweep"),
        help="output directory (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    if args.command == "single":
        defaults = (6.0, 2, 4) if args.kind == "nmr" else (9.0, 8, 7)
        parameters = tuple(
            default if value is None else value
            for default, value in zip(defaults, (args.r_cut, args.n_max, args.l_max), strict=True)
        )
        output = args.output or Path("output") / f"soap_{args.kind}.csv"
        return _run(args, [(output, (*parameters, args.weight_m))])

    combinations = dict.fromkeys(
        (r_cut, n_max, l_max, weight_m)
        for r_cut in (args.r_cut or range(2, 11))
        for n_max in (args.n_max or range(1, 11))
        for l_max in (args.l_max or range(1, min(max(n_max, 1), 20) + 1))
        for weight_m in (args.weight_m or (None,))
    )
    outputs = []
    for parameters in combinations:
        r_cut, n_max, l_max, weight_m = parameters
        radius = str(float(r_cut)).removesuffix(".0")
        name = f"soap_{args.kind}_r{radius}_n{n_max}_l{l_max}"
        if weight_m is not None:
            name += f"_m{weight_m}_c{args.weight_c}"
        output = args.output_dir / f"{name}.csv"
        outputs.append((output, parameters))
    return _run(args, outputs)
