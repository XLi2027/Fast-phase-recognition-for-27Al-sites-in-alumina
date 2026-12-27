import argparse
import csv
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from alumina_export._output import atomic_text_output

EFG_COLUMNS = ("file_name", "v_xx", "v_xx_abs", "v_yy", "v_yy_abs", "v_zz", "v_zz_abs")
NMR_COLUMNS = (
    "file_name", "atom_num", "ori_shift", "adj_shift", "cq", "cq_times", "cq_abs", "cqt_abs", "eta",
)
DEFAULT_INPUT = Path("data/vasp")
SHIFT_REFERENCE = 555.19
CQ_FACTOR = 146.6


def _read_atom_rows(lines: Iterator[str], columns: slice) -> dict[int, tuple[float, ...]]:
    rows = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or re.fullmatch(r"-+", stripped):
            if rows:
                break
            continue

        fields = stripped.split()
        if not fields[0].isdecimal() or len(fields) < columns.stop:
            raise ValueError(f"invalid atom row: {stripped}")
        atom = int(fields[0])
        if atom in rows:
            raise ValueError(f"duplicate atom number {atom}")
        values = tuple(float(field.upper().replace("D", "E")) for field in fields[columns])
        if not all(map(math.isfinite, values)):
            raise ValueError(f"non-finite value in atom row {atom}")
        rows[atom] = values
    return rows


def _read_outcar(
    path: Path, section: str, table_header: str, columns: slice
) -> tuple[list[str], dict[int, tuple[float, ...]]]:
    elements = []
    counts = []
    poscar_title = ""
    in_section = False
    rows = {}

    with path.open(encoding="utf-8", errors="replace") as stream:
        try:
            for line in stream:
                if match := re.match(r"\s*VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line):
                    elements.append(match[1])
                elif match := re.match(r"\s*ions per type\s*=\s*(.+)", line):
                    counts = [int(count) for count in match[1].split()]
                elif line.lstrip().startswith("POSCAR:"):
                    poscar_title = line.partition(":")[2].strip()

                if section in line:
                    in_section = True
                elif "CSA tensor" in line:
                    in_section = False
                elif in_section and re.search(table_header, line):
                    rows = _read_atom_rows(stream, columns)
                    break
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    if not rows:
        raise ValueError(f"{path}: missing or empty {section!r} table")

    if len(elements) >= len(counts) > 0:
        species = [
            element
            for element, count in zip(elements, counts)
            for _ in range(count)
        ]
    else:
        # Older inputs may only identify the species in the POSCAR title, e.g. Al4 O6.
        formula = "".join(poscar_title.split())
        if not re.fullmatch(r"(?:[A-Z][a-z]?\d+)+", formula):
            raise ValueError(f"{path}: could not identify atom species")
        species = [
            element
            for element, count in re.findall(r"([A-Z][a-z]?)(\d+)", formula)
            for _ in range(int(count))
        ]

    if rows.keys() != set(range(1, len(species) + 1)):
        raise ValueError(f"{path}: atom numbers in {section!r} do not match the OUTCAR composition")
    return species, rows


def _efg_values(material: Path) -> tuple[list[str], dict[int, tuple[float, ...]]]:
    return _read_outcar(
        material / "EFG" / "OUTCAR",
        "Electric field gradients after diagonalization",
        r"^\s*ion\s+V_xx\b",
        slice(1, 4),
    )


def _nmr_values(
    material: Path, shift_reference: float, cq_factor: float
) -> tuple[list[str], dict[int, tuple[float, ...]]]:
    shift_file = material / "OUTCAR"
    quadrupolar_file = material / "EFG" / "OUTCAR"
    species, shifts = _read_outcar(
        shift_file, "INCLUDING G=0 CONTRIBUTION", r"\(absolute, valence and core\)", slice(4, 5)
    )
    quadrupolar_species, quadrupolar = _read_outcar(
        quadrupolar_file, "NMR quadrupolar parameters", r"^\s*ion\s+Cq\(MHz\)", slice(1, 3)
    )
    if species != quadrupolar_species:
        raise ValueError(f"{shift_file} and {quadrupolar_file}: atom species or order differ")

    values = {}
    for atom, (shift,) in shifts.items():
        cq, eta = quadrupolar[atom]
        scaled_cq = cq * cq_factor
        values[atom] = (shift, shift + shift_reference, cq, scaled_cq, abs(cq), abs(scaled_cq), eta)
    return species, values


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def _export(argv: list[str] | None, *, nmr: bool) -> int:
    name = "nmr" if nmr else "efg"
    parser = argparse.ArgumentParser(
        prog=f"alumina-{name}",
        description=f"Export {name.upper()} data from VASP OUTCAR files to CSV.",
    )
    parser.add_argument(
        "-i", "--input-dir", type=Path, default=DEFAULT_INPUT,
        help="directory containing mp-* material folders (default: %(default)s)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("output") / f"{name}.csv",
        help="CSV output path (default: %(default)s)",
    )
    parser.add_argument(
        "--all-atoms", action="store_true", help="include all atoms (default: Al only)",
    )
    if nmr:
        parser.add_argument(
            "--shift-reference", type=_finite_float, default=SHIFT_REFERENCE,
            help="value added to the raw shift (default: %(default)s)",
        )
        parser.add_argument(
            "--cq-factor", type=_finite_float, default=CQ_FACTOR,
            help="multiplier used for cq_times (default: %(default)s)",
        )
    args = parser.parse_args(argv)

    try:
        materials = sorted(
            folder for folder in args.input_dir.iterdir()
            if folder.name.startswith("mp-") and (folder / "EFG").is_dir()
        )
        if not materials:
            raise ValueError(f"{args.input_dir}: no mp-* material directories with an EFG folder")

        exported = 0
        with atomic_text_output(args.output, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(NMR_COLUMNS if nmr else EFG_COLUMNS)
            for material in materials:
                if nmr:
                    species, values = _nmr_values(material, args.shift_reference, args.cq_factor)
                else:
                    species, values = _efg_values(material)

                for atom, element in enumerate(species, start=1):
                    if element != "Al" and not args.all_atoms:
                        continue
                    if nmr:
                        writer.writerow((material.name, atom, *values[atom]))
                    else:
                        vxx, vyy, vzz = values[atom]
                        writer.writerow((material.name, vxx, abs(vxx), vyy, abs(vyy), vzz, abs(vzz)))
                    exported += 1
            if not exported:
                raise ValueError(f"{args.input_dir}: no Al atoms found in the parsed materials")
    except (OSError, ValueError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1

    print(f"Exported {exported} rows to {args.output}")
    return 0


def efg_main(argv: list[str] | None = None) -> int:
    return _export(argv, nmr=False)


def nmr_main(argv: list[str] | None = None) -> int:
    return _export(argv, nmr=True)
