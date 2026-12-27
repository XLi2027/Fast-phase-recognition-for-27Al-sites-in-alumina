import argparse
import json
import os
import sys
from pathlib import Path

from mp_api.client import MPRester, MPRestError

from alumina_export._output import atomic_text_output


def fetch_records(api_key: str) -> list[dict[str, str | None]]:
    with MPRester(api_key=api_key, mute_progress_bars=True) as client:
        documents = client.materials.summary.search(
            chemsys="Al-O",
            fields=["material_id", "formula_pretty"],
        )

    return [
        {
            "pretty_formula": document.formula_pretty,
            "material_id": str(document.material_id),
        }
        for document in documents
    ]


def write_records(records: list[dict[str, str | None]], output: Path) -> None:
    with atomic_text_output(output) as stream:
        json.dump(records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="alumina-export",
        description="Export Materials Project Al-O material summaries to JSON.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("alumina.json"),
        help="JSON output path (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    api_key = os.getenv("MP_API_KEY", "").strip()
    if not api_key:
        parser.error("set the MP_API_KEY environment variable before exporting")

    try:
        records = fetch_records(api_key)
    except (MPRestError, OSError, ValueError):
        print(
            "Materials Project query failed. Check your API key and network connection.",
            file=sys.stderr,
        )
        return 1

    try:
        write_records(records, args.output)
    except OSError as error:
        print(f"Could not write {args.output}: {error}", file=sys.stderr)
        return 1

    print(f"Exported {len(records)} records to {args.output}")
    return 0
