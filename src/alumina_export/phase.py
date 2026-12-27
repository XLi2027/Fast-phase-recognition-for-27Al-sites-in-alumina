"""Command-line entry point for phase analysis and visualization."""

import argparse
import csv
import math
import sys
from pathlib import Path

from alumina_export._output import atomic_text_output

OUTPUT_DIR = Path("output/phase")


def _write_sites(paths, analyzer, output):
    with atomic_text_output(output, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "file", "atom_index", "element", "adj_shift", "cqt_abs", "coordination",
                         "eta_bin", "phase"))
        for index, path in enumerate(paths, start=1):
            for site in analyzer.analyze(path).sites:
                writer.writerow((index, path.name, site.atom_index, site.element, site.adj_shift, site.cqt_abs,
                                 site.coordination, site.eta_bin, site.phase))
    print(f"Phase analysis saved to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alumina-phase", description="Analyze and visualize alumina phase changes.")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="export site-wise predictions and phase assignments as CSV")
    view = commands.add_parser("view", help="open the interactive 3D phase viewer")
    gif = commands.add_parser("gif", help="render a GIF from the phase frames")
    for command in (analyze, view, gif):
        command.add_argument("source", type=Path, help="a .vasp file or a directory of .vasp frames")
        command.add_argument(
            "--assets-dir", type=Path, required=True,
            help="directory containing trained models and scaling-reference CSVs (see the README for the layout)",
        )

    analyze.add_argument("-o", "--output", type=Path, default=OUTPUT_DIR / "phase_sites.csv")
    view.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="directory for screenshots and CSV exports")
    view.add_argument("--start", type=int, default=0, help="initial frame index, zero-based")
    view.add_argument("--width", type=int, default=1800)
    view.add_argument("--height", type=int, default=1100)
    view.add_argument("--sphere-resolution", type=int, default=36)
    gif.add_argument("-o", "--output", type=Path, default=OUTPUT_DIR / "phase_change.gif")
    gif.add_argument("--fps", type=int, default=2)
    gif.add_argument("--zoom", type=float, default=0.8)
    gif.add_argument("--no-legend", action="store_true")
    args = parser.parse_args(argv)

    try:
        from alumina_export.phase_analysis import PhaseAnalyzer, list_structure_files

        paths = list_structure_files(args.source)
        if args.command == "view":
            if min(args.width, args.height) < 1 or args.sphere_resolution < 3:
                raise ValueError("window dimensions must be positive and sphere resolution at least 3")
            from alumina_export.phase_viewer import PhaseViewerApp

            app = PhaseViewerApp(
                paths, PhaseAnalyzer(args.assets_dir), args.output_dir, window_size=(args.width, args.height),
                start_frame=args.start, sphere_resolution=args.sphere_resolution,
            )
            try:
                app.run()
            finally:
                app.plotter.close()
            return 0

        from alumina_export.ml_model import check_paths

        extension = ".csv" if args.command == "analyze" else ".gif"
        if args.output.suffix.lower() != extension:
            raise ValueError(f"output must end in {extension}")
        if args.command == "gif" and (args.fps < 1 or not math.isfinite(args.zoom) or args.zoom <= 0):
            raise ValueError("fps and zoom must be positive")
        analyzer = PhaseAnalyzer(args.assets_dir)
        check_paths([*paths, *analyzer.asset_paths], [args.output])
        if args.command == "analyze":
            _write_sites(paths, analyzer, args.output)
        else:
            from alumina_export.phase_render import write_phase_change_gif

            write_phase_change_gif(paths, analyzer, args.output, fps=args.fps, zoom=args.zoom,
                                   show_legend=not args.no_legend)
    except ModuleNotFoundError as error:
        extras = "soap,ml,xgboost" if args.command == "analyze" else "soap,ml,xgboost,phase"
        print(f"Install dependencies with python -m pip install '.[{extras}]'. ({error})", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        print(f"alumina-phase {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
