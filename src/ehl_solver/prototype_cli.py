"""Reproducible CPU point-contact prototype command-line interface."""

import argparse
from pathlib import Path

from ehl_solver.application import (
    ApplicationError,
    ApplicationRunRequest,
    PointContactCase,
    clean_json,
    digest,
    load_point_case,
    load_run,
    run_application,
    run_case,
    save_state,
    write_failure_markdown,
    write_markdown,
)

__all__ = [
    "PointContactCase",
    "clean_json",
    "digest",
    "load_run",
    "main",
    "run_case",
    "save_state",
    "write_failure_markdown",
    "write_markdown",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, help="JSON configuration with SI physical quantities")
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    parser.add_argument(
        "--seed", type=Path, help="Accepted prototype output for spatial warm start"
    )
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="skip the optional interactive 3D plot (the standard summary is always saved)",
    )
    args = parser.parse_args(argv)
    try:
        case = load_point_case(args.case)
        result = run_application(
            ApplicationRunRequest(
                case=case,
                output_directory=args.output,
                seed_directory=args.seed,
                maximum_iterations=args.max_iterations,
                plots=not args.no_plots,
            )
        )
    except ApplicationError as exc:
        parser.error(str(exc))
    except (ValueError, TypeError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))

    report = result.report
    print(f"{report['status']}: {case.load_n:g} N, (ny,nx)=({case.ny},{case.nx}), {case.transport}")
    if "independent_audit" in report:
        audit = report["independent_audit"]
        print(
            f"Film min/central: {audit['minimum_film_m'] * 1e9:.3f} / "
            f"{audit['central_film_m'] * 1e9:.3f} nm"
        )
        print(
            f"Independent force: {audit['force_n']:.12g} N; "
            f"mass: {audit['mass']['mass_maximum']:.3e}"
        )
    print(f"Report: {args.output / 'report.md'}")
    interactive_plot = args.output / "interactive_3d.html"
    if interactive_plot.exists():
        print(f"Interactive 3D plots: {interactive_plot}")
    return 0 if result.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
