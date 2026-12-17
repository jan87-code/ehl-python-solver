"""Compare saved finite-roller roots using independent CPU requalification."""

import argparse
import json
from pathlib import Path

import matplotlib

from ehl_solver.finite_roller_reporting import write_engineering_summary
from ehl_solver.visualization import write_axial_load_comparison, write_run_summary
from examples.qualify_finite_roller_saved_state import qualify_saved_state_with_profiles


def postprocess_saved_states(report_paths, output_dir):
    """Write comparative SI profiles, figures and qualified case summaries."""
    paths = [Path(path).resolve() for path in report_paths]
    if not 1 <= len(paths) <= 8 or len(paths) != len(set(paths)):
        raise ValueError("provide one to eight distinct source reports")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")

    cases = []
    for path in paths:
        summary, profiles = qualify_saved_state_with_profiles(path)
        status = summary["qualification"]["status"]
        if status not in (
            "independently_requalified_accepted_root",
            "independent_audit_passed_provenance_incomplete",
        ):
            raise ValueError(f"{path}: saved state is not an independently audited root: {status}")
        cases.append((path, summary, profiles))

    output.mkdir(parents=True, exist_ok=False)
    series = []
    for index, (_, summary, profiles) in enumerate(cases, start=1):
        identifier = f"case_{index:02d}"
        reproducible = summary["qualification"]["reproducible_execution"]
        provenance_label = "provenance complete" if reproducible else "execution not reproducible"
        tilt_mrad = 1e3 * summary["engineering_metrics"]["axial_tilt_rad"]
        series.append({
            "id": identifier,
            "label": f"{identifier}: {tilt_mrad:+.3g} mrad, {provenance_label}",
            "y_m": profiles["axial_y_m"],
            "line_load_n_per_m": profiles["axial_line_load_n_per_m"],
        })
    axial = write_axial_load_comparison(series, directory=output, stem="comparison")
    entries = []
    metric_names = (
        "h_c_m", "h_c_coordinates_m", "h_min_m", "h_min_coordinates_m",
        "p_max_pa", "p_max_coordinates_m", "pressure_centroid_m",
        "load_integrated_n", "physical_contact_moment_x_n_m", "moment_about_y_n_m",
        "outer_band_load_n_left_right", "outermost_axial_row_load_n",
        "pressure_support_bounds_by_peak_fraction", "boundary_pressure_max_pa",
    )
    for index, (path, summary, profiles) in enumerate(cases, start=1):
        identifier = f"case_{index:02d}"
        qualification = summary["qualification"]
        figure, centerline = write_run_summary(
            profiles["rolling_x_m"],
            profiles["axial_y_m"],
            profiles["pressure_pa"],
            profiles["film_m"],
            directory=output,
            case_name=identifier,
            load_n=summary["case_configuration"]["load_n"],
            formulation="finite-roller-jfo",
            status="accepted_numerical_root",
            force_audit=summary["independent_cpu_audit"],
            backend=f"CPU re-audit; provenance valid={qualification['provenance_valid']}",
        )
        summary["engineering_outputs"] = {
            "standard_figure": figure.name,
            "standard_centerline_profiles": centerline.name,
            "axial_load_profile": axial["profiles"][identifier],
            "comparison_plot": axial["plot"],
        }
        summary_path = output / f"{identifier}_engineering_summary.json"
        write_engineering_summary(summary_path, summary)
        metrics = summary["engineering_metrics"]
        entries.append({
            "id": identifier,
            "source_report_path": str(path),
            "source_report_sha256": summary["source_report_sha256"],
            "state_archive_sha256": summary["state_artifact"]["archive_sha256"],
            "qualification": qualification,
            "case_configuration": summary["case_configuration"],
            "engineering_metrics": {name: metrics[name] for name in metric_names},
            "summary": summary_path.name,
            "axial_load_profile": axial["profiles"][identifier],
            "standard_figure": figure.name,
        })
    comparison = {
        "schema": "finite_roller_saved_root_comparison",
        "schema_version": 1,
        "coordinate_convention": cases[0][1]["coordinate_convention"],
        "physical_validation": cases[0][1]["physical_validation"],
        "axial_load_plot": axial["plot"],
        "cases": entries,
    }
    comparison_path = output / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    comparison = postprocess_saved_states(args.report, args.output_dir)
    print(
        f"Postprocessed {len(comparison['cases'])} independently audited roots: "
        f"{args.output_dir}"
    )
    return (
        0
        if all(case["qualification"]["reproducible_execution"] for case in comparison["cases"])
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
