"""Compare a synthetic matrix-free axial-end update with frozen dry cases.

The correction is a sensitivity probe only, not a finite-body or FE model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ehl_solver.backend import make_backend
from ehl_solver.contact_compliance import (
    HalfSpaceFFTCompliance,
    SyntheticAxialEndCompliance,
)
from ehl_solver.dry_contact import solve_finite_roller_dry_contact
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase

GRIDS = ((33, 65), (65, 129))
TILTS_RAD = (0.0, 5e-4, -5e-4)
CORRECTION_FRACTIONS = (0.0, 0.1, 0.5)


def _outer_band_loads(pressure, x_m, y_m, length_m, fraction):
    dy = float(y_m[1] - y_m[0])
    lower_edges = y_m - dy / 2
    upper_edges = y_m + dy / 2
    half_length = length_m / 2
    negative_width = np.maximum(
        0.0,
        np.minimum(upper_edges, -half_length + fraction * length_m) - lower_edges,
    )
    positive_width = np.maximum(
        0.0,
        upper_edges - np.maximum(lower_edges, half_length - fraction * length_m),
    )
    line_load = pressure.sum(axis=1) * float(x_m[1] - x_m[0])
    return {
        "negative_end_load_n": float(line_load @ negative_width),
        "positive_end_load_n": float(line_load @ positive_width),
    }


def _solve_case(nx, ny, tilt_rad, correction_fraction, backend):
    case = FiniteRollerEHLCase(
        nx=nx,
        ny=ny,
        axial_tilt_rad=tilt_rad,
    )
    x_m = np.linspace(
        -case.domain_half_width_x_m,
        case.domain_half_width_x_m,
        nx,
    )
    dy = case.roller_length_m / ny
    y_m = -case.roller_length_m / 2 + (np.arange(ny) + 0.5) * dy
    dx = float(x_m[1] - x_m[0])
    reference = HalfSpaceFFTCompliance(
        (ny, nx),
        dx,
        dy,
        case.contact_modulus_pa,
        backend,
    )
    reference_norm_bound = reference.pressure_norm_bound_m_per_pa
    compliance = SyntheticAxialEndCompliance(
        (ny, nx),
        dx,
        dy,
        y_m,
        reference,
        correction_fraction * reference_norm_bound,
        end_fraction=0.1,
        backend=backend,
    )

    started = time.perf_counter()
    result = solve_finite_roller_dry_contact(
        x_m,
        y_m,
        case.geometry(),
        case.roller_length_m,
        case.load_n,
        case.contact_modulus_pa,
        backend=backend,
        compliance=compliance,
    )
    elapsed = time.perf_counter() - started
    pressure = np.asarray(result.pressure_pa, dtype=np.float64)
    displacement = np.asarray(result.elastic_displacement_m, dtype=np.float64)
    gap = np.asarray(result.gap_m, dtype=np.float64)
    centroid_y = float(
        np.sum(pressure * y_m[:, None]) * dx * dy / result.loads.force_n
    )
    support_rows = np.flatnonzero(
        np.max(pressure, axis=1) >= 0.01 * float(np.max(pressure))
    )
    metrics = {
        "tilt_rad": tilt_rad,
        "synthetic_correction_fraction_of_reference_norm_bound": (
            correction_fraction
        ),
        "synthetic_correction_peak_m_per_pa": (
            correction_fraction * reference_norm_bound
        ),
        "reference_pressure_norm_bound_m_per_pa": reference_norm_bound,
        "load_n": result.loads.force_n,
        "relative_load_error": abs(result.loads.force_n - case.load_n) / case.load_n,
        "contact_moment_x_n_m": result.loads.moment_x_n_m,
        "pressure_centroid_y_m": centroid_y,
        "approach_m": result.approach_m,
        "minimum_gap_m": float(np.min(gap)),
        "maximum_pressure_pa": float(np.max(pressure)),
        "maximum_displacement_m": float(np.max(displacement)),
        "outermost_axial_row_load_n": [
            float(np.sum(pressure[index]) * dx * dy) for index in (0, -1)
        ],
        "outer_band_loads": {
            str(fraction): _outer_band_loads(
                pressure, x_m, y_m, case.roller_length_m, fraction
            )
            for fraction in (0.02, 0.05, 0.1)
        },
        "one_percent_peak_support_clearance_cells": (
            int(support_rows[0]),
            int(ny - 1 - support_rows[-1]),
        ),
        "relative_kkt_residual": result.relative_kkt_residual,
        "iterations": result.iterations,
        "solve_seconds": elapsed,
    }
    return x_m, y_m, result, metrics


def run(output_dir: Path):
    campaign_started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=False)
    backend = make_backend("numpy")
    report = {
        "study": "synthetic_axial_end_compliance_dry_contact_sensitivity",
        "status": "comparison_only_not_finite_body_or_FE_validation",
        "backend": "NumPy float64",
        "array_order": "(ny,nx)",
        "pressure_unit": "Pa",
        "length_unit": "m",
        "load_unit": "N",
        "grid_refinement_nx_ny": [list(grid) for grid in GRIDS],
        "maximum_grid_pressure_cells": max(nx * ny for nx, ny in GRIDS),
        "dense_compliance_matrix_materialized": False,
        "tilts_rad": list(TILTS_RAD),
        "correction_fractions": list(CORRECTION_FRACTIONS),
        "correction_definition": (
            "C=C_halfspace+fraction*B_C*w*w.T, where B_C is the FFT "
            "pressure-to-displacement norm upper bound; "
            "w is the normalized fractional-cell-overlap weight of the "
            "outer axial 10% bands"
        ),
        "geometry": {
            "load_n": 100.0,
            "radius_x_m": 0.01,
            "roller_length_m": 0.001,
            "end_relief_m": 2e-6,
            "end_blend_fraction": 0.1,
            "contact_modulus_pa": 113e9,
        },
        "cases": {},
        "mirror_comparisons": {},
        "changes_from_half_space": {},
        "grid_refinement_changes": {},
    }
    archived = {}
    for nx, ny in GRIDS:
        grid_key = f"{nx}x{ny}"
        report["cases"][grid_key] = {}
        report["mirror_comparisons"][grid_key] = {}
        report["changes_from_half_space"][grid_key] = {}
        for tilt_rad in TILTS_RAD:
            tilt_key = f"{tilt_rad:+.7f}"
            report["cases"][grid_key][tilt_key] = {}
            report["changes_from_half_space"][grid_key][tilt_key] = {}
            for correction_fraction in CORRECTION_FRACTIONS:
                x_m, y_m, result, metrics = _solve_case(
                    nx,
                    ny,
                    tilt_rad,
                    correction_fraction,
                    backend,
                )
                correction_key = f"{correction_fraction:.3f}"
                stem = (
                    f"{grid_key}_tilt_{tilt_rad:+.7f}_"
                    f"correction_{correction_key}"
                )
                pressure = np.asarray(result.pressure_pa, dtype=np.float64)
                np.savez_compressed(
                    output_dir / f"{stem}.npz",
                    x_m=x_m,
                    y_m=y_m,
                    pressure_pa=pressure,
                    displacement_m=np.asarray(
                        result.elastic_displacement_m,
                        dtype=np.float64,
                    ),
                    gap_m=np.asarray(result.gap_m, dtype=np.float64),
                )
                metrics["field_archive"] = f"{stem}.npz"
                report["cases"][grid_key][tilt_key][correction_key] = metrics
                archived[(nx, ny, tilt_rad, correction_fraction)] = pressure

            reference = report["cases"][grid_key][tilt_key]["0.000"]
            reference_pressure = archived[(nx, ny, tilt_rad, 0.0)]
            reference_load = reference["load_n"]
            for correction_fraction in CORRECTION_FRACTIONS[1:]:
                correction_key = f"{correction_fraction:.3f}"
                candidate = report["cases"][grid_key][tilt_key][correction_key]
                candidate_pressure = archived[
                    (nx, ny, tilt_rad, correction_fraction)
                ]
                reference_moment = reference["contact_moment_x_n_m"]
                relative_moment_change = (
                    None
                    if abs(reference_moment) <= 1e-12
                    else (
                        candidate["contact_moment_x_n_m"] - reference_moment
                    )
                    / abs(reference_moment)
                )
                report["changes_from_half_space"][grid_key][tilt_key][
                    correction_key
                ] = {
                    "pressure_relative_l2": float(
                        np.linalg.norm(candidate_pressure - reference_pressure)
                        / max(
                            float(np.linalg.norm(reference_pressure)),
                            np.finfo(float).tiny,
                        )
                    ),
                    "approach_change_nm": (
                        candidate["approach_m"] - reference["approach_m"]
                    )
                    * 1e9,
                    "maximum_pressure_relative_change": (
                        candidate["maximum_pressure_pa"]
                        - reference["maximum_pressure_pa"]
                    )
                    / reference["maximum_pressure_pa"],
                    "contact_moment_change_n_m": (
                        candidate["contact_moment_x_n_m"] - reference_moment
                    ),
                    "contact_moment_relative_change": relative_moment_change,
                    "pressure_centroid_change_um": (
                        candidate["pressure_centroid_y_m"]
                        - reference["pressure_centroid_y_m"]
                    )
                    * 1e6,
                    "outer_10_percent_load_change_n": {
                        end: (
                            candidate["outer_band_loads"]["0.1"][key]
                            - reference["outer_band_loads"]["0.1"][key]
                        )
                        for end, key in (
                            ("negative_end", "negative_end_load_n"),
                            ("positive_end", "positive_end_load_n"),
                        )
                    },
                    "relative_force_change": (
                        candidate["load_n"] - reference_load
                    )
                    / reference_load,
                }

        for correction_fraction in CORRECTION_FRACTIONS:
            positive = archived[(nx, ny, 5e-4, correction_fraction)]
            negative = archived[(nx, ny, -5e-4, correction_fraction)]
            denominator = max(float(np.linalg.norm(positive)), np.finfo(float).tiny)
            correction_key = f"{correction_fraction:.3f}"
            report["mirror_comparisons"][grid_key][correction_key] = {
                "pressure_reflection_relative_l2": float(
                    np.linalg.norm(positive - negative[::-1]) / denominator
                ),
                "expected_moment_sign_reversal": bool(
                    report["cases"][grid_key]["+0.0005000"][correction_key][
                        "contact_moment_x_n_m"
                    ]
                    * report["cases"][grid_key]["-0.0005000"][correction_key][
                        "contact_moment_x_n_m"
                    ]
                    < 0
                ),
            }

    coarse_key = f"{GRIDS[0][0]}x{GRIDS[0][1]}"
    fine_key = f"{GRIDS[1][0]}x{GRIDS[1][1]}"
    report["grid_refinement_changes"] = {}
    for tilt_rad in TILTS_RAD:
        tilt_key = f"{tilt_rad:+.7f}"
        report["grid_refinement_changes"][tilt_key] = {}
        for correction_fraction in CORRECTION_FRACTIONS:
            correction_key = f"{correction_fraction:.3f}"
            coarse = report["cases"][coarse_key][tilt_key][correction_key]
            fine = report["cases"][fine_key][tilt_key][correction_key]
            coarse_moment = coarse["contact_moment_x_n_m"]
            report["grid_refinement_changes"][tilt_key][correction_key] = {
                "approach_change_nm": (
                    fine["approach_m"] - coarse["approach_m"]
                )
                * 1e9,
                "maximum_pressure_relative_change": (
                    fine["maximum_pressure_pa"] - coarse["maximum_pressure_pa"]
                )
                / coarse["maximum_pressure_pa"],
                "contact_moment_change_n_m": (
                    fine["contact_moment_x_n_m"] - coarse_moment
                ),
                "contact_moment_relative_change": (
                    None
                    if abs(coarse_moment) <= 1e-12
                    else (fine["contact_moment_x_n_m"] - coarse_moment)
                    / abs(coarse_moment)
                ),
                "outer_10_percent_load_change_n": {
                    end: (
                        fine["outer_band_loads"]["0.1"][key]
                        - coarse["outer_band_loads"]["0.1"][key]
                    )
                    for end, key in (
                        ("negative_end", "negative_end_load_n"),
                        ("positive_end", "positive_end_load_n"),
                    )
                },
                "relative_load_error_fine": fine["relative_load_error"],
                "relative_kkt_residual_fine": fine["relative_kkt_residual"],
            }

    report["total_solver_seconds"] = sum(
        case["solve_seconds"]
        for grid_cases in report["cases"].values()
        for tilt_cases in grid_cases.values()
        for case in tilt_cases.values()
    )
    report["campaign_wall_seconds"] = time.perf_counter() - campaign_started
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.output_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
