"""Advisory stationary finite-roller grid, domain and resource diagnostics."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ehl_solver.device_krylov import gmres_workspace_estimate
from ehl_solver.elasticity import fft_workspace_estimate
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase
from ehl_solver.geometry import BlendedParabolicAxialProfile
from ehl_solver.resource_monitor import available_physical_memory_bytes


def finite_roller_preflight(
    case: FiniteRollerEHLCase,
    *,
    workspace_limit_bytes: int = 2**30,
    gmres_restart: int = 60,
    maximum_krylov_cycles: int = 10,
    available_memory_bytes: int | None = None,
) -> dict:
    """Assess one prescribed-tilt case without allocating a solver or predicting support."""
    for name, value in (
        ("workspace_limit_bytes", workspace_limit_bytes),
        ("gmres_restart", gmres_restart),
        ("maximum_krylov_cycles", maximum_krylov_cycles),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if gmres_restart > 60:
        raise ValueError("gmres_restart must not exceed the hybrid solver limit of 60")
    if available_memory_bytes is not None and (
        type(available_memory_bytes) is not int or available_memory_bytes < 0
    ):
        raise ValueError("available_memory_bytes must be a nonnegative integer")

    memory_error = None
    if available_memory_bytes is None:
        try:
            available_memory_bytes = available_physical_memory_bytes()
        except RuntimeError as exc:
            memory_error = str(exc)

    hertz = case.hertz
    ax, ay = hertz.semi_axis_x_m, hertz.semi_axis_y_m
    dx = 2.0 * case.domain_half_width_x_m / (case.nx - 1)
    dy = case.roller_length_m / (case.ny - 1)
    y = np.linspace(-case.half_length_m, case.half_length_m, case.ny)
    profile = BlendedParabolicAxialProfile(
        case.half_length_m, case.end_relief_m, case.end_zone_fraction
    )
    crown = profile(y)
    tilt_change = abs(float(np.tan(case.axial_tilt_rad))) * dy
    max_crown_step = float(np.max(np.abs(np.diff(crown))))
    max_combined_step = float(
        np.max(np.abs(np.diff(crown) + float(np.tan(case.axial_tilt_rad)) * dy))
    )
    nominal_axial_clearance = case.half_length_m - ay
    nominal_x_clearance = case.domain_half_width_x_m - ax
    x_cells = 2.0 * ax / dx
    y_cells = 2.0 * ay / dy
    blend_cells = case.end_zone_fraction * case.roller_length_m / dy
    film_reference = case.correlation().central_film_m

    fft_shape, fft_bytes = fft_workspace_estimate((case.ny, case.nx))
    field_rows = 2 * (case.nx - 2) * (case.ny - 2)
    vector_size = field_rows + 1
    gmres_bytes = gmres_workspace_estimate(
        vector_size, gmres_restart, maximum_krylov_cycles * gmres_restart
    )
    basis_bytes = 8 * vector_size * (min(vector_size, gmres_restart) + 1)
    factor_extrapolation = int(89_710_988 * (field_rows / 97_410) ** 1.5)

    reference = FiniteRollerEHLCase()
    signature = case.physical_signature()
    reference_signature = reference.physical_signature()
    signature.pop("axial_tilt_rad")
    reference_signature.pop("axial_tilt_rad")
    default_physics = (
        signature == reference_signature
        and case.domain_half_width_x_m == reference.domain_half_width_x_m
    )
    known_roots = {
        (65, 129, 0.0),
        (65, 129, 0.00025),
        (769, 513, 0.0),
        (769, 513, 0.00025),
        (769, 513, 0.0005),
        (769, 577, 0.0),
        (769, 577, 0.0005),
    }
    known_root = default_physics and (case.nx, case.ny, case.axial_tilt_rad) in known_roots
    target_memory_case = (
        default_physics
        and (case.nx, case.ny, case.axial_tilt_rad) == (769, 577, 0.00025)
        and gmres_restart == 60
        and maximum_krylov_cycles == 10
    )
    findings = []

    def add(name, status, reason, evidence):
        findings.append(dict(name=name, status=status, reason=reason, evidence=evidence))

    add(
        "nominal_boundaries",
        "pass" if nominal_x_clearance > 0 and nominal_axial_clearance > 0 else "warning",
        "Hertz ellipse has positive geometric boundary clearance."
        if nominal_x_clearance > 0 and nominal_axial_clearance > 0
        else "Nominal Hertz ellipse reaches or exceeds an axial boundary.",
        "geometric estimate, not EHL support",
    )
    add(
        "nominal_grid_resolution",
        "pass" if min(x_cells, y_cells) >= 8 and blend_cells >= 4 else "warning",
        "Nominal diameters span at least 8 cells and each blend spans at least 4 cells."
        if min(x_cells, y_cells) >= 8 and blend_cells >= 4
        else "Nominal contact or crown blend is coarsely sampled (8/4-cell heuristic).",
        "heuristic screening, not a grid-convergence test",
    )
    add(
        "crown_gradient_sampling",
        "pass" if max_combined_step <= 0.25 * film_reference else "warning",
        "Largest sampled crown-plus-tilt step is at most 25% of the film correlation."
        if max_combined_step <= 0.25 * film_reference
        else "A crown-plus-tilt step exceeds 25% of the film correlation (heuristic).",
        "correlation-based heuristic; neither actual film nor a convergence test",
    )
    add(
        "configured_workspace",
        "blocker" if max(fft_bytes, gmres_bytes) > workspace_limit_bytes else "pass",
        "FFT or GMRES estimate exceeds its existing configured workspace guard."
        if max(fft_bytes, gmres_bytes) > workspace_limit_bytes
        else "FFT and GMRES estimates fit their existing configured workspace guards.",
        "existing solver admission formulas; dynamic CUDA free-memory guard not checked",
    )
    if memory_error:
        memory_reason = f"Available physical RAM could not be measured: {memory_error}."
    elif target_memory_case and available_memory_bytes < 42 * 2**30:
        memory_reason = (
            "Available RAM is below the 42 GiB planning floor for this grid; "
            "commit headroom and peak allocations remain unmeasured."
        )
    else:
        memory_reason = (
            "Available RAM is a snapshot, not a peak-memory guarantee; "
            "commit headroom and full-solve temporary allocations remain unmeasured."
        )
    add("host_memory", "warning", memory_reason, "measured snapshot and uncertain extrapolation")
    add(
        "numerical_envelope",
        "pass" if known_root else "warning",
        "A matching prescribed-tilt numerical root is documented; this does not prove "
        "convergence for another seed or resolve the outlet spike."
        if known_root
        else "No exact case/grid match is listed among the selected documented roots; "
        "numerical convergence and physical validity are not established.",
        "recorded numerical cases, not physical validation",
    )
    status = (
        "blocker" if any(item["status"] == "blocker" for item in findings)
        else "warning" if any(item["status"] == "warning" for item in findings)
        else "pass"
    )
    return {
        "schema": "finite_roller_presolve_preflight",
        "schema_version": 1,
        "status": status,
        "scope": "stationary prescribed-tilt isothermal donor/JFO; x is entrainment, (ny,nx)",
        "case_configuration": asdict(case),
        "geometry": {
            "nominal_hertz_semi_axis_x_m": ax,
            "nominal_hertz_semi_axis_y_m": ay,
            "roller_half_length_m": case.half_length_m,
            "crown_end_relief_m": case.end_relief_m,
            "tilt_end_height_m": case.half_length_m * float(np.tan(case.axial_tilt_rad)),
            "inlet_nominal_clearance_m": nominal_x_clearance,
            "outlet_nominal_clearance_m": nominal_x_clearance,
            "negative_axial_nominal_clearance_m": nominal_axial_clearance,
            "positive_axial_nominal_clearance_m": nominal_axial_clearance,
            "inlet_nominal_clearance_cells": nominal_x_clearance / dx,
            "outlet_nominal_clearance_cells": nominal_x_clearance / dx,
            "negative_axial_nominal_clearance_cells": nominal_axial_clearance / dy,
            "positive_axial_nominal_clearance_cells": nominal_axial_clearance / dy,
        },
        "grid": {
            "shape_ny_nx": [case.ny, case.nx],
            "dx_m": dx,
            "dy_m": dy,
            "nominal_x_diameter_cells": x_cells,
            "nominal_y_diameter_cells": y_cells,
            "end_blend_cells": blend_cells,
            "max_crown_height_step_m": max_crown_step,
            "max_sampled_crown_slope": max_crown_step / dy,
            "tilt_height_step_m": tilt_change,
            "max_crown_plus_tilt_height_step_m": max_combined_step,
            "correlation_central_film_reference_m": film_reference,
            "max_crown_step_over_film_reference": max_crown_step / film_reference,
            "max_crown_plus_tilt_step_over_film_reference": max_combined_step / film_reference,
        },
        "resources": {
            "available_physical_memory_bytes": available_memory_bytes,
            "available_physical_memory_error": memory_error,
            "available_commit_headroom_bytes": None,
            "cuda_free_memory_bytes": None,
            "fft_shape_ny_nx": list(fft_shape),
            "fft_workspace_estimate_bytes": fft_bytes,
            "gmres_workspace_estimate_bytes": gmres_bytes,
            "gmres_basis_payload_bytes": basis_bytes,
            "gmres_restart": gmres_restart,
            "maximum_krylov_cycles": maximum_krylov_cycles,
            "workspace_limit_bytes": workspace_limit_bytes,
            "factor_lu_bytes_n_1p5_extrapolation": factor_extrapolation,
            "factor_reference": "257x193: 97410 field rows, 89710988 L/U bytes",
            "target_grid_free_ram_planning_floor_bytes": (
                42 * 2**30 if target_memory_case else None
            ),
            "target_grid_free_commit_planning_floor_bytes": (
                60 * 2**30 if target_memory_case else None
            ),
        },
        "findings": findings,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-json", type=Path, help="JSON object of FiniteRollerEHLCase inputs")
    args = parser.parse_args(argv)
    config = (
        {} if args.case_json is None
        else json.loads(args.case_json.read_text(encoding="utf-8"))
    )
    report = finite_roller_preflight(FiniteRollerEHLCase(**config))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 2 if report["status"] == "blocker" else 0


if __name__ == "__main__":
    raise SystemExit(main())
