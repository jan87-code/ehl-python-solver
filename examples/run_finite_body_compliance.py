"""Compare a bounded solid-roller FE reference with the half-space operator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ehl_solver.contact_compliance import HalfSpaceFFTCompliance
from ehl_solver.finite_body_compliance import FiniteRollerFECompliance
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase

FE_SHAPE = (9, 9)
CURRENT_CASE_SHAPE = (17, 17)
MESH_LEVELS = (
    {"name": "coarse", "radial_layers": 6, "surface_subdivisions": 1, "outer_sectors": 7},
    {"name": "medium", "radial_layers": 8, "surface_subdivisions": 2, "outer_sectors": 7},
    {"name": "fine", "radial_layers": 8, "surface_subdivisions": 3, "outer_sectors": 7},
)
CURRENT_CASE_MESH_LEVELS = (8, 10, 12)


def _cell_edges(centers):
    edges = np.empty(centers.size + 1, dtype=np.float64)
    edges[0] = centers[0]
    edges[-1] = centers[-1]
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    return edges


def _overlap_matrix(source_edges, target_edges):
    lower = np.maximum(target_edges[:-1, None], source_edges[None, :-1])
    upper = np.minimum(target_edges[1:, None], source_edges[None, 1:])
    return np.maximum(0.0, upper - lower)


def conservative_resample(
    pressure_pa,
    source_x_m,
    source_y_m,
    target_shape=FE_SHAPE,
):
    """Area-average cell fields onto a smaller grid, preserving integrated force."""
    pressure = np.asarray(pressure_pa, dtype=np.float64)
    source_x = np.asarray(source_x_m, dtype=np.float64)
    source_y = np.asarray(source_y_m, dtype=np.float64)
    if pressure.shape != (source_y.size, source_x.size):
        raise ValueError("pressure shape must be (len(source_y_m), len(source_x_m))")
    if source_x.size < 2 or source_y.size < 2:
        raise ValueError("source axes must each contain at least two points")
    if (
        not np.all(np.isfinite(source_x))
        or not np.all(np.isfinite(source_y))
        or np.any(np.diff(source_x) <= 0)
        or np.any(np.diff(source_y) <= 0)
    ):
        raise ValueError("source axes must be finite and strictly increasing")
    if not isinstance(target_shape, (tuple, list)) or len(target_shape) != 2:
        raise ValueError("target_shape must contain two positive integers")
    if any(
        isinstance(size, bool)
        or not isinstance(size, (int, np.integer))
        or size < 1
        for size in target_shape
    ):
        raise ValueError("target_shape must contain two positive integers")
    if not np.all(np.isfinite(pressure)):
        raise ValueError("source pressure must be finite")
    pressure_scale = max(float(np.max(np.abs(pressure))), 1.0)
    negative_tolerance = 64.0 * np.finfo(np.float64).eps * pressure_scale
    if float(np.min(pressure)) < -negative_tolerance:
        raise ValueError("source pressure has a negative value beyond roundoff tolerance")
    roundoff_negative_count = int(np.count_nonzero(pressure < 0))
    pressure = np.maximum(pressure, 0.0)
    source_x_edges = _cell_edges(source_x)
    source_y_edges = _cell_edges(source_y)
    target_x_edges = np.linspace(source_x_edges[0], source_x_edges[-1], target_shape[1] + 1)
    target_y_edges = np.linspace(source_y_edges[0], source_y_edges[-1], target_shape[0] + 1)
    overlap_x = _overlap_matrix(source_x_edges, target_x_edges)
    overlap_y = _overlap_matrix(source_y_edges, target_y_edges)
    target_dx = float(target_x_edges[1] - target_x_edges[0])
    target_dy = float(target_y_edges[1] - target_y_edges[0])
    target_pressure = overlap_y @ pressure @ overlap_x.T / (target_dx * target_dy)
    target_x = 0.5 * (target_x_edges[:-1] + target_x_edges[1:])
    target_y = 0.5 * (target_y_edges[:-1] + target_y_edges[1:])
    source_force = float(
        np.sum(
            pressure
            * np.diff(source_y_edges)[:, None]
            * np.diff(source_x_edges)[None, :]
        )
    )
    target_force = float(np.sum(target_pressure) * target_dx * target_dy)
    return (
        target_x,
        target_y,
        target_pressure,
        source_force,
        target_force,
        roundoff_negative_count,
    )


def _normalize_pressure(shape, x_m, y_m, dx_m, dy_m, load_n=100.0):
    total = float(np.sum(shape) * dx_m * dy_m)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("pressure pattern must have positive finite area integral")
    return np.asarray(shape, dtype=np.float64) * (load_n / total)


def pressure_patterns(case, x_m, y_m, dx_m, dy_m, load_n):
    xx, yy = np.meshgrid(x_m, y_m)
    ax = case.hertz.semi_axis_x_m
    ay = case.hertz.semi_axis_y_m
    central = np.exp(-0.5 * ((xx / (0.65 * ax)) ** 2 + (yy / (0.65 * ay)) ** 2))
    uniform = ((np.abs(xx) <= 1.5 * ax) & (np.abs(yy) <= 1.5 * ay)).astype(float)
    near_end = (
        (np.abs(xx) <= 1.5 * ax)
        & (yy >= case.half_length_m - 2.0 * dy_m)
    ).astype(float)
    tilted = np.exp(-0.5 * ((xx / ax) ** 2 + ((yy + 0.08 * case.roller_length_m) / ay) ** 2))
    tilted *= 1.0 - 0.6 * yy / case.half_length_m
    return {
        "central_patch": _normalize_pressure(central, x_m, y_m, dx_m, dy_m, load_n),
        "uniform_patch": _normalize_pressure(uniform, x_m, y_m, dx_m, dy_m, load_n),
        "near_loaded_end_patch": _normalize_pressure(
            near_end, x_m, y_m, dx_m, dy_m, load_n
        ),
        "asymmetric_tilted_patch": _normalize_pressure(
            tilted, x_m, y_m, dx_m, dy_m, load_n
        ),
    }


def _relative_l2(reference, candidate):
    return float(
        np.linalg.norm(candidate - reference)
        / max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
    )


def _displacement_metrics(reference, candidate):
    difference = candidate - reference
    return {
        "relative_l2": _relative_l2(reference, candidate),
        "rms_change_m": float(np.sqrt(np.mean(difference**2))),
        "maximum_absolute_change_m": float(np.max(np.abs(difference))),
        "maximum_absolute_location_cell_yx": tuple(
            int(value)
            for value in np.unravel_index(
                np.argmax(np.abs(difference)),
                difference.shape,
            )
        ),
    }


def _datum_aligned_metrics(reference, candidate, x_m, y_m):
    """Compare raw fields and fields after removing a best-fit offset and tilt."""
    raw_metrics = _displacement_metrics(reference, candidate)
    xx, yy = np.meshgrid(x_m, y_m)
    design = np.column_stack((np.ones(xx.size), xx.ravel(), yy.ravel()))
    difference = (candidate - reference).ravel()
    offset_m, slope_x, slope_y = np.linalg.lstsq(design, difference, rcond=None)[0]
    fitted_plane = (design @ np.array((offset_m, slope_x, slope_y))).reshape(
        reference.shape
    )
    aligned_metrics = _displacement_metrics(
        reference,
        candidate - fitted_plane,
    )
    return {
        "raw": raw_metrics,
        "datum_aligned": aligned_metrics,
        "removed_normal_displacement_plane": {
            "offset_m": float(offset_m),
            "slope_x_m_per_m": float(slope_x),
            "slope_y_m_per_m": float(slope_y),
            "fit_basis": "1, x, y; equivalent normal translation and two small tilts",
        },
    }


def _assess_delta_range(
    compliance,
    halfspace_combined,
    halfspace_counterface,
    *,
    probe_count=16,
    validation_count=16,
    seed=20261216,
):
    """Estimate output-subspace compressibility without assembling a dense map."""
    rng = np.random.default_rng(seed)

    def apply_positive_delta(pressure):
        return (
            compliance.apply(pressure)
            + halfspace_counterface(pressure)
            - halfspace_combined(pressure)
        )

    def apply_signed_delta(pressure):
        positive = np.maximum(pressure, 0.0)
        negative = np.maximum(-pressure, 0.0)
        return apply_positive_delta(positive) - apply_positive_delta(negative)

    training = rng.standard_normal((int(np.prod(compliance.shape)), probe_count))
    sample_images = np.column_stack(
        [
            apply_signed_delta(training[:, index].reshape(compliance.shape)).ravel()
            for index in range(probe_count)
        ]
    )
    left_vectors, singular_values, _ = np.linalg.svd(
        sample_images,
        full_matrices=False,
    )
    validation = rng.standard_normal(
        (int(np.prod(compliance.shape)), validation_count)
    )
    validation_images = [
        apply_signed_delta(validation[:, index].reshape(compliance.shape)).ravel()
        for index in range(validation_count)
    ]
    ranks = (1, 2, 4, 8, 16)
    errors = {}
    for rank in ranks:
        basis = left_vectors[:, :rank]
        relative_errors = []
        for image in validation_images:
            residual = image - basis @ (basis.T @ image)
            relative_errors.append(
                float(
                    np.linalg.norm(residual)
                    / max(np.linalg.norm(image), np.finfo(np.float64).tiny)
                )
            )
        errors[str(rank)] = {
            "mean_relative_projection_error": float(np.mean(relative_errors)),
            "maximum_relative_projection_error": float(np.max(relative_errors)),
        }
    return {
        "method": (
            "randomized output-range probes with a held-out projection check; "
            "signed probes are split into positive and negative physical loads. "
            "No dense pressure-to-displacement matrix is assembled."
        ),
        "pressure_cell_count": int(np.prod(compliance.shape)),
        "training_probe_count": probe_count,
        "validation_probe_count": validation_count,
        "seed": seed,
        "normalized_training_image_singular_values": (
            singular_values / max(float(singular_values[0]), np.finfo(float).tiny)
        ).tolist(),
        "held_out_relative_projection_error_by_rank": errors,
    }


def _load_ehl_fields(path):
    with np.load(path) as fields:
        required = ("x_m", "y_m", "pressure_pa", "film_thickness_m")
        missing = [key for key in required if key not in fields]
        if missing:
            raise ValueError(f"EHL archive is missing fields: {missing}")
        return {key: np.array(fields[key], copy=True) for key in required}


def run(output_dir: Path, ehl_fields_path: Path):
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=False)
    case = FiniteRollerEHLCase(nx=17, ny=17)
    ehl_fields = _load_ehl_fields(ehl_fields_path)
    coarse_mapping = conservative_resample(
        ehl_fields["pressure_pa"],
        ehl_fields["x_m"],
        ehl_fields["y_m"],
        FE_SHAPE,
    )
    (
        x_m,
        y_m,
        accepted_pressure,
        source_load,
        remapped_load,
        roundoff_negative_cells,
    ) = coarse_mapping
    (
        current_x_m,
        current_y_m,
        current_pressure,
        current_source_load,
        current_remapped_load,
        current_roundoff_negative_cells,
    ) = conservative_resample(
        ehl_fields["pressure_pa"],
        ehl_fields["x_m"],
        ehl_fields["y_m"],
        CURRENT_CASE_SHAPE,
    )
    dx_m = float(x_m[1] - x_m[0])
    dy_m = float(y_m[1] - y_m[0])
    pattern_cases = pressure_patterns(
        case,
        x_m,
        y_m,
        dx_m,
        dy_m,
        case.load_n,
    )
    all_cases = {"accepted_positive_0p5_mrad": accepted_pressure, **pattern_cases}
    halfspace_combined = HalfSpaceFFTCompliance(
        FE_SHAPE,
        dx_m,
        dy_m,
        case.contact_modulus_pa,
    )
    halfspace_counterface = HalfSpaceFFTCompliance(
        FE_SHAPE,
        dx_m,
        dy_m,
        2.0 * case.contact_modulus_pa,
    )
    report = {
        "study": "finite_roller_FE_support_condition_sensitivity",
        "status": "conditional_surrogate_not_actual_bearing_assembly_validation",
        "backend": "NumPy/SciPy CPU float64 sparse linear tetrahedral FE",
        "array_order": "(ny,nx)",
        "coordinates_and_units": {
            "x": "rolling tangent arc length [m], entrainment +x",
            "y": "roller axis [m], center at zero",
            "pressure": "compressive pressure [Pa]",
            "displacement": "positive opening [m], opposite inward FE normal motion",
            "force": "normal resultant [N]",
        },
        "assumptions": {
            "body_geometry": (
                "solid cylinder of nominal radius Rx=10 mm and axial length 1 mm; "
                "outer radius R(y)=Rx-g(y) uses the current 2 um parabolic crown "
                "with smooth outer-10% blend"
            ),
            "contact_surface_mapping": (
                "EHL x is mapped to cylinder arc length Rx*theta; pressure is "
                "constant per projected EHL cell and integrated over curved "
                "surface triangles"
            ),
            "material": (
                "two equal isotropic bodies are assumed; nu=0.30 is an explicit "
                "surrogate, and E=2*(1-nu**2)*E*=205.66 GPa is derived to match "
                "the existing combined E*=113 GPa. The opposing body remains "
                "a half-space with effective modulus 2*E*"
            ),
            "support": (
                "all centerline nodes are bonded to an ideal rigid shaft; one "
                "back-side tangential DOF prevents free spin. This is a chosen "
                "support idealization, not documented hardware"
            ),
            "datum": (
                "undeformed cylinder; rigid-axis support displacement is zero; "
                "delta is the cell-center FE surface displacement projected "
                "opposite the outward normal"
            ),
            "limitations": (
                "circular rolling surface differs from the EHL parabolic local "
                "gap at fourth order; actual roller material, shaft, bearing "
                "stiffness and mating-body geometry are not specified"
            ),
        },
        "support_sensitivity": {
            "reference_mode": (
                "existing fully fixed centerline plus one back-side tangential "
                "restraint, retained unchanged"
            ),
            "balanced_mode": (
                "six scalar pin constraints remove only the six rigid modes; "
                "a nonnegative normal-pressure distribution on the unloaded "
                "wrap with cos(theta)<0.2 is optimized to close the contact "
                "force and moment"
            ),
            "opposing_pressure_objective": (
                "minimize area-weighted pressure-squared norm subject to exact "
                "six-component wrench balance; this is a balanced surrogate, "
                "not a bearing contact law"
            ),
            "datum_alignment": (
                "fit and remove the least-squares normal-displacement plane "
                "a+b*x+c*y before comparing elastic shape"
            ),
        },
        "grid_mapping": {
            "input_archive": str(ehl_fields_path),
            "input_grid_shape_yx": list(ehl_fields["pressure_pa"].shape),
            "FE_grid_shape_yx": list(FE_SHAPE),
            "method": "conservative rectangular cell-overlap area averaging",
            "source_integrated_force_n": source_load,
            "FE_grid_integrated_force_n": remapped_load,
            "relative_force_mapping_error": abs(remapped_load - source_load)
            / max(abs(source_load), np.finfo(float).tiny),
            "roundoff_negative_source_cells_set_to_zero": roundoff_negative_cells,
            "roundoff_negative_pressure_tolerance_pa": 64.0
            * np.finfo(np.float64).eps
            * max(float(np.max(np.abs(ehl_fields["pressure_pa"]))), 1.0),
            "FE_dx_m": dx_m,
            "FE_dy_m": dy_m,
        },
        "current_case_grid_mapping": {
            "FE_grid_shape_yx": list(CURRENT_CASE_SHAPE),
            "method": "conservative rectangular cell-overlap area averaging",
            "source_integrated_force_n": current_source_load,
            "FE_grid_integrated_force_n": current_remapped_load,
            "relative_force_mapping_error": abs(
                current_remapped_load - current_source_load
            )
            / max(abs(current_source_load), np.finfo(float).tiny),
            "roundoff_negative_source_cells_set_to_zero": (
                current_roundoff_negative_cells
            ),
            "FE_dx_m": float(current_x_m[1] - current_x_m[0]),
            "FE_dy_m": float(current_y_m[1] - current_y_m[0]),
        },
        "mesh_levels": {},
        "cases": {},
        "mesh_convergence": {},
        "balanced_support_mesh_levels": {},
        "balanced_support_mesh_convergence": {},
    }

    previous_total = {}
    balanced_total_by_level = {}
    support_cases = (
        "central_patch",
        "near_loaded_end_patch",
        "asymmetric_tilted_patch",
    )
    for level in MESH_LEVELS:
        level_name = level["name"]
        construction_started = time.perf_counter()
        compliance = FiniteRollerFECompliance(
            x_m,
            y_m,
            radius_m=case.radius_x_m,
            length_m=case.roller_length_m,
            combined_modulus_pa=case.contact_modulus_pa,
            poisson_ratio=0.30,
            axial_profile=case.geometry().components[0].axial_profile_m,
            radial_layers=level["radial_layers"],
            surface_subdivisions=level["surface_subdivisions"],
            outer_sectors=level["outer_sectors"],
        )
        setup_seconds = time.perf_counter() - construction_started
        report["mesh_levels"][level_name] = {
            **compliance.mesh_summary,
            "setup_and_factorization_seconds": setup_seconds,
        }
        report["cases"][level_name] = {}
        report["mesh_convergence"][level_name] = {}
        for case_name, pressure in all_cases.items():
            apply_started = time.perf_counter()
            roller_displacement = compliance.apply(pressure)
            apply_seconds = time.perf_counter() - apply_started
            counterface_displacement = halfspace_counterface(pressure)
            total_displacement = roller_displacement + counterface_displacement
            halfspace_displacement = halfspace_combined(pressure)
            report["cases"][level_name][case_name] = {
                "projected_load_n": float(np.sum(pressure) * dx_m * dy_m),
                "FE_roller_displacement": _displacement_metrics(
                    halfspace_combined(pressure) * 0.5,
                    roller_displacement,
                ),
                "combined_FE_plus_counterface_vs_halfspace": _displacement_metrics(
                    halfspace_displacement,
                    total_displacement,
                ),
                "combined_FE_plus_counterface_vs_halfspace_with_datum_alignment": (
                    _datum_aligned_metrics(
                        halfspace_displacement,
                        total_displacement,
                        x_m,
                        y_m,
                    )
                ),
                "FE_apply_seconds": apply_seconds,
                "force_audit": compliance.last_audit.__dict__,
            }
            previous_total.setdefault(level_name, {})[case_name] = total_displacement
            if level_name == MESH_LEVELS[-1]["name"]:
                np.savez_compressed(
                    output_dir / f"{case_name}_{level_name}.npz",
                    x_m=x_m,
                    y_m=y_m,
                    pressure_pa=pressure,
                    halfspace_displacement_m=halfspace_displacement,
                    fe_roller_displacement_m=roller_displacement,
                    combined_displacement_m=total_displacement,
                    difference_m=total_displacement - halfspace_displacement,
                )

        balanced_setup_started = time.perf_counter()
        balanced_compliance = FiniteRollerFECompliance(
            x_m,
            y_m,
            radius_m=case.radius_x_m,
            length_m=case.roller_length_m,
            combined_modulus_pa=case.contact_modulus_pa,
            poisson_ratio=0.30,
            axial_profile=case.geometry().components[0].axial_profile_m,
            radial_layers=level["radial_layers"],
            surface_subdivisions=level["surface_subdivisions"],
            outer_sectors=level["outer_sectors"],
            support_mode="minimal",
        )
        balanced_setup_seconds = time.perf_counter() - balanced_setup_started
        balanced_total_by_level[level_name] = {}
        report["balanced_support_mesh_levels"][level_name] = {
            **balanced_compliance.mesh_summary,
            "support_dofs": int(balanced_compliance._fixed_dofs.size),
            "rigid_body_mode_rank": balanced_compliance._rigid_body_mode_rank,
            "setup_and_factorization_seconds": balanced_setup_seconds,
            "cases": {},
        }
        for case_name in support_cases:
            pressure = all_cases[case_name]
            apply_started = time.perf_counter()
            balanced_roller = balanced_compliance.apply_balanced(pressure)
            apply_seconds = time.perf_counter() - apply_started
            balanced_total = balanced_roller + halfspace_counterface(pressure)
            halfspace_displacement = halfspace_combined(pressure)
            rigid_total = previous_total[level_name][case_name]
            balanced_total_by_level[level_name][case_name] = balanced_total
            report["balanced_support_mesh_levels"][level_name]["cases"][
                case_name
            ] = {
                "combined_FE_plus_counterface_vs_halfspace": (
                    _datum_aligned_metrics(
                        halfspace_displacement,
                        balanced_total,
                        x_m,
                        y_m,
                    )
                ),
                "balanced_vs_rigid_centerline": _datum_aligned_metrics(
                    rigid_total,
                    balanced_total,
                    x_m,
                    y_m,
                ),
                "FE_apply_and_balance_seconds": apply_seconds,
                "balanced_load_audit": (
                    balanced_compliance.last_balanced_support_audit.__dict__
                ),
                "FE_force_and_moment_audit": balanced_compliance.last_audit.__dict__,
            }
            if level_name == MESH_LEVELS[-1]["name"]:
                np.savez_compressed(
                    output_dir / f"{case_name}_balanced_support_fine.npz",
                    x_m=x_m,
                    y_m=y_m,
                    pressure_pa=pressure,
                    halfspace_displacement_m=halfspace_displacement,
                    rigid_centerline_displacement_m=rigid_total,
                    balanced_roller_displacement_m=balanced_roller,
                    balanced_total_displacement_m=balanced_total,
                    opposing_pressure_pa=balanced_compliance.last_opposing_pressure_pa,
                    opposing_theta_segments=np.asarray(
                        [
                            (start, end)
                            for start, end, _ in balanced_compliance._theta_segments
                        ]
                    ),
                    opposing_y_segments=np.asarray(
                        [(start, end) for start, end, _ in balanced_compliance._y_segments]
                    ),
                )

    coarse_name, medium_name, fine_name = (level["name"] for level in MESH_LEVELS)
    for case_name in all_cases:
        report["mesh_convergence"][medium_name][case_name] = _displacement_metrics(
            previous_total[coarse_name][case_name],
            previous_total[medium_name][case_name],
        )
        report["mesh_convergence"][fine_name][case_name] = _displacement_metrics(
            previous_total[medium_name][case_name],
            previous_total[fine_name][case_name],
        )
    for case_name in support_cases:
        report["balanced_support_mesh_convergence"].setdefault(
            medium_name, {}
        )[case_name] = _displacement_metrics(
            balanced_total_by_level[coarse_name][case_name],
            balanced_total_by_level[medium_name][case_name],
        )
        report["balanced_support_mesh_convergence"].setdefault(
            fine_name, {}
        )[case_name] = _displacement_metrics(
            balanced_total_by_level[medium_name][case_name],
            balanced_total_by_level[fine_name][case_name],
        )

    compression_started = time.perf_counter()
    report["small_grid_delta_compressibility_experiment"] = _assess_delta_range(
        compliance,
        halfspace_combined,
        halfspace_counterface,
    )
    report["small_grid_delta_compressibility_experiment"][
        "elapsed_seconds"
    ] = time.perf_counter() - compression_started

    current_case_levels = {}
    current_case_displacements = {}
    current_dx_m = float(current_x_m[1] - current_x_m[0])
    current_dy_m = float(current_y_m[1] - current_y_m[0])
    current_halfspace = HalfSpaceFFTCompliance(
        CURRENT_CASE_SHAPE,
        current_dx_m,
        current_dy_m,
        case.contact_modulus_pa,
    )
    current_counterface = HalfSpaceFFTCompliance(
        CURRENT_CASE_SHAPE,
        current_dx_m,
        current_dy_m,
        2.0 * case.contact_modulus_pa,
    )
    previous_current_displacement = None
    for radial_layers in CURRENT_CASE_MESH_LEVELS:
        setup_started = time.perf_counter()
        current_compliance = FiniteRollerFECompliance(
            current_x_m,
            current_y_m,
            radius_m=case.radius_x_m,
            length_m=case.roller_length_m,
            combined_modulus_pa=case.contact_modulus_pa,
            poisson_ratio=0.30,
            axial_profile=case.geometry().components[0].axial_profile_m,
            radial_layers=radial_layers,
            surface_subdivisions=1,
            outer_sectors=8,
        )
        setup_seconds = time.perf_counter() - setup_started
        apply_started = time.perf_counter()
        roller_displacement = current_compliance.apply(current_pressure)
        apply_seconds = time.perf_counter() - apply_started
        total_displacement = (
            roller_displacement + current_counterface(current_pressure)
        )
        halfspace_displacement = current_halfspace(current_pressure)
        level_name = f"radial_{radial_layers}"
        current_case_levels[level_name] = {
            **current_compliance.mesh_summary,
            "setup_and_factorization_seconds": setup_seconds,
            "FE_apply_seconds": apply_seconds,
            "FE_roller_displacement": _displacement_metrics(
                current_halfspace(current_pressure) * 0.5,
                roller_displacement,
            ),
            "combined_FE_plus_counterface_vs_halfspace": _displacement_metrics(
                halfspace_displacement,
                total_displacement,
            ),
            "force_audit": current_compliance.last_audit.__dict__,
        }
        current_case_displacements[level_name] = total_displacement
        if previous_current_displacement is not None:
            current_case_levels[level_name][
                "change_from_previous_radial_mesh"
            ] = _displacement_metrics(
                previous_current_displacement,
                total_displacement,
            )
        previous_current_displacement = total_displacement
        if radial_layers == CURRENT_CASE_MESH_LEVELS[-1]:
            np.savez_compressed(
                output_dir / "accepted_positive_0p5_mrad_current_case_fine.npz",
                x_m=current_x_m,
                y_m=current_y_m,
                pressure_pa=current_pressure,
                halfspace_displacement_m=halfspace_displacement,
                fe_roller_displacement_m=roller_displacement,
                combined_displacement_m=total_displacement,
                difference_m=total_displacement - halfspace_displacement,
            )
    report["current_case_mesh_levels"] = current_case_levels
    fine_total = current_case_displacements[
        f"radial_{CURRENT_CASE_MESH_LEVELS[-1]}"
    ]
    fine_halfspace = current_halfspace(current_pressure)
    correction = fine_total - fine_halfspace
    interpolator = RegularGridInterpolator(
        (current_y_m, current_x_m),
        correction,
        bounds_error=False,
        fill_value=None,
    )
    yy, xx = np.meshgrid(ehl_fields["y_m"], ehl_fields["x_m"], indexing="ij")
    correction_fine = interpolator(np.column_stack((yy.ravel(), xx.ravel()))).reshape(
        yy.shape
    )
    adjusted_film = ehl_fields["film_thickness_m"] + correction_fine
    center_index = (
        int(np.argmin(np.abs(ehl_fields["y_m"]))),
        int(np.argmin(np.abs(ehl_fields["x_m"]))),
    )
    center_correction = float(correction_fine[center_index])
    center_aligned_correction = correction_fine - center_correction
    center_aligned_film = (
        ehl_fields["film_thickness_m"] + center_aligned_correction
    )
    baseline_min_index = np.unravel_index(
        np.argmin(ehl_fields["film_thickness_m"]),
        ehl_fields["film_thickness_m"].shape,
    )
    raw_min_index = np.unravel_index(
        np.argmin(adjusted_film),
        adjusted_film.shape,
    )
    aligned_min_index = np.unravel_index(
        np.argmin(center_aligned_film),
        center_aligned_film.shape,
    )
    report["accepted_case_frozen_pressure_perturbation"] = {
        "interpretation": (
            "single-shot compliance perturbation on the accepted pressure; "
            "not a re-solved force-balanced EHL root. The center-aligned result "
            "removes only a spatially uniform displacement at x=y=0 to expose "
            "shape change; it is not an h0/load-closure solution"
        ),
        "baseline_h_min_m": float(np.min(ehl_fields["film_thickness_m"])),
        "baseline_h_min_location_xy_m": [
            float(ehl_fields["x_m"][baseline_min_index[1]]),
            float(ehl_fields["y_m"][baseline_min_index[0]]),
        ],
        "perturbed_h_min_m": float(np.min(adjusted_film)),
        "perturbed_h_min_location_xy_m": [
            float(ehl_fields["x_m"][raw_min_index[1]]),
            float(ehl_fields["y_m"][raw_min_index[0]]),
        ],
        "minimum_film_change_m": float(
            np.min(adjusted_film) - np.min(ehl_fields["film_thickness_m"])
        ),
        "center_aligned_h_min_m": float(np.min(center_aligned_film)),
        "center_aligned_h_min_location_xy_m": [
            float(ehl_fields["x_m"][aligned_min_index[1]]),
            float(ehl_fields["y_m"][aligned_min_index[0]]),
        ],
        "center_aligned_compliance_change_range_m": [
            float(np.min(center_aligned_correction)),
            float(np.max(center_aligned_correction)),
        ],
        "maximum_absolute_interpolated_compliance_change_m": float(
            np.max(np.abs(correction_fine))
        ),
        "center_film_change_m": center_correction,
        "film_remains_positive_in_frozen_pressure_perturbation": bool(
            np.min(adjusted_film) > 0
        ),
        "not_a_production_solver_result": True,
    }
    report["total_wall_seconds"] = time.perf_counter() - started
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ehl-fields", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.output_dir, args.ehl_fields)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
