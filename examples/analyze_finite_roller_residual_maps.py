"""Map saved finite-roller mass/JFO residuals without solving or evaluating Mx."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase
from ehl_solver.limited_system import LimitedLoadProbe
from ehl_solver.limited_transport import limited_fluxes
from ehl_solver.transport_candidate import donor_fluxes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ENDPOINTS = RESULTS / "finite_roller_moment_20261120_205804"
SAVED_RUNS = (
    ("zero_accepted", ENDPOINTS / "A_zero_moment_769x577", 0.0),
    ("positive_endpoint_accepted", ENDPOINTS / "B_positive_0p5_mrad_769x577", 0.0),
    ("negative_endpoint_accepted", ENDPOINTS / "C_negative_0p5_mrad_769x577", 0.0),
    (
        "half_moment_blend",
        RESULTS / "finite_roller_moment_blend_seed_20261121_033000"
        / "D_half_moment_769x577",
        0.0,
    ),
    (
        "half_moment_retry",
        RESULTS / "finite_roller_moment_midpoint_retry_20261120_221500"
        / "D_half_moment_retry_769x577",
        0.0,
    ),
    (
        "seventyfive_percent_continuation",
        RESULTS / "finite_roller_moment_continuation_20261120_223000"
        / "D_continuation_75pct_769x577",
        0.0,
    ),
    (
        "twelvepointfive_percent_target",
        RESULTS / "finite_roller_moment_path_20261216_111504"
        / "E_path_012.50pct_attempt_01_769x577",
        0.0,
    ),
    (
        "onepointfive_six_percent_target",
        RESULTS / "finite_roller_moment_path_20261216_112941"
        / "E_path_001.56pct_attempt_01_769x577",
        0.0,
    ),
    (
        "nested_prescribed_quarter_mrad",
        RESULTS / "finite_roller_nested_moment_20261216_1515"
        / "C_plus_000250urad_769x577",
        0.00025,
    ),
)
_CROSS = np.array([[False, True, False], [True, True, True], [False, True, False]])
_BANDS_CELLS = (1, 2, 4, 8)


def _read_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return np.array(archive["state"], dtype=np.float64, copy=True)


def _interface_distance(mask):
    edge = binary_dilation(mask, structure=_CROSS) != binary_erosion(
        mask, structure=_CROSS, border_value=0
    )
    return distance_transform_edt(~edge)


def _boundary_concentration(residual, distance):
    energy = residual**2
    total = float(energy.sum())
    area = residual.size
    result = {}
    for band in _BANDS_CELLS:
        cells = distance <= band
        area_fraction = float(np.count_nonzero(cells) / area)
        energy_fraction = float(energy[cells].sum() / max(total, 1e-300))
        result[str(band)] = {
            "area_fraction": area_fraction,
            "energy_fraction": energy_fraction,
            "energy_enrichment": energy_fraction / max(area_fraction, 1e-300),
        }
    count = max(1, int(np.ceil(0.01 * area)))
    top = np.argpartition(np.abs(residual).ravel(), -count)[-count:]
    result["top_one_percent"] = {
        "within_2_cells_fraction": float(
            np.count_nonzero(distance.ravel()[top] <= 2) / count
        ),
        "within_4_cells_fraction": float(
            np.count_nonzero(distance.ravel()[top] <= 4) / count
        ),
    }
    return result


def _saved_progress(directory):
    progress = {}
    heartbeat_counts = {}
    for path in directory.glob("*_report.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        for record in report.get("newton_history", ()):
            iteration = int(record["iteration"])
            values = {
                key: record[key]
                for key in (
                    "nonlinear_residual_l2",
                    "nonlinear_residual_linf",
                    "mass_residual_linf",
                    "complementarity_residual_linf",
                    "force_residual",
                    "accepted_alpha",
                    "merit",
                    "accepted_recovery",
                )
                if key in record
            }
            if "models" in record:
                models = record["models"]
                values["linear_model_attempts"] = len(models)
                values["gmres_iterations_sum"] = sum(
                    int(model.get("linear_iterations", 0))
                    for model in models
                )
            progress[iteration] = values
    for path in directory.glob("*_heartbeat.jsonl"):
        for line in path.open(encoding="utf-8"):
            event = json.loads(line)
            iteration = event.get("iteration")
            if iteration is None:
                continue
            iteration = int(iteration)
            values = progress.setdefault(iteration, {})
            if event.get("stage") in ("setup", "correction_complete"):
                for key in ("nonlinear_residual_l2", "nonlinear_residual_linf"):
                    if key in event:
                        values[key] = event[key]
            if event.get("stage") == "correction_complete":
                values["accepted_alpha"] = event.get("accepted_step_alpha")
                values["accepted_recovery"] = event.get("accepted_recovery")
            elif event.get("stage") == "linear_solve":
                counts = heartbeat_counts.setdefault(iteration, {})
                counts["linear_model_attempts"] = (
                    counts.get("linear_model_attempts", 0) + 1
                )
            elif event.get("stage") == "linear_validation":
                counts = heartbeat_counts.setdefault(iteration, {})
                counts["gmres_iterations_sum"] = (
                    counts.get("gmres_iterations_sum", 0)
                    + int(event.get("gmres_iterations", 0))
                )
    for iteration, counts in heartbeat_counts.items():
        values = progress.setdefault(iteration, {})
        for key, value in counts.items():
            values.setdefault(key, value)
    # Saved checkpoint i is the state at the start of Newton-history iteration i.
    return progress


def _map_state(
    label,
    checkpoint,
    state,
    fixed_tilt,
    moment_probe,
    prescribed_probe,
    saved_progress,
):
    if state.shape == (moment_probe.size,):
        probe = moment_probe
        working_state = state
        angle = float(state[-1] * moment_probe.angle_scale_rad)
    elif state.shape == (prescribed_probe.size,):
        probe = prescribed_probe
        working_state = state
        angle = float(fixed_tilt)
    elif state.shape == (moment_probe.size - 1,):
        probe = prescribed_probe
        working_state = state
        angle = float(fixed_tilt)
    else:
        raise ValueError(f"Unexpected state shape {state.shape} for {label}")

    pressure, theta, film = probe.fields(working_state)
    problem = probe.system.problem
    limited = limited_fluxes(
        problem.x_m,
        problem.y_m,
        film,
        pressure,
        theta,
        probe.case.fluid(),
        probe.case.entrainment_m_s,
    )
    if probe.transport_fraction < 1:
        donor = donor_fluxes(
            problem.x_m,
            problem.y_m,
            film,
            pressure,
            theta,
            probe.case.fluid(),
            probe.case.entrainment_m_s,
        )
        flux = (
            donor[0] + probe.transport_fraction * (limited[0] - donor[0]),
            limited[1],
        )
    else:
        flux = limited
    mass = probe.mass(flux).reshape(problem.shape[0] - 2, problem.shape[1] - 2)
    n = probe.n
    base = working_state[:-1] if probe.moment_control else working_state
    deficit = base[n : 2 * n].reshape(mass.shape)
    pressure_state = base[:n].reshape(mass.shape)
    jfo = np.minimum(pressure_state, deficit)
    support = pressure[1:-1, 1:-1] > 0.01 * float(pressure.max())
    full_film = pressure_state >= deficit
    support_distance = _interface_distance(support)
    cavitation_distance = _interface_distance(full_film)

    mass_energy = mass**2
    jfo_energy = jfo**2
    force_residual = float(
        (problem.load_n(pressure) - probe.case.load_n) / probe.case.load_n
    )
    known_squared = float(mass_energy.sum() + jfo_energy.sum() + force_residual**2)
    global_y, global_x = np.unravel_index(
        int(np.argmax(np.abs(mass))), mass.shape
    )
    top_count = min(5, mass.size)
    top_indices = np.argpartition(np.abs(mass).ravel(), -top_count)[-top_count:]
    top_indices = top_indices[np.argsort(-np.abs(mass).ravel()[top_indices])]
    top_cells = []
    for flat in top_indices:
        row, col = np.unravel_index(int(flat), mass.shape)
        top_cells.append(
            {
                "grid_index_ny_nx": [int(row + 1), int(col + 1)],
                "x_um": float(problem.x_m[col + 1] * 1e6),
                "y_um": float(problem.y_m[row + 1] * 1e6),
                "mass_residual": float(mass[row, col]),
                "pressure_mpa": float(pressure[row + 1, col + 1] / 1e6),
                "theta": float(theta[row + 1, col + 1]),
                "distance_to_support_edge_cells": float(support_distance[row, col]),
                "distance_to_cavitation_edge_cells": float(
                    cavitation_distance[row, col]
                ),
            }
        )
    top_jfo_indices = np.argpartition(np.abs(jfo).ravel(), -top_count)[-top_count:]
    top_jfo_indices = top_jfo_indices[
        np.argsort(-np.abs(jfo).ravel()[top_jfo_indices])
    ]
    top_jfo_cells = []
    for flat in top_jfo_indices:
        row, col = np.unravel_index(int(flat), jfo.shape)
        top_jfo_cells.append(
            {
                "grid_index_ny_nx": [int(row + 1), int(col + 1)],
                "x_um": float(problem.x_m[col + 1] * 1e6),
                "y_um": float(problem.y_m[row + 1] * 1e6),
                "jfo_residual": float(jfo[row, col]),
                "pressure_mpa": float(pressure[row + 1, col + 1] / 1e6),
                "theta": float(theta[row + 1, col + 1]),
                "distance_to_support_edge_cells": float(support_distance[row, col]),
                "distance_to_cavitation_edge_cells": float(
                    cavitation_distance[row, col]
                ),
            }
        )
    row_energy = mass_energy.sum(axis=1)
    col_energy = mass_energy.sum(axis=0)
    result = {
        "trajectory": label,
        "checkpoint": int(checkpoint),
        "alpha_mrad": angle * 1e3,
        "state_dimension": int(state.size),
        "mass_l2": float(np.linalg.norm(mass)),
        "mass_linf": float(np.max(np.abs(mass))),
        "jfo_l2": float(np.linalg.norm(jfo)),
        "jfo_linf": float(np.max(np.abs(jfo))),
        "force_residual": force_residual,
        "known_residual_l2_without_moment": float(np.sqrt(known_squared)),
        "mass_merit_share_without_moment": float(
            mass_energy.sum() / max(known_squared, 1e-300)
        ),
        "jfo_merit_share_without_moment": float(
            jfo_energy.sum() / max(known_squared, 1e-300)
        ),
        "pressure_support_fraction": float(np.mean(support)),
        "full_film_branch_fraction": float(np.mean(full_film)),
        "minimum_film_nm": float(film.min() * 1e9),
        "mass_energy_within_support_edge": _boundary_concentration(
            mass, support_distance
        ),
        "mass_energy_within_cavitation_edge": _boundary_concentration(
            mass, cavitation_distance
        ),
        "jfo_energy_within_support_edge": _boundary_concentration(
            jfo, support_distance
        ),
        "jfo_energy_within_cavitation_edge": _boundary_concentration(
            jfo, cavitation_distance
        ),
        "largest_mass_cell": {
            "x_um": float(problem.x_m[global_x + 1] * 1e6),
            "y_um": float(problem.y_m[global_y + 1] * 1e6),
            "support_edge_distance_cells": float(
                support_distance[global_y, global_x]
            ),
            "cavitation_edge_distance_cells": float(
                cavitation_distance[global_y, global_x]
            ),
        },
        "top_five_mass_cells": top_cells,
        "top_five_jfo_cells": top_jfo_cells,
        "mass_energy_peak_axial_row_fraction": float(
            row_energy.max() / max(float(row_energy.sum()), 1e-300)
        ),
        "mass_energy_peak_rolling_column_fraction": float(
            col_energy.max() / max(float(col_energy.sum()), 1e-300)
        ),
    }
    history = saved_progress.get(int(checkpoint))
    if history is not None:
        result["saved_newton_history"] = history.copy()
        saved_total = history.get("nonlinear_residual_l2")
        if saved_total is not None:
            total_squared = float(saved_total) ** 2
            extra_squared = total_squared - known_squared
            result["saved_aggregate_residual_l2"] = float(saved_total)
            result["saved_aggregate_merit"] = total_squared / (
                2 * (2 * n + 1 + int(probe.moment_control))
            )
            result["saved_residual_energy_unresolved_by_mass_jfo_force"] = (
                float(extra_squared)
            )
            extra_for_share = max(0.0, extra_squared)
            result["saved_full_merit_energy_shares"] = {
                "mass": float(mass_energy.sum() / total_squared),
                "jfo": float(jfo_energy.sum() / total_squared),
                "force": float(force_residual**2 / total_squared),
                "unresolved": float(extra_for_share / total_squared),
            }
            if total_squared > 0 and probe.moment_control:
                result["saved_unresolved_energy_share"] = float(
                    extra_for_share / total_squared
                )
    return result


def main():
    case = FiniteRollerEHLCase(
        nx=769,
        ny=577,
        axial_tilt_rad=0.0,
        maximum_physical_nodes=450000,
    )
    moment_probe = LimitedLoadProbe(
        case, transport_fraction=0.0, moment_target_n_m=0.0
    )
    prescribed_case = FiniteRollerEHLCase(
        nx=769,
        ny=577,
        axial_tilt_rad=0.00025,
        maximum_physical_nodes=450000,
    )
    prescribed_probe = LimitedLoadProbe(
        prescribed_case, transport_fraction=0.0
    )
    summaries = []
    for label, directory, fixed_tilt in SAVED_RUNS:
        saved_progress = _saved_progress(directory)
        for path in sorted(directory.glob("*_checkpoint_*.npz")):
            checkpoint = int(path.stem.rsplit("_", 1)[1])
            state = _read_state(path)
            if fixed_tilt and state.size != prescribed_probe.size:
                raise ValueError(f"Unexpected prescribed-tilt state in {path}")
            summaries.append(
                _map_state(
                    label,
                    checkpoint,
                    state,
                    fixed_tilt,
                    moment_probe,
                    prescribed_probe,
                    saved_progress,
                )
            )

    zero = _read_state(
        ENDPOINTS
        / "A_zero_moment_769x577"
        / "A_zero_moment_769x577_accepted_state.npz"
    )
    positive = _read_state(
        ENDPOINTS
        / "B_positive_0p5_mrad_769x577"
        / "B_positive_0p5_mrad_769x577_accepted_state.npz"
    )
    midpoint = 0.5 * (zero[:-1] + positive[:-1])
    summaries.append(
        _map_state(
            "endpoint_interpolation_seed",
            0,
            midpoint,
            0.00025,
            moment_probe,
            prescribed_probe,
            {},
        )
    )
    print(
        json.dumps(
            {
                "grid_order": "(ny,nx)",
                "grid_shape": [577, 769],
                "pressure_support_threshold": "1% of peak pressure",
                "cavitation_branch": "P >= D, with D=1-theta",
                "four_cell_band_area_fraction": {
                    "pressure_support": 0.03268748937135083,
                    "cavitation_branch": 0.02951079870755626,
                },
                "history_alignment": (
                    "Newton-history iteration i is paired with saved checkpoint i."
                ),
                "unresolved_merit_remainder": (
                    "Archived total residual L2 squared minus reconstructed mass, "
                    "JFO, and force squared norms; it is inferred, not a newly "
                    "evaluated moment residual."
                ),
                "moment_policy": (
                    "No checkpoint audit JSON is read and no checkpoint Mx "
                    "or moment residual is evaluated."
                ),
                "saved_state_spatial_residuals": summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
