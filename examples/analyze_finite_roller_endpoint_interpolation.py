"""Audit an unaccepted midpoint seed formed from accepted finite-roller roots."""

import json
from pathlib import Path

import numpy as np

from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase
from ehl_solver.limited_audit import audit_limited_state, limited_mass_audit
from ehl_solver.limited_system import LimitedLoadProbe

ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = ROOT / "results" / "finite_roller_moment_20261120_205804"
INTERRUPTED = (
    ROOT
    / "results"
    / "finite_roller_nested_moment_20261216_1515"
    / "C_plus_000250urad_769x577"
)


def _read_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return np.array(archive["state"], dtype=np.float64, copy=True)


def _accepted_endpoint(label, folder):
    report_path = ENDPOINTS / folder / f"{folder}_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "accepted_audited_root":
        raise ValueError(f"{label} endpoint is not an accepted audited root")
    return _read_state(ENDPOINTS / folder / f"{folder}_accepted_state.npz")


def main():
    zero = _accepted_endpoint("zero-tilt", "A_zero_moment_769x577")
    positive = _accepted_endpoint("positive-tilt", "B_positive_0p5_mrad_769x577")
    checkpoint = _read_state(
        INTERRUPTED / "C_plus_000250urad_769x577_checkpoint_014.npz"
    )
    if zero.shape != positive.shape or zero.size != 882_052:
        raise ValueError("Expected matching 769x577 bordered endpoint states")

    # State blocks are P=p/pH, D=1-theta, h0/Href, and alpha/(0.5 mrad).
    interpolated_alpha = 0.5 * (zero[-1] + positive[-1]) * 5e-4
    if not np.isclose(interpolated_alpha, 0.00025, rtol=0.0, atol=1e-15):
        raise ValueError("Endpoint angles do not interpolate to +0.25 mrad")
    midpoint = 0.5 * (zero[:-1] + positive[:-1])
    case = FiniteRollerEHLCase(
        nx=769,
        ny=577,
        axial_tilt_rad=0.00025,
        maximum_physical_nodes=450000,
    )
    probe = LimitedLoadProbe(case, transport_fraction=0.0)
    if checkpoint.shape != midpoint.shape:
        raise ValueError("Checkpoint state does not match prescribed-tilt state")

    results = {}
    for label, state in (
        ("zero_endpoint_seed", zero[:-1]),
        ("checkpoint_014_seed", checkpoint),
        ("endpoint_interpolation_seed", midpoint),
    ):
        pressure, theta, film = probe.fields(state)
        residual = probe.residual(state)
        mass_audit = limited_mass_audit(
            probe.system.problem,
            case.fluid(),
            case.entrainment_m_s,
            film,
            pressure,
            theta,
            transport_fraction=probe.transport_fraction,
        )
        n = probe.n
        result = {
            "strict_field_feasible": probe.feasible(state),
            "mass_residual_l2": float(np.linalg.norm(residual[:n])),
            "mass_residual_linf": float(np.max(np.abs(residual[:n]))),
            "complementarity_residual_linf": float(
                np.max(np.abs(residual[n : 2 * n]))
            ),
            "force_residual_relative": float(residual[2 * n]),
            "pressure_min_pa": float(pressure.min()),
            "pressure_max_pa": float(pressure.max()),
            "theta_min": float(theta.min()),
            "theta_max": float(theta.max()),
            "minimum_film_m": float(film.min()),
            "h0_m": probe.offset_m(state),
            "independent_mass_audit": mass_audit,
        }
        if label == "endpoint_interpolation_seed":
            result["independent_film_elasticity_audit"] = audit_limited_state(
                probe, state, direct=True
            )
        results[label] = result

    print(
        json.dumps(
            {
                "grid_order": "(ny,nx)",
                "grid_shape": [577, 769],
                "target_tilt_rad": case.axial_tilt_rad,
                "interpolated_endpoint_tilt_rad": float(interpolated_alpha),
                "transport_fraction": probe.transport_fraction,
                "initial_seed_diagnostics_only": results,
                "warning": (
                    "Unaccepted-state contact moments are diagnostics only, not "
                    "outer moment-function evaluations."
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
