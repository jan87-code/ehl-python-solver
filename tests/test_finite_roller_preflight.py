import json

import numpy as np
import pytest

from ehl_solver.device_krylov import gmres_workspace_estimate
from ehl_solver.elasticity import ElasticityOperator
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase
from ehl_solver.finite_roller_preflight import finite_roller_preflight
from examples import run_finite_roller_ehl


def finding(report, name):
    return next(item for item in report["findings"] if item["name"] == name)


@pytest.mark.parametrize("tilt", [0.0, 0.00025])
def test_qualified_small_cases_report_geometric_estimates_and_known_root(tilt):
    case = FiniteRollerEHLCase(axial_tilt_rad=tilt)
    report = finite_roller_preflight(case, available_memory_bytes=8 * 2**30)
    geometry, grid = report["geometry"], report["grid"]
    assert geometry["nominal_hertz_semi_axis_x_m"] == pytest.approx(0.00013376721960613904)
    assert geometry["negative_axial_nominal_clearance_m"] == pytest.approx(
        case.half_length_m - case.hertz.semi_axis_y_m
    )
    assert geometry["inlet_nominal_clearance_m"] == pytest.approx(
        case.domain_half_width_x_m - case.hertz.semi_axis_x_m
    )
    assert geometry["tilt_end_height_m"] == pytest.approx(
        case.half_length_m * np.tan(tilt)
    )
    y = np.linspace(-case.half_length_m, case.half_length_m, case.ny)
    crown = case.geometry().components[0].axial_profile_m(y)
    assert grid["max_crown_height_step_m"] == pytest.approx(np.max(np.abs(np.diff(crown))))
    assert finding(report, "numerical_envelope")["status"] == "pass"
    assert finding(report, "host_memory")["status"] == "warning"
    assert report["status"] == "warning"
    json.dumps(report, allow_nan=False)


def test_geometric_warnings_do_not_become_solve_blockers():
    case = FiniteRollerEHLCase(nx=5, ny=5, load_n=200.0)
    report = finite_roller_preflight(case, available_memory_bytes=8 * 2**30)
    assert report["geometry"]["negative_axial_nominal_clearance_m"] < 0
    assert finding(report, "nominal_boundaries")["status"] == "warning"
    assert finding(report, "nominal_grid_resolution")["status"] == "warning"
    assert finding(report, "crown_gradient_sampling")["status"] == "warning"
    assert finding(report, "numerical_envelope")["status"] == "warning"
    assert report["status"] == "warning"


def test_workspace_uses_solver_guards_and_rejects_small_budget():
    case = FiniteRollerEHLCase(nx=17, ny=33)
    report = finite_roller_preflight(case, workspace_limit_bytes=1024, available_memory_bytes=1)
    resources = report["resources"]
    operator = ElasticityOperator((case.ny, case.nx), 1e-5, 1e-5, case.contact_modulus_pa)
    assert resources["fft_workspace_estimate_bytes"] == operator.estimated_workspace_bytes
    assert resources["gmres_workspace_estimate_bytes"] == gmres_workspace_estimate(
        2 * (case.nx - 2) * (case.ny - 2) + 1, 60, 600
    )
    assert finding(report, "configured_workspace")["status"] == "blocker"
    assert report["status"] == "blocker"


def test_deferred_grid_memory_is_warning_not_a_peak_prediction():
    case = FiniteRollerEHLCase(
        nx=769, ny=577, axial_tilt_rad=0.00025, maximum_physical_nodes=450000
    )
    report = finite_roller_preflight(case, available_memory_bytes=28 * 2**30)
    resources = report["resources"]
    assert resources["gmres_workspace_estimate_bytes"] == 917_452_112
    assert resources["gmres_basis_payload_bytes"] == 430_440_888
    assert resources["target_grid_free_ram_planning_floor_bytes"] == 42 * 2**30
    assert resources["target_grid_free_commit_planning_floor_bytes"] == 60 * 2**30
    assert resources["available_commit_headroom_bytes"] is None
    assert "below" in finding(report, "host_memory")["reason"]
    assert finding(report, "numerical_envelope")["status"] == "warning"
    assert report["status"] == "warning"


def test_missing_memory_telemetry_is_explicit(monkeypatch):
    def unavailable():
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr(
        "ehl_solver.finite_roller_preflight.available_physical_memory_bytes", unavailable
    )
    report = finite_roller_preflight(FiniteRollerEHLCase())
    assert report["resources"]["available_physical_memory_bytes"] is None
    assert "telemetry unavailable" in finding(report, "host_memory")["reason"]
    assert report["status"] == "warning"


def test_runner_records_blocker_before_constructing_probe(tmp_path, monkeypatch):
    report = finite_roller_preflight(
        FiniteRollerEHLCase(), workspace_limit_bytes=1024, available_memory_bytes=1
    )
    monkeypatch.setattr(run_finite_roller_ehl, "finite_roller_preflight", lambda _: report)

    def no_probe(*_args, **_kwargs):
        raise AssertionError("solver was allocated despite workspace blocker")

    monkeypatch.setattr(run_finite_roller_ehl, "LimitedLoadProbe", no_probe)
    root, result = run_finite_roller_ehl.solve_case(tmp_path, "blocked", 65, 129, 0.0)
    assert root is None
    assert result["status"] == "setup_or_hybrid_failure"
    assert result["preflight"]["status"] == "blocker"
    saved = tmp_path / "blocked_65x129" / "blocked_65x129_preflight.json"
    assert json.loads(saved.read_text()) == report


def test_runner_does_not_block_advisory_warning(tmp_path, monkeypatch):
    called = []

    def probe(*_args, **_kwargs):
        called.append(True)
        raise RuntimeError("test stops before allocating a solver")

    monkeypatch.setattr(run_finite_roller_ehl, "LimitedLoadProbe", probe)
    root, report = run_finite_roller_ehl.solve_case(tmp_path, "advisory", 65, 129, 0.0)
    assert root is None
    assert called == [True]
    assert report["preflight"]["status"] == "warning"
    assert report["failure_reason"] == "RuntimeError: test stops before allocating a solver"
