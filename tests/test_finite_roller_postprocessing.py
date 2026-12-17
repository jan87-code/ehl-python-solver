import json

import matplotlib
import numpy as np
import pytest
from scipy.integrate import trapezoid

matplotlib.use("Agg")

from ehl_solver.finite_roller_ehl import (
    FiniteRollerEHLCase,
    finite_roller_hertz_seed,
    finite_roller_metrics,
)
from ehl_solver.finite_roller_reporting import add_finite_roller_engineering_outputs
from ehl_solver.limited_system import LimitedLoadProbe
from examples import postprocess_finite_roller_saved_states as postprocess
from examples.run_finite_roller_ehl import save_profiles


def test_comparison_writes_si_profiles_and_preserves_qualification(tmp_path, monkeypatch):
    case = FiniteRollerEHLCase(nx=17, ny=33)
    probe = LimitedLoadProbe(case, transport_fraction=0.0)
    state = finite_roller_hertz_seed(case)
    metrics, profiles = finite_roller_metrics(case, probe, state)
    metrics, profiles = add_finite_roller_engineering_outputs(
        metrics, profiles, probe.system.problem.x_m, probe.system.problem.y_m
    )
    reports = [tmp_path / "first.json", tmp_path / "second.json"]

    def qualified(path):
        complete = path.name == "first.json"
        qualification = {
            "status": (
                "independently_requalified_accepted_root"
                if complete else "independent_audit_passed_provenance_incomplete"
            ),
            "provenance_valid": complete,
            "reproducible_execution": complete,
        }
        return {
            "qualification": qualification,
            "independent_cpu_audit": metrics["audit"],
            "case_configuration": {"load_n": case.load_n},
            "coordinate_convention": {"length_unit": "m", "force_unit": "N"},
            "physical_validation": {"status": "not_established"},
            "engineering_metrics": metrics,
            "source_report_sha256": "a" * 64,
            "state_artifact": {"archive_sha256": "b" * 64},
        }, profiles

    monkeypatch.setattr(postprocess, "qualify_saved_state_with_profiles", qualified)
    output = tmp_path / "comparison"
    result = postprocess.postprocess_saved_states(reports, output)
    assert result["physical_validation"]["status"] == "not_established"
    assert result["cases"][1]["qualification"]["provenance_valid"] is False
    data = np.genfromtxt(
        output / result["cases"][0]["axial_load_profile"], delimiter=",", names=True
    )
    expected = trapezoid(profiles["pressure_pa"], x=profiles["rolling_x_m"], axis=1)
    np.testing.assert_allclose(data["axial_line_load_n_per_m"], expected)
    assert trapezoid(data["axial_line_load_n_per_m"], x=data["y_m"]) == pytest.approx(
        metrics["load_integrated_n"]
    )
    assert (output / result["axial_load_plot"]).is_file()
    assert (output / result["cases"][0]["standard_figure"]).is_file()
    saved = json.loads((output / result["cases"][1]["summary"]).read_text())
    assert saved["qualification"]["status"] == "independent_audit_passed_provenance_incomplete"
    assert saved["engineering_metrics"]["h_min_coordinates_m"] == metrics["h_min_coordinates_m"]
    with pytest.raises(FileExistsError):
        postprocess.postprocess_saved_states(reports, output)


def test_comparison_refuses_intermediate_state_before_creating_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        postprocess,
        "qualify_saved_state_with_profiles",
        lambda _path: (
            {"qualification": {"status": "intermediate_checkpoint_not_an_accepted_root"}},
            {},
        ),
    )
    output = tmp_path / "comparison"
    with pytest.raises(ValueError, match="not an independently audited root"):
        postprocess.postprocess_saved_states([tmp_path / "source.json"], output)
    assert not output.exists()


def test_comparison_rejects_repeated_or_unbounded_inputs(tmp_path):
    with pytest.raises(ValueError, match="one to eight distinct"):
        postprocess.postprocess_saved_states([tmp_path / "same"] * 2, tmp_path / "out")
    with pytest.raises(ValueError, match="one to eight distinct"):
        postprocess.postprocess_saved_states(
            [tmp_path / str(index) for index in range(9)], tmp_path / "out"
        )


def test_comparison_command_uses_headless_backend(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(postprocess.matplotlib, "use", calls.append)
    monkeypatch.setattr(
        postprocess,
        "postprocess_saved_states",
        lambda _reports, _output: {"cases": [{"qualification": {"reproducible_execution": True}}]},
    )
    assert postprocess.main(["--report", "case.json", "--output-dir", str(tmp_path)]) == 0
    assert calls == ["Agg"]


def test_runner_saves_matching_axial_load_profile(tmp_path):
    case = FiniteRollerEHLCase(nx=17, ny=33)
    probe = LimitedLoadProbe(case, transport_fraction=0.0)
    state = finite_roller_hertz_seed(case)
    metrics, profiles = finite_roller_metrics(case, probe, state)
    metrics, profiles = add_finite_roller_engineering_outputs(
        metrics, profiles, probe.system.problem.x_m, probe.system.problem.y_m
    )
    metrics.update(newton_corrections=0, runtime_seconds=0.0)
    outputs = save_profiles(
        tmp_path, "sample", case, probe, state, metrics, profiles, metrics["audit"]
    )
    data = np.genfromtxt(tmp_path / outputs["axial_load_profile"], delimiter=",", names=True)
    np.testing.assert_allclose(
        data["axial_line_load_n_per_m"], profiles["axial_line_load_n_per_m"]
    )
    assert (tmp_path / outputs["axial_load_plot"]).is_file()
