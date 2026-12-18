from pathlib import Path

import pytest

from ehl_solver import application
from ehl_solver.application import (
    ApplicationError,
    ApplicationProgress,
    ApplicationRunRequest,
    load_point_case,
    preflight_run,
    run_application,
)
from ehl_solver.property_load_newton import PropertyLoadNewtonError

ROOT = Path(__file__).parents[1]


def small_case():
    return load_point_case(ROOT / "cases" / "circular_50n.json")


def test_preflight_reports_resource_and_existing_output_blockers(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    request = ApplicationRunRequest(
        case=small_case(),
        output_directory=output,
        workspace_limit_bytes=1,
    )

    preflight = preflight_run(request)

    assert not preflight.ready
    assert preflight.schema_version == 1
    assert preflight.grid_nodes == 33 * 33
    assert preflight.fft_workspace_bytes > preflight.workspace_limit_bytes
    assert {
        check.name for check in preflight.checks if check.status == "blocker"
    } == {"fft_workspace", "output_directory"}
    with pytest.raises(ApplicationError, match="fft_workspace"):
        run_application(request)


def test_progress_callback_failure_is_reported_without_starting_run(tmp_path):
    output = tmp_path / "callback-failure"

    def fail_callback(_event: ApplicationProgress):
        raise RuntimeError("UI event channel unavailable")

    with pytest.raises(ApplicationError, match="UI event channel unavailable") as exc:
        run_application(
            ApplicationRunRequest(case=small_case(), output_directory=output),
            progress_callback=fail_callback,
        )

    assert exc.value.code == "progress_callback_failed"
    assert exc.value.phase == "progress"
    assert not output.exists()


def test_solver_rejection_is_a_result_not_an_accepted_root(tmp_path, monkeypatch):
    def fail_before_valid_root(*_args, **_kwargs):
        raise PropertyLoadNewtonError(
            "Newton failed before a valid root",
            history=[],
            last_root=None,
            diagnostics={"iteration": 0},
        )

    monkeypatch.setattr(application, "_solve_property_load_state", fail_before_valid_root)
    request = ApplicationRunRequest(
        case=small_case(),
        output_directory=tmp_path / "rejected",
        plots=False,
    )

    result = run_application(request)

    assert result.status == "rejected"
    assert not result.accepted
    assert result.solution_path is None
    assert result.independent_audit is None
    assert "Newton failed before a valid root" in result.report["failure_reason"]


def test_shared_workflow_runs_existing_50n_case_and_reports_acceptance(tmp_path):
    events = []
    request = ApplicationRunRequest(
        case=small_case(),
        output_directory=tmp_path / "50n",
        plots=False,
    )

    result = run_application(request, progress_callback=events.append)

    assert result.schema_version == 1
    assert result.accepted
    assert result.status == "accepted_numerical_root"
    assert result.preflight.ready
    assert result.independent_audit["numerically_accepted"]
    assert result.report_path.is_file()
    assert result.summary_path.is_file()
    assert result.solution_path is not None
    assert result.solution_path.is_file()
    assert events[0].phase == "preflight"
    assert events[0].status == "ready"
    assert events[0].iteration is None
    assert any(event.phase == "solver_iteration" for event in events)
    assert events[-1].phase == "finished"
    assert events[-1].status == result.status
    assert all(
        event.status == "running"
        for event in events
        if event.phase == "solver_iteration"
    )
