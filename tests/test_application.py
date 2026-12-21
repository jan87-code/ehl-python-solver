import json
from dataclasses import replace
from pathlib import Path

import numpy as np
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
from ehl_solver.results import load_results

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


def test_line_preflight_rejects_point_seeds_and_too_small_workspace(tmp_path):
    from ehl_solver.gui import _default_line_case

    request = ApplicationRunRequest(
        case=_default_line_case(), output_directory=tmp_path / "line",
        seed_directory=tmp_path / "point-seed", workspace_limit_bytes=1,
        maximum_iterations=100,
    )
    preflight = preflight_run(request)
    assert not preflight.ready
    assert preflight.grid_nodes == 65
    assert {check.name for check in preflight.checks if check.status == "blocker"} == {
        "fft_workspace", "seed_artifacts"
    }


def test_backend_preflight_fallback_explicit_failure_and_unsupported_point(tmp_path, monkeypatch):
    from ehl_solver import application_backend
    from ehl_solver.gui import _default_line_case

    def unavailable():
        raise RuntimeError("no compatible CUDA device")

    monkeypatch.setattr(application_backend, "_cuda_resources", unavailable)
    line = _default_line_case()
    automatic = preflight_run(ApplicationRunRequest(line, tmp_path / "auto", backend="auto"))
    assert automatic.ready
    assert automatic.backend.selected == "cpu"
    assert automatic.backend.status == "warning"
    assert "no compatible CUDA device" in automatic.backend.detail
    explicit = preflight_run(ApplicationRunRequest(line, tmp_path / "cuda", backend="cuda"))
    assert not explicit.ready
    assert explicit.backend.status == "blocker"
    assert explicit.backend.selected == "unavailable"
    assert not preflight_run(
        ApplicationRunRequest(small_case(), tmp_path / "point", backend="cuda")
    ).ready
    point_auto = preflight_run(
        ApplicationRunRequest(small_case(), tmp_path / "point-auto", backend="auto")
    )
    assert point_auto.ready and point_auto.backend.selected == "cpu"
    with pytest.raises(ValueError, match="backend"):
        ApplicationRunRequest(line, tmp_path / "invalid", backend="rocm")


def test_backend_preflight_rejects_insufficient_gpu_memory(tmp_path, monkeypatch):
    from ehl_solver import application_backend
    from ehl_solver.gui import _default_line_case

    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 1}
    )
    request = ApplicationRunRequest(_default_line_case(), tmp_path / "cuda", backend="cuda")
    preflight = preflight_run(request)
    assert not preflight.ready
    assert "exceeds half" in preflight.backend.detail
    fallback = preflight_run(
        ApplicationRunRequest(_default_line_case(), tmp_path / "auto", backend="auto")
    )
    assert fallback.ready and fallback.backend.selected == "cpu"
    assert fallback.backend.resources["gpu_memory_free_bytes"] == 1
    with pytest.raises(ApplicationError, match="CUDA preflight"):
        run_application(request)


def test_point_cuda_preflight_limits_transport_and_workspace(tmp_path, monkeypatch):
    from ehl_solver import application_backend

    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 2**30}
    )
    donor = preflight_run(ApplicationRunRequest(small_case(), tmp_path / "donor", backend="cuda"))
    assert donor.ready and donor.backend.selected == "cuda"
    assert donor.backend.resources["gpu_workspace_estimate_bytes"] > donor.fft_workspace_bytes
    arithmetic = replace(small_case(), transport="arithmetic")
    explicit = preflight_run(ApplicationRunRequest(arithmetic, tmp_path / "bad", backend="cuda"))
    assert not explicit.ready and "donor" in explicit.backend.detail
    automatic = preflight_run(
        ApplicationRunRequest(arithmetic, tmp_path / "fallback", backend="auto")
    )
    assert automatic.ready and automatic.backend.selected == "cpu"
    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 1}
    )
    assert not preflight_run(
        ApplicationRunRequest(small_case(), tmp_path / "oom", backend="cuda")
    ).ready
    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 2**30}
    )
    limited = preflight_run(
        ApplicationRunRequest(small_case(), tmp_path / "limited", backend="cuda",
                              workspace_limit_bytes=donor.fft_workspace_bytes)
    )
    assert not limited.ready
    assert any(check.name == "gmres_workspace" and check.status == "blocker"
               for check in limited.checks)


@pytest.mark.parametrize("recovery", [False, True])
def test_point_hybrid_donor_model_matches_application_active_ties_and_recovery(recovery):
    from ehl_solver.limited_system import LimitedLoadLinearization
    from ehl_solver.prototype import hertz_guess

    case = small_case()
    system = case.system()
    state, _ = hertz_guess(case, system)
    state[0] = state[system.n] = 0.0
    active = system.full(state).copy()
    if recovery:
        active[0] = not active[0]
        positive = np.flatnonzero(state[:system.n] > 1e-6)[0]
        active[positive] = not active[positive]
    view = system.correction_view(state, active) if recovery else system
    model = LimitedLoadLinearization(
        case, state, np.zeros_like(state), preconditioner="local",
        active_full=active, transport_fraction=0.0,
    )
    direction = np.random.default_rng(42).normal(size=state.size) * 1e-4
    np.testing.assert_allclose(view.residual(state), model.residual(state), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        view.jacobian_vector(state, direction), model.jacobian_vector(state, direction),
        atol=1e-12, rtol=1e-11,
    )


def test_point_cuda_rejects_incorrect_complete_correction(monkeypatch):
    from types import SimpleNamespace

    from ehl_solver import point_cuda
    from ehl_solver.cavitating_newton import CavitatingLinearError
    from ehl_solver.prototype import hertz_guess

    class BadHybrid:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, _model, state, **_kwargs):
            return SimpleNamespace(direction=np.zeros_like(state), timings={})

    monkeypatch.setattr(point_cuda, "HybridJFOCorrectionSolver", BadHybrid)
    case = small_case()
    system = case.system()
    state, _ = hertz_guess(case, system)
    adapter = point_cuda.PointCudaCorrection(case, workspace_limit_bytes=2**30)
    with pytest.raises(CavitatingLinearError, match="application CPU true-residual gate"):
        adapter(system, state)


@pytest.mark.parametrize("failure", ["out_of_memory", "device_failure"])
def test_point_cuda_runtime_failure_is_operational_error(monkeypatch, failure):
    torch = pytest.importorskip("torch")
    from ehl_solver import point_cuda
    from ehl_solver.prototype import hertz_guess

    class FailedHybrid:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, _model, _state, **_kwargs):
            if failure == "out_of_memory":
                raise torch.cuda.OutOfMemoryError("synthetic out of memory")
            raise RuntimeError("synthetic CUDA device failure")

    monkeypatch.setattr(point_cuda, "HybridJFOCorrectionSolver", FailedHybrid)
    case = small_case()
    system = case.system()
    state, _ = hertz_guess(case, system)
    adapter = point_cuda.PointCudaCorrection(case, workspace_limit_bytes=2**30)
    with pytest.raises(point_cuda.PointCudaExecutionError, match="CUDA correction failed"):
        adapter(system, state)


@pytest.mark.parametrize(
    "cuda_version, hip_version", [(None, None), (None, "6.0"), ("12.8", "6.0")]
)
def test_backend_preflight_rejects_non_nvidia_torch(
    tmp_path, monkeypatch, cuda_version, hip_version
):
    import sys
    from types import SimpleNamespace

    from ehl_solver.gui import _default_line_case

    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(version=SimpleNamespace(cuda=cuda_version, hip=hip_version)),
    )
    preflight = preflight_run(
        ApplicationRunRequest(_default_line_case(), tmp_path / "cuda", backend="cuda")
    )
    assert not preflight.ready
    assert "NVIDIA CUDA build" in preflight.backend.detail


def test_gpu_allocation_failure_is_not_a_numerical_rejection(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from ehl_solver import line_application
    from ehl_solver.gui import _default_line_case
    from ehl_solver.line_ehl import LineEHLConvergenceError, LineEHLLoadConvergenceError

    def fail_solve(*args, **kwargs):
        try:
            try:
                raise torch.cuda.OutOfMemoryError("synthetic CUDA allocation failure")
            except torch.cuda.OutOfMemoryError as exc:
                raise LineEHLConvergenceError("coupling failure", [], None) from exc
        except LineEHLConvergenceError as exc:
            raise LineEHLLoadConvergenceError("load failure", [], None) from exc

    monkeypatch.setattr(line_application, "solve_line_ehl_at_load", fail_solve)
    with pytest.raises(ApplicationError, match="CUDA allocation failed") as error:
        run_application(
            ApplicationRunRequest(_default_line_case(), tmp_path / "oom", maximum_iterations=100)
        )
    assert error.value.code == "execution_failed"
    assert json.loads((tmp_path / "oom" / "summary.json").read_text())["status"] == "running"


def test_preflight_warns_for_explicit_higher_node_budget(tmp_path):
    case = replace(small_case(), ny=151, nx=151, maximum_physical_nodes=30000)
    preflight = preflight_run(ApplicationRunRequest(case, tmp_path / "run"))

    check = next(c for c in preflight.checks if c.name == "physical_node_budget")
    assert preflight.ready
    assert check.status == "warning"
    assert "22801" in check.detail
    assert "30000" in check.detail
    assert "20000" in check.detail

    limited = preflight_run(
        ApplicationRunRequest(case, tmp_path / "limited", workspace_limit_bytes=1)
    )
    assert not limited.ready
    assert any(c.name == "fft_workspace" and c.status == "blocker" for c in limited.checks)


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


def test_line_progress_failure_is_not_reported_as_numerical_rejection(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ehl_solver import line_application
    from ehl_solver.gui import _default_line_case

    iteration = SimpleNamespace(
        compliance_factor=1.0, iteration=1, mass_maximum=0.1,
        film_defect_scaled=0.1, pressure_update_relative=0.1,
    )

    def fake_solve(*args, coupling_options, **kwargs):
        try:
            coupling_options["iteration_observer"](1e-7, iteration)
        except (RuntimeError, ValueError):
            pytest.fail("observer failure was mistaken for a root-finding failure")

    def fail_on_iteration(event):
        if event.diagnostic and event.diagnostic["stage"] == "line_coupling_iteration":
            raise RuntimeError("event transport failed")

    monkeypatch.setattr(line_application, "solve_line_ehl_at_load", fake_solve)
    with pytest.raises(ApplicationError, match="event transport failed") as error:
        run_application(
            ApplicationRunRequest(_default_line_case(), tmp_path / "line", maximum_iterations=100),
            progress_callback=fail_on_iteration,
        )
    assert error.value.code == "progress_callback_failed"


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

    result = run_application(request, progress_callback=lambda _event: None)

    assert result.status == "rejected"
    assert not result.accepted
    assert result.solution_path is None
    assert result.independent_audit is None
    assert "Newton failed before a valid root" in result.report["failure_reason"]
    saved = load_results(request.output_directory)
    assert saved.classification != "accepted_root"
    assert saved.diagnostic_history[-1]["heartbeat_status"] == "rejected"


def test_shared_workflow_selects_noninteractive_plot_backend(tmp_path, monkeypatch):
    backend_calls = []
    run_calls = []
    case = small_case()
    output_directory = tmp_path / "headless"
    monkeypatch.setattr(
        "matplotlib.use",
        lambda backend, force=False: backend_calls.append((backend, force)),
    )

    def reject_run(run_case, run_output, **kwargs):
        run_calls.append((run_case, run_output, kwargs))
        return {"status": "rejected", "iterations": []}

    monkeypatch.setattr(application, "run_case", reject_run)

    result = run_application(
        ApplicationRunRequest(
            case=case,
            output_directory=output_directory,
            plots=False,
        )
    )

    assert result.status == "rejected"
    assert backend_calls == [("Agg", True)]
    assert run_calls[0][0] is case
    assert run_calls[0][1] == output_directory


def test_cooperative_cancellation_at_observer_keeps_checkpoint_unaccepted(tmp_path):
    checks = 0

    def cancel_after_initial_state():
        nonlocal checks
        checks += 1
        return checks >= 2

    output = tmp_path / "cancelled"
    events = []
    result = run_application(
        ApplicationRunRequest(case=small_case(), output_directory=output, plots=False),
        cancellation_requested=cancel_after_initial_state,
        progress_callback=events.append,
    )

    assert result.status == "cancelled"
    assert not result.accepted
    assert result.solution_path is None
    assert result.report["cancellation"]["safe_boundary"] == "newton_state_observer"
    assert result.report["cancellation"]["last_checkpoint_iteration"] == 0
    assert (output / "state_000.npz").is_file()
    assert json.loads(result.summary_path.read_text())["status"] == "cancelled"
    saved = load_results(output)
    assert saved.classification == "cancelled_run"
    assert saved.archive_role == "incomplete_checkpoint"
    assert saved.diagnostic_history_status == "complete"
    assert saved.diagnostic_history[-1]["heartbeat_status"] == "cancelled"
    from ehl_solver.gui import _saved_diagnostic_samples

    assert _saved_diagnostic_samples(saved.report)[0][0] == 0
    with pytest.raises(ValueError, match="accepted numerical root"):
        application.load_run(output)


def test_accepted_root_is_committed_before_run_summary_postprocessing(tmp_path, monkeypatch):
    output = tmp_path / "postprocessing-failure"

    def fail_summary(*_args, **_kwargs):
        raise OSError("summary writer interrupted")

    monkeypatch.setattr(application, "write_run_summary", fail_summary)
    with pytest.raises(OSError, match="summary writer interrupted"):
        application.run_case(small_case(), output, plots=False)

    saved_report = json.loads((output / "summary.json").read_text())
    assert saved_report["status"] == "accepted_numerical_root"
    assert saved_report["independent_audit"]["numerically_accepted"]
    case, root, _ = application.load_run(output)
    assert application.audit_root(case, root)["numerically_accepted"]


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
    saved = load_results(request.output_directory)
    assert saved.classification == "accepted_root"
    assert saved.diagnostic_history_status == "complete"
    records = saved.diagnostic_history
    assert records[0]["stage"] == "run_start"
    assert records[-1]["stage"] == "run_end"
    assert any(r["stage"] == "correction_start" and r["nonlinear_residual_l2"] > 0 for r in records)
    assert any(r["stage"] == "line_search_trial" for r in records)
    assert any(
        r["stage"] == "gmres_true_residual"
        and r["gmres_true_residual_status"] == "current"
        and r["gmres_true_residual_rhs_kind"] == r["gmres_rhs_kind"]
        for r in records
    )
    live = [event.diagnostic for event in events if event.phase == "solver_diagnostic"]
    assert [r["sequence"] for r in live] == sorted({r["sequence"] for r in live})
    assert saved.pressure_pa.shape == (result.case.ny, result.case.nx)
    assert "field_derived" in saved.engineering_metrics
    assert events[0].phase == "preflight"
    assert events[0].status == "ready"
    assert events[0].backend.selected == "cpu"
    assert events[0].iteration is None
    assert any(event.phase == "solver_iteration" for event in events)
    states = [event for event in events if event.phase == "solver_iteration"]
    for event, saved_state in zip(states, result.report["iterations"], strict=True):
        assert event.mass_audit["relative_local_balance"] == (
            saved_state["audit"]["relative_local_balance"]
        )
        assert event.relative_force_error == pytest.approx(
            abs(saved_state["load_n"] / result.case.load_n - 1)
        )
        assert event.elapsed_seconds >= 0
    assert events[-1].phase == "finished"
    assert events[-1].status == result.status
    assert all(
        event.status == "running"
        for event in events
        if event.phase == "solver_iteration"
    )
    uninstrumented = run_application(
        ApplicationRunRequest(
            case=small_case(), output_directory=tmp_path / "reference", plots=False
        )
    )
    reference = load_results(uninstrumented.output_directory)
    assert uninstrumented.accepted
    np.testing.assert_array_equal(saved.pressure_pa, reference.pressure_pa)
    np.testing.assert_array_equal(saved.film_m, reference.film_m)
