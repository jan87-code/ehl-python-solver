import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from ehl_solver.application import (
    ApplicationRunRequest,
    digest,
    load_point_case,
    run_case,
)
from ehl_solver.application_worker import ApplicationWorker
from ehl_solver.results import load_results


def small_case():
    return load_point_case(Path(__file__).parents[1] / "cases" / "circular_50n.json")


def receive_terminal(worker, timeout=30):
    events = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = worker.poll_event(timeout=0.1)
        if event is None:
            continue
        events.append(event)
        if event.kind in {"completed", "cancelled", "error", "interrupted"}:
            return events, event
    raise AssertionError("worker did not produce a terminal event")


class FakeProcess:
    def __init__(self, *, alive, exitcode=None):
        self.alive = alive
        self.exitcode = exitcode
        self.terminated = False
        self.killed = False
        self.join_timeouts = []

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.alive = False

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        return None

    def close(self):
        return None


def test_spawn_worker_completes_and_cleans_up(tmp_path):
    output = tmp_path / "accepted"
    case = replace(small_case(), maximum_physical_nodes=30000)
    worker = ApplicationWorker(
        ApplicationRunRequest(case=case, output_directory=output, plots=False)
    )
    worker.start()
    try:
        events, terminal = receive_terminal(worker)
    finally:
        worker.close()

    assert terminal.kind == "completed"
    assert terminal.result is not None
    assert terminal.result.accepted
    assert terminal.result.independent_audit["numerically_accepted"]
    assert terminal.result.case.maximum_physical_nodes == 30000
    assert json.loads((output / "case.json").read_text())["maximum_physical_nodes"] == 30000
    assert any(check.status == "warning" for check in terminal.result.preflight.checks)
    assert any(event.kind == "progress" for event in events)
    assert not worker.is_alive


def test_spawn_worker_cooperatively_cancels_without_promoting_checkpoint(tmp_path):
    output = tmp_path / "cancelled"
    worker = ApplicationWorker(
        ApplicationRunRequest(case=small_case(), output_directory=output, plots=False),
        cancellation_grace_seconds=10,
    )
    worker.start()
    try:
        worker.request_cancel()
        events, terminal = receive_terminal(worker)
    finally:
        worker.close()

    assert terminal.kind == "cancelled"
    assert terminal.result is not None
    assert not terminal.result.accepted
    assert terminal.result.status == "cancelled"
    assert terminal.result.solution_path is None
    assert not (output / "solution.npz").exists()
    assert not worker.is_alive
    assert any(event.kind == "progress" for event in events)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_line_worker_cancels_at_a_coupling_boundary(tmp_path, backend):
    from ehl_solver.gui import _default_line_case

    if backend == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or torch.version.cuda is None:
            pytest.skip("NVIDIA CUDA is unavailable")
    output = tmp_path / "line-cancelled"
    worker = ApplicationWorker(
        ApplicationRunRequest(
            case=_default_line_case(), output_directory=output, maximum_iterations=100,
            backend=backend,
        ),
        cancellation_grace_seconds=20,
    )
    worker.start()
    try:
        deadline = time.monotonic() + 30
        saw_coupling = False
        while time.monotonic() < deadline:
            event = worker.poll_event(timeout=0.1)
            if event and event.progress and event.progress.diagnostic:
                if event.progress.diagnostic["stage"] == "line_coupling_iteration":
                    saw_coupling = True
                    worker.request_cancel()
                    break
        assert saw_coupling
        _, terminal = receive_terminal(worker, timeout=30)
    finally:
        worker.close()

    assert terminal.kind == "cancelled"
    assert terminal.result.status == "cancelled"
    assert not terminal.result.accepted
    result = load_results(output)
    assert result.classification == "cancelled_run"
    assert result.diagnostic_history_status == "complete"
    assert result.report["runtime"]["backend"]["selected"] == backend
    assert not (output / "solution.npz").exists()


def test_worker_gpu_allocation_failure_is_interrupted(tmp_path, monkeypatch):
    import queue
    import threading

    torch = pytest.importorskip("torch")
    from ehl_solver import application_backend, line_application
    from ehl_solver.application_worker import _worker_entry
    from ehl_solver.gui import _default_line_case
    from ehl_solver.line_ehl import LineEHLConvergenceError, LineEHLLoadConvergenceError

    def fail_solve(*args, **kwargs):
        try:
            try:
                raise torch.cuda.OutOfMemoryError("synthetic GPU out of memory")
            except torch.cuda.OutOfMemoryError as exc:
                raise LineEHLConvergenceError("coupling failure", [], None) from exc
        except LineEHLConvergenceError as exc:
            raise LineEHLLoadConvergenceError("load failure", [], None) from exc

    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 2**30}
    )
    monkeypatch.setattr(line_application, "make_backend", lambda *args: object())
    monkeypatch.setattr(line_application, "solve_line_ehl_at_load", fail_solve)
    output = tmp_path / "gpu-oom"
    request = ApplicationRunRequest(
        _default_line_case(), output, maximum_iterations=100, backend="cuda"
    )
    events = queue.Queue()
    _worker_entry(request, threading.Event(), events)
    messages = []
    while not events.empty():
        messages.append(events.get())
    assert messages[-1].kind == "error"
    assert messages[-1].error.code == "execution_failed"
    assert "CUDA allocation failed" in messages[-1].error.message
    saved = load_results(output)
    assert saved.classification == "interrupted_run"
    assert saved.diagnostic_history_status == "interrupted"
    assert saved.report["runtime"]["backend"]["selected"] == "cuda"
    assert not (output / "solution.npz").exists()


def test_point_worker_gpu_failure_is_interrupted_not_rejected(tmp_path, monkeypatch):
    import queue
    import threading

    from ehl_solver import application, application_backend
    from ehl_solver.application_worker import _worker_entry
    from ehl_solver.point_cuda import PointCudaExecutionError

    monkeypatch.setattr(
        application_backend, "_cuda_resources", lambda: {"gpu_memory_free_bytes": 2**30}
    )

    def fail_cuda(*_args, **_kwargs):
        raise PointCudaExecutionError("CUDA allocation failed: synthetic out of memory")

    monkeypatch.setattr(application, "PointCudaCorrection", fail_cuda)
    output = tmp_path / "point-gpu-oom"
    request = ApplicationRunRequest(small_case(), output, backend="cuda")
    events = queue.Queue()
    _worker_entry(request, threading.Event(), events)
    messages = []
    while not events.empty():
        messages.append(events.get())
    assert messages[-1].kind == "error"
    assert messages[-1].error.code == "execution_failed"
    assert "CUDA allocation failed" in messages[-1].error.message
    saved = load_results(output)
    assert saved.classification == "interrupted_run"
    assert saved.report["runtime"]["backend"]["selected"] == "cuda"
    assert not (output / "solution.npz").exists()


def test_cuda_point_worker_cancels_without_promoting_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("NVIDIA CUDA is unavailable")
    output = tmp_path / "point-cuda-cancelled"
    worker = ApplicationWorker(
        ApplicationRunRequest(small_case(), output, backend="cuda", plots=False),
        cancellation_grace_seconds=20,
    )
    worker.start()
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            event = worker.poll_event(timeout=0.1)
            if event and event.progress and event.progress.phase == "solver_iteration":
                worker.request_cancel()
                break
        else:
            pytest.fail("worker did not report a Newton state")
        _, terminal = receive_terminal(worker, timeout=60)
    finally:
        worker.close()
    assert terminal.kind == "cancelled"
    assert not terminal.result.accepted
    assert load_results(output).classification == "cancelled_run"
    assert not (output / "solution.npz").exists()


def test_spawn_worker_reports_preflight_failure_and_cleans_up(tmp_path):
    worker = ApplicationWorker(
        ApplicationRunRequest(
            case=small_case(),
            output_directory=tmp_path / "invalid",
            maximum_iterations=101,
        )
    )
    worker.start()
    try:
        _, terminal = receive_terminal(worker)
    finally:
        worker.close()

    assert terminal.kind == "error"
    assert terminal.error is not None
    assert terminal.error.code == "preflight_blocked"
    assert not worker.is_alive


def test_cancel_fallback_terminates_then_kills_unresponsive_process(tmp_path):
    worker = ApplicationWorker(
        ApplicationRunRequest(case=small_case(), output_directory=tmp_path / "fallback"),
        termination_grace_seconds=0,
        kill_grace_seconds=0,
    )
    process = FakeProcess(alive=True)
    worker._process = process
    try:
        worker._terminate_with_fallback()
        assert process.terminated
        assert process.killed
    finally:
        worker.close()


def test_unresponsive_spawned_process_is_stopped_after_cancel_deadline(tmp_path):
    worker = ApplicationWorker(
        ApplicationRunRequest(case=small_case(), output_directory=tmp_path / "hang"),
        cancellation_grace_seconds=0.1,
        termination_grace_seconds=0.2,
        kill_grace_seconds=0.2,
    )
    worker._process = worker._context.Process(target=time.sleep, args=(30,))
    worker.start()
    try:
        worker.request_cancel()
        _, terminal = receive_terminal(worker, timeout=5)
    finally:
        worker.close()

    assert terminal.kind == "interrupted"
    assert terminal.error is not None
    assert terminal.error.code == "worker_terminated"
    assert not worker.is_alive


def test_forced_worker_termination_marks_checkpoints_interrupted(tmp_path):
    case = small_case()
    output = tmp_path / "partial"
    worker = ApplicationWorker(
        ApplicationRunRequest(case=case, output_directory=output),
        cancellation_grace_seconds=0,
        termination_grace_seconds=0,
        kill_grace_seconds=0,
    )
    output.mkdir()
    (output / "state_000.npz").write_bytes(b"checkpoint only")
    (output / "summary.json").write_text(
        json.dumps({"status": "running", "case": asdict(case), "iterations": []})
    )
    (output / "diagnostics.jsonl").write_bytes(
        b'{"sequence":1,"stage":"run_start"}\n{"sequence":2'
    )
    worker._process = FakeProcess(alive=True)
    worker._started = True
    try:
        worker.cancel()
        _, terminal = receive_terminal(worker)
    finally:
        worker.close()

    report = json.loads((output / "summary.json").read_text())
    assert terminal.kind == "interrupted"
    assert report["status"] == "interrupted"
    assert "state_sha256" not in report
    assert not (output / "solution.npz").exists()
    assert "checkpoints, not accepted roots" in (output / "report.md").read_text()
    result = load_results(output)
    assert result.classification == "interrupted_run"
    assert result.archive_role is None
    assert result.diagnostic_history_status == "truncated"
    assert result.diagnostic_history[0]["stage"] == "run_start"


def test_worker_recovers_final_cancelled_report_when_event_is_lost(tmp_path):
    case = small_case()
    output = tmp_path / "cancelled-before-exit"
    worker = ApplicationWorker(
        ApplicationRunRequest(case=case, output_directory=output)
    )
    output.mkdir()
    (output / "summary.json").write_text(
        json.dumps(
            {
                "status": "cancelled",
                "case": asdict(case),
                "failure_reason": "cancelled at a safe boundary",
                "cancellation": {"safe_boundary": "newton_state_observer"},
            }
        )
    )
    worker._process = FakeProcess(alive=False, exitcode=1)
    worker._started = True
    worker.request_cancel()
    try:
        terminal = worker.poll_event(timeout=0)
    finally:
        worker.close()

    assert terminal is not None
    assert terminal.kind == "cancelled"
    assert terminal.result is not None
    assert not terminal.result.accepted
    assert terminal.result.status == "cancelled"
    assert json.loads((output / "summary.json").read_text())["status"] == "cancelled"


def test_worker_recovers_and_preserves_a_valid_accepted_root(tmp_path):
    case = small_case()
    output = tmp_path / "accepted-before-exit"
    worker = ApplicationWorker(
        ApplicationRunRequest(case=case, output_directory=output, plots=False)
    )
    report = run_case(case, output, plots=False)
    assert report["status"] == "accepted_numerical_root"
    worker._process = FakeProcess(alive=False, exitcode=1)
    worker._started = True
    try:
        terminal = worker.poll_event(timeout=0)
    finally:
        worker.close()

    assert terminal is not None
    assert terminal.kind == "completed"
    assert terminal.result is not None
    assert terminal.result.accepted
    assert terminal.result.independent_audit["numerically_accepted"]
    assert (
        terminal.result.report["worker_recovery"]["status"]
        == "accepted_root_requalified_after_worker_exit"
    )
    assert terminal.result.report_path.is_file()


def test_worker_requalifies_solution_saved_before_summary_commit(tmp_path):
    case = small_case()
    output = tmp_path / "accepted-before-summary-commit"
    worker = ApplicationWorker(
        ApplicationRunRequest(case=case, output_directory=output, plots=False)
    )
    report = run_case(case, output, plots=False)
    assert report["status"] == "accepted_numerical_root"
    report["status"] = "running"
    for field in (
        "state_sha256",
        "independent_audit",
        "history",
        "history_audit",
        "run_summary_figure",
    ):
        report.pop(field, None)
    (output / "summary.json").write_text(json.dumps(report))
    worker._process = FakeProcess(alive=False, exitcode=1)
    worker._started = True
    try:
        terminal = worker.poll_event(timeout=0)
    finally:
        worker.close()

    assert terminal is not None
    assert terminal.kind == "completed"
    assert terminal.result is not None
    assert terminal.result.accepted
    assert (
        terminal.result.report["worker_recovery"]["status"]
        == "accepted_root_requalified_from_solution_archive"
    )
    assert not terminal.result.report["worker_recovery"]["history_audit_available"]
    assert terminal.result.report["state_sha256"] == digest(output / "solution.npz")
