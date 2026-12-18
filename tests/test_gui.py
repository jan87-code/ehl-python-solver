import hashlib
import json
import threading
import time

import numpy as np
import pytest

from ehl_solver.application_worker import ApplicationWorkerError, ApplicationWorkerEvent
from ehl_solver.gui import (
    GuiDependencyError,
    GuiWorkflow,
    build_point_case,
    create_main_window,
    describe_saved_result,
    describe_worker_event,
    main,
)
from ehl_solver.prototype import PointContactCase


class FakeWorker:
    def __init__(self, request, events=()):
        self.request = request
        self.events = list(events)
        self.started = False
        self.cancel_requested = False
        self.is_alive = False

    def start(self):
        self.started = True
        self.is_alive = True

    def request_cancel(self):
        self.cancel_requested = True

    def poll_event(self, timeout=0.0):
        if self.events:
            event = self.events.pop(0)
            if event.kind in {"completed", "cancelled", "error", "interrupted"}:
                self.is_alive = False
            return event
        time.sleep(timeout)
        return None

    def close(self):
        self.is_alive = False


class CancellableFakeWorker(FakeWorker):
    def __init__(self, request):
        super().__init__(request)
        self._cancel = threading.Event()

    def request_cancel(self):
        super().request_cancel()
        self._cancel.set()

    def poll_event(self, timeout=0.0):
        if self._cancel.wait(timeout):
            self.is_alive = False
            return ApplicationWorkerEvent(
                "cancelled",
                error=ApplicationWorkerError(
                    code="cancelled", phase="worker", message="cancelled in test"
                ),
            )
        return None


def _qt_app(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from ehl_solver.gui import _load_qt

    qt = _load_qt()
    app = qt[1].QApplication.instance() or qt[1].QApplication([])
    return app, qt


def _wait_for_window_worker(window, app, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        poller = window._poller
        if poller is None or not poller.isRunning():
            app.processEvents()
            return
        time.sleep(0.01)
    worker = window.workflow.worker
    worker_status = "not started" if worker is None else worker.is_alive
    raise AssertionError(
        "GUI worker event pump did not finish; "
        f"status={window.status_label.text()!r}; "
        f"worker_alive={worker_status}; "
        f"events={window.event_log.toPlainText()[-1500:]!r}"
    )


def _small_case():
    return PointContactCase(load_n=50.0, ny=33, nx=33)


def test_case_form_uses_existing_validation():
    values = {"load_n": "not-a-number"}

    with pytest.raises(ValueError):
        build_point_case(values, _small_case())

    with pytest.raises(ValueError, match="Odd grids"):
        build_point_case({"nx": "32"}, _small_case())


def test_workflow_runs_existing_preflight_before_starting_worker(tmp_path):
    instances = []

    def create_worker(request):
        worker = FakeWorker(request)
        instances.append(worker)
        return worker

    workflow = GuiWorkflow(worker_factory=create_worker)
    preflight = workflow.start_case(_small_case(), tmp_path / "new-run")

    assert preflight.ready
    assert instances[0].started
    assert instances[0].request.plots is False
    assert instances[0].request.case == _small_case()


def test_blocked_preflight_never_starts_worker(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    instances = []
    workflow = GuiWorkflow(worker_factory=lambda request: instances.append(FakeWorker(request)))

    preflight = workflow.start_case(_small_case(), existing)

    assert not preflight.ready
    assert any(check.name == "output_directory" for check in preflight.checks)
    assert not instances


def test_cancellation_request_is_nonblocking_and_worker_failure_is_visible(tmp_path):
    failure = ApplicationWorkerEvent(
        "error",
        error=ApplicationWorkerError(
            code="worker_failed", phase="worker", message="solver worker failed"
        ),
    )
    worker = FakeWorker(None, events=[failure])
    workflow = GuiWorkflow(
        worker_factory=lambda request: worker if request.plots is False else pytest.fail()
    )
    workflow.start_case(_small_case(), tmp_path / "run")

    assert workflow.request_cancel()
    assert worker.cancel_requested
    event = worker.poll_event()
    assert "worker_failed" in describe_worker_event(event)
    assert "solver worker failed" in describe_worker_event(event)


def test_interrupted_event_is_not_reported_as_cancellation():
    event = ApplicationWorkerEvent(
        "interrupted",
        error=ApplicationWorkerError(
            code="worker_terminated", phase="worker", message="forced stop"
        ),
    )

    assert describe_worker_event(event).startswith("Interrupted")
    assert "forced stop" in describe_worker_event(event)


def test_invalid_result_bundle_is_reported_by_the_results_service(tmp_path):
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    workflow = GuiWorkflow()

    with pytest.raises(ValueError, match="no versioned manifest"):
        workflow.open_results(invalid)


def test_missing_optional_gui_dependency_has_install_guidance(monkeypatch, capsys):
    import ehl_solver.gui as gui

    original_import = gui.importlib.import_module

    def import_without_qt(name, *args, **kwargs):
        if name.startswith("PySide6"):
            raise ModuleNotFoundError("missing optional Qt", name="PySide6")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(gui.importlib, "import_module", import_without_qt)

    assert main() == 2
    assert "ehl-solver[gui]" in capsys.readouterr().err
    with pytest.raises(GuiDependencyError):
        gui._load_qt()


def _write_versioned_result(directory):
    directory.mkdir()
    case = {"nx": 3, "ny": 3, "load_n": 50.0}
    x_m = np.array([-1e-6, 0.0, 1e-6], dtype=np.float64)
    y_m = np.array([-1e-6, 0.0, 1e-6], dtype=np.float64)
    pressure = np.arange(9, dtype=np.float64).reshape(3, 3) * 1e6
    film = np.full((3, 3), 2e-7, dtype=np.float64)
    np.savez_compressed(
        directory / "solution.npz",
        x_m=x_m,
        y_m=y_m,
        pressure_pa=pressure,
        film_m=film,
    )
    digest = hashlib.sha256((directory / "solution.npz").read_bytes()).hexdigest()
    (directory / "case.json").write_text(json.dumps(case), encoding="utf-8")
    report = {
        "status": "accepted_numerical_root",
        "case": case,
        "state_sha256": digest,
        "independent_audit": {"numerically_accepted": True},
        "runtime": {"git_revision": "a" * 40},
        "initialization": {"method": "test"},
    }
    (directory / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    from ehl_solver.results import write_result_manifest

    write_result_manifest(directory)


def test_qt_window_displays_fields_units_and_qualification(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    output = tmp_path / "result"
    _write_versioned_result(output)
    workflow = GuiWorkflow()
    window = create_main_window(workflow=workflow, qt=qt)
    try:
        result = workflow.open_results(output)
        window._display_result(result)
        window.show()
        app.processEvents()

        assert window.isVisible()
        assert window.pressure_table.rowCount() == 3
        assert window.pressure_table.columnCount() == 3
        assert window.pressure_table.item(2, 2).text() == "8e+06"
        assert "Numerical qualification: numerically_accepted" in (
            window.result_status.toPlainText()
        )
        assert "Provenance: recorded" in window.result_status.toPlainText()
        assert "Physical validation: not established" in describe_saved_result(result)
    finally:
        window.close()
        app.processEvents()


def test_qt_window_reports_worker_failure_from_background_event_pump(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    failure = ApplicationWorkerEvent(
        "error",
        error=ApplicationWorkerError(
            code="worker_failed", phase="worker", message="synthetic failure"
        ),
    )
    worker = FakeWorker(None, events=[failure])
    workflow = GuiWorkflow(
        worker_factory=lambda request: worker if request.plots is False else pytest.fail()
    )
    window = create_main_window(workflow=workflow, qt=qt)
    window.output_edit.setText(str(tmp_path / "failed-run"))
    try:
        window._start_run()
        _wait_for_window_worker(window, app)

        assert "worker_failed" in window.status_label.text()
        assert "synthetic failure" in window.event_log.toPlainText()
        assert window.run_button.isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_qt_window_requests_cancellation_without_blocking(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    worker = CancellableFakeWorker(None)
    workflow = GuiWorkflow(
        worker_factory=lambda request: worker if request.plots is False else pytest.fail()
    )
    window = create_main_window(workflow=workflow, qt=qt)
    window.output_edit.setText(str(tmp_path / "cancelled-run"))
    try:
        window._start_run()
        started = time.monotonic()
        window._request_cancel()
        elapsed = time.monotonic() - started
        _wait_for_window_worker(window, app)

        assert elapsed < 0.1
        assert worker.cancel_requested
        assert "cancelled" in window.status_label.text()
        assert window.run_button.isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_gui_runs_the_qualified_small_cpu_case_and_opens_its_bundle(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    workflow = GuiWorkflow()
    window = create_main_window(workflow=workflow, qt=qt)
    output = tmp_path / "small-cpu-run"
    window._populate_case(_small_case())
    window.output_edit.setText(str(output))
    try:
        window._start_run()
        _wait_for_window_worker(window, app, timeout=60.0)

        assert output.joinpath("manifest.json").is_file()
        assert "Run status: accepted_numerical_root" in window.result_status.toPlainText()
        assert "Numerical qualification: numerically_accepted" in (
            window.result_status.toPlainText()
        )
        assert window.pressure_table.rowCount() == 33
        assert window.film_table.columnCount() == 33
    finally:
        window.close()
        app.processEvents()


def test_gui_entrypoint_runs_the_qt_event_loop(monkeypatch):
    app, qt = _qt_app(monkeypatch)
    qt[0].QTimer.singleShot(50, app.quit)

    assert main() == 0
