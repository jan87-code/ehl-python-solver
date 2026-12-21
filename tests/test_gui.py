import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ehl_solver.application import ApplicationProgress, ApplicationRunRequest
from ehl_solver.application_worker import ApplicationWorkerError, ApplicationWorkerEvent
from ehl_solver.gui import (
    GuiDependencyError,
    GuiWorkflow,
    _diagnostic_sample,
    _qt_plugin_directory,
    _saved_diagnostic_samples,
    build_point_case,
    create_main_window,
    describe_saved_result,
    describe_worker_event,
    main,
)
from ehl_solver.prototype import PointContactCase


@pytest.fixture(autouse=True)
def isolate_gui_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "ehl_solver.gui._gui_settings",
        lambda qt_core: qt_core.QSettings(
            str(tmp_path / "default-settings.ini"), qt_core.QSettings.Format.IniFormat
        ),
    )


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


def test_gui_displays_worker_backend_fallback():
    from ehl_solver.application_backend import BackendAssessment

    event = ApplicationWorkerEvent(
        "progress",
        progress=ApplicationProgress(
            phase="preflight", status="ready", iteration=None, maximum_iterations=100,
            backend=BackendAssessment(
                "auto", "cpu", "warning", "CUDA unavailable; Auto will use CPU.", {}
            ),
        ),
    )
    message = describe_worker_event(event)
    assert "auto -> cpu" in message
    assert "CUDA unavailable" in message


def test_diagnostic_samples_validate_order_and_do_not_invent_missing_values():
    audit = {
        "relative_local_balance": 1e-8,
        "relative_global_balance": 0.0,
        "maximum_complementarity": 1e-11,
    }
    sample = _diagnostic_sample(2, audit, None)
    assert sample[1]["global mass"] == 0.0
    assert sample[1]["relative force"] is None
    assert _saved_diagnostic_samples({
        "case": {"load_n": 50.0},
        "iterations": [{"iteration": 2, "audit": audit, "load_n": 45.0}],
    })[0][1]["relative force"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="finite"):
        _diagnostic_sample(1, {**audit, "relative_local_balance": float("nan")}, 0.0)
    with pytest.raises(ValueError, match="invalid saved force"):
        _saved_diagnostic_samples({
            "case": {"load_n": 50.0},
            "iterations": [{"iteration": 2, "audit": audit, "load_n": "invalid"}],
        })
    with pytest.raises(ValueError, match="strictly ordered"):
        _saved_diagnostic_samples({
            "case": {"load_n": 50.0},
            "iterations": [
                {"iteration": 1, "audit": audit, "load_n": 50.0},
                {"iteration": 1, "audit": audit, "load_n": 50.0},
            ],
        })


def test_gui_displays_live_audits_and_reports_invalid_order(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    window = create_main_window(qt=qt)
    audit = {
        "relative_local_balance": 1e-8,
        "relative_global_balance": 1e-9,
        "maximum_complementarity": 1e-11,
    }
    event = ApplicationWorkerEvent(
        "progress",
        progress=ApplicationProgress(
            phase="solver_iteration",
            status="running",
            iteration=0,
            maximum_iterations=30,
            mass_audit=audit,
            relative_force_error=1e-3,
            elapsed_seconds=1.0,
        ),
    )
    try:
        window._handle_worker_event(event)
        assert len(window._diagnostic_samples) == 1
        window._refresh_diagnostics()
        assert window.diagnostic_axes.get_yscale() == "log"
        assert "Newton state 0" in window.diagnostic_status.text()
        window._handle_worker_event(event)
        assert "strictly ordered" in window.diagnostic_status.text()
        assert len(window._diagnostic_samples) == 1
    finally:
        window.close()
        app.processEvents()


def test_gui_gmres_restart_freshness_and_invalid_events(monkeypatch):
    app, qt = _qt_app(monkeypatch)
    window = create_main_window(qt=qt)
    try:
        records = [
            {"sequence": 1, "stage": "correction_start", "iteration": 0,
             "nonlinear_residual_l2": 1.0},
            {"sequence": 2, "stage": "gmres_true_residual", "gmres_rhs_kind": "a",
             "gmres_true_residual_rhs_kind": "a", "gmres_true_residual_status": "current",
             "gmres_true_relative_residual": 1e-10},
            {"sequence": 3, "stage": "gmres_restart", "gmres_rhs_kind": "b",
             "gmres_restart_count": 1, "gmres_residual_estimate": 1e-3,
             "gmres_true_residual_rhs_kind": "a", "gmres_true_residual_status": "stale",
             "gmres_true_relative_residual": 1e-10},
        ]
        for record in records:
            window._handle_solver_diagnostic(record)
        assert "stale, RHS=a" in window.diagnostic_status.text()
        window._refresh_diagnostics()
        labels = {line.get_label(): line for line in window.gmres_axes.lines}
        assert list(labels["GMRES true relative residual"].get_xdata()) == [2]
        assert list(labels["GMRES estimate (preconditioned)"].get_xdata()) == [3]
        window._handle_solver_diagnostic({"sequence": 4, "stage": "gmres",
                                          "gmres_residual_estimate": -1})
        assert "Invalid diagnostics" in window.diagnostic_status.text()
        window._handle_solver_diagnostic(records[-1])
        assert "out-of-order" in window.diagnostic_status.text()
    finally:
        window.close()
        app.processEvents()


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


def test_gui_node_budget_persists_and_reaches_worker(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    settings_path = str(tmp_path / "settings.ini")
    settings = qt[0].QSettings(settings_path, qt[0].QSettings.Format.IniFormat)
    failure = ApplicationWorkerEvent(
        "error",
        error=ApplicationWorkerError(code="test", phase="worker", message="done"),
    )
    workers = []

    def create_worker(request):
        worker = FakeWorker(request, events=[failure])
        workers.append(worker)
        return worker

    window = create_main_window(
        workflow=GuiWorkflow(worker_factory=create_worker), qt=qt, settings=settings
    )
    try:
        assert window.case_edits["maximum_physical_nodes"].text() == "20000"
        window.case_edits["maximum_physical_nodes"].setText("30000")
        window.case_edits["maximum_physical_nodes"].editingFinished.emit()
        window.case_edits["nx"].setText("151")
        window.case_edits["ny"].setText("151")
        assert "22801" in window.grid_nodes_label.text()
        assert "30000" in window.grid_nodes_label.text()
        window.output_edit.setText(str(tmp_path / "run"))
        window._start_run()
        _wait_for_window_worker(window, app)
        assert workers[0].request.case.maximum_physical_nodes == 30000
        assert workers[0].request.case.nx == 151
        assert "WARNING: physical_node_budget" in window.preflight_text.toPlainText()
    finally:
        window.close()
        app.processEvents()

    reloaded = qt[0].QSettings(settings_path, qt[0].QSettings.Format.IniFormat)
    second = create_main_window(qt=qt, settings=reloaded)
    try:
        assert second.case_edits["maximum_physical_nodes"].text() == "30000"
        second._populate_case(_small_case())
        assert second._read_case().maximum_physical_nodes == 30000
    finally:
        second.close()
        app.processEvents()


def test_gui_saves_typed_node_budget_on_focus_change(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    from PySide6.QtTest import QTest

    settings = qt[0].QSettings(
        str(tmp_path / "settings.ini"), qt[0].QSettings.Format.IniFormat
    )
    window = create_main_window(qt=qt, settings=settings)
    try:
        window.show()
        app.processEvents()
        edit = window.case_edits["maximum_physical_nodes"]
        edit.setFocus()
        app.processEvents()
        assert edit.hasFocus()
        edit.selectAll()
        QTest.keyClicks(edit, "50000")
        window.output_edit.setFocus()
        app.processEvents()
        assert int(settings.value("maximum_physical_nodes")) == 50000
    finally:
        window.close()
        app.processEvents()


def test_gui_saves_typed_node_budget_when_closing(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    from PySide6.QtTest import QTest

    settings = qt[0].QSettings(
        str(tmp_path / "settings.ini"), qt[0].QSettings.Format.IniFormat
    )
    window = create_main_window(qt=qt, settings=settings)
    window.show()
    app.processEvents()
    edit = window.case_edits["maximum_physical_nodes"]
    edit.setFocus()
    app.processEvents()
    assert edit.hasFocus()
    edit.selectAll()
    QTest.keyClicks(edit, "50000")
    window.close()
    app.processEvents()
    assert int(settings.value("maximum_physical_nodes")) == 50000


@pytest.mark.parametrize("value", ["not-a-number", "0", "20001", "1100001"])
def test_gui_rejects_invalid_node_budgets_without_persisting(
    tmp_path, monkeypatch, value
):
    app, qt = _qt_app(monkeypatch)
    settings = qt[0].QSettings(
        str(tmp_path / "settings.ini"), qt[0].QSettings.Format.IniFormat
    )
    window = create_main_window(qt=qt, settings=settings)
    errors = []
    monkeypatch.setattr(window, "_show_error", errors.append)
    try:
        window.case_edits["maximum_physical_nodes"].setText(value)
        window.case_edits["maximum_physical_nodes"].editingFinished.emit()
        window.output_edit.setText(str(tmp_path / "run"))
        window._start_run()
        assert errors
        assert window.workflow.worker is None
        assert settings.value("maximum_physical_nodes") is None
    finally:
        window.close()
        app.processEvents()


def test_gui_loads_large_case_using_configured_budget(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    settings = qt[0].QSettings(
        str(tmp_path / "settings.ini"), qt[0].QSettings.Format.IniFormat
    )
    case_path = tmp_path / "large.json"
    case_path.write_text(json.dumps({"nx": 151, "ny": 151}), encoding="utf-8")
    window = create_main_window(qt=qt, settings=settings)
    monkeypatch.setattr(
        qt[1].QFileDialog,
        "getOpenFileName",
        lambda *args: (str(case_path), "JSON case (*.json)"),
    )
    try:
        window.case_edits["maximum_physical_nodes"].setText("30000")
        window._choose_case()
        assert window._read_case().maximum_physical_nodes == 30000
        assert window._read_case().nx == 151
    finally:
        window.close()
        app.processEvents()


def test_gui_rejects_grid_exceeding_configured_budget(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    settings = qt[0].QSettings(
        str(tmp_path / "settings.ini"), qt[0].QSettings.Format.IniFormat
    )
    window = create_main_window(qt=qt, settings=settings)
    errors = []
    monkeypatch.setattr(window, "_show_error", errors.append)
    try:
        window.case_edits["nx"].setText("151")
        window.case_edits["ny"].setText("151")
        window.output_edit.setText(str(tmp_path / "run"))
        window._start_run()
        assert "22801" in errors[0]
        assert "20000" in errors[0]
        assert window.workflow.worker is None
    finally:
        window.close()
        app.processEvents()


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


def test_qt_platform_plugins_are_found_in_qt_subdirectory(tmp_path):
    class FakeLibraryPath:
        PluginsPath = 1

    class FakeLibraryInfo:
        LibraryPath = FakeLibraryPath

        @staticmethod
        def path(_):
            return str(tmp_path / "not-installed")

    class FakeQtCore:
        QLibraryInfo = FakeLibraryInfo

    package_directory = tmp_path / "PySide6"
    expected = package_directory / "Qt" / "plugins"
    (expected / "platforms").mkdir(parents=True)

    assert _qt_plugin_directory(FakeQtCore, package_directory) == expected


def _write_versioned_result(directory, *, status="accepted_numerical_root"):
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
        "status": status,
        "case": case,
        "state_sha256": digest,
        "independent_audit": {
            "numerically_accepted": status == "accepted_numerical_root"
        },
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
        assert window._plot_canvas is not None
        assert window._pressure_axes.get_xlabel() == "x [mm]"
        assert window._pressure_axes.get_ylabel() == "y [mm]"
        pressure_display = np.asarray(window._pressure_axes.images[0].get_array())
        film_display = np.asarray(window._film_axes.images[0].get_array())
        assert pressure_display[2, 2] == 0.008
        assert film_display[2, 2] == 200.0
        assert any(
            np.allclose(np.asarray(points), [[0.001, 0.001]])
            for points in (
                collection.get_offsets()
                for collection in window._pressure_axes.collections
            )
        )
        assert any(
            np.allclose([0.0, 0.0], point)
            for collection in window._film_axes.collections
            for point in collection.get_offsets()
        )
        assert any(
            action.text() == "Zoom" for action in window._plot_toolbar.actions()
        )
        assert any(
            action.text() == "Pan" for action in window._plot_toolbar.actions()
        )
        assert "Numerical qualification: numerically_accepted" in (
            window.result_status.toPlainText()
        )
        assert "Provenance: recorded" in window.result_status.toPlainText()
        assert "Physical validation: not established" in describe_saved_result(result)
        metrics_text = window.result_status.toPlainText()
        assert "Integrated force:" in metrics_text
        assert "First moment integral x*p dA:" in metrics_text
        assert "First moment integral y*p dA:" in metrics_text

        from matplotlib.backend_bases import MouseEvent

        pixel_x, pixel_y = window._pressure_axes.transData.transform(
            (0.0009, 0.0009)
        )
        mouse_event = MouseEvent(
            "motion_notify_event", window._plot_canvas, pixel_x, pixel_y
        )
        window._plot_canvas.callbacks.process("motion_notify_event", mouse_event)
        assert "x=0.0009 mm, y=0.0009 mm" in window.coordinate_label.text()
        assert "p=0.008 GPa" in window.coordinate_label.text()
    finally:
        window.close()
        app.processEvents()


def test_gui_prompts_before_legacy_loading_and_never_qualifies_it(
    tmp_path, monkeypatch
):
    app, qt = _qt_app(monkeypatch)
    output = tmp_path / "legacy-result"
    _write_versioned_result(output)
    output.joinpath("manifest.json").unlink()
    window = create_main_window(workflow=GuiWorkflow(), qt=qt)
    monkeypatch.setattr(window, "_show_error", lambda _: None)
    try:
        monkeypatch.setattr(window, "_confirm_legacy_bundle", lambda: False)
        window._open_result_directory(output)
        assert "explicit compatibility was declined" in window.status_label.text()
        assert window._result is None

        monkeypatch.setattr(window, "_confirm_legacy_bundle", lambda: True)
        window._open_result_directory(output)

        assert window._result.classification == "legacy_provenance_incomplete"
        assert "Numerical qualification: legacy_provenance_incomplete" in (
            window.result_status.toPlainText()
        )
        assert "FAILED / NOT AN ACCEPTED SOLUTION" in (
            window._figure._suptitle.get_text()
        )
    finally:
        window.close()
        app.processEvents()


def test_gui_reports_interrupted_and_missing_field_results(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    interrupted = tmp_path / "interrupted-result"
    _write_versioned_result(interrupted, status="interrupted")
    missing_fields = tmp_path / "metadata-only-result"
    _write_versioned_result(missing_fields, status="rejected")
    missing_fields.joinpath("solution.npz").unlink()
    missing_fields.joinpath("manifest.json").unlink()
    from ehl_solver.results import write_result_manifest

    write_result_manifest(missing_fields)
    window = create_main_window(workflow=GuiWorkflow(), qt=qt)
    monkeypatch.setattr(window, "_show_error", lambda _: None)
    try:
        window._open_result_directory(interrupted)
        assert window._result.classification == "interrupted_run"
        assert "Run status: interrupted" in window.result_status.toPlainText()
        assert "FAILED / NOT AN ACCEPTED SOLUTION" in (
            window._figure._suptitle.get_text()
        )

        window._open_result_directory(missing_fields)
        assert window._result.classification == "rejected_run"
        assert "No field arrays are available" in window.plot_placeholder.text()
        assert "no field archive" in window.result_status.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_gui_rejects_tampered_and_missing_bundles(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    tampered = tmp_path / "tampered-result"
    _write_versioned_result(tampered)
    with tampered.joinpath("solution.npz").open("ab") as stream:
        stream.write(b"tamper")
    missing = tmp_path / "missing-result"
    window = create_main_window(workflow=GuiWorkflow(), qt=qt)
    monkeypatch.setattr(window, "_show_error", lambda _: None)
    try:
        window._open_result_directory(tampered)
        assert window._result is None
        assert "checksum or size mismatch" in window.result_status.toPlainText()
        assert window._plot_canvas is None

        window._open_result_directory(missing)
        assert window._result is None
        assert "Unable to open result bundle" in window.result_status.toPlainText()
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
        assert window._result is not None
        assert window._result.schema_version == 1
        assert window._result.classification == "accepted_root"
        assert window._result.qualification_status == "numerically_accepted"
        assert window._result.provenance_status == "recorded"
        assert window._result.integrity_status == "verified"
        assert "Run status: accepted_numerical_root" in window.result_status.toPlainText()
        assert "Numerical qualification: numerically_accepted" in (
            window.result_status.toPlainText()
        )
        assert window._plot_canvas is not None
        assert window._pressure_axes.get_title() == "Unfiltered pressure field"
        assert window._film_axes.get_title().startswith("Film-thickness field")
        assert window._diagnostic_samples
        assert "diagnostic history: complete" in window.diagnostic_status.text()
        assert any(r["stage"] == "gmres_true_residual" for r in window._solver_events)
        window._refresh_diagnostics()
        assert window.diagnostic_axes.get_yscale() == "log"
    finally:
        window.close()
        app.processEvents()


def test_gui_runs_and_reopens_a_qualified_small_line_case(tmp_path, monkeypatch):
    app, qt = _qt_app(monkeypatch)
    window = create_main_window(qt=qt)
    output = tmp_path / "line-cpu-run"
    case_path = Path(__file__).parents[1] / "cases" / "line_1000n_per_m.json"
    monkeypatch.setattr(
        qt[1].QFileDialog, "getOpenFileName", lambda *args: (str(case_path), "JSON case (*.json)")
    )
    window._choose_case()
    assert window.contact_combo.currentData() == "classical_line_contact"
    window.output_edit.setText(str(output))
    try:
        window._start_run()
        _wait_for_window_worker(window, app, timeout=120.0)

        assert window._result is not None, window.status_label.text()
        result = window.workflow.open_results(output)
        assert result.schema_version == 2
        assert result.case_type == "classical_line_contact"
        assert result.classification == "accepted_root"
        assert result.qualification_status == "numerically_accepted"
        assert result.report["independent_audit"]["numerically_accepted"]
        runtime = result.report["runtime"]
        assert runtime["source_worktree_status"] in {"clean", "dirty", "unavailable"}
        if runtime["source_worktree_status"] != "clean":
            assert result.provenance_status == "incomplete"
            assert result.provenance["execution_commit"] is None
        assert result.report["nondimensionalization"]["length_m"] > 0
        assert result.diagnostic_history_status == "complete"
        assert any(record["stage"] == "line_coupling_iteration"
                   for record in result.diagnostic_history)
        from ehl_solver.application_worker import _validated_saved_root
        from ehl_solver.line_application import audit_line_solution, audit_saved_line_solution

        assert audit_saved_line_solution(window._line_case, output / "solution.npz")[
            "numerically_accepted"
        ]
        recovered, recovery_error = _validated_saved_root(
            ApplicationRunRequest(window._line_case, output, maximum_iterations=100)
        )
        assert recovery_error is None
        assert recovered[2]["numerically_accepted"]
        with np.load(output / "solution.npz", allow_pickle=False) as archive:
            altered = audit_line_solution(
                window._line_case, archive["pressure_pa"], archive["theta"],
                archive["film_m"] * 1.01, archive["displacement_m"], float(archive["offset_m"]),
            )
        assert not altered["numerically_accepted"]
        window._display_result(result)
        assert window._pressure_axes.get_ylabel() == "Pressure [GPa]"
        assert window._film_axes.get_ylabel() == "Film thickness [nm]"
        assert "Integrated line load:" in window.result_status.toPlainText()
        assert "Physical validation: not established" in window.result_status.toPlainText()
        window._refresh_diagnostics()
        assert "Line Picard" in window.gmres_axes.texts[0].get_text()
    finally:
        window.close()
        app.processEvents()


def test_gui_cuda_line_worker_matches_independently_audited_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("NVIDIA CUDA is unavailable")
    from ehl_solver.application import run_application

    app, qt = _qt_app(monkeypatch)
    window = create_main_window(qt=qt)
    output = tmp_path / "line-cuda"
    window.contact_combo.setCurrentIndex(1)
    window.backend_combo.setCurrentIndex(window.backend_combo.findData("cuda"))
    window.output_edit.setText(str(output))
    try:
        window._start_run()
        _wait_for_window_worker(window, app, timeout=180.0)
        gpu = window.workflow.open_results(output)
        assert gpu.classification == "accepted_root", window.status_label.text()
        assert gpu.report["independent_audit"]["numerically_accepted"]
        backend = gpu.report["runtime"]["backend"]
        assert backend["requested"] == backend["selected"] == "cuda"
        assert backend["resources"]["gpu_model"]
        assert backend["resources"]["cuda_runtime"]
        assert backend["resources"]["pytorch_version"]
        assert backend["resources"]["gpu_memory_free_bytes"] > 0
        assert any(r["stage"] == "line_coupling_iteration" for r in gpu.diagnostic_history)
        assert gpu.diagnostic_history_status == "complete"
        assert window._pressure_axes is not None
        assert "Backend: cuda -> cuda" in window.result_status.toPlainText()
        cpu_output = tmp_path / "line-cpu"
        cpu = run_application(
            ApplicationRunRequest(
                window._line_case, cpu_output, maximum_iterations=100, backend="cpu"
            )
        )
        assert cpu.accepted and cpu.independent_audit["numerically_accepted"]
        reference = window.workflow.open_results(cpu_output)
        np.testing.assert_allclose(gpu.pressure_pa, reference.pressure_pa, rtol=2e-9, atol=1e-8)
        np.testing.assert_allclose(gpu.film_m, reference.film_m, rtol=2e-9, atol=1e-18)
        assert gpu.report["independent_audit"]["line_load_n_m"] == pytest.approx(
            reference.report["independent_audit"]["line_load_n_m"], rel=2e-9
        )
    finally:
        window.close()
        app.processEvents()


def test_gui_cuda_point_worker_matches_independently_audited_cpu(tmp_path, monkeypatch):
    import time

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("NVIDIA CUDA is unavailable")
    from ehl_solver.application import load_point_case

    app, qt = _qt_app(monkeypatch)
    window = create_main_window(qt=qt)
    case = load_point_case(Path(__file__).parents[1] / "cases" / "circular_50n.json")
    window._populate_case(case)
    try:
        cpu_output = tmp_path / "point-cpu"
        window.output_edit.setText(str(cpu_output))
        started = time.perf_counter()
        window._start_run()
        _wait_for_window_worker(window, app, timeout=180.0)
        cpu_wall = time.perf_counter() - started
        reference = window.workflow.open_results(cpu_output)
        assert reference.classification == "accepted_root", window.status_label.text()
        assert reference.report["independent_audit"]["numerically_accepted"]

        window.backend_combo.setCurrentIndex(window.backend_combo.findData("cuda"))
        output = tmp_path / "point-cuda"
        window.output_edit.setText(str(output))
        started = time.perf_counter()
        window._start_run()
        _wait_for_window_worker(window, app, timeout=180.0)
        gpu_wall = time.perf_counter() - started
        gpu = window.workflow.open_results(output)
        assert gpu.classification == "accepted_root", window.status_label.text()
        assert gpu.report["independent_audit"]["numerically_accepted"]
        backend = gpu.report["runtime"]["backend"]
        assert backend["requested"] == backend["selected"] == "cuda"
        assert backend["resources"]["gpu_process_peak_allocated_bytes"] > 0
        assert backend["resources"]["gpu_model"]
        assert backend["resources"]["cuda_runtime"]
        assert backend["resources"]["pytorch_version"]
        assert gpu.diagnostic_history_status == "complete"
        assert any(
            r["stage"] == "gmres_true_residual"
            and r["gmres_true_residual_status"] == "current"
            and r["gmres_rhs_kind"] == r["gmres_true_residual_rhs_kind"]
            for r in gpu.diagnostic_history
        )
        assert "Backend: cuda -> cuda" in window.result_status.toPlainText()
        differences = []
        for actual, expected in (
            (gpu.pressure_pa, reference.pressure_pa), (gpu.film_m, reference.film_m)
        ):
            difference = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            differences.append(difference)
            assert difference < 5e-7
        print(
            f"point GUI worker CPU {cpu_wall:.3f}s; CUDA {gpu_wall:.3f}s; "
            f"pressure/film relative L2 {differences}; resources {backend['resources']}"
        )
    finally:
        window.close()
        app.processEvents()


def test_gui_entrypoint_runs_the_qt_event_loop(monkeypatch):
    app, qt = _qt_app(monkeypatch)
    qt[0].QTimer.singleShot(50, app.quit)

    assert main() == 0
