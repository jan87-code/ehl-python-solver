"""Minimal optional Qt desktop frontend for the CPU point-contact workflow."""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping

from ehl_solver.application import (
    ApplicationRunRequest,
    load_point_case,
    preflight_run,
)
from ehl_solver.application_worker import (
    ApplicationWorker,
    ApplicationWorkerError,
    ApplicationWorkerEvent,
)
from ehl_solver.prototype import PointContactCase
from ehl_solver.results import SavedResult, load_results

_CASE_FIELDS = (
    ("load_n", "Load [N]", float),
    ("radius_m", "Equivalent radius [m]", float),
    ("contact_modulus_pa", "Contact modulus [Pa]", float),
    ("viscosity_pa_s", "Ambient viscosity [Pa s]", float),
    ("density_kg_m3", "Density [kg/m^3]", float),
    ("entrainment_m_s", "Mean entrainment [+x, m/s]", float),
    ("alpha_per_pa", "Pressure-viscosity slope [1/Pa]", float),
    ("roelands_pressure_pa", "Roelands pressure [Pa]", float),
    ("viscosity_reference_pa_s", "Reference viscosity [Pa s]", float),
    ("ny", "Grid rows ny", int),
    ("nx", "Grid columns nx", int),
    ("domain_half_width_x_m", "x half-domain [m]", float),
    ("domain_half_width_y_m", "y half-domain [m]", float),
)


class GuiDependencyError(RuntimeError):
    """Raised when the optional desktop dependency is not installed."""


def _load_qt():
    try:
        qt_package = importlib.import_module("PySide6")
        qt_core = importlib.import_module("PySide6.QtCore")
        qt_widgets = importlib.import_module("PySide6.QtWidgets")
    except ModuleNotFoundError as exc:
        if exc.name == "PySide6" or exc.name == "shiboken6":
            raise GuiDependencyError(
                "The desktop interface is optional. Install it with "
                '`python -m pip install "ehl-solver[gui]"`.'
            ) from exc
        raise
    plugin_directory = Path(qt_package.__file__).resolve().parent / "plugins"
    if not plugin_directory.is_dir():
        raise GuiDependencyError(
            "The PySide6 installation is missing its Qt platform plugins; "
            'reinstall with `python -m pip install "ehl-solver[gui]"`.'
        )
    qt_core.QCoreApplication.addLibraryPath(str(plugin_directory))
    return qt_core, qt_widgets


def build_point_case(
    values: Mapping[str, str], base_case: PointContactCase | None = None
) -> PointContactCase:
    """Parse editable SI fields through the existing validated case model."""
    data = asdict(base_case or PointContactCase())
    for field in _CASE_FIELDS:
        key, converter = field[0], field[2]
        raw = values.get(key, str(data[key])).strip()
        if not raw and key.startswith("domain_half_width_"):
            data[key] = None
        else:
            data[key] = converter(raw)
    return PointContactCase(**data)


class GuiWorkflow:
    """Qt-independent orchestration that delegates to the shared services."""

    def __init__(
        self,
        *,
        worker_factory: Callable[[ApplicationRunRequest], Any] = ApplicationWorker,
        result_loader: Callable[..., SavedResult] = load_results,
    ):
        self._worker_factory = worker_factory
        self._result_loader = result_loader
        self.worker = None

    def start_case(self, case: PointContactCase, output_directory: str | Path):
        if self.worker is not None and self.worker.is_alive:
            raise RuntimeError("an application worker is already running")
        request = ApplicationRunRequest(
            case=case,
            output_directory=Path(output_directory).expanduser().resolve(),
            plots=False,
        )
        preflight = preflight_run(request)
        if not preflight.ready:
            return preflight
        worker = self._worker_factory(request)
        worker.start()
        self.worker = worker
        return preflight

    def request_cancel(self) -> bool:
        if self.worker is None or not self.worker.is_alive:
            return False
        self.worker.request_cancel()
        return True

    def finish_worker(self) -> None:
        self.worker = None

    def open_results(
        self, directory: str | Path, *, compatibility: str = "strict"
    ) -> SavedResult:
        return self._result_loader(directory, compatibility=compatibility)


def describe_worker_event(event: ApplicationWorkerEvent) -> str:
    if event.kind == "progress" and event.progress is not None:
        progress = event.progress
        if progress.phase == "solver_iteration":
            details = [f"Newton {progress.iteration}/{progress.maximum_iterations}"]
            if progress.force_n is not None:
                details.append(f"force {progress.force_n:.6g} N")
            if progress.mass_maximum is not None:
                details.append(f"mass residual {progress.mass_maximum:.3e}")
            if progress.central_film_m is not None:
                details.append(f"central film {progress.central_film_m:.6g} m")
            return " | ".join(details)
        return f"{progress.phase}: {progress.status}"
    if event.kind == "error" and event.error is not None:
        return f"Worker error [{event.error.code}]: {event.error.message}"
    if event.kind == "interrupted" and event.error is not None:
        return f"Interrupted [{event.error.code}]: {event.error.message}"
    if event.result is not None:
        return f"{event.kind}: {event.result.status}"
    return event.kind


def describe_saved_result(result: SavedResult) -> str:
    schema = "legacy" if result.schema_version is None else str(result.schema_version)
    return "\n".join(
        (
            f"Bundle schema: {schema}",
            f"Run status: {result.run_status}",
            f"Classification: {result.classification}",
            f"Numerical qualification: {result.qualification_status}",
            f"Provenance: {result.provenance_status}",
            f"Artifact integrity: {result.integrity_status}",
            "Physical validation: not established",
        )
    )


def _make_poller_class(QtCore):
    class WorkerPoller(QtCore.QThread):
        event_received = QtCore.Signal(object)

        def __init__(self, worker, parent=None):
            super().__init__(parent)
            self._worker = worker

        def run(self):
            while True:
                try:
                    event = self._worker.poll_event(timeout=0.1)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    try:
                        self._worker.close()
                    except Exception as close_exc:
                        message += f"; cleanup failed: {type(close_exc).__name__}: {close_exc}"
                    self.event_received.emit(
                        ApplicationWorkerEvent(
                            "error",
                            error=ApplicationWorkerError(
                                code="worker_event_poll_failed",
                                phase="worker",
                                message=message,
                            ),
                        )
                    )
                    return
                if event is None:
                    continue
                self.event_received.emit(event)
                if event.kind in {"completed", "cancelled", "error", "interrupted"}:
                    return

    return WorkerPoller


def create_main_window(*, workflow: GuiWorkflow | None = None, qt=None):
    """Create the Qt window lazily so CPU-only installs can import this module."""
    QtCore, QtWidgets = _load_qt() if qt is None else qt
    WorkerPoller = _make_poller_class(QtCore)

    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.workflow = workflow or GuiWorkflow()
            self._base_case = PointContactCase()
            self._poller = None
            self._result: SavedResult | None = None
            self._terminal_event_received = False
            self.setWindowTitle("EHL Solver - CPU Point Contact")
            self.resize(1100, 800)
            self._build_ui()
            self._populate_case(self._base_case)

        def _build_ui(self):
            central = QtWidgets.QWidget(self)
            root_layout = QtWidgets.QVBoxLayout(central)
            case_group = QtWidgets.QGroupBox("Circular point-contact case (SI units)")
            case_layout = QtWidgets.QGridLayout(case_group)
            self.case_edits = {}
            for index, field in enumerate(_CASE_FIELDS):
                key, label = field[0], field[1]
                edit = QtWidgets.QLineEdit()
                self.case_edits[key] = edit
                case_layout.addWidget(QtWidgets.QLabel(label), index // 3, (index % 3) * 2)
                case_layout.addWidget(edit, index // 3, (index % 3) * 2 + 1)
            self.transport_combo = QtWidgets.QComboBox()
            self.transport_combo.addItems(["donor", "arithmetic"])
            case_layout.addWidget(QtWidgets.QLabel("Transport formulation"), 4, 0)
            case_layout.addWidget(self.transport_combo, 4, 1)
            self.load_case_button = QtWidgets.QPushButton("Load case JSON")
            self.load_case_button.clicked.connect(self._choose_case)
            case_layout.addWidget(self.load_case_button, 4, 2, 1, 2)
            root_layout.addWidget(case_group)

            output_row = QtWidgets.QHBoxLayout()
            self.output_edit = QtWidgets.QLineEdit()
            self.output_edit.setPlaceholderText("New run directory")
            self.output_browse_button = QtWidgets.QPushButton("Choose output parent")
            self.output_browse_button.clicked.connect(self._choose_output_parent)
            output_row.addWidget(QtWidgets.QLabel("Run output"))
            output_row.addWidget(self.output_edit, 1)
            output_row.addWidget(self.output_browse_button)
            root_layout.addLayout(output_row)

            buttons = QtWidgets.QHBoxLayout()
            self.run_button = QtWidgets.QPushButton("Preflight and run")
            self.run_button.clicked.connect(self._start_run)
            self.cancel_button = QtWidgets.QPushButton("Request cancellation")
            self.cancel_button.setEnabled(False)
            self.cancel_button.clicked.connect(self._request_cancel)
            self.open_result_button = QtWidgets.QPushButton("Open saved results")
            self.open_result_button.clicked.connect(self._choose_results)
            buttons.addWidget(self.run_button)
            buttons.addWidget(self.cancel_button)
            buttons.addWidget(self.open_result_button)
            root_layout.addLayout(buttons)

            self.status_label = QtWidgets.QLabel("Ready. CPU circular point contact only.")
            root_layout.addWidget(self.status_label)
            self.progress_bar = QtWidgets.QProgressBar()
            self.progress_bar.setRange(0, 100)
            root_layout.addWidget(self.progress_bar)
            self.preflight_text = QtWidgets.QPlainTextEdit()
            self.preflight_text.setReadOnly(True)
            self.preflight_text.setMaximumHeight(100)
            root_layout.addWidget(self.preflight_text)
            self.event_log = QtWidgets.QPlainTextEdit()
            self.event_log.setReadOnly(True)
            self.event_log.setMaximumHeight(100)
            root_layout.addWidget(self.event_log)

            self.result_status = QtWidgets.QPlainTextEdit()
            self.result_status.setReadOnly(True)
            self.result_status.setMaximumHeight(130)
            root_layout.addWidget(self.result_status)
            self.field_tabs = QtWidgets.QTabWidget()
            self.pressure_table = QtWidgets.QTableWidget()
            self.film_table = QtWidgets.QTableWidget()
            self.field_tabs.addTab(self.pressure_table, "Pressure [Pa gauge]")
            self.field_tabs.addTab(self.film_table, "Film thickness [m]")
            root_layout.addWidget(self.field_tabs, 1)
            self.setCentralWidget(central)

        def _populate_case(self, case: PointContactCase):
            self._base_case = case
            values = asdict(case)
            for field in _CASE_FIELDS:
                key = field[0]
                self.case_edits[key].setText(str(values[key]))
            self.transport_combo.setCurrentText(case.transport)

        def _read_case(self):
            values = {key: edit.text() for key, edit in self.case_edits.items()}
            case = build_point_case(values, self._base_case)
            case = PointContactCase(
                **{**asdict(case), "transport": self.transport_combo.currentText()}
            )
            self._base_case = case
            return case

        def _choose_case(self):
            path = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load point-contact case", "", "JSON case (*.json)"
            )[0]
            if not path:
                return
            try:
                case = load_point_case(path)
                self._populate_case(case)
                self.status_label.setText(f"Loaded case: {Path(path).name}")
            except Exception as exc:
                self._show_error(f"Invalid case: {exc}")

        def _choose_output_parent(self):
            parent = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Choose parent for a new run directory"
            )
            if parent:
                target = Path(parent) / "ehl-run"
                suffix = 1
                while target.exists():
                    target = Path(parent) / f"ehl-run-{suffix:03d}"
                    suffix += 1
                self.output_edit.setText(str(target))

        def _start_run(self):
            try:
                case = self._read_case()
                output = self.output_edit.text().strip()
                if not output:
                    raise ValueError("Choose a new run output directory.")
                preflight = self.workflow.start_case(case, output)
            except Exception as exc:
                self._show_error(f"Unable to start run: {exc}")
                return
            self.preflight_text.setPlainText(
                "\n".join(
                    f"{check.status.upper()}: {check.name} - {check.detail}"
                    for check in preflight.checks
                )
            )
            if not preflight.ready:
                self.status_label.setText("Preflight blocked; correct the case or output path.")
                return
            worker = self.workflow.worker
            self._terminal_event_received = False
            self.run_button.setEnabled(False)
            self.cancel_button.setEnabled(True)
            self.progress_bar.setValue(0)
            self.status_label.setText("CPU worker started.")
            self._poller = WorkerPoller(worker, self)
            self._poller.event_received.connect(self._handle_worker_event)
            self._poller.finished.connect(self._poller_finished)
            self._poller.start()

        def _request_cancel(self):
            try:
                if self.workflow.request_cancel():
                    self.cancel_button.setEnabled(False)
                    self.status_label.setText(
                        "Cancellation requested; waiting for a safe worker boundary."
                    )
            except Exception as exc:
                self._show_error(f"Unable to request cancellation: {exc}")

        def _handle_worker_event(self, event: ApplicationWorkerEvent):
            message = describe_worker_event(event)
            self.event_log.appendPlainText(message)
            if event.kind == "progress" and event.progress is not None:
                progress = event.progress
                if progress.iteration is not None and progress.maximum_iterations:
                    self.progress_bar.setMaximum(progress.maximum_iterations)
                    self.progress_bar.setValue(progress.iteration)
                self.status_label.setText(message)
                return
            self._terminal_event_received = True
            self.workflow.finish_worker()
            self.cancel_button.setEnabled(False)
            self.status_label.setText(message)
            output = self.output_edit.text().strip()
            if output and Path(output).is_dir():
                try:
                    self._display_result(self.workflow.open_results(output))
                except Exception as exc:
                    self.result_status.setPlainText(f"Saved result unavailable: {exc}")

        def _poller_finished(self):
            if self._poller is not None:
                self._poller.deleteLater()
                self._poller = None
            self.run_button.setEnabled(True)
            if not self._terminal_event_received and self.workflow.worker is not None:
                self.workflow.finish_worker()

        def _choose_results(self):
            directory = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Open versioned result bundle"
            )
            if directory:
                self._open_result_directory(directory)

        def _open_result_directory(self, directory):
            try:
                self._display_result(self.workflow.open_results(directory))
            except Exception as exc:
                self._result = None
                self.result_status.setPlainText(f"Unable to open result bundle: {exc}")
                self._show_error(f"Invalid result bundle: {exc}")

        def _display_result(self, result: SavedResult):
            self._result = result
            self.result_status.setPlainText(
                describe_saved_result(result)
                + "\n"
                + json.dumps(result.engineering_metrics, indent=2, allow_nan=False)
            )
            if (
                result.x_m is None
                or result.y_m is None
                or result.pressure_pa is None
                or result.film_m is None
            ):
                self.pressure_table.clear()
                self.film_table.clear()
                return
            self._populate_field_table(
                self.pressure_table, result.x_m, result.y_m, result.pressure_pa
            )
            self._populate_field_table(self.film_table, result.x_m, result.y_m, result.film_m)

        @staticmethod
        def _populate_field_table(table, x_m, y_m, field):
            ny, nx = field.shape
            table.setRowCount(ny)
            table.setColumnCount(nx)
            table.setHorizontalHeaderLabels([f"{x:.3e}" for x in x_m])
            table.setVerticalHeaderLabels([f"{y:.3e}" for y in y_m])
            for row in range(ny):
                for column in range(nx):
                    table.setItem(
                        row,
                        column,
                        QtWidgets.QTableWidgetItem(f"{field[row, column]:.6g}"),
                    )
            table.resizeColumnsToContents()

        def _show_error(self, message):
            self.status_label.setText(message)
            QtWidgets.QMessageBox.warning(self, "EHL Solver", message)

        def closeEvent(self, event):
            worker_active = (
                self.workflow.worker is not None and self.workflow.worker.is_alive
            )
            poller_active = self._poller is not None and self._poller.isRunning()
            if worker_active or poller_active:
                if worker_active:
                    self.workflow.request_cancel()
                    message = "Cancellation requested. Wait for the worker to stop before closing."
                else:
                    message = "Worker interface is finishing. Wait before closing."
                self.status_label.setText(message)
                event.ignore()
                return
            event.accept()

    return MainWindow()


def main() -> int:
    try:
        QtCore, QtWidgets = _load_qt()
    except GuiDependencyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = create_main_window(qt=(QtCore, QtWidgets))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
