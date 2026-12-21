"""Optional Qt desktop frontend for the shared contact workflows."""

from __future__ import annotations

import importlib
import json
import math
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

import numpy as np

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
from ehl_solver.constitutive import roelands_index_from_ambient_slope
from ehl_solver.hertz import line_contact_hertz
from ehl_solver.line_application_case import LineApplicationCase, line_application_case_from_config
from ehl_solver.property_load_newton import FORCE_RELATIVE_GATE
from ehl_solver.property_reynolds import JFO_COMPLEMENTARITY_GATE, MASS_BALANCE_GATE
from ehl_solver.prototype import (
    DEFAULT_MAXIMUM_PHYSICAL_NODES,
    TRUE_LINEAR_RESIDUAL_GATE,
    PointContactCase,
)
from ehl_solver.results import SavedResult, load_results, validate_diagnostic_record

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
_ADVANCED_FIELDS = (("maximum_physical_nodes", "Maximum grid nodes", int),)
_LINE_FIELDS = (
    ("line_load_n_m", "Line load [N/m]", float),
    ("radius_m", "Equivalent cylinder radius [m]", float),
    ("contact_modulus_pa", "Contact modulus [Pa]", float),
    ("viscosity_pa_s", "Ambient viscosity [Pa s]", float),
    ("density_kg_m3", "Density [kg/m^3]", float),
    ("viscosity_index", "Roelands viscosity index [-]", float),
    ("entrainment_m_s", "Mean entrainment [+x, m/s]", float),
    ("nx", "Grid nodes nx", int),
    ("domain_min_x_m", "x minimum [m]", float),
    ("domain_max_x_m", "x maximum [m]", float),
    ("film_scale_m", "Film scale [m]", float),
    ("elastic_reference_length_m", "Elastic reference length [m]", float),
    ("h0_lower_m", "Lower film-offset bracket [m]", float),
    ("h0_upper_m", "Upper film-offset bracket [m]", float),
)


def _default_line_case():
    hertz = line_contact_hertz(1000.0, 0.01, 113e9, 1.0)
    width = 20 * hertz.half_width_m
    return LineApplicationCase(
        line_load_n_m=1000.0, radius_m=0.01, contact_modulus_pa=113e9,
        viscosity_pa_s=0.04, density_kg_m3=850.0,
        viscosity_index=roelands_index_from_ambient_slope(2.21e-8, 0.04),
        entrainment_m_s=0.1, nx=65, domain_min_x_m=-width, domain_max_x_m=width,
        film_scale_m=0.25e-6, elastic_reference_length_m=width,
        h0_lower_m=0.1e-6, h0_upper_m=1e-6,
    )


class GuiDependencyError(RuntimeError):
    """Raised when the optional desktop dependency is not installed."""


def _qt_plugin_directory(qt_core, package_directory: Path) -> Path:
    candidates = (
        package_directory / "plugins",
        package_directory / "Qt" / "plugins",
        Path(
            qt_core.QLibraryInfo.path(
                qt_core.QLibraryInfo.LibraryPath.PluginsPath
            )
        ),
    )
    for candidate in candidates:
        if (candidate / "platforms").is_dir():
            return candidate
    raise GuiDependencyError(
        "The PySide6 installation is missing its Qt platform plugins; "
        'reinstall with `python -m pip install "ehl-solver[gui]"`.'
    )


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
    plugin_directory = _qt_plugin_directory(
        qt_core, Path(qt_package.__file__).resolve().parent
    )
    qt_core.QCoreApplication.addLibraryPath(str(plugin_directory))
    return qt_core, qt_widgets


def _gui_settings(qt_core):
    return qt_core.QSettings("EHL Solver", "EHL Solver")


def build_point_case(
    values: Mapping[str, str], base_case: PointContactCase | None = None
) -> PointContactCase:
    """Parse editable SI fields through the existing validated case model."""
    data = asdict(base_case or PointContactCase())
    for field in _CASE_FIELDS + _ADVANCED_FIELDS:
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

    def start_case(
        self, case: PointContactCase | LineApplicationCase, output_directory: str | Path,
        *, backend: Literal["auto", "cpu", "cuda"] = "cpu",
    ):
        if self.worker is not None and self.worker.is_alive:
            raise RuntimeError("an application worker is already running")
        request = ApplicationRunRequest(
            case=case,
            output_directory=Path(output_directory).expanduser().resolve(),
            plots=False,
            maximum_iterations=100 if isinstance(case, LineApplicationCase) else 30,
            backend=backend,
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
        if progress.phase == "preflight" and progress.backend is not None:
            data = progress.backend
            return (
                f"Backend: {data.requested} -> {data.selected}. "
                f"{data.detail}"
            )
        if progress.phase == "solver_iteration":
            details = [f"Newton {progress.iteration}/{progress.maximum_iterations}"]
            if progress.force_n is not None:
                details.append(f"force {progress.force_n:.6g} N")
            if progress.mass_maximum is not None:
                details.append(f"mass residual {progress.mass_maximum:.3e}")
            if progress.central_film_m is not None:
                details.append(f"central film {progress.central_film_m:.6g} m")
            return " | ".join(details)
        if progress.phase == "solver_diagnostic" and progress.diagnostic is not None:
            data = progress.diagnostic
            stage = str(data.get("stage", "unavailable"))
            if data.get("solver") == "line_picard" and stage != "line_coupling_iteration":
                return f"Line solver: {stage}"
            if stage == "line_coupling_iteration":
                return (
                    f"Line coupling {data.get('coupling_iteration', 'unavailable')} "
                    f"| compliance {data.get('compliance_factor', 'unavailable')} "
                    f"| mass {data.get('mass_maximum', 'unavailable')}"
                )
            if stage in {"line_search_trial", "line_search_revision", "line_search_selection"}:
                return (
                    f"{stage}: alpha={data.get('alpha', 'unavailable')}, "
                    f"accepted={data.get('accepted', 'unavailable')}, "
                    f"reason={data.get('reason', 'unavailable')}"
                )
            if stage in {"linear_rejected", "correction_failed"}:
                return f"{stage}: {data.get('reason', 'unavailable')}"
            return f"Newton {data.get('iteration', 'unavailable')} | {stage}"
        return f"{progress.phase}: {progress.status}"
    if event.kind == "error" and event.error is not None:
        return f"Worker error [{event.error.code}]: {event.error.message}"
    if event.kind == "interrupted" and event.error is not None:
        return f"Interrupted [{event.error.code}]: {event.error.message}"
    if event.result is not None:
        return f"{event.kind}: {event.result.status}"
    return event.kind


def _diagnostic_sample(iteration, audit, force_relative_error):
    """Validate existing dimensionless audit values without replacing missing data."""
    if type(iteration) is not int or iteration < 0 or not isinstance(audit, Mapping):
        raise ValueError("invalid Newton diagnostic iteration or audit")
    values = {}
    for label, value in (
        ("local mass", audit.get("relative_local_balance")),
        ("global mass", audit.get("relative_global_balance")),
        ("JFO complementarity", audit.get("maximum_complementarity")),
        ("relative force", force_relative_error),
    ):
        if value is None:
            values[label] = None
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} diagnostic is not numeric")
        elif not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} diagnostic must be finite and nonnegative")
        else:
            values[label] = float(value)
    return iteration, values


def _saved_diagnostic_samples(report):
    rows = report.get("iterations")
    if rows is None:
        return []
    if not isinstance(rows, (list, tuple)):
        raise ValueError("saved Newton diagnostic history is not a list")
    case = report.get("case")
    target = case.get("load_n") if isinstance(case, Mapping) else None
    result = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("invalid saved Newton diagnostic record")
        force = row.get("load_n")
        relative = None
        if force is not None and target is not None:
            if (
                isinstance(force, bool) or not isinstance(force, (int, float))
                or isinstance(target, bool) or not isinstance(target, (int, float))
                or not math.isfinite(force) or not math.isfinite(target) or target <= 0
            ):
                raise ValueError("invalid saved force or target load")
            relative = abs(force / target - 1)
        result.append(_diagnostic_sample(row.get("iteration"), row.get("audit"), relative))
    if any(b[0] <= a[0] for a, b in zip(result, result[1:], strict=False)):
        raise ValueError("saved Newton diagnostic iterations are not strictly ordered")
    return result


def _describe_diagnostic_sample(sample):
    values = sample[1]
    return "; ".join(
        f"{label}: {'unavailable' if value is None else f'{value:.3e}'}"
        for label, value in values.items()
    )


def describe_solver_diagnostic(data):
    def field(name):
        value = data.get(name)
        if value is None:
            return "unavailable"
        if isinstance(value, float):
            return f"{value:.4g}" if math.isfinite(value) else "invalid"
        return str(value)

    stage = data.get("stage", "unavailable")
    true_status = data.get("gmres_true_residual_status", "not_computed")
    if data.get("gmres_true_relative_residual") is None:
        true_status = "not_computed"
    estimate_status = "current" if stage in {"gmres", "gmres_restart"} else "stale/unavailable"
    search = ""
    if stage in {"line_search_trial", "line_search_revision", "line_search_selection"}:
        search = (
            f"; step={field('alpha')}, accepted={field('accepted')}, "
            f"reason={field('reason')}"
        )
    elif stage == "correction_complete":
        search = f"; final step={field('alpha')}, accepted={field('accepted')}"
    return (
        f"CPU | phase={stage} | Newton={field('iteration')} | model={field('recovery')} | "
        f"GMRES iteration={field('gmres_solve_iteration')}, "
        f"restart={field('gmres_restart_count')}, RHS={field('gmres_rhs_kind')} | "
        f"estimated (left-preconditioned)={field('gmres_residual_estimate')} "
        f"({estimate_status}) | "
        f"true relative={field('gmres_true_relative_residual')} "
        f"({true_status}, RHS={field('gmres_true_residual_rhs_kind')}) | "
        f"nonlinear L2={field('nonlinear_residual_l2')} (correction-start sample; no gate) | "
        f"correction elapsed={field('correction_elapsed_seconds')} s | "
        f"process RSS={field('process_rss_bytes')} bytes; "
        f"available RAM={field('available_ram_bytes')} bytes "
        f"(sample Unix time={field('memory_sample_unix_seconds')}){search}"
    )


def describe_saved_result(result: SavedResult) -> str:
    schema = "legacy" if result.schema_version is None else str(result.schema_version)
    lines = [
        f"Bundle schema: {schema}",
        f"Run status: {result.run_status}",
        f"Classification: {result.classification}",
        f"Numerical qualification: {result.qualification_status}",
        f"Provenance: {result.provenance_status}",
        f"Artifact integrity: {result.integrity_status}",
        "Physical validation: not established",
    ]
    runtime = result.report.get("runtime")
    backend = runtime.get("backend") if isinstance(runtime, Mapping) else None
    if isinstance(backend, Mapping):
        lines.append(
            f"Backend: {backend.get('requested', 'unavailable')} -> "
            f"{backend.get('selected', 'unavailable')}"
        )
    if result.manifest is not None and result.manifest.get("field_archive_error"):
        lines.append(f"Field archive unavailable: {result.manifest['field_archive_error']}")
    return "\n".join(lines)


def describe_field_metrics(result: SavedResult) -> str:
    metrics = result.engineering_metrics.get("field_derived")
    if not isinstance(metrics, Mapping):
        return "Field-derived force and moments: unavailable (no field archive)."

    def format_value(value, unit):
        return "unavailable" if value is None else f"{float(value):.6g} {unit}"

    def format_coordinate(value):
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return f"{float(value[0]):.6g} m"
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return "unavailable"
        return f"({float(value[0]):.6g}, {float(value[1]):.6g}) m"

    if result.case_type == "classical_line_contact":
        return "\n".join((
            "Field-derived line-contact metrics:",
            f"Integrated line load: {format_value(metrics.get('line_load_n_m'), 'N/m')}",
            f"Peak pressure: {format_value(metrics.get('peak_pressure_pa'), 'Pa')} "
            f"at {format_coordinate(metrics.get('peak_pressure_coordinate_m'))}",
            f"Minimum film: {format_value(metrics.get('minimum_film_m'), 'm')} "
            f"at {format_coordinate(metrics.get('minimum_film_coordinate_m'))}",
        ))
    return "\n".join(
        (
            "Field-derived engineering metrics (nested trapezoidal integration):",
            f"Integrated force: {format_value(metrics.get('integrated_force_n'), 'N')}",
            "First moment integral x*p dA: "
            f"{format_value(metrics.get('pressure_first_moment_x_n_m'), 'N m')}",
            "First moment integral y*p dA: "
            f"{format_value(metrics.get('pressure_first_moment_y_n_m'), 'N m')}",
            f"Peak pressure: {format_value(metrics.get('peak_pressure_pa'), 'Pa')} "
            f"at {format_coordinate(metrics.get('peak_pressure_coordinate_m'))}",
            f"Minimum film: {format_value(metrics.get('minimum_film_m'), 'm')} "
            f"at {format_coordinate(metrics.get('minimum_film_coordinate_m'))}",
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


def create_main_window(*, workflow: GuiWorkflow | None = None, qt=None, settings=None):
    """Create the Qt window lazily so CPU-only installs can import this module."""
    QtCore, QtWidgets = _load_qt() if qt is None else qt
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure

    from ehl_solver.visualization import plot_run_summary

    WorkerPoller = _make_poller_class(QtCore)

    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.workflow = workflow or GuiWorkflow()
            self.settings = settings if settings is not None else _gui_settings(QtCore)
            self._base_case = PointContactCase()
            self._line_case = _default_line_case()
            self._poller = None
            self._result: SavedResult | None = None
            self._terminal_event_received = False
            self._figure = None
            self._plot_canvas = None
            self._plot_toolbar = None
            self._pressure_axes = None
            self._film_axes = None
            self._diagnostic_samples = []
            self._solver_events = deque(maxlen=20000)
            self._solver_event_status = "unavailable"
            self._diagnostics_dirty = False
            self.setWindowTitle("EHL Solver - Contact Workflows")
            self.resize(1100, 800)
            self._build_ui()
            self._diagnostics_timer = QtCore.QTimer(self)
            self._diagnostics_timer.setInterval(250)
            self._diagnostics_timer.timeout.connect(self._refresh_diagnostics)
            self._diagnostics_timer.start()
            self._populate_case(self._base_case)
            self._populate_line_case(self._line_case)
            self.case_edits["maximum_physical_nodes"].setText(
                str(self.settings.value("maximum_physical_nodes", DEFAULT_MAXIMUM_PHYSICAL_NODES))
            )

        def _build_ui(self):
            central = QtWidgets.QWidget(self)
            root_layout = QtWidgets.QVBoxLayout(central)
            type_row = QtWidgets.QHBoxLayout()
            self.contact_combo = QtWidgets.QComboBox()
            self.contact_combo.addItem("Circular point contact", "circular_point_contact")
            self.contact_combo.addItem("Classical line contact", "classical_line_contact")
            type_row.addWidget(QtWidgets.QLabel("Contact type"))
            type_row.addWidget(self.contact_combo)
            self.backend_combo = QtWidgets.QComboBox()
            self.backend_combo.addItem("CPU", "cpu")
            self.backend_combo.addItem("Auto", "auto")
            self.backend_combo.addItem("CUDA", "cuda")
            type_row.addWidget(QtWidgets.QLabel("Backend"))
            type_row.addWidget(self.backend_combo)
            root_layout.addLayout(type_row)
            case_group = QtWidgets.QGroupBox("Circular point-contact case (SI units)")
            self.point_group = case_group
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
            self.line_group = QtWidgets.QGroupBox("Classical line-contact case (SI units)")
            line_layout = QtWidgets.QGridLayout(self.line_group)
            self.line_edits = {}
            for index, (key, label, _) in enumerate(_LINE_FIELDS):
                edit = QtWidgets.QLineEdit()
                self.line_edits[key] = edit
                line_layout.addWidget(QtWidgets.QLabel(label), index // 3, (index % 3) * 2)
                line_layout.addWidget(edit, index // 3, (index % 3) * 2 + 1)
            self.load_line_case_button = QtWidgets.QPushButton("Load case JSON")
            self.load_line_case_button.clicked.connect(self._choose_case)
            line_layout.addWidget(self.load_line_case_button, 4, 4, 1, 2)
            root_layout.addWidget(self.line_group)
            self.line_group.hide()

            advanced_group = QtWidgets.QGroupBox("Advanced settings")
            self.point_advanced_group = advanced_group
            advanced_layout = QtWidgets.QHBoxLayout(advanced_group)
            limit_edit = QtWidgets.QLineEdit()
            self.case_edits["maximum_physical_nodes"] = limit_edit
            limit_edit.setToolTip(
                "Supported limits: 20000, 30000, 40000, 50000, 70000, "
                "100000, 300000, 1100000."
            )
            advanced_layout.addWidget(QtWidgets.QLabel("Maximum grid nodes"))
            advanced_layout.addWidget(limit_edit)
            self.grid_nodes_label = QtWidgets.QLabel()
            advanced_layout.addWidget(self.grid_nodes_label, 1)
            root_layout.addWidget(advanced_group)
            self.contact_combo.currentIndexChanged.connect(self._change_contact_type)
            for key in ("ny", "nx", "maximum_physical_nodes"):
                self.case_edits[key].textChanged.connect(self._update_grid_nodes)
            limit_edit.editingFinished.connect(self._save_node_limit)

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

            self.status_label = QtWidgets.QLabel("Ready. Select a contact type and backend.")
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
            plot_group = QtWidgets.QGroupBox("Read-only saved-result fields")
            self.plot_layout = QtWidgets.QVBoxLayout(plot_group)
            self.plot_placeholder = QtWidgets.QLabel(
                "Open a saved result bundle to view pressure and film fields."
            )
            self.plot_placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.plot_layout.addWidget(self.plot_placeholder)
            self.coordinate_label = QtWidgets.QLabel(
                "Move the pointer over a field map to inspect physical coordinates."
            )
            self.plot_layout.addWidget(self.coordinate_label)
            tabs = QtWidgets.QTabWidget()
            tabs.addTab(plot_group, "Results")
            diagnostics = QtWidgets.QWidget()
            diagnostic_layout = QtWidgets.QVBoxLayout(diagnostics)
            self.diagnostic_status = QtWidgets.QLabel(
                "No solver diagnostics available yet."
            )
            self.diagnostic_status.setWordWrap(True)
            diagnostic_layout.addWidget(self.diagnostic_status)
            self.diagnostic_figure = Figure(figsize=(7, 4))
            self.diagnostic_axes, self.gmres_axes = self.diagnostic_figure.subplots(2, 1)
            self.diagnostic_canvas = FigureCanvasQTAgg(self.diagnostic_figure)
            diagnostic_layout.addWidget(self.diagnostic_canvas, 1)
            tabs.addTab(diagnostics, "Convergence")
            root_layout.addWidget(tabs, 1)
            self.setCentralWidget(central)

        def _refresh_diagnostics(self):
            if not self._diagnostics_dirty:
                return
            self._diagnostics_dirty = False
            axes = self.diagnostic_axes
            axes.clear()
            line_events = [r for r in self._solver_events
                           if r.get("stage") == "line_coupling_iteration"]
            if line_events:
                for label, field in (
                    ("Mass maximum", "mass_maximum"),
                    ("Film defect", "film_defect_scaled"),
                    ("Pressure update", "pressure_update_relative"),
                ):
                    points = [
                        (r["sequence"], r[field]) for r in line_events
                        if isinstance(r.get(field), (int, float))
                        and math.isfinite(r[field]) and r[field] > 0
                    ]
                    if points:
                        axes.semilogy(
                            [p[0] for p in points], [p[1] for p in points], label=label
                        )
                axes.axhline(1e-8, color="grey", linestyle="--", label="Coupling gates 1e-8")
                axes.set_xlabel("Diagnostic event sequence (all load trials)")
                axes.set_ylabel("Dimensionless diagnostic")
                axes.legend(fontsize="small")
                self.gmres_axes.clear()
                self.gmres_axes.text(
                    0.5, 0.5, "Line Picard solver: GMRES diagnostics not applicable",
                    ha="center", va="center", transform=self.gmres_axes.transAxes,
                )
                self.diagnostic_figure.tight_layout()
                self.diagnostic_canvas.draw_idle()
                return
            for label in ("local mass", "global mass", "JFO complementarity", "relative force"):
                points = [
                    (iteration, values[label])
                    for iteration, values in self._diagnostic_samples
                    if values[label] is not None and values[label] > 0
                ]
                if points:
                    axes.semilogy([p[0] for p in points], [p[1] for p in points], label=label)
            nonlinear = [
                (r["iteration"], r["nonlinear_residual_l2"])
                for r in self._solver_events
                if r.get("stage") == "correction_start"
                and isinstance(r.get("iteration"), int)
                and isinstance(r.get("nonlinear_residual_l2"), (int, float))
                and r["nonlinear_residual_l2"] > 0
            ]
            if nonlinear:
                axes.semilogy(
                    [p[0] for p in nonlinear], [p[1] for p in nonlinear],
                    label="nonlinear L2 (no gate)",
                )
            axes.axhline(
                MASS_BALANCE_GATE, color="grey", linestyle="--",
                label=f"mass gate {MASS_BALANCE_GATE:.0e}",
            )
            axes.axhline(
                JFO_COMPLEMENTARITY_GATE, color="orange", linestyle=":",
                label=f"JFO gate {JFO_COMPLEMENTARITY_GATE:.0e}",
            )
            axes.axhline(
                FORCE_RELATIVE_GATE, color="black", linestyle=":",
                label=f"force gate {FORCE_RELATIVE_GATE:.0e}",
            )
            axes.set_yscale("log")
            axes.set_xlabel("Newton state")
            axes.set_ylabel("Dimensionless diagnostic")
            axes.legend(fontsize="small")
            linear = self.gmres_axes
            linear.clear()
            for label, field, stages in (
                ("GMRES estimate (preconditioned)", "gmres_residual_estimate",
                 {"gmres", "gmres_restart"}),
                ("GMRES true relative residual", "gmres_true_relative_residual",
                 {"gmres_true_residual"}),
            ):
                points = [
                    (r["sequence"], r[field]) for r in self._solver_events
                    if r.get("stage") in stages
                    and (field != "gmres_true_relative_residual"
                         or r.get("gmres_true_residual_status") == "current")
                    and isinstance(r.get("sequence"), int)
                    and isinstance(r.get(field), (int, float))
                    and math.isfinite(r[field]) and r[field] > 0
                ]
                if points:
                    linear.semilogy(
                        [p[0] for p in points], [p[1] for p in points],
                        marker=".", linestyle="None", label=label,
                    )
            linear.axhline(
                TRUE_LINEAR_RESIDUAL_GATE, color="black", linestyle=":",
                label=f"true residual gate {TRUE_LINEAR_RESIDUAL_GATE:.0e}",
            )
            linear.set_yscale("log")
            linear.set_xlabel("Diagnostic event sequence (all RHS)")
            linear.set_ylabel("Linear residual (different scalings)")
            linear.legend(fontsize="small")
            self.diagnostic_figure.tight_layout()
            self.diagnostic_canvas.draw_idle()

        def _node_limit(self):
            value = int(self.case_edits["maximum_physical_nodes"].text().strip())
            return PointContactCase(maximum_physical_nodes=value).maximum_physical_nodes

        def _change_contact_type(self):
            is_line = self.contact_combo.currentData() == "classical_line_contact"
            self.point_group.setVisible(not is_line)
            self.point_advanced_group.setVisible(not is_line)
            self.line_group.setVisible(is_line)

        def _populate_line_case(self, case):
            self._line_case = case
            values = asdict(case)
            for key, _, _ in _LINE_FIELDS:
                self.line_edits[key].setText(str(values[key]))

        def _save_node_limit(self):
            try:
                value = self._node_limit()
            except ValueError as exc:
                self.status_label.setText(f"Invalid maximum grid nodes: {exc}")
                return False
            self.settings.setValue("maximum_physical_nodes", value)
            self.settings.sync()
            if self.settings.status() != QtCore.QSettings.Status.NoError:
                self.status_label.setText("Unable to save maximum grid nodes to GUI settings.")
                return False
            return True

        def _update_grid_nodes(self):
            try:
                nodes = int(self.case_edits["ny"].text()) * int(self.case_edits["nx"].text())
                nodes_text = str(nodes)
            except ValueError:
                nodes_text = "invalid grid"
            limit = self.case_edits["maximum_physical_nodes"].text().strip() or "unset"
            self.grid_nodes_label.setText(f"Grid nodes: {nodes_text}; limit: {limit}")

        def _populate_case(self, case: PointContactCase):
            self._base_case = case
            values = asdict(case)
            for field in _CASE_FIELDS:
                key = field[0]
                self.case_edits[key].setText(str(values[key]))
            self.transport_combo.setCurrentText(case.transport)

        def _read_case(self):
            if self.contact_combo.currentData() == "classical_line_contact":
                values = {
                    key: converter(self.line_edits[key].text().strip())
                    for key, _, converter in _LINE_FIELDS
                }
                self._line_case = LineApplicationCase(**values)
                return self._line_case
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
                values = json.loads(Path(path).read_text(encoding="utf-8"))
                if isinstance(values, dict) and values.get("type") == "classical_line_contact":
                    case = line_application_case_from_config(values)
                    self._populate_line_case(case)
                    self.contact_combo.setCurrentIndex(1)
                else:
                    case = load_point_case(path, maximum_physical_nodes=self._node_limit())
                    self._populate_case(case)
                    self.contact_combo.setCurrentIndex(0)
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
                if isinstance(case, PointContactCase) and not self._save_node_limit():
                    raise ValueError("Unable to persist maximum grid nodes in GUI settings.")
                output = self.output_edit.text().strip()
                if not output:
                    raise ValueError("Choose a new run output directory.")
                preflight = self.workflow.start_case(
                    case, output, backend=self.backend_combo.currentData()
                )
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
            self._diagnostic_samples = []
            self._solver_events.clear()
            self._solver_event_status = "live"
            self._diagnostics_dirty = True
            self._terminal_event_received = False
            self.run_button.setEnabled(False)
            self.cancel_button.setEnabled(True)
            self.progress_bar.setValue(0)
            self.status_label.setText(f"{preflight.backend.selected.upper()} worker started.")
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

        def _handle_solver_diagnostic(self, data):
            try:
                validate_diagnostic_record(data)
                if self._solver_events and data["sequence"] <= self._solver_events[-1]["sequence"]:
                    raise ValueError("out-of-order solver diagnostics")
            except ValueError as exc:
                self.diagnostic_status.setText(f"Invalid diagnostics: {exc}")
                return
            if len(self._solver_events) == self._solver_events.maxlen:
                self._solver_event_status = "live windowed; complete journal saved"
            self._solver_events.append(data)
            self._diagnostics_dirty = True
            if data.get("solver") == "line_picard":
                self.diagnostic_status.setText(
                    f"Line solver: {data.get('stage')}; "
                    f"Diagnostic history: {self._solver_event_status}."
                )
                return
            self.diagnostic_status.setText(
                f"{describe_solver_diagnostic(data)} | {self._solver_event_status}. "
                "Only current independently checked true residuals are plotted."
            )

        def _handle_worker_event(self, event: ApplicationWorkerEvent):
            message = describe_worker_event(event)
            self.event_log.appendPlainText(message)
            if event.kind == "progress" and event.progress is not None:
                progress = event.progress
                if progress.phase == "solver_diagnostic" and progress.diagnostic is not None:
                    self._handle_solver_diagnostic(progress.diagnostic)
                if progress.phase == "solver_iteration" and progress.mass_audit is not None:
                    try:
                        sample = _diagnostic_sample(
                            progress.iteration, progress.mass_audit, progress.relative_force_error
                        )
                        if (
                            self._diagnostic_samples
                            and sample[0] <= self._diagnostic_samples[-1][0]
                        ):
                            raise ValueError(
                                "Newton diagnostic iterations are not strictly ordered"
                            )
                        self._diagnostic_samples.append(sample)
                        self._diagnostics_dirty = True
                        missing = [
                            label for label, value in sample[1].items() if value is None
                        ]
                        elapsed = progress.elapsed_seconds
                        if (
                            isinstance(elapsed, (int, float))
                            and not isinstance(elapsed, bool)
                            and math.isfinite(elapsed)
                            and elapsed >= 0
                        ):
                            elapsed_text = f"{elapsed:.1f} s"
                        else:
                            elapsed_text = "unavailable"
                        missing_text = (
                            f" Missing: {', '.join(missing)}." if missing else ""
                        )
                        self.diagnostic_status.setText(
                            f"Newton state {sample[0]}; CPU; elapsed "
                            f"{elapsed_text}. "
                            f"{_describe_diagnostic_sample(sample)}. "
                            "GMRES details are shown when available; "
                            "zero values are omitted from logarithmic plots."
                            f"{missing_text}"
                        )
                    except ValueError as exc:
                        self.diagnostic_status.setText(f"Invalid diagnostics: {exc}")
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
                    self.result_status.setPlainText(
                        f"Saved result unavailable: {type(exc).__name__}: {exc}"
                    )

        def _poller_finished(self):
            if self._poller is not None:
                self._poller.deleteLater()
                self._poller = None
            self.run_button.setEnabled(True)
            if not self._terminal_event_received and self.workflow.worker is not None:
                self.workflow.finish_worker()

        def _choose_results(self):
            directory = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Open saved result bundle"
            )
            if directory:
                self._open_result_directory(directory)

        def _confirm_legacy_bundle(self):
            answer = QtWidgets.QMessageBox.question(
                self,
                "Legacy result bundle",
                "This bundle has no versioned manifest. Open it using explicit "
                "legacy compatibility? Its provenance will remain incomplete "
                "and it will not be upgraded to a qualified result.",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            return answer == QtWidgets.QMessageBox.StandardButton.Yes

        def _show_result_error(self, message):
            self._result = None
            self._clear_visualization("No visualization is available for this result.")
            self.result_status.setPlainText(f"Unable to open result bundle: {message}")
            self._show_error(f"Invalid result bundle: {message}")

        def _open_result_directory(self, directory):
            try:
                result = self.workflow.open_results(directory)
            except ValueError as exc:
                if "pass compatibility='legacy'" not in str(exc):
                    self._show_result_error(str(exc))
                    return
                if not self._confirm_legacy_bundle():
                    self.status_label.setText(
                        "Legacy result not opened; explicit compatibility was declined."
                    )
                    return
                try:
                    result = self.workflow.open_results(
                        directory, compatibility="legacy"
                    )
                except Exception as legacy_exc:
                    self._show_result_error(str(legacy_exc))
                    return
            except Exception as exc:
                self._show_result_error(str(exc))
                return
            self._display_result(result)

        def _display_result(self, result: SavedResult):
            self._result = result
            self._solver_events.clear()
            self._solver_events.extend(result.diagnostic_history)
            self._solver_event_status = result.diagnostic_history_status
            try:
                self._diagnostic_samples = _saved_diagnostic_samples(result.report)
                latest = (
                    f" Latest: {_describe_diagnostic_sample(self._diagnostic_samples[-1])}."
                    if self._diagnostic_samples else " No saved Newton states are available."
                )
                self.diagnostic_status.setText(
                    f"Saved Newton states: {len(self._diagnostic_samples)}; "
                    f"diagnostic history: {result.diagnostic_history_status} "
                    f"({len(self._solver_events)} displayed records). "
                    + (
                        f"Latest: {describe_solver_diagnostic(self._solver_events[-1])}. "
                        if self._solver_events else
                        "GMRES, nonlinear L2, timing and RAM unavailable. "
                    )
                    +
                    f"Zero values are omitted from logarithmic plots.{latest}"
                )
                if result.case_type == "classical_line_contact":
                    self.diagnostic_status.setText(
                        f"Line coupling diagnostics: {result.diagnostic_history_status} "
                        f"({len(self._solver_events)} displayed records). "
                        "GMRES diagnostics are not applicable."
                    )
            except ValueError as exc:
                self._diagnostic_samples = []
                self.diagnostic_status.setText(f"Invalid saved diagnostics: {exc}")
            self._diagnostics_dirty = True
            self.result_status.setPlainText(
                describe_saved_result(result)
                + "\n"
                + describe_field_metrics(result)
            )
            if (
                result.x_m is None
                or result.pressure_pa is None
                or result.film_m is None
                or (result.case_type != "classical_line_contact" and result.y_m is None)
            ):
                self._clear_visualization(
                    "No field arrays are available in this result bundle."
                )
                return
            self._clear_visualization()
            if result.case_type == "classical_line_contact":
                figure = Figure(figsize=(10, 7))
                pressure_axes, film_axes = figure.subplots(2, 1, sharex=True)
                x = result.x_m * 1e3
                pressure = result.pressure_pa * 1e-9
                film = result.film_m * 1e9
                pressure_axes.plot(x, pressure)
                peak = int(np.argmax(pressure))
                pressure_axes.plot(x[peak], pressure[peak], "ro", label="Maximum pressure")
                pressure_axes.set_ylabel("Pressure [GPa]")
                pressure_axes.legend()
                film_axes.plot(x, film)
                minimum = int(np.argmin(film))
                film_axes.plot(x[minimum], film[minimum], "ro", label="Minimum film")
                film_axes.set_xlabel("x [mm] (entrainment +x)")
                film_axes.set_ylabel("Film thickness [nm]")
                film_axes.legend()
                figure.suptitle(f"Line contact: {result.qualification_status}")
                figure.tight_layout()
                self._figure = figure
                self._plot_canvas = FigureCanvasQTAgg(figure)
                self._plot_canvas.setParent(self)
                self._plot_toolbar = NavigationToolbar2QT(self._plot_canvas, self)
                self.plot_layout.insertWidget(0, self._plot_toolbar)
                self.plot_layout.insertWidget(1, self._plot_canvas, 1)
                self.plot_placeholder.hide()
                self._pressure_axes = pressure_axes
                self._film_axes = film_axes
                self._plot_canvas.mpl_connect("motion_notify_event", self._inspect_plot_coordinate)
                self._plot_canvas.draw_idle()
                return
            report_audit = result.report.get("independent_audit")
            try:
                figure, _, _ = plot_run_summary(
                    result.x_m,
                    result.y_m,
                    result.pressure_pa,
                    result.film_m,
                    load_n=float(result.case_configuration.get("load_n", 0.0)),
                    formulation="saved-result",
                    status=(
                        "accepted_numerical_root"
                        if result.classification == "accepted_root"
                        and result.qualification_status == "numerically_accepted"
                        else result.classification
                    ),
                    force_audit=(
                        report_audit if isinstance(report_audit, dict) else None
                    ),
                    backend="Saved result",
                    figure=Figure(figsize=(14, 10)),
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                self._clear_visualization("Unable to render this result's fields.")
                self.result_status.appendPlainText(
                    f"\nVisualization unavailable: {type(exc).__name__}: {exc}"
                )
                return
            self._figure = figure
            self._plot_canvas = FigureCanvasQTAgg(figure)
            self._plot_canvas.setParent(self)
            self._plot_toolbar = NavigationToolbar2QT(self._plot_canvas, self)
            self.plot_layout.insertWidget(0, self._plot_toolbar)
            self.plot_layout.insertWidget(1, self._plot_canvas, 1)
            self.plot_placeholder.hide()
            self._pressure_axes = next(
                axes
                for axes in figure.axes
                if axes.get_title() == "Unfiltered pressure field"
            )
            self._film_axes = next(
                axes
                for axes in figure.axes
                if axes.get_title().startswith("Film-thickness field")
            )
            self._plot_canvas.mpl_connect(
                "motion_notify_event", self._inspect_plot_coordinate
            )
            self._plot_canvas.draw_idle()

        def _clear_visualization(self, message=None):
            for widget in (self._plot_toolbar, self._plot_canvas):
                if widget is not None:
                    self.plot_layout.removeWidget(widget)
                    widget.setParent(None)
                    widget.deleteLater()
            if self._figure is not None:
                self._figure.clear()
            self._figure = None
            self._plot_toolbar = None
            self._plot_canvas = None
            self._pressure_axes = None
            self._film_axes = None
            if message is not None:
                self.plot_placeholder.setText(message)
            self.plot_placeholder.show()
            self.coordinate_label.setText(
                "Move the pointer over a field map to inspect physical coordinates."
            )

        def _inspect_plot_coordinate(self, event):
            result = self._result
            if (
                result is None
                or result.x_m is None
                or result.pressure_pa is None
                or result.film_m is None
                or event.inaxes not in (self._pressure_axes, self._film_axes)
                or event.xdata is None
            ):
                return
            x_mm = result.x_m * 1e3
            if result.case_type == "classical_line_contact":
                column = int(np.argmin(np.abs(x_mm - event.xdata)))
                if event.inaxes is self._pressure_axes:
                    label = f"p={result.pressure_pa[column] * 1e-9:.6g} GPa"
                else:
                    label = f"h={result.film_m[column] * 1e9:.6g} nm"
                self.coordinate_label.setText(
                    f"x={event.xdata:.6g} mm; nearest node {x_mm[column]:.6g} mm, {label}"
                )
                return
            if result.y_m is None or event.ydata is None:
                return
            y_mm = result.y_m * 1e3
            column = int(np.argmin(np.abs(x_mm - event.xdata)))
            row = int(np.argmin(np.abs(y_mm - event.ydata)))
            if event.inaxes is self._pressure_axes:
                value = result.pressure_pa[row, column] * 1e-9
                label = f"p={value:.6g} GPa"
            else:
                value = result.film_m[row, column] * 1e9
                label = f"h={value:.6g} nm"
            self.coordinate_label.setText(
                f"x={event.xdata:.6g} mm, y={event.ydata:.6g} mm; "
                f"nearest grid node ({x_mm[column]:.6g}, {y_mm[row]:.6g}) mm, "
                f"{label}"
            )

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
