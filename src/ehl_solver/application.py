"""Shared application workflow for stationary contact solvers."""

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import scipy
from scipy.fft import next_fast_len

from ehl_solver.application_backend import BackendAssessment, assess_backend
from ehl_solver.elasticity import fft_workspace_estimate
from ehl_solver.heartbeat import SolverHeartbeat
from ehl_solver.line_application_case import LineApplicationCase
from ehl_solver.point_cuda import PointCudaCorrection, PointCudaExecutionError
from ehl_solver.property_coupled import PropertyCoupledSolution
from ehl_solver.property_load_newton import (
    PropertyLoadNewtonError,
    PropertyStateObserverError,
    _solve_property_load_state,
)
from ehl_solver.property_warm import WarmPropertyRoot
from ehl_solver.prototype import (
    DEFAULT_MAXIMUM_PHYSICAL_NODES,
    PointContactCase,
    audit_history,
    audit_root,
    hertz_guess,
    transfer_guess,
)
from ehl_solver.resource_monitor import available_physical_memory_bytes, process_working_set_bytes
from ehl_solver.results import write_result_manifest
from ehl_solver.visualization import write_run_summary


@dataclass(frozen=True)
class ApplicationRunRequest:
    case: PointContactCase | LineApplicationCase
    output_directory: Path
    seed_directory: Path | None = None
    maximum_iterations: int = 30
    plots: bool = True
    workspace_limit_bytes: int = 2**30
    backend: Literal["auto", "cpu", "cuda"] = "cpu"

    def __post_init__(self):
        if self.backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("backend must be 'auto', 'cpu', or 'cuda'")
        object.__setattr__(self, "output_directory", Path(self.output_directory))
        if self.seed_directory is not None:
            object.__setattr__(self, "seed_directory", Path(self.seed_directory))


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    status: Literal["pass", "warning", "blocker"]
    detail: str


@dataclass(frozen=True)
class CasePreflight:
    schema_version: int
    ready: bool
    grid_nodes: int
    fft_workspace_bytes: int
    workspace_limit_bytes: int
    checks: tuple[PreflightCheck, ...]
    backend: BackendAssessment | None = None


@dataclass(frozen=True)
class ApplicationProgress:
    phase: Literal["preflight", "solver_iteration", "solver_diagnostic", "finished"]
    status: str
    iteration: int | None
    maximum_iterations: int
    force_n: float | None = None
    mass_maximum: float | None = None
    central_film_m: float | None = None
    mass_audit: Mapping[str, float] | None = None
    relative_force_error: float | None = None
    elapsed_seconds: float | None = None
    diagnostic: Mapping[str, object] | None = None
    backend: BackendAssessment | None = None


@dataclass(frozen=True)
class ApplicationRunResult:
    schema_version: int
    case: PointContactCase | LineApplicationCase
    status: str
    accepted: bool
    output_directory: Path
    report_path: Path
    summary_path: Path
    solution_path: Path | None
    independent_audit: Mapping[str, object] | None
    report: Mapping[str, object]
    preflight: CasePreflight


class ApplicationError(RuntimeError):
    def __init__(
        self,
        code: str,
        phase: str,
        message: str,
        *,
        output_directory: Path | None = None,
        preflight: CasePreflight | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.output_directory = output_directory
        self.preflight = preflight


class _ProgressCallbackFailure(RuntimeError):
    pass


class _CancellationRequested(RuntimeError):
    pass


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def load_point_case(
    path: str | Path | None = None, *, maximum_physical_nodes: int | None = None
) -> PointContactCase:
    """Load the existing flat SI JSON format into the validated case model."""
    if path is None:
        values = {}
    else:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Point-contact case JSON must be an object")
    if maximum_physical_nodes is not None:
        values["maximum_physical_nodes"] = maximum_physical_nodes
    return PointContactCase(**values)


def preflight_run(request: ApplicationRunRequest) -> CasePreflight:
    """Check request, output, seed artifact presence and the solver FFT guard."""
    if not isinstance(request, ApplicationRunRequest):
        raise TypeError("request must be an ApplicationRunRequest")
    if isinstance(request.case, LineApplicationCase):
        case = request.case
        fft_bytes = 64 * next_fast_len(3 * case.nx - 2)
        workspace_valid = (
            type(request.workspace_limit_bytes) is int and request.workspace_limit_bytes > 0
        )
        workspace_fits = (
            workspace_valid
            and fft_bytes <= min(request.workspace_limit_bytes, 2**28)
        )
        iteration_valid = (
            type(request.maximum_iterations) is int and 1 <= request.maximum_iterations <= 100
        )
        backend = assess_backend(request.backend, is_line=True, fft_bytes=fft_bytes)
        checks = (
            PreflightCheck("case_validation", "pass", "Line-contact SI inputs validated."),
            PreflightCheck("backend", backend.status, backend.detail),
            PreflightCheck(
                "iteration_budget", "pass" if iteration_valid else "blocker",
                "Line coupling iteration budget must be an integer within 1..100.",
            ),
            PreflightCheck(
                "fft_workspace", "pass" if workspace_fits else "blocker",
                f"Line FFT estimate is {fft_bytes} bytes; the operator limit is 268435456 "
                f"bytes and the requested limit is {request.workspace_limit_bytes} bytes.",
            ),
            PreflightCheck(
                "output_directory", "blocker" if request.output_directory.exists() else "pass",
                "Output directory must not already exist.",
            ),
            PreflightCheck(
                "seed_artifacts", "pass" if request.seed_directory is None else "blocker",
                "Line contact uses an h0 bracket; point-contact seed directories are incompatible.",
            ),
        )
        return CasePreflight(
            schema_version=1,
            ready=all(check.status != "blocker" for check in checks),
            grid_nodes=case.nx,
            fft_workspace_bytes=fft_bytes,
            workspace_limit_bytes=request.workspace_limit_bytes,
            checks=checks,
            backend=backend,
        )
    if not isinstance(request.case, PointContactCase):
        raise TypeError("request.case must be a validated point- or line-contact case")

    case = request.case
    nodes = case.ny * case.nx
    _, fft_bytes = fft_workspace_estimate((case.ny, case.nx))
    from ehl_solver.device_krylov import gmres_workspace_estimate

    gmres_bytes = gmres_workspace_estimate(2 * (case.ny - 2) * (case.nx - 2) + 1, 60, 600)
    backend = assess_backend(
        request.backend, is_line=False, fft_bytes=fft_bytes,
        point_transport=case.transport, gmres_bytes=gmres_bytes,
    )
    checks = [
        PreflightCheck(
            "case_validation", "pass", "PointContactCase validated its SI inputs and grid."
        ),
        PreflightCheck("backend", backend.status, backend.detail),
        PreflightCheck(
            "physical_node_budget",
            "warning" if case.maximum_physical_nodes > DEFAULT_MAXIMUM_PHYSICAL_NODES else "pass",
            f"Grid has {nodes} nodes; configured limit is {case.maximum_physical_nodes}. "
            + (
                f"The configured limit exceeds the default {DEFAULT_MAXIMUM_PHYSICAL_NODES}; "
                "memory and convergence are not guaranteed."
                if case.maximum_physical_nodes > DEFAULT_MAXIMUM_PHYSICAL_NODES
                else f"Default limit is {DEFAULT_MAXIMUM_PHYSICAL_NODES}."
            ),
        ),
    ]

    iteration_valid = (
        type(request.maximum_iterations) is int
        and 0 <= request.maximum_iterations <= 100
    )
    checks.append(
        PreflightCheck(
            "iteration_budget",
            "pass" if iteration_valid else "blocker",
            "Correction budget is within 0..100."
            if iteration_valid
            else "Correction budget must be an integer within 0..100.",
        )
    )

    workspace_valid = (
        type(request.workspace_limit_bytes) is int and request.workspace_limit_bytes > 0
    )
    workspace_fits = workspace_valid and fft_bytes <= request.workspace_limit_bytes
    checks.append(
        PreflightCheck(
            "fft_workspace",
            "pass" if workspace_fits else "blocker",
            f"Guarded FFT workspace estimate is {fft_bytes} bytes; "
            f"configured limit is {request.workspace_limit_bytes} bytes."
            if workspace_valid
            else "Workspace limit must be a positive integer.",
        )
    )
    if backend.selected == "cuda":
        checks.append(
            PreflightCheck(
                "gmres_workspace",
                "pass" if workspace_valid and gmres_bytes <= request.workspace_limit_bytes
                else "blocker",
                f"Device GMRES workspace estimate is {gmres_bytes} bytes; "
                f"configured limit is {request.workspace_limit_bytes} bytes.",
            )
        )

    output_available = not request.output_directory.exists()
    checks.append(
        PreflightCheck(
            "output_directory",
            "pass" if output_available else "blocker",
            "Output directory is available."
            if output_available
            else f"Output directory already exists: {request.output_directory}",
        )
    )

    if request.seed_directory is None:
        seed_check = PreflightCheck(
            "seed_artifacts", "pass", "Use the unaccepted Hertz initializer."
        )
    else:
        seed_summary = request.seed_directory / "summary.json"
        seed_state = request.seed_directory / "solution.npz"
        seed_available = (
            request.seed_directory.is_dir() and seed_summary.is_file() and seed_state.is_file()
        )
        seed_check = PreflightCheck(
            "seed_artifacts",
            "pass" if seed_available else "blocker",
            "Seed report and state archive are present; acceptance and checksum are re-audited "
            "during preparation."
            if seed_available
            else f"Seed directory must contain summary.json and solution.npz: "
            f"{request.seed_directory}",
        )
    checks.append(seed_check)

    checks_tuple = tuple(checks)
    return CasePreflight(
        schema_version=1,
        ready=all(check.status != "blocker" for check in checks_tuple),
        grid_nodes=nodes,
        fft_workspace_bytes=fft_bytes,
        workspace_limit_bytes=request.workspace_limit_bytes,
        checks=checks_tuple,
        backend=backend,
    )


def _emit_progress(
    callback: Callable[[ApplicationProgress], None] | None,
    event: ApplicationProgress,
) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception as exc:
        raise _ProgressCallbackFailure(
            f"Progress callback failed during {event.phase}: {exc}"
        ) from exc


def run_application(
    request: ApplicationRunRequest,
    *,
    progress_callback: Callable[[ApplicationProgress], None] | None = None,
    cancellation_requested: Callable[[], bool] | None = None,
) -> ApplicationRunResult:
    """Run one validated point-contact case through preflight, solver and audit."""
    preflight = preflight_run(request)
    if not preflight.ready:
        reasons = "; ".join(
            f"{check.name}: {check.detail}"
            for check in preflight.checks
            if check.status == "blocker"
        )
        raise ApplicationError(
            "preflight_blocked",
            "preflight",
            reasons,
            output_directory=request.output_directory,
            preflight=preflight,
        )
    import matplotlib

    matplotlib.use("Agg", force=True)
    try:
        _emit_progress(
            progress_callback,
            ApplicationProgress(
                phase="preflight",
                status="ready",
                iteration=None,
                maximum_iterations=request.maximum_iterations,
                backend=preflight.backend,
            ),
        )
        if isinstance(request.case, LineApplicationCase):
            from ehl_solver.line_application import run_line_case

            report = run_line_case(
                request, preflight.backend, progress_callback, cancellation_requested
            )
        else:
            report = run_case(
                request.case,
                request.output_directory,
                seed_directory=request.seed_directory,
                maximum_iterations=request.maximum_iterations,
                plots=request.plots,
                workspace_limit_bytes=request.workspace_limit_bytes,
                progress_callback=progress_callback,
                cancellation_requested=cancellation_requested,
                backend_provenance=asdict(preflight.backend),
            )
    except _ProgressCallbackFailure as exc:
        raise ApplicationError(
            "progress_callback_failed",
            "progress",
            str(exc),
            output_directory=request.output_directory,
            preflight=preflight,
        ) from exc
    except PropertyStateObserverError as exc:
        callback_error = exc.__cause__
        code = (
            "progress_callback_failed"
            if isinstance(callback_error, _ProgressCallbackFailure)
            else "observer_failed"
        )
        message = str(callback_error or exc)
        raise ApplicationError(
            code,
            "progress" if code == "progress_callback_failed" else "execution",
            message,
            output_directory=request.output_directory,
            preflight=preflight,
        ) from exc
    except (OSError, ValueError, TypeError, MemoryError, PointCudaExecutionError) as exc:
        raise ApplicationError(
            "execution_failed",
            "execution",
            str(exc),
            output_directory=request.output_directory,
            preflight=preflight,
        ) from exc

    status = str(report["status"])
    accepted = status == "accepted_numerical_root"
    try:
        _emit_progress(
            progress_callback,
            ApplicationProgress(
                phase="finished",
                status=status,
                iteration=(
                    len(report["iterations"]) - 1 if report.get("iterations") else None
                ),
                maximum_iterations=request.maximum_iterations,
                force_n=(
                    float(report["independent_audit"]["force_n"])
                    if "independent_audit" in report
                    and "force_n" in report["independent_audit"]
                    else None
                ),
                mass_maximum=(
                    float(report["independent_audit"]["mass"]["mass_maximum"])
                    if "independent_audit" in report
                    and "mass" in report["independent_audit"]
                    else None
                ),
                central_film_m=(
                    float(report["independent_audit"]["central_film_m"])
                    if "independent_audit" in report
                    and "central_film_m" in report["independent_audit"]
                    else None
                ),
            ),
        )
    except _ProgressCallbackFailure as exc:
        raise ApplicationError(
            "progress_callback_failed",
            "progress",
            str(exc),
            output_directory=request.output_directory,
            preflight=preflight,
        ) from exc

    output_directory = request.output_directory
    solution_path = output_directory / "solution.npz"
    return ApplicationRunResult(
        schema_version=1,
        case=request.case,
        status=status,
        accepted=accepted,
        output_directory=output_directory,
        report_path=output_directory / "report.md",
        summary_path=output_directory / "summary.json",
        solution_path=solution_path if solution_path.is_file() else None,
        independent_audit=report.get("independent_audit"),
        report=report,
        preflight=preflight,
    )


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite_diagnostic": repr(value)}
    return value


class _HeartbeatProgressStream:
    def __init__(self, callback, maximum_iterations):
        self.callback = callback
        self.maximum_iterations = maximum_iterations
        self.last_gmres_event = 0.0

    def write(self, text):
        if not text.startswith("HEARTBEAT "):
            return len(text)
        record = json.loads(text[len("HEARTBEAT "):])
        now = time.monotonic()
        if record["stage"] == "gmres" and now - self.last_gmres_event < 0.25:
            return len(text)
        if record["stage"] == "gmres":
            self.last_gmres_event = now
        _emit_progress(
            self.callback,
            ApplicationProgress(
                phase="solver_diagnostic",
                status="running",
                iteration=record.get("iteration"),
                maximum_iterations=self.maximum_iterations,
                diagnostic=record,
            ),
        )
        return len(text)

    def flush(self):
        pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_root_archive(case, path):
    with np.load(path, allow_pickle=False) as archive:
        problem = case.problem()
        np.testing.assert_array_equal(archive["x_m"], problem.x_m)
        np.testing.assert_array_equal(archive["y_m"], problem.y_m)
        solution = PropertyCoupledSolution(
            archive["pressure_pa"],
            archive["theta"],
            archive["film_m"],
            archive["displacement_m"],
            problem.load_n(archive["pressure_pa"]),
            {},
            (),
            1.0,
        )
        return WarmPropertyRoot(float(archive["offset_m"]), solution)


def load_run(directory):
    """Re-audit an accepted prototype result before using its fields as a seed."""
    directory = Path(directory)
    report = json.loads((directory / "summary.json").read_text())
    if report["status"] != "accepted_numerical_root":
        raise ValueError("Warm start requires an accepted numerical root")
    case = PointContactCase(**report["case"])
    path = directory / "solution.npz"
    if digest(path) != report["state_sha256"]:
        raise ValueError("Seed state checksum does not match report")
    root = _load_root_archive(case, path)
    audit = audit_root(case, root)
    if not audit["numerically_accepted"]:
        raise ValueError("Saved seed failed independent numerical audit")
    return case, root, report


def save_state(path, system, state, root):
    s = root.solution
    np.savez_compressed(
        path,
        state_dimensionless=state,
        x_m=system.problem.x_m,
        y_m=system.problem.y_m,
        pressure_pa=s.pressure_pa,
        theta=s.fractional_film_content,
        film_m=s.film_thickness_m,
        displacement_m=s.elastic_displacement_m,
        offset_m=root.central_film_offset_m,
    )


def write_markdown(directory, report):
    case = report["case"]
    audit = report["independent_audit"]
    hd = audit["hamrock_dowson"]
    rows = []
    for label, field, delta in (
        ("Minimum", "minimum_film_m", "minimum_relative_correlation_difference"),
        ("Central", "central_film_m", "central_relative_correlation_difference"),
    ):
        solved, reference = audit[field] * 1e9, hd[field] * 1e9
        rows.append(f"| {label} | {solved:.5f} | {reference:.5f} | {audit[delta]:+.3%} |")
    table_rows = "\n".join(rows)
    local = audit["mass"]["relative_local_balance"]
    global_balance = audit["mass"]["relative_global_balance"]
    text = f"""# Circular point-contact prototype result

Status: **{report["status"]}**. Load {case["load_n"]:g} N;
mesh (ny,nx)=({case["ny"]},{case["nx"]}); transport {case["transport"]}.

| Film quantity | Solved [nm] | Hamrock–Dowson [nm] | Relative difference |
| --- | ---: | ---: | ---: |
{table_rows}

Force: {audit["force_n"]:.15g} N; relative force error {audit["force_relative_error"]:.3e}.
Scaled maximum mass residual: {audit["mass"]["mass_maximum"]:.3e}.
Relative local/global mass balance: {local:.3e} / {global_balance:.3e}.

This is a steady, isothermal, fully flooded, smooth circular Newtonian-lubricant
model with declared pressure-dependent fluid laws. Temperature, roughness,
thermal effects and shear thinning are not modeled. No particular real
lubricant is experimentally validated.

A single converged run does not establish mesh/domain independence or a
physical error bound. Correlation agreement is reported separately from
equation/force/feasibility acceptance. Inspect the unfiltered pressure and
perform grid/domain studies before engineering use. Donor capacity has
first-order numerical diffusion; arithmetic capacity remains a reference.

Inputs: `case.json`; exact states and SI fields: `solution.npz`;
interactive 3D surfaces: `interactive_3d.html`;
full histories/audits/source hashes: `summary.json`;
package sources: `source/ehl_solver/`.
"""
    (directory / "report.md").write_text(text)


def write_failure_markdown(directory, report):
    diagnostics = json.dumps(clean_json(report.get("failure_diagnostics", {})), indent=2)
    status = report["status"]
    status_detail = {
        "cancelled": (
            "The run was cooperatively cancelled at a safe solver boundary. "
            "Saved iteration states are checkpoints, not accepted roots."
        ),
        "interrupted": (
            "The worker stopped before completing qualification. Saved iteration states "
            "are checkpoints, not accepted roots."
        ),
    }.get(status, "No valid numerical root was produced, so solution fields are unavailable.")
    text = f"""# Circular point-contact prototype result

Status: **{status}**. {status_detail}

Failure: {report.get("failure_reason", "No valid numerical root was produced.")}

Failure diagnostics:

```json
{diagnostics}
```

Inspect `summary.json` for the complete run history, inputs, and runtime
metadata. This report does not imply physical validation.
"""
    (directory / "report.md").write_text(text)


def run_case(
    case,
    directory,
    *,
    seed_directory=None,
    maximum_iterations=30,
    plots=True,
    workspace_limit_bytes=2**30,
    progress_callback=None,
    cancellation_requested=None,
    backend_provenance=None,
):
    if type(maximum_iterations) is not int or not 0 <= maximum_iterations <= 100:
        raise ValueError("Correction budget must be in 0..100")
    started = time.perf_counter()
    directory = Path(directory)
    if cancellation_requested is not None and cancellation_requested():
        directory.mkdir(parents=True, exist_ok=False)
        case_values = asdict(case)
        (directory / "case.json").write_text(json.dumps(case_values, indent=2))
        report = {
            "status": "cancelled",
            "case": case_values,
            "maximum_corrections": maximum_iterations,
            "iterations": [],
            "physical_validation_complete": False,
            "failure_reason": "Cancellation requested before solver setup.",
            "cancellation": {"safe_boundary": "before_solver_setup"},
        }
        atomic_write_text(
            directory / "summary.json",
            json.dumps(clean_json(report), indent=2, allow_nan=False),
        )
        write_failure_markdown(directory, report)
        write_result_manifest(directory)
        return report
    system = case.system(workspace_limit_bytes=workspace_limit_bytes)
    if seed_directory is None:
        state, initialization = hertz_guess(case, system)
    else:
        old_case, old_root, _ = load_run(seed_directory)
        state, initialization = transfer_guess(old_case, case, old_root, system)
        initialization.update(
            source=str(seed_directory), source_sha256=digest(Path(seed_directory) / "solution.npz")
        )
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "case.json").write_text(json.dumps(asdict(case), indent=2))
    try:
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            ).stdout.strip()
            or None
        )
    except OSError:
        revision = None
    report = dict(
        status="running",
        case=asdict(case),
        initialization=initialization,
        coordinates="(ny,nx), x follows mean entrainment; fields SI",
        nondimensionalization=dict(
            length_m=system.problem.length_scale_m,
            film_m=system.problem.film_scale_m,
            pressure_pa=system.problem.pressure_scale_pa,
            reynolds_parameter=system.problem.reynolds_parameter,
            unknowns="P=p/p_ref,D=1-theta,h0/h_ref; C-order interior",
        ),
        runtime=dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            git_revision=revision,
            backend=backend_provenance or {
                "requested": "cpu", "selected": "cpu", "resources": {}
            },
        ),
        maximum_corrections=maximum_iterations,
        maximum_krylov_cycles=10,
        iterations=[],
        physical_validation_complete=False,
        spatial_validation="not established by a single run",
    )
    package = Path(__file__).parent
    source = directory / "source" / "ehl_solver"
    source.mkdir(parents=True)
    report["source_sha256"] = {}
    for path in sorted(package.glob("*.py")):
        shutil.copyfile(path, source / path.name)
        report["source_sha256"][path.name] = digest(path)

    def write():
        atomic_write_text(
            directory / "summary.json",
            json.dumps(clean_json(report), indent=2, allow_nan=False),
        )

    latest = {}

    def observe(iteration, raw, root):
        save_state(directory / f"state_{iteration:03d}.npz", system, raw, root)
        latest["state"] = raw.copy()
        report["iterations"].append(
            dict(
                iteration=iteration,
                load_n=root.solution.load_n,
                audit=root.solution.audit,
                offset_m=root.central_film_offset_m,
            )
        )
        write()
        mass_maximum = root.solution.audit.get("mass_maximum")
        _emit_progress(
            progress_callback,
            ApplicationProgress(
                phase="solver_iteration",
                status="running",
                iteration=iteration,
                maximum_iterations=maximum_iterations,
                force_n=float(root.solution.load_n),
                mass_maximum=(
                    float(mass_maximum) if mass_maximum is not None else None
                ),
                central_film_m=float(root.solution.film_thickness_m[
                    case.ny // 2, case.nx // 2
                ]),
                mass_audit={
                    key: float(root.solution.audit[key])
                    for key in (
                        "relative_local_balance",
                        "relative_global_balance",
                        "maximum_complementarity",
                    )
                },
                relative_force_error=abs(float(root.solution.load_n / case.load_n - 1)),
                elapsed_seconds=time.perf_counter() - started,
            ),
        )
        if cancellation_requested is not None and cancellation_requested():
            raise _CancellationRequested(
                f"Cancellation requested at completed Newton state {iteration}."
            )

    write()
    memory_sample_at = 0.0
    memory_sample = {}

    def sample_memory():
        nonlocal memory_sample_at
        now = time.monotonic()
        if now - memory_sample_at >= 2.0:
            for name, measure in (
                ("process_rss_bytes", process_working_set_bytes),
                ("available_ram_bytes", available_physical_memory_bytes),
            ):
                try:
                    memory_sample[name] = measure()
                    memory_sample[f"{name}_error"] = None
                except (OSError, RuntimeError, ValueError) as exc:
                    memory_sample[name] = None
                    memory_sample[f"{name}_error"] = str(exc)
            memory_sample["memory_sample_unix_seconds"] = time.time()
            memory_sample_at = now
        return memory_sample

    heartbeat = (
        SolverHeartbeat(
            directory / "diagnostics.jsonl",
            interval_seconds=2.0,
            stream=_HeartbeatProgressStream(progress_callback, maximum_iterations),
            metrics_provider=sample_memory,
        )
        if progress_callback is not None
        else None
    )
    true_residual_available = False

    def diagnostic_observer(*, stage, iteration, **metrics):
        nonlocal true_residual_available
        if stage == "correction_start":
            true_residual_available = False
            heartbeat.begin_correction(
                iteration, maximum_newton_iterations=maximum_iterations,
                maximum_gmres_iterations=600,
            )
        metrics.pop("emit", None)
        if stage == "gmres_true_residual":
            true_residual_available = metrics.get("gmres_true_relative_residual") is not None
        if stage not in {"gmres_start", "gmres", "gmres_restart", "gmres_true_residual"}:
            metrics["gmres_true_residual_status"] = (
                "stale" if true_residual_available else "not_computed"
            )
        if stage == "correction_complete":
            heartbeat.end_correction(iteration, **metrics)
        else:
            heartbeat.update(stage=stage, iteration=iteration, emit=True, **metrics)

    heartbeat_status = "interrupted"
    try:
        try:
            correction_solver = None
            if report["runtime"]["backend"]["selected"] == "cuda":
                correction_solver = PointCudaCorrection(
                    case, workspace_limit_bytes=workspace_limit_bytes
                )
            root = _solve_property_load_state(
                system,
                state,
                maximum_iterations,
                10,
                1e-10,
                True,
                active_lookahead=True,
                content_bound_pivots=True,
                state_observer=observe,
                diagnostic_observer=diagnostic_observer if heartbeat else None,
                correction_solver=correction_solver,
            )
            heartbeat_status = "finished"
        except PropertyLoadNewtonError:
            heartbeat_status = "rejected"
            raise
        except PropertyStateObserverError as exc:
            if isinstance(exc.__cause__, _CancellationRequested):
                heartbeat_status = "cancelled"
            raise
        finally:
            if heartbeat is not None:
                heartbeat.close(status=heartbeat_status)
        report["status"] = "accepted_numerical_root"
        history = root.solution.history
    except PropertyLoadNewtonError as exc:
        root, history = exc.last_root, exc.history
        report.update(
            status="rejected", failure_reason=str(exc), failure_diagnostics=exc.diagnostics
        )
    except PropertyStateObserverError as exc:
        if not isinstance(exc.__cause__, _CancellationRequested):
            raise
        report.update(
            status="cancelled",
            failure_reason=str(exc.__cause__),
            cancellation={
                "safe_boundary": "newton_state_observer",
                "last_checkpoint_iteration": (
                    report["iterations"][-1]["iteration"] if report["iterations"] else None
                ),
            },
        )
        write()
        write_failure_markdown(directory, report)
        write_result_manifest(directory)
        return report
    if root is None:
        write()
        write_failure_markdown(directory, report)
        write_result_manifest(directory)
        return report
    report["history"] = history
    report["independent_audit"] = audit_root(case, root)
    if report["independent_audit"]["numerically_accepted"] != (
        report["status"] == "accepted_numerical_root"
    ):
        raise RuntimeError("Independent final acceptance disagrees with nonlinear solver")
    report["history_audit"] = audit_history(history)
    if report["runtime"]["backend"]["selected"] == "cuda":
        import torch

        device = report["runtime"]["backend"]["resources"]["device_index"]
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        report["runtime"]["backend"]["resources"].update(
            gpu_memory_free_after_bytes=int(free),
            gpu_memory_total_bytes=int(total),
            gpu_process_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
            gpu_process_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
        )
    save_state(directory / "solution.npz", system, latest["state"], root)
    report["state_sha256"] = digest(directory / "solution.npz")
    write()
    summary_figure, profile_data = write_run_summary(
        system.problem.x_m,
        system.problem.y_m,
        root.solution.pressure_pa,
        root.solution.film_thickness_m,
        directory=directory,
        case_name="point_contact",
        load_n=case.load_n,
        formulation=f"{case.transport}-flux",
        status=report["status"],
        force_audit=report["independent_audit"],
        newton_corrections=len(history),
        backend=(
            "Hybrid CUDA / CPU SuperLU"
            if report["runtime"]["backend"]["selected"] == "cuda"
            else "CPU (NumPy/SciPy)"
        ),
        runtime_seconds=time.perf_counter() - started,
        field_archive_path=directory / "solution.npz",
        reference_case=case,
    )
    report["run_summary_figure"] = summary_figure.name
    report["run_summary_profiles"] = profile_data.name
    report["run_summary_metadata"] = (
        summary_figure.with_name(f"{summary_figure.stem}_metadata.json").name
    )
    report["runtime"]["run_elapsed_seconds"] = time.perf_counter() - started
    write()
    write_markdown(directory, report)
    if plots:
        from ehl_solver.interactive_plot import write_interactive_plot

        shutil.copyfile(summary_figure, directory / "fields.png")
        write_interactive_plot(
            case, root, report["status"], directory / "interactive_3d.html"
        )
    write_result_manifest(directory)
    return report
