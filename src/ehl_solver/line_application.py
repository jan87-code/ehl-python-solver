"""Application adapter and independent CPU audit for classical line EHL."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy

from ehl_solver.backend import make_backend
from ehl_solver.line_application_case import LineApplicationCase
from ehl_solver.line_cavitation import audit_variable_property_line_flux
from ehl_solver.line_contact import PlaneStrainLineElasticityOperator
from ehl_solver.line_ehl import (
    LineEHLLoadConvergenceError,
    audit_line_elasticity_direct,
    solve_line_ehl_at_load,
)


class _LineObserverInterrupted(Exception):
    """Keep application interruption distinct from load-root failures."""


def audit_line_solution(case, pressure, theta, film, displacement, offset):
    """Recompute flux, load and direct elasticity without trusting solver diagnostics."""
    model = case.solver_case()
    pressure = np.asarray(pressure, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    film = np.asarray(film, dtype=np.float64)
    displacement = np.asarray(displacement, dtype=np.float64)
    if any(field.shape != model.x_m.shape for field in (pressure, theta, film, displacement)):
        raise ValueError("line audit fields do not match the grid")
    if not all(np.all(np.isfinite(field)) for field in (pressure, theta, film, displacement)):
        raise ValueError("line audit fields must be finite")
    if not np.isfinite(offset):
        raise ValueError("line audit offset must be finite")
    mass = audit_variable_property_line_flux(
        model.x_m, film, pressure, theta, model.fluid, model.entrainment_speed_m_s,
        length_scale_m=model.length_scale_m, film_scale_m=model.film_scale_m,
        pressure_scale_pa=model.pressure_scale_pa,
    )
    operator = PlaneStrainLineElasticityOperator(
        model.x_m, model.e_star_pa, model.elastic_reference_length_m, make_backend("numpy")
    )
    direct = audit_line_elasticity_direct(pressure, operator)
    direct_error = float(
        np.max(np.abs(direct - displacement))
        / max(np.max(np.abs(direct)), np.finfo(np.float64).tiny)
    )
    film_error = float(np.max(np.abs(offset + model.geometry_m + direct - film)))
    load = float(np.sum(pressure) * model.dx_m)
    load_error = abs(load / model.line_load_n_m - 1.0)
    accepted = bool(
        mass["mass_maximum"] <= 1e-8
        and mass["relative_local_balance"] <= 1e-10
        and mass["relative_global_balance"] <= 1e-10
        and mass["maximum_complementarity"] <= 1e-10
        and mass["minimum_pressure_pa"] >= -model.pressure_scale_pa * 1e-10
        and mass["minimum_fractional_film_content"] >= -1e-10
        and mass["maximum_fractional_film_content"] <= 1.0 + 1e-10
        and mass["boundary_pressure_maximum_pa"] == 0.0
        and np.all(film > 0)
        and load_error <= 1e-5
        and direct_error <= 1e-12
        and film_error <= 1e-12 * model.film_scale_m
    )
    return {
        "numerically_accepted": accepted,
        "line_load_n_m": load,
        "relative_line_load_error": load_error,
        "mass": mass,
        "direct_elasticity_relative_error": direct_error,
        "direct_film_reconstruction_maximum_m": film_error,
        "central_film_m": float(np.interp(0.0, model.x_m, film)),
    }


def audit_saved_line_solution(case, path):
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["x_m"], case.solver_case().x_m):
            raise ValueError("saved line coordinates do not match the case")
        return audit_line_solution(
            case, archive["pressure_pa"], archive["theta"], archive["film_m"],
            archive["displacement_m"], float(archive["offset_m"]),
        )


def run_line_case(request, backend_assessment, progress_callback, cancellation_requested):
    from ehl_solver.application import (
        ApplicationProgress,
        _CancellationRequested,
        _emit_progress,
        _ProgressCallbackFailure,
        atomic_write_text,
        clean_json,
        digest,
    )
    from ehl_solver.results import write_result_manifest

    case = request.case
    if not isinstance(case, LineApplicationCase):
        raise TypeError("line execution requires a LineApplicationCase")
    if backend_assessment is None or backend_assessment.status == "blocker":
        raise ValueError("line execution requires a passing backend preflight")
    output = Path(request.output_directory)
    output.mkdir(parents=True, exist_ok=False)
    values = {"type": "classical_line_contact", **asdict(case)}
    (output / "case.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    started = time.perf_counter()
    report = {
        "status": "running",
        "case": values,
        "iterations": [],
        "physical_validation_complete": False,
        "spatial_validation": "not established by a single run",
        "initialization": {"method": "load_bracket"},
    }
    package = Path(__file__).parent
    revision = None
    worktree_status = "unavailable"
    try:
        completed = subprocess.run(
            ["git", "-C", str(package), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        candidate = completed.stdout.strip()
        if completed.returncode == 0 and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", candidate):
            revision = candidate
            status = subprocess.run(
                ["git", "-C", str(package), "status", "--porcelain",
                 "--untracked-files=all", "--", "."],
                capture_output=True, text=True, check=False,
            )
            if status.returncode == 0:
                worktree_status = "dirty" if status.stdout else "clean"
    except OSError:
        pass
    model = case.solver_case()
    report["runtime"] = {
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "git_revision": revision if worktree_status == "clean" else None,
        "checkout_revision": revision,
        "source_worktree_status": worktree_status,
        "backend": asdict(backend_assessment),
    }
    report["nondimensionalization"] = {
        "length_m": model.length_scale_m,
        "film_m": model.film_scale_m,
        "pressure_pa": model.pressure_scale_pa,
        "elastic_reference_length_m": model.elastic_reference_length_m,
        "reynolds_parameter": (
            12 * model.fluid.viscosity_pa_s * model.entrainment_speed_m_s
            * model.length_scale_m / (model.film_scale_m**2 * model.pressure_scale_pa)
        ),
    }
    source = output / "source" / "ehl_solver"
    source.mkdir(parents=True)
    report["source_sha256"] = {}
    for path in sorted(package.glob("*.py")):
        shutil.copyfile(path, source / path.name)
        report["source_sha256"][path.name] = digest(source / path.name)
    sequence = 0
    journal_path = output / "diagnostics.jsonl"

    def write_report():
        atomic_write_text(
            output / "summary.json", json.dumps(clean_json(report), indent=2, allow_nan=False)
        )

    def event(stage, **metrics):
        nonlocal sequence
        sequence += 1
        record = {
            "sequence": sequence,
            "stage": stage,
            "solver": "line_picard",
            "run_elapsed_seconds": time.perf_counter() - started,
            **metrics,
        }
        with journal_path.open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(record, allow_nan=False) + "\n")
        _emit_progress(
            progress_callback,
            ApplicationProgress(
                phase="solver_diagnostic", status="running", iteration=None,
                maximum_iterations=request.maximum_iterations, diagnostic=record,
            ),
        )

    def observe(offset, iteration):
        try:
            event(
                "line_coupling_iteration", h0_m=offset,
                compliance_factor=iteration.compliance_factor,
                coupling_iteration=iteration.iteration,
                mass_maximum=iteration.mass_maximum,
                film_defect_scaled=iteration.film_defect_scaled,
                pressure_update_relative=iteration.pressure_update_relative,
            )
            if cancellation_requested is not None and cancellation_requested():
                raise _CancellationRequested("Cancellation requested at a line coupling boundary.")
        except (_ProgressCallbackFailure, _CancellationRequested) as exc:
            raise _LineObserverInterrupted from exc

    write_report()
    event("run_start", backend=backend_assessment.selected)
    try:
        if cancellation_requested is not None and cancellation_requested():
            raise _CancellationRequested("Cancellation requested before solver setup.")
        root = solve_line_ehl_at_load(
            model,
            (case.h0_lower_m, case.h0_upper_m),
            backend=(
                make_backend("torch", "cuda")
                if backend_assessment.selected == "cuda" else make_backend("numpy")
            ),
            coupling_options={
                "maximum_iterations_per_stage": request.maximum_iterations,
                "iteration_observer": observe,
            },
        )
        if cancellation_requested is not None and cancellation_requested():
            raise _CancellationRequested("Cancellation requested before final line audit.")
        solution = root.coupled_solution
        audit = audit_line_solution(
            case, solution.pressure_pa, solution.fractional_film_content,
            solution.film_thickness_m, solution.elastic_displacement_m,
            solution.central_film_offset_m,
        )
        if cancellation_requested is not None and cancellation_requested():
            raise _CancellationRequested("Cancellation requested before saving the line result.")
        report["independent_audit"] = audit
        if not audit["numerically_accepted"]:
            report.update(status="rejected", failure_reason="Independent line audit failed.")
        else:
            archive = output / "solution.npz"
            np.savez_compressed(
                archive, x_m=model.x_m, pressure_pa=solution.pressure_pa,
                film_m=solution.film_thickness_m, theta=solution.fractional_film_content,
                displacement_m=solution.elastic_displacement_m,
                offset_m=np.array(solution.central_film_offset_m),
            )
            report.update(
                status="accepted_numerical_root",
                state_sha256=digest(archive),
                load_trials=[asdict(trial) for trial in root.trials],
            )
    except _CancellationRequested as exc:
        report.update(status="cancelled", failure_reason=str(exc))
    except _LineObserverInterrupted as exc:
        if isinstance(exc.__cause__, _CancellationRequested):
            report.update(status="cancelled", failure_reason=str(exc.__cause__))
        elif isinstance(exc.__cause__, _ProgressCallbackFailure):
            raise exc.__cause__ from None
        else:
            raise RuntimeError("line observer stopped without a recorded cause") from exc
    except LineEHLLoadConvergenceError as exc:
        cause = exc
        while cause is not None:
            if type(cause).__name__ == "OutOfMemoryError" and (
                type(cause).__module__.startswith("torch")
            ):
                raise MemoryError(f"CUDA allocation failed during line solve: {cause}") from exc
            cause = cause.__cause__
        report.update(
            status="rejected", failure_reason=str(exc),
            load_trials=[asdict(trial) for trial in exc.trials],
        )
    event("run_end", heartbeat_status=report["status"])
    write_report()
    (output / "report.md").write_text(
        f"# Classical line-contact run\n\nStatus: {report['status']}\n\n"
        "Numerical acceptance does not establish physical validation.\n",
        encoding="utf-8",
    )
    write_result_manifest(output)
    return report
