"""Adapt the existing hybrid donor correction to the point application."""

import math
from dataclasses import replace

import numpy as np

from ehl_solver.cavitating_newton import CavitatingLinearError
from ehl_solver.hybrid_jfo import HybridJFOCorrectionSolver
from ehl_solver.limited_system import LimitedLoadLinearization


class PointCudaExecutionError(Exception):
    """A CUDA execution failure, distinct from numerical nonconvergence."""


class PointCudaCorrection:
    def __init__(self, case, *, workspace_limit_bytes):
        if case.transport != "donor":
            raise ValueError("CUDA point contact requires donor transport")
        self.case = case
        self.workspace_limit_bytes = workspace_limit_bytes
        try:
            self.hybrid = HybridJFOCorrectionSolver(
                case, workspace_limit_bytes=workspace_limit_bytes
            )
        except (RuntimeError, MemoryError) as exc:
            raise PointCudaExecutionError(f"CUDA initialization failed: {exc}") from exc

    def __call__(self, view, state, *, progress_callback=None, **options):
        model = LimitedLoadLinearization(
            self.case,
            state,
            np.zeros_like(state),
            preconditioner="local",
            active_full=view.full(state),
            transport_fraction=0.0,
            workspace_limit_bytes=self.workspace_limit_bytes,
        )
        residual = view.residual(state)
        parity = float(np.max(np.abs(residual - model.residual(state))))
        if not math.isfinite(parity) or parity > 1e-10:
            raise CavitatingLinearError(
                "hybrid donor model disagrees with application residual",
                {"application_residual_parity_linf": parity},
            )

        true_residual_seen = False

        def progress(*, stage, **metrics):
            nonlocal true_residual_seen
            if stage == "linear_validation":
                stage = "gmres_true_residual"
                true_residual_seen = metrics.get("gmres_true_relative_residual") is not None
                metrics.update(
                    gmres_rhs_kind="complete_cpu_residual",
                    gmres_true_residual_rhs_kind="complete_cpu_residual",
                    gmres_true_residual_status="current",
                )
            elif stage in {"gmres", "gmres_restart"}:
                # The device solver's last explicit residual can be from a
                # previous restart; only linear_validation is marked current.
                metrics.pop("gmres_true_residual_norm", None)
                metrics.pop("gmres_true_relative_residual", None)
                metrics["gmres_rhs_kind"] = "complete_cpu_residual"
                metrics["gmres_residual_estimate_kind"] = "left_preconditioned_norm"
                metrics["gmres_true_residual_status"] = (
                    "stale" if true_residual_seen else "not_computed"
                )
            progress_callback(stage=stage, **metrics)

        try:
            result = self.hybrid(
                model, state,
                progress_callback=progress if progress_callback is not None else None,
                **options,
            )
        except CavitatingLinearError:
            raise
        except (RuntimeError, MemoryError) as exc:
            raise PointCudaExecutionError(f"CUDA correction failed: {exc}") from exc
        error = view.jacobian_vector(state, result.direction) + residual
        relative = float(np.linalg.norm(error) / max(np.linalg.norm(residual), 1e-300))
        tolerance = options.get("krylov_rtol", 1e-9)
        if not math.isfinite(relative) or relative > 5 * tolerance:
            raise CavitatingLinearError(
                "hybrid correction failed application CPU true-residual gate",
                {
                    "application_true_linear_residual": relative,
                    "application_residual_parity_linf": parity,
                    **result.timings,
                },
            )
        return replace(
            result,
            true_linear_residual=relative,
            timings={
                **result.timings,
                "application_true_linear_residual": relative,
                "application_residual_parity_linf": parity,
            },
        )
