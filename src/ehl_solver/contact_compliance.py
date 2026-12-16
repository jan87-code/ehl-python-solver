"""Pressure-to-displacement compliance operators for load-controlled dry contact."""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np

from ehl_solver.backend import Backend, as_float64, make_backend
from ehl_solver.elasticity import ElasticityOperator, cell_integrated_kernel


class ContactCompliance(Protocol):
    """Linear, self-adjoint positive compliance on a cell-centred grid.

    The bound is an upper bound on the pressure-to-displacement L2 operator
    norm in metres per pascal. A custom implementation must uphold this
    contract; the solver does not certify external FE-derived operators.
    """

    shape: tuple[int, int]
    backend: Backend
    dx_m: float
    dy_m: float
    @property
    def pressure_norm_bound_m_per_pa(self) -> float:
        """Bound the pressure-to-displacement norm [m/Pa]."""

    def __call__(self, pressure_pa: Any) -> Any:
        """Return displacement in metres on the same backend and grid."""


class HalfSpaceFFTCompliance(ElasticityOperator, ContactCompliance):
    """Existing cell-integrated, zero-padded half-space FFT compliance."""

    def __init__(
        self, grid_shape, dx, dy, e_star_pa, backend=None, *, memory_limit_bytes=2**30
    ):
        super().__init__(
            grid_shape, dx, dy, e_star_pa, backend, memory_limit_bytes=memory_limit_bytes
        )
        self.dx_m = float(dx)
        self.dy_m = float(dy)

    @property
    def pressure_norm_bound_m_per_pa(self) -> float:
        return float(
            self.backend.xp.max(self.backend.xp.abs(self.kernel_spectrum)).item()
        )


class DirectHalfSpaceCompliance(ContactCompliance):
    """Dense direct half-space influence coefficients, for small reference grids."""

    def __init__(
        self,
        grid_shape: tuple[int, int],
        dx: float,
        dy: float,
        e_star_pa: float,
        backend: Backend | None = None,
        *,
        memory_limit_bytes: int = 2**26,
    ):
        if type(memory_limit_bytes) is not int or memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be a positive integer")
        cell_integrated_kernel((1, 1), dx, dy, e_star_pa)
        if len(grid_shape) != 2 or any(
            type(size) is not int or size < 1 for size in grid_shape
        ):
            raise ValueError("grid_shape must contain two positive integers (ny, nx)")
        self.shape = grid_shape
        self.backend = make_backend() if backend is None else backend
        self.dx_m = float(dx)
        self.dy_m = float(dy)
        ny, nx = grid_shape
        count = ny * nx
        if count > 1024 or 32 * count**2 > memory_limit_bytes:
            raise MemoryError("direct contact influence matrix exceeds its reference budget")
        kernel = cell_integrated_kernel(grid_shape, dx, dy, e_star_pa)
        rows, cols = np.indices(grid_shape)
        rows, cols = rows.reshape(-1), cols.reshape(-1)
        matrix = kernel[
            rows[:, None] - rows[None, :] + ny - 1,
            cols[:, None] - cols[None, :] + nx - 1,
        ]
        absolute = np.abs(matrix)
        self._pressure_norm_bound_m_per_pa = float(
            np.sqrt(np.max(np.sum(absolute, axis=0)) * np.max(np.sum(absolute, axis=1)))
        )
        self._matrix_cpu = matrix
        self._matrix = as_float64(matrix, self.backend)

    @property
    def pressure_norm_bound_m_per_pa(self) -> float:
        return self._pressure_norm_bound_m_per_pa

    def __call__(self, pressure_pa):
        pressure = as_float64(pressure_pa, self.backend)
        if tuple(pressure.shape) != self.shape:
            raise ValueError("pressure_pa must match compliance shape (ny,nx)")
        return (self._matrix @ pressure.reshape(-1)).reshape(self.shape)


class MatrixCompliance(ContactCompliance):
    """Dense symmetric positive-semidefinite pressure-to-displacement matrix."""

    def __init__(
        self,
        grid_shape,
        dx,
        dy,
        matrix,
        backend=None,
        *,
        memory_limit_bytes=2**26,
    ):
        if type(memory_limit_bytes) is not int or memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be a positive integer")
        if len(grid_shape) != 2 or any(
            type(size) is not int or size < 1 for size in grid_shape
        ):
            raise ValueError("grid_shape must contain two positive integers (ny,nx)")
        if (
            isinstance(dx, bool)
            or isinstance(dy, bool)
            or not np.isfinite(dx)
            or not np.isfinite(dy)
            or dx <= 0
            or dy <= 0
        ):
            raise ValueError("dx and dy must be positive finite metres")
        ny, nx = grid_shape
        count = ny * nx
        if count > 1024:
            raise MemoryError(
                "dense compliance validation is limited to 1024 pressure cells"
            )
        dense = np.asarray(matrix, dtype=np.float64)
        if dense.shape != (count, count):
            raise ValueError("matrix must have shape (ny*nx, ny*nx)")
        if not np.all(np.isfinite(dense)):
            raise ValueError("matrix must contain only finite values")
        if dense.nbytes > memory_limit_bytes:
            raise MemoryError("compliance matrix exceeds its explicit memory budget")
        symmetry_scale = max(
            float(np.linalg.norm(dense, ord=np.inf)),
            np.finfo(np.float64).tiny,
        )
        if (
            np.linalg.norm(dense - dense.T, ord=np.inf)
            > 1e-12 * symmetry_scale
        ):
            raise ValueError("compliance matrix must be symmetric")
        dense = 0.5 * (dense + dense.T)
        eigenvalues = np.linalg.eigvalsh(dense)
        smallest = float(eigenvalues[0])
        eigenvalue_scale = max(
            abs(float(eigenvalues[-1])),
            np.finfo(np.float64).tiny,
        )
        if smallest < -1e-10 * eigenvalue_scale:
            raise ValueError("compliance matrix must be positive semidefinite")

        self.shape = grid_shape
        self.backend = make_backend() if backend is None else backend
        self.dx_m = float(dx)
        self.dy_m = float(dy)
        self._matrix_cpu = dense
        self._matrix = as_float64(dense, self.backend)
        self._pressure_norm_bound_m_per_pa = max(float(eigenvalues[-1]), 0.0)

    @property
    def pressure_norm_bound_m_per_pa(self) -> float:
        return self._pressure_norm_bound_m_per_pa

    def __call__(self, pressure_pa):
        pressure = as_float64(pressure_pa, self.backend)
        if tuple(pressure.shape) != self.shape:
            raise ValueError("pressure_pa must match compliance shape (ny,nx)")
        return (self._matrix @ pressure.reshape(-1)).reshape(self.shape)


class RankOneCompliance(ContactCompliance):
    """Matrix-free positive rank-one update to a reference compliance."""

    def __init__(
        self,
        reference_compliance,
        weight,
        coefficient_m_per_pa,
    ):
        required = (
            "shape",
            "backend",
            "dx_m",
            "dy_m",
            "pressure_norm_bound_m_per_pa",
        )
        if not all(hasattr(reference_compliance, name) for name in required):
            raise ValueError("reference_compliance does not implement ContactCompliance")
        if (
            isinstance(coefficient_m_per_pa, bool)
            or not np.isfinite(coefficient_m_per_pa)
            or coefficient_m_per_pa < 0
        ):
            raise ValueError("coefficient_m_per_pa must be finite and nonnegative")
        weight_cpu = np.asarray(weight, dtype=np.float64)
        if (
            weight_cpu.shape != reference_compliance.shape
            or not np.all(np.isfinite(weight_cpu))
        ):
            raise ValueError("weight must be finite and match compliance shape (ny,nx)")
        weight_norm = float(np.linalg.norm(weight_cpu))
        if not math.isfinite(weight_norm) or weight_norm <= 0:
            raise ValueError("weight must have a finite nonzero L2 norm")
        reference_bound = float(reference_compliance.pressure_norm_bound_m_per_pa)
        if not math.isfinite(reference_bound) or reference_bound < 0:
            raise ValueError("reference compliance must provide a finite nonnegative norm bound")

        self.shape = reference_compliance.shape
        self.backend = reference_compliance.backend
        self.dx_m = float(reference_compliance.dx_m)
        self.dy_m = float(reference_compliance.dy_m)
        self.reference_compliance = reference_compliance
        self.coefficient_m_per_pa = float(coefficient_m_per_pa)
        self._weight_cpu = np.array(weight_cpu / weight_norm, copy=True)
        self._weight = as_float64(self._weight_cpu, self.backend)
        self._pressure_norm_bound_m_per_pa = (
            reference_bound + self.coefficient_m_per_pa
        )

    @property
    def pressure_norm_bound_m_per_pa(self) -> float:
        return self._pressure_norm_bound_m_per_pa

    def __call__(self, pressure_pa):
        pressure = as_float64(pressure_pa, self.backend)
        if tuple(pressure.shape) != self.shape:
            raise ValueError("pressure_pa must match compliance shape (ny,nx)")
        coefficient = self.coefficient_m_per_pa * self.backend.xp.sum(
            self._weight * pressure
        )
        return self.reference_compliance(pressure) + coefficient * self._weight


class SyntheticAxialEndCompliance(RankOneCompliance):
    """Synthetic matrix-free end correction; not a finite-body or FE result."""

    def __init__(
        self,
        grid_shape,
        dx,
        dy,
        y_m,
        reference_compliance,
        peak_m_per_pa,
        *,
        end_fraction=0.1,
        backend=None,
    ):
        if len(grid_shape) != 2:
            raise ValueError("grid_shape must be (ny,nx)")
        ny, nx = grid_shape
        y = np.asarray(y_m, dtype=np.float64)
        if y.shape != (ny,) or ny < 3 or not np.all(np.isfinite(y)):
            raise ValueError("y_m must contain one finite axial coordinate per row")
        if not np.all(np.diff(y) > 0):
            raise ValueError("y_m must be strictly increasing")
        spacing = float(y[1] - y[0])
        if not np.allclose(np.diff(y), spacing, rtol=1e-10, atol=0.0):
            raise ValueError("y_m must be uniformly spaced")
        if (
            isinstance(end_fraction, bool)
            or not np.isfinite(end_fraction)
            or not 0 < end_fraction <= 0.5
        ):
            raise ValueError("end_fraction must lie in (0, 0.5]")
        if (
            isinstance(peak_m_per_pa, bool)
            or not np.isfinite(peak_m_per_pa)
            or peak_m_per_pa < 0
        ):
            raise ValueError("peak_m_per_pa must be finite and nonnegative")
        if not all(
            hasattr(reference_compliance, name)
            for name in (
                "shape",
                "dx_m",
                "dy_m",
                "backend",
                "pressure_norm_bound_m_per_pa",
            )
        ):
            raise ValueError("reference_compliance does not implement ContactCompliance")
        if (
            reference_compliance.shape != grid_shape
            or not math.isclose(reference_compliance.dx_m, dx, rel_tol=1e-10)
            or not math.isclose(reference_compliance.dy_m, dy, rel_tol=1e-10)
        ):
            raise ValueError("reference_compliance must match grid and spacing")
        if backend is not None and backend != reference_compliance.backend:
            raise ValueError("backend must match reference_compliance backend")

        edges = np.array([y[0] - spacing / 2, y[-1] + spacing / 2])
        length = float(edges[-1] - edges[0])
        end_width = end_fraction * length
        cell_lower, cell_upper = y - spacing / 2, y + spacing / 2
        negative_overlap = np.maximum(
            0.0,
            np.minimum(cell_upper, edges[0] + end_width) - cell_lower,
        )
        positive_overlap = np.maximum(
            0.0,
            cell_upper - np.maximum(cell_lower, edges[-1] - end_width),
        )
        axial_weight = (negative_overlap + positive_overlap) / spacing
        weight = np.broadcast_to(axial_weight[:, None], grid_shape)
        if not np.any(weight):
            raise ValueError("end_fraction produced an empty synthetic end region")
        super().__init__(
            reference_compliance,
            weight,
            peak_m_per_pa,
        )
