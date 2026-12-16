"""Sparse 3-D tetrahedral reference compliance for an idealized finite roller."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class FiniteBodyAudit:
    """Force and rigid-mode checks from one finite-body compliance application."""

    projected_pressure_force_n: float
    curved_surface_normal_force_n: float
    applied_force_vector_n: tuple[float, float, float]
    support_reaction_vector_n: tuple[float, float, float]
    force_balance_relative_error: float
    free_dof_residual_relative: float
    rigid_body_mode_rank: int


def _tetrahedron_stiffness(
    vertices_m: np.ndarray,
    young_modulus_pa: float,
    poisson_ratio: float,
) -> tuple[np.ndarray, float]:
    """Return constant-strain linear-tetrahedron stiffness and volume."""
    interpolation = np.column_stack((np.ones(4), vertices_m))
    determinant = float(np.linalg.det(interpolation))
    volume = abs(determinant) / 6.0
    if not isfinite(volume) or volume <= np.finfo(np.float64).tiny:
        raise ValueError("finite-body mesh contains a degenerate tetrahedron")

    shape_coefficients = np.linalg.inv(interpolation)
    gradients = shape_coefficients[1:, :].T
    b_matrix = np.zeros((6, 12), dtype=np.float64)
    for node, (gx, gy, gz) in enumerate(gradients):
        column = 3 * node
        b_matrix[0, column] = gx
        b_matrix[1, column + 1] = gy
        b_matrix[2, column + 2] = gz
        b_matrix[3, column] = gy
        b_matrix[3, column + 1] = gx
        b_matrix[4, column + 1] = gz
        b_matrix[4, column + 2] = gy
        b_matrix[5, column] = gz
        b_matrix[5, column + 2] = gx

    shear_modulus = young_modulus_pa / (2.0 * (1.0 + poisson_ratio))
    lame_lambda = (
        young_modulus_pa
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    elasticity = np.zeros((6, 6), dtype=np.float64)
    elasticity[:3, :3] = lame_lambda
    elasticity[np.arange(3), np.arange(3)] += 2.0 * shear_modulus
    elasticity[3:, 3:] = np.eye(3) * shear_modulus
    stiffness = volume * (b_matrix.T @ elasticity @ b_matrix)
    return stiffness, volume


class FiniteRollerFECompliance:
    """Pressure-to-opening map for a sparse, small 3-D roller FE reference.

    The body is a solid circular cylinder whose outer radius follows
    ``radius_m - axial_profile(y)``. A rigid axle is assumed perfectly bonded
    along the cylinder axis; one back-side tangential DOF prevents free spin.
    The roller is one of two equal isotropic bodies. Its Young modulus is
    calibrated from the combined Hertz modulus so its half-space compliance
    would be half the existing combined half-space compliance.

    The FE stiffness is sparse and factored once. No pressure-to-displacement
    matrix is formed. This is a CPU reference, not a production EHL backend.
    """

    def __init__(
        self,
        x_centers_m: np.ndarray,
        y_centers_m: np.ndarray,
        *,
        radius_m: float,
        length_m: float,
        combined_modulus_pa: float,
        poisson_ratio: float,
        axial_profile,
        radial_layers: int = 2,
        surface_subdivisions: int = 1,
        outer_sectors: int = 8,
        maximum_dofs: int = 30000,
    ):
        self.x_m = np.asarray(x_centers_m, dtype=np.float64)
        self.y_m = np.asarray(y_centers_m, dtype=np.float64)
        if (
            self.x_m.ndim != 1
            or self.y_m.ndim != 1
            or min(self.x_m.size, self.y_m.size) < 3
            or not np.all(np.isfinite(self.x_m))
            or not np.all(np.isfinite(self.y_m))
            or np.any(np.diff(self.x_m) <= 0)
            or np.any(np.diff(self.y_m) <= 0)
        ):
            raise ValueError("x_centers_m and y_centers_m must be finite ascending axes")
        for axis, name in ((self.x_m, "x"), (self.y_m, "y")):
            spacing = np.diff(axis)
            if not np.allclose(spacing, spacing[0], rtol=1e-10, atol=1e-15):
                raise ValueError(f"{name} centers must be uniformly spaced")
        for value, name in (
            (radius_m, "radius_m"),
            (length_m, "length_m"),
            (combined_modulus_pa, "combined_modulus_pa"),
        ):
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive finite SI")
        if isinstance(poisson_ratio, bool) or not (
            isfinite(poisson_ratio) and -1.0 < poisson_ratio < 0.5
        ):
            raise ValueError("poisson_ratio must lie strictly between -1 and 0.5")
        if not callable(axial_profile):
            raise ValueError("axial_profile must be callable")
        for value, name in (
            (radial_layers, "radial_layers"),
            (surface_subdivisions, "surface_subdivisions"),
            (outer_sectors, "outer_sectors"),
            (maximum_dofs, "maximum_dofs"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if surface_subdivisions not in (1, 2, 3, 4):
            raise ValueError("surface_subdivisions must be 1, 2, 3, or 4")
        if self.x_m.size * self.y_m.size > 1024:
            raise MemoryError("finite-body reference is limited to 1024 pressure cells")
        if radial_layers > 12 or outer_sectors > 64:
            raise ValueError("radial_layers and outer_sectors exceed bounded mesh limits")
        if maximum_dofs > 30000:
            raise ValueError("maximum_dofs cannot exceed the bounded 30000-DOF limit")

        self.radius_m = float(radius_m)
        self.length_m = float(length_m)
        self.combined_modulus_pa = float(combined_modulus_pa)
        self.poisson_ratio = float(poisson_ratio)
        self.young_modulus_pa = (
            2.0
            * (1.0 - self.poisson_ratio**2)
            * self.combined_modulus_pa
        )
        self.radial_layers = radial_layers
        self.surface_subdivisions = surface_subdivisions
        self.shape = (self.y_m.size, self.x_m.size)
        self.dx_m = float(self.x_m[1] - self.x_m[0])
        self.dy_m = float(self.y_m[1] - self.y_m[0])
        self._profile = axial_profile
        self._radial_fractions = np.concatenate(
            (
                [0.0],
                1.0 - 0.5 ** np.arange(1, radial_layers, dtype=np.float64),
                [1.0],
            )
        )
        self._x_edges_m = self._cell_edges(self.x_m)
        self._y_edges_m = self._cell_edges(self.y_m)
        if not np.isclose(
            self._y_edges_m[[0, -1]],
            [-self.length_m / 2.0, self.length_m / 2.0],
            rtol=0.0,
            atol=1e-12 * self.length_m,
        ).all():
            raise ValueError("y cells must span the full physical roller length")
        self._y_edges_m[[0, -1]] = (
            -self.length_m / 2.0,
            self.length_m / 2.0,
        )
        if np.max(np.abs(self._x_edges_m)) >= np.pi * self.radius_m:
            raise ValueError("rolling-direction domain must lie within one half circumference")

        self._theta_segments, self._cell_theta_start = self._make_theta_segments(
            outer_sectors
        )
        (
            self._y_segments,
            self._cell_y_start,
            self._cell_y_center_indices,
        ) = self._make_y_segments()
        self._coordinates_m, self._node_ids = self._make_nodes()
        self._tetrahedra = self._make_tetrahedra()
        self._fixed_dofs, self._rigid_body_mode_rank = self._make_support_dofs()

        ndof = 3 * self._coordinates_m.shape[0]
        if ndof > maximum_dofs:
            raise MemoryError(
                f"finite-body FE has {ndof} DOFs; limit is {maximum_dofs}"
            )
        self.ndof = ndof
        self._stiffness = self._assemble_stiffness()
        free = np.ones(ndof, dtype=bool)
        free[self._fixed_dofs] = False
        self._free_dofs = np.flatnonzero(free)
        reduced = self._stiffness[self._free_dofs][:, self._free_dofs].tocsc()
        try:
            self._factor = splu(reduced)
        except RuntimeError as exc:
            raise ValueError("finite-body support constraints leave a singular stiffness") from exc

        self._cell_normals, self._cell_surface_areas = self._surface_cell_geometry()
        self.last_audit: FiniteBodyAudit | None = None

    @staticmethod
    def _cell_edges(centers: np.ndarray) -> np.ndarray:
        spacing = float(centers[1] - centers[0])
        return np.concatenate(
            ([centers[0] - spacing / 2.0], centers + spacing / 2.0)
        )

    def _make_theta_segments(self, outer_sectors: int):
        theta_edges = self._x_edges_m / self.radius_m
        subdivisions = self.surface_subdivisions
        theta_segments: list[tuple[float, float, int]] = []
        left = np.linspace(-np.pi, theta_edges[0], outer_sectors + 1)
        right = np.linspace(theta_edges[-1], np.pi, outer_sectors + 1)
        theta_segments.extend(
            (float(a), float(b), -1)
            for a, b in zip(left[:-1], left[1:], strict=True)
        )
        cell_starts = []
        for i in range(self.shape[1]):
            cell_starts.append(len(theta_segments))
            local = np.linspace(
                theta_edges[i], theta_edges[i + 1], subdivisions + 1
            )
            theta_segments.extend(
                (float(a), float(b), i)
                for a, b in zip(local[:-1], local[1:], strict=True)
            )
        theta_segments.extend(
            (float(a), float(b), -1)
            for a, b in zip(right[:-1], right[1:], strict=True)
        )
        return theta_segments, np.asarray(cell_starts, dtype=np.int64)

    def _make_y_segments(self):
        subdivisions = self.surface_subdivisions
        y_segments: list[tuple[float, float, int]] = []
        cell_starts = []
        cell_center_indices = []
        for j in range(self.shape[0]):
            cell_starts.append(len(y_segments))
            local_count = subdivisions
            if (
                self._y_edges_m[j] < 0.0 < self._y_edges_m[j + 1]
                and local_count % 2
            ):
                local_count += 1
            local = np.linspace(
                self._y_edges_m[j],
                self._y_edges_m[j + 1],
                local_count + 1,
            )
            y_segments.extend(
                (float(a), float(b), j)
                for a, b in zip(local[:-1], local[1:], strict=True)
            )
            center_offset = local_count // 2
            if local_count % 2:
                first_segment_index = len(y_segments) - local_count
                cell_center_indices.append(
                    (
                        first_segment_index + center_offset,
                        first_segment_index + center_offset + 1,
                    )
                )
            else:
                center_index = len(y_segments) - local_count + center_offset
                cell_center_indices.append((center_index, center_index))
        return (
            y_segments,
            np.asarray(cell_starts, dtype=np.int64),
            np.asarray(cell_center_indices, dtype=np.int64),
        )

    def _make_nodes(self):
        theta = np.asarray([segment[0] for segment in self._theta_segments])
        y_nodes = np.asarray(
            [segment[0] for segment in self._y_segments]
            + [self._y_segments[-1][1]],
            dtype=np.float64,
        )
        relief = np.asarray(self._profile(y_nodes), dtype=np.float64)
        if relief.shape != y_nodes.shape or not np.all(np.isfinite(relief)):
            raise ValueError("axial_profile must return finite one-dimensional relief [m]")
        radii = self.radius_m - relief
        if np.any(radii <= 0):
            raise ValueError("axial profile leaves a nonpositive roller radius")

        ntheta = theta.size
        node_ids = np.empty(
            (y_nodes.size, self.radial_layers + 1, ntheta),
            dtype=np.int64,
        )
        node_ids[:, 0, :] = -1
        coordinates = []
        for j, y_value in enumerate(y_nodes):
            node_ids[j, 0, 0] = len(coordinates)
            coordinates.append((0.0, y_value, 0.0))
            for layer in range(1, self.radial_layers + 1):
                radial_fraction = self._radial_fractions[layer]
                radius = radial_fraction * radii[j]
                for k, angle in enumerate(theta):
                    node_ids[j, layer, k] = len(coordinates)
                    coordinates.append(
                        (radius * np.sin(angle), y_value, radius * np.cos(angle))
                    )
        self._y_nodes_m = y_nodes
        self._theta_nodes_rad = theta
        self._ntheta = ntheta
        return np.asarray(coordinates, dtype=np.float64), node_ids

    def _cross_section_triangles(self):
        triangles = []
        for k in range(self._ntheta):
            next_k = (k + 1) % self._ntheta
            triangles.append((0, 1 + k, 1 + next_k))
        for layer in range(1, self.radial_layers):
            inner = 1 + (layer - 1) * self._ntheta
            outer = 1 + layer * self._ntheta
            for k in range(self._ntheta):
                next_k = (k + 1) % self._ntheta
                triangles.append((inner + k, outer + k, outer + next_k))
                triangles.append((inner + k, outer + next_k, inner + next_k))
        return triangles

    def _node_at_cross_section(self, axial_index: int, section_index: int) -> int:
        if section_index == 0:
            return int(self._node_ids[axial_index, 0, 0])
        layer = (section_index - 1) // self._ntheta + 1
        theta_index = (section_index - 1) % self._ntheta
        return int(self._node_ids[axial_index, layer, theta_index])

    def _make_tetrahedra(self):
        triangles = self._cross_section_triangles()
        tetrahedra = []
        axial_segment_count = self._y_nodes_m.size - 1
        for axial_index in range(axial_segment_count):
            mirrored_split = axial_index > (axial_segment_count - 1) / 2.0
            for triangle in triangles:
                section = sorted(triangle)
                bottom = [
                    self._node_at_cross_section(axial_index, i) for i in section
                ]
                top = [
                    self._node_at_cross_section(axial_index + 1, i) for i in section
                ]
                if mirrored_split:
                    tetrahedra.extend(
                        (
                            (top[0], top[1], top[2], bottom[2]),
                            (top[0], top[1], bottom[1], bottom[2]),
                            (top[0], bottom[0], bottom[1], bottom[2]),
                        )
                    )
                else:
                    tetrahedra.extend(
                        (
                        (bottom[0], bottom[1], bottom[2], top[2]),
                        (bottom[0], bottom[1], top[1], top[2]),
                        (bottom[0], top[0], top[1], top[2]),
                        )
                    )
        return np.asarray(tetrahedra, dtype=np.int64)

    def _make_support_dofs(self):
        centerline = self._node_ids[:, 0, 0]
        fixed = list((3 * centerline[:, None] + np.arange(3)).reshape(-1))
        back_angle_index = int(np.argmin(np.abs(self._theta_nodes_rad + np.pi)))
        middle_y_index = int(np.argmin(np.abs(self._y_nodes_m)))
        back_surface_node = int(
            self._node_ids[middle_y_index, self.radial_layers, back_angle_index]
        )
        fixed.append(3 * back_surface_node)
        fixed_dofs = np.unique(np.asarray(fixed, dtype=np.int64))

        coordinates = self._coordinates_m
        rigid_modes = np.zeros((3 * coordinates.shape[0], 6), dtype=np.float64)
        for node, (x, y, z) in enumerate(coordinates):
            rigid_modes[3 * node : 3 * node + 3, :3] = np.eye(3)
            point = np.array([x, y, z])
            rigid_modes[3 * node : 3 * node + 3, 3:] = np.column_stack(
                (
                    np.cross((1.0, 0.0, 0.0), point),
                    np.cross((0.0, 1.0, 0.0), point),
                    np.cross((0.0, 0.0, 1.0), point),
                )
            )
        support_modes = rigid_modes[fixed_dofs]
        norms = np.linalg.norm(support_modes, axis=0)
        nonzero = norms > 0
        support_modes[:, nonzero] /= norms[nonzero]
        rank = int(np.linalg.matrix_rank(support_modes))
        if rank != 6:
            raise ValueError(f"support constraints remove only {rank} of 6 rigid modes")
        return fixed_dofs, rank

    def _assemble_stiffness(self):
        entries_per_element = 12 * 12
        entry_count = self._tetrahedra.shape[0] * entries_per_element
        data = np.empty(entry_count, dtype=np.float64)
        rows = np.empty(entry_count, dtype=np.int32)
        cols = np.empty(entry_count, dtype=np.int32)
        for element_index, tetrahedron in enumerate(self._tetrahedra):
            element_stiffness, _ = _tetrahedron_stiffness(
                self._coordinates_m[tetrahedron],
                self.young_modulus_pa,
                self.poisson_ratio,
            )
            dofs = (3 * tetrahedron[:, None] + np.arange(3)).reshape(-1)
            offset = element_index * entries_per_element
            rows[offset : offset + entries_per_element] = np.repeat(dofs, 12)
            cols[offset : offset + entries_per_element] = np.tile(dofs, 12)
            data[offset : offset + entries_per_element] = element_stiffness.reshape(-1)
        ndof = 3 * self._coordinates_m.shape[0]
        return coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsc()

    def _surface_cell_geometry(self):
        normals = np.zeros((*self.shape, 3), dtype=np.float64)
        areas = np.zeros(self.shape, dtype=np.float64)
        for y_segment_index, (_, _, j) in enumerate(self._y_segments):
            for theta_segment_index, (_, _, i) in enumerate(self._theta_segments):
                if i < 0:
                    continue
                nodes = self._surface_quad_nodes(
                    y_segment_index,
                    theta_segment_index,
                )
                for triangle in self._surface_triangles(nodes, y_segment_index):
                    area, normal = self._triangle_area_normal(triangle)
                    normals[j, i] += area * normal
                    areas[j, i] += area
        normals /= np.maximum(
            np.linalg.norm(normals, axis=2, keepdims=True),
            np.finfo(np.float64).tiny,
        )
        return normals, areas

    def _surface_triangles(self, nodes, y_segment_index: int):
        if y_segment_index > (len(self._y_segments) - 1) / 2.0:
            return ((nodes[0], nodes[1], nodes[3]), (nodes[1], nodes[2], nodes[3]))
        return ((nodes[0], nodes[1], nodes[2]), (nodes[0], nodes[2], nodes[3]))

    def _surface_quad_nodes(self, y_segment_index: int, theta_segment_index: int):
        next_theta = (theta_segment_index + 1) % self._ntheta
        return (
            int(self._node_ids[y_segment_index, self.radial_layers, theta_segment_index]),
            int(self._node_ids[y_segment_index, self.radial_layers, next_theta]),
            int(self._node_ids[y_segment_index + 1, self.radial_layers, next_theta]),
            int(self._node_ids[y_segment_index + 1, self.radial_layers, theta_segment_index]),
        )

    def _triangle_area_normal(self, triangle):
        points = self._coordinates_m[np.asarray(triangle, dtype=np.int64)]
        cross = np.cross(points[1] - points[0], points[2] - points[0])
        magnitude = float(np.linalg.norm(cross))
        if magnitude <= np.finfo(np.float64).tiny:
            raise ValueError("finite-body surface mesh contains a degenerate triangle")
        normal = cross / magnitude
        radial = np.mean(points[:, [0, 2]], axis=0)
        if np.dot(normal[[0, 2]], radial) < 0:
            normal = -normal
        return 0.5 * magnitude, normal

    def apply(self, pressure_pa: np.ndarray) -> np.ndarray:
        """Return opening displacement [m] at EHL cell centers for pressure [Pa]."""
        pressure = np.asarray(pressure_pa, dtype=np.float64)
        if pressure.shape != self.shape:
            raise ValueError(f"pressure_pa must have shape {self.shape} (ny,nx)")
        if not np.all(np.isfinite(pressure)) or np.any(pressure < 0):
            raise ValueError("pressure_pa must be finite and nonnegative")

        force = np.zeros(self.ndof, dtype=np.float64)
        projected_force = float(np.sum(pressure) * self.dx_m * self.dy_m)
        scalar_surface_force = 0.0
        for y_segment_index, (_, _, j) in enumerate(self._y_segments):
            for theta_segment_index, (_, _, i) in enumerate(self._theta_segments):
                if i < 0:
                    continue
                p = float(pressure[j, i])
                nodes = self._surface_quad_nodes(
                    y_segment_index,
                    theta_segment_index,
                )
                for triangle in self._surface_triangles(nodes, y_segment_index):
                    area, normal = self._triangle_area_normal(triangle)
                    nodal_force = -p * area / 3.0 * normal
                    for node in triangle:
                        force[3 * node : 3 * node + 3] += nodal_force
                    scalar_surface_force += p * area

        displacement = np.zeros(self.ndof, dtype=np.float64)
        displacement[self._free_dofs] = self._factor.solve(
            force[self._free_dofs]
        )
        residual = self._stiffness @ displacement - force
        reaction_vector = np.zeros_like(force)
        reaction_vector[self._fixed_dofs] = residual[self._fixed_dofs]
        reactions = reaction_vector.reshape(-1, 3).sum(axis=0)
        applied = force.reshape(-1, 3).sum(axis=0)
        balance = float(
            np.linalg.norm(applied + reactions)
            / max(np.linalg.norm(applied), np.finfo(np.float64).tiny)
        )
        free_residual = float(
            np.linalg.norm(residual[self._free_dofs])
            / max(np.linalg.norm(force[self._free_dofs]), np.finfo(np.float64).tiny)
        )
        self.last_audit = FiniteBodyAudit(
            projected_pressure_force_n=projected_force,
            curved_surface_normal_force_n=scalar_surface_force,
            applied_force_vector_n=tuple(float(value) for value in applied),
            support_reaction_vector_n=tuple(float(value) for value in reactions),
            force_balance_relative_error=balance,
            free_dof_residual_relative=free_residual,
            rigid_body_mode_rank=self._rigid_body_mode_rank,
        )

        opening = np.empty(self.shape, dtype=np.float64)
        for j in range(self.shape[0]):
            for i in range(self.shape[1]):
                theta_start = int(self._cell_theta_start[i])
                y_center_indices = self._cell_y_center_indices[j]
                theta_center_indices = (
                    (theta_start + self.surface_subdivisions // 2,)
                    if self.surface_subdivisions % 2 == 0
                    else (
                        theta_start + self.surface_subdivisions // 2,
                        theta_start + self.surface_subdivisions // 2 + 1,
                    )
                )
                y_indices = (
                    (int(y_center_indices[0]),)
                    if y_center_indices[0] == y_center_indices[1]
                    else tuple(int(index) for index in y_center_indices)
                )
                center_dofs = [
                    int(
                        self._node_ids[
                            y_index,
                            self.radial_layers,
                            theta_index,
                        ]
                    )
                    for y_index in y_indices
                    for theta_index in theta_center_indices
                ]
                center_displacement = np.mean(
                    [
                        displacement[3 * node : 3 * node + 3]
                        for node in center_dofs
                    ],
                    axis=0,
                )
                opening[j, i] = -float(
                    np.dot(center_displacement, self._cell_normals[j, i])
                )
        return opening

    @property
    def mesh_summary(self) -> dict[str, int | float]:
        volumes = np.empty(self._tetrahedra.shape[0], dtype=np.float64)
        for index, tetrahedron in enumerate(self._tetrahedra):
            interpolation = np.column_stack(
                (np.ones(4), self._coordinates_m[tetrahedron])
            )
            volumes[index] = abs(float(np.linalg.det(interpolation))) / 6.0
        return {
            "nodes": int(self._coordinates_m.shape[0]),
            "tetrahedra": int(self._tetrahedra.shape[0]),
            "degrees_of_freedom": int(self.ndof),
            "radial_layers": self.radial_layers,
            "surface_subdivisions": self.surface_subdivisions,
            "minimum_tetrahedron_volume_m3": float(np.min(volumes)),
            "maximum_tetrahedron_volume_m3": float(np.max(volumes)),
        }
