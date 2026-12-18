"""Matplotlib plots for coupled Reynolds-elasticity solutions and histories."""

from __future__ import annotations

import json
import math
import os
import re
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks

if TYPE_CHECKING:
    from ehl_solver.coupled import CoupledReynoldsSolution, CoupledSnapshot
    from ehl_solver.load_control import FullFilmLoadSolution
    from ehl_solver.monolithic import (
        ComplianceContinuationStep,
        MonolithicIteration,
        MonolithicLoadContinuation,
        MonolithicLoadSolution,
        PreconditionerBenchmark,
    )
    from ehl_solver.prototype import PointContactCase
    from ehl_solver.pseudo_arclength import PseudoArclengthResult


def _validated_plot_fields(
    x_m: ArrayLike,
    y_m: ArrayLike,
    pressure_pa: ArrayLike,
    film_thickness_m: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    pressure = np.asarray(pressure_pa, dtype=np.float64)
    film = np.asarray(film_thickness_m, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or min(x.size, y.size) < 2:
        raise ValueError("x_m and y_m must be 1-D coordinate vectors")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("coordinates must contain only finite values")
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("coordinates must be strictly ascending")
    if pressure.shape != (y.size, x.size) or film.shape != pressure.shape:
        raise ValueError("pressure and film arrays must have shape (ny, nx)")
    if not np.all(np.isfinite(pressure)) or not np.all(np.isfinite(film)):
        raise ValueError("pressure and film must contain only finite values")
    return x, y, pressure, film


def interpolate_cross_section(
    x_m: ArrayLike,
    y_m: ArrayLike,
    field: ArrayLike,
    *,
    axis: str,
    coordinate_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Interpolate an x- or y-directed section through a `(ny, nx)` field.

    ``axis="x"`` returns values along x at the requested transverse y
    coordinate; ``axis="y"`` returns values along y at the requested x.
    Linear interpolation is performed between grid nodes as needed. Requests
    outside the coordinate domain raise ``ValueError`` rather than extrapolate.
    """
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    values = np.asarray(field, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or values.shape != (y.size, x.size):
        raise ValueError("field must have shape (ny, nx) matching x_m and y_m")
    if axis not in ("x", "y"):
        raise ValueError("axis must be 'x' or 'y'")
    if not np.isfinite(coordinate_m):
        raise ValueError("coordinate_m must be finite")
    fixed_coordinates = y if axis == "x" else x
    if coordinate_m < fixed_coordinates[0] or coordinate_m > fixed_coordinates[-1]:
        raise ValueError("requested cross-section is outside the coordinate domain")
    interpolator = RegularGridInterpolator(
        (y, x), values, method="linear", bounds_error=True
    )
    if axis == "x":
        points = np.column_stack((np.full_like(x, coordinate_m), x))
        coordinates = x
    else:
        points = np.column_stack((y, np.full_like(y, coordinate_m)))
        coordinates = y
    return coordinates.copy(), np.asarray(interpolator(points), dtype=np.float64)


def _final_field_numpy(field: ArrayLike) -> NDArray[np.float64]:
    """Convert final fields for plotting, including an explicit CUDA-to-host copy."""
    if hasattr(field, "detach") and hasattr(field, "cpu"):
        field = field.detach().cpu().numpy()
    return np.asarray(field, dtype=np.float64)


def _contact_film_display_range(
    pressure_pa: NDArray[np.float64],
    film_m: NDArray[np.float64],
    requested_range_nm: tuple[float, float] | None,
) -> tuple[tuple[float, float], float | None]:
    film_nm = film_m * 1e9
    if requested_range_nm is not None:
        display_range = tuple(float(value) for value in requested_range_nm)
        cap = display_range[1] if np.max(film_nm) > display_range[1] else None
        return display_range, cap

    lower = math.floor(float(np.min(film_nm)) / 5.0) * 5.0
    maximum_pressure = float(np.max(pressure_pa))
    support = (
        film_nm[pressure_pa >= 0.05 * maximum_pressure]
        if maximum_pressure > 0.0
        else film_nm
    )
    contact_upper = float(np.max(support))
    cap = max(
        lower + 5.0,
        math.ceil(1.15 * contact_upper / 100.0) * 100.0,
    )
    upper = min(cap, float(np.max(film_nm)))
    if upper <= lower:
        upper = lower + max(5.0, abs(lower) * 0.05)
    return (lower, upper), cap if np.max(film_nm) > cap else None


def _analytic_contact_references(
    reference_case: PointContactCase | None,
) -> dict[str, Any] | None:
    if reference_case is None:
        return None
    hertz = getattr(reference_case, "hertz", None)
    correlation = getattr(reference_case, "correlation", None)
    if hertz is None or not callable(correlation):
        raise ValueError("reference_case must provide hertz and correlation()")
    film = correlation()
    values = (
        hertz.radius_m,
        hertz.peak_pressure_pa,
        film.central_film_m,
        film.minimum_film_m,
    )
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError("Analytic contact references must be positive and finite")
    return {
        "hertz_radius_m": float(hertz.radius_m),
        "hertz_peak_pressure_pa": float(hertz.peak_pressure_pa),
        "hamrock_dowson_central_film_m": float(film.central_film_m),
        "hamrock_dowson_minimum_film_m": float(film.minimum_film_m),
    }


def _extremum_locations(
    field: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    *,
    maximum: bool,
) -> tuple[float, list[tuple[float, float]]]:
    value = float(np.max(field) if maximum else np.min(field))
    tolerance = max(abs(value), 1.0) * 1e-14
    rows, columns = np.where(np.isclose(field, value, rtol=0.0, atol=tolerance))
    return value, [
        (float(x_m[column]), float(y_m[row]))
        for row, column in zip(rows, columns, strict=True)
    ]


def plot_run_summary(
    x_m: ArrayLike,
    y_m: ArrayLike,
    pressure_pa: ArrayLike,
    film_thickness_m: ArrayLike,
    *,
    load_n: float,
    formulation: str,
    status: str,
    force_audit: dict[str, Any] | None = None,
    newton_corrections: int | None = None,
    backend: str = "CPU",
    runtime_seconds: float | None = None,
    film_display_range_nm: tuple[float, float] | None = None,
    reference_case: PointContactCase | None = None,
    figure: Figure | None = None,
) -> tuple[Figure, dict[str, NDArray[np.float64]], dict[str, Any]]:
    """Create the standard 2x2 summary and raw y=0 profiles.

    The outlet marker is the rightmost positive-x centerline local maximum
    after the centerline maximum, with prominence of at least 5% of field
    p_max; it is a locator, not a resolution test.
    """
    x, y, pressure, film = _validated_plot_fields(
        x_m, y_m, _final_field_numpy(pressure_pa), _final_field_numpy(film_thickness_m)
    )
    if x[0] > 0.0 or x[-1] < 0.0:
        raise ValueError("x_m must span x=0 to define the central film thickness")
    if not np.isfinite(load_n):
        raise ValueError("load_n must be finite")
    if not formulation.strip() or not status.strip() or not backend.strip():
        raise ValueError("formulation, status and backend must be nonempty")
    if newton_corrections is not None and newton_corrections < 0:
        raise ValueError("newton_corrections must be nonnegative")
    if runtime_seconds is not None and (
        not np.isfinite(runtime_seconds) or runtime_seconds < 0
    ):
        raise ValueError("runtime_seconds must be finite and nonnegative")
    if film_display_range_nm is not None and (
        len(film_display_range_nm) != 2
        or not np.all(np.isfinite(film_display_range_nm))
        or film_display_range_nm[0] >= film_display_range_nm[1]
    ):
        raise ValueError("film_display_range_nm must be a finite increasing pair")
    references = _analytic_contact_references(reference_case)

    center_y, center_pressure = interpolate_cross_section(
        x, y, pressure, axis="x", coordinate_m=0.0
    )
    _, center_film = interpolate_cross_section(
        x, y, film, axis="x", coordinate_m=0.0
    )
    central_film = float(np.interp(0.0, x, center_film))
    minimum_film, minimum_locations = _extremum_locations(
        film, x, y, maximum=False
    )
    maximum_pressure, maximum_locations = _extremum_locations(
        pressure, x, y, maximum=True
    )
    minimum_xy = minimum_locations[0]
    center_minimum_i = int(np.argmin(center_film))
    centerline_minimum = float(center_film[center_minimum_i])
    centerline_minimum_x = float(center_y[center_minimum_i])
    centerline_prominence = max(
        abs(maximum_pressure) * 0.05, np.finfo(float).tiny
    )
    centerline_global_i = int(np.argmax(center_pressure))
    centerline_peaks, _ = find_peaks(
        center_pressure, prominence=centerline_prominence
    )
    downstream_peaks = centerline_peaks[centerline_peaks > centerline_global_i]
    centerline_spike_i = (
        int(downstream_peaks[-1]) if downstream_peaks.size else None
    )
    centerline_spike = (
        {
            "pressure_pa": float(center_pressure[centerline_spike_i]),
            "x_m": float(center_y[centerline_spike_i]),
        }
        if centerline_spike_i is not None
        else None
    )
    film_range, film_cap = _contact_film_display_range(
        pressure, film, film_display_range_nm
    )
    film_values_nm = film * 1e9
    film_clipped_below = bool(np.min(film_values_nm) < film_range[0])
    film_clipped_above = bool(np.max(film_values_nm) > film_range[1])

    audit_text = "force audit n/a"
    if force_audit:
        relative_force = next(
            (
                force_audit[key]
                for key in ("force_relative_error", "relative_force_error")
                if key in force_audit
            ),
            None,
        )
        force_residual = next(
            (
                force_audit[key]
                for key in ("force_residual_n", "load_residual_n")
                if key in force_audit
            ),
            None,
        )
        if relative_force is not None:
            audit_text = f"force rel. error={float(relative_force):.2e}"
        elif force_residual is not None:
            audit_text = f"force residual={float(force_residual):.2e} N"

    accepted = status in ("accepted", "accepted_numerical_root", "ACCEPTED")
    status_label = "ACCEPTED" if accepted else "FAILED / NOT AN ACCEPTED SOLUTION"
    title = f"{load_n:g} N, {y.size}x{x.size}, {formulation}, {status_label}"
    centerline_spike_text = (
        f"centerline outlet peak={centerline_spike['pressure_pa'] * 1e-9:.4g} GPa "
        f"at x={centerline_spike['x_m'] * 1e3:.4g} mm"
        if centerline_spike is not None
        else "centerline outlet peak=n/a"
    )
    metadata = [
        f"h_c={central_film * 1e9:.4g} nm",
        f"h_min={minimum_film * 1e9:.4g} nm at "
        f"({minimum_xy[0] * 1e3:.4g}, {minimum_xy[1] * 1e3:.4g}) mm",
        f"centerline minimum={centerline_minimum * 1e9:.4g} nm at "
        f"x={centerline_minimum_x * 1e3:.4g} mm",
        f"p_max={maximum_pressure * 1e-9:.4g} GPa",
        audit_text,
        f"Newton corrections={newton_corrections if newton_corrections is not None else 'n/a'}",
        backend,
        f"runtime={runtime_seconds:.4g} s"
        if runtime_seconds is not None
        else "runtime=n/a",
        centerline_spike_text,
        (
            "Hamrock-Dowson h_cen="
            f"{references['hamrock_dowson_central_film_m'] * 1e9:.4g} nm, "
            f"h_min={references['hamrock_dowson_minimum_film_m'] * 1e9:.4g} nm"
            if references is not None
            else "Hamrock-Dowson reference=n/a"
        ),
    ]

    if figure is None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    else:
        fig = figure
        fig.clear()
        axes = fig.subplots(2, 2)
    fig.suptitle(title, y=0.99, fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        0.95,
        textwrap.fill(" | ".join(metadata), width=165),
        ha="center",
        va="top",
        fontsize=8,
    )
    x_mm, y_mm = x * 1e3, y * 1e3
    pressure_image = axes[0, 0].imshow(
        pressure * 1e-9,
        extent=(x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]),
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap="magma",
        vmin=float(np.min(pressure) * 1e-9),
        vmax=float(np.max(pressure) * 1e-9),
    )
    fig.colorbar(pressure_image, ax=axes[0, 0], label="Pressure [GPa]")
    axes[0, 0].set(
        xlabel="x [mm]",
        ylabel="y [mm]",
        title="Unfiltered pressure field",
        xlim=(x_mm[0], x_mm[-1]),
        ylim=(y_mm[0], y_mm[-1]),
    )
    axes[0, 0].annotate(
        "+x entrainment",
        xy=(0.24, 0.94),
        xytext=(0.06, 0.94),
        xycoords="axes fraction",
        textcoords="axes fraction",
        color="white",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.4},
        bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 2},
    )

    film_image = axes[0, 1].imshow(
        film * 1e9,
        extent=(x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]),
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap="viridis",
        vmin=film_range[0],
        vmax=film_range[1],
    )
    fig.colorbar(
        film_image,
        ax=axes[0, 1],
        label="Film thickness [nm]",
        extend=(
            "both"
            if film_clipped_below and film_clipped_above
            else "min"
            if film_clipped_below
            else "max"
            if film_clipped_above
            else "neither"
        ),
    )
    axes[0, 0].scatter(
        [location[0] * 1e3 for location in maximum_locations],
        [location[1] * 1e3 for location in maximum_locations],
        marker="x",
        color="cyan",
        s=42,
        linewidths=1.5,
        label=f"Global p_max ({len(maximum_locations)} tied node(s))",
    )
    if centerline_spike is not None:
        axes[0, 0].scatter(
            [centerline_spike["x_m"] * 1e3],
            [0.0],
            marker="*",
            color="lime",
            edgecolors="black",
            s=75,
            label="Centerline outlet peak",
        )
    axes[0, 0].legend(loc="best", fontsize=8)
    axes[0, 1].scatter(
        [location[0] * 1e3 for location in minimum_locations],
        [location[1] * 1e3 for location in minimum_locations],
        marker="x",
        color="red",
        s=45,
        label=f"Global h_min at ({minimum_xy[0] * 1e3:.4g}, "
        f"{minimum_xy[1] * 1e3:.4g}) mm",
    )
    axes[0, 1].set(
        xlabel="x [mm]",
        ylabel="y [mm]",
        title="Film-thickness field",
        xlim=(x_mm[0], x_mm[-1]),
        ylim=(y_mm[0], y_mm[-1]),
    )
    axes[0, 1].scatter(
        [0.0],
        [0.0],
        marker="o",
        facecolors="none",
        edgecolors="white",
        s=55,
        linewidths=1.5,
        label=f"h_c={central_film * 1e9:.4g} nm at (0,0)",
    )
    axes[0, 1].legend(loc="lower right", fontsize=8)
    axes[0, 1].annotate(
        "+x entrainment",
        xy=(0.98, 0.94),
        xytext=(0.80, 0.94),
        xycoords="axes fraction",
        textcoords="axes fraction",
        color="black",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.4},
    )
    if min(pressure.shape) >= 16 and maximum_pressure > 0:
        rows, columns = np.nonzero(pressure >= 0.05 * maximum_pressure)
        if rows.size:
            xmin, xmax = x_mm[columns.min()], x_mm[columns.max()]
            ymin, ymax = y_mm[rows.min()], y_mm[rows.max()]
            xmargin = max(0.2 * (xmax - xmin), x_mm[1] - x_mm[0])
            ymargin = max(0.2 * (ymax - ymin), y_mm[1] - y_mm[0])
            xbounds = (max(x_mm[0], xmin - xmargin), min(x_mm[-1], xmax + xmargin))
            ybounds = (max(y_mm[0], ymin - ymargin), min(y_mm[-1], ymax + ymargin))
            if (
                xbounds[1] - xbounds[0] < 0.6 * (x_mm[-1] - x_mm[0])
                and ybounds[1] - ybounds[0] < 0.6 * (y_mm[-1] - y_mm[0])
            ):
                inset = axes[0, 1].inset_axes([0.03, 0.53, 0.40, 0.40])
                inset.imshow(
                    film_values_nm,
                    extent=(x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]),
                    origin="lower",
                    interpolation="nearest",
                    aspect="equal",
                    cmap="viridis",
                    vmin=film_range[0],
                    vmax=film_range[1],
                )
                inset.scatter(
                    [location[0] * 1e3 for location in minimum_locations],
                    [location[1] * 1e3 for location in minimum_locations],
                    marker="x", color="red", s=18,
                )
                inset.scatter([0], [0], marker="o", facecolors="none",
                              edgecolors="white", s=18)
                inset.set(xlim=xbounds, ylim=ybounds, title="Contact detail [mm]")
                inset.tick_params(labelsize=6, pad=1)
                inset.title.set_fontsize(7)
    if film_clipped_below or film_clipped_above:
        clipping_label = (
            f"{film_range[0]:g}-{film_range[1]:g} nm"
            if film_display_range_nm is not None
            else f"{film_range[1]:g} nm"
        )
        axes[0, 1].set_title(
            f"Film-thickness field; display clipped to {clipping_label}"
        )

    centerline_x_mm = center_y * 1e3
    axes[1, 0].plot(centerline_x_mm, center_pressure * 1e-9, linewidth=1.0)
    if references is not None:
        hertz_x = references["hertz_radius_m"]
        hertz_pressure = references["hertz_peak_pressure_pa"] * np.sqrt(
            np.maximum(1.0 - (center_y / hertz_x) ** 2, 0.0)
        )
        axes[1, 0].plot(
            centerline_x_mm,
            hertz_pressure * 1e-9,
            linestyle="--",
            linewidth=1.0,
            label=(
                "Dry Hertz reference "
                f"(p0={references['hertz_peak_pressure_pa'] * 1e-9:.4g} GPa)"
            ),
        )
    if centerline_spike is not None:
        axes[1, 0].scatter(
            [centerline_spike["x_m"] * 1e3],
            [centerline_spike["pressure_pa"] * 1e-9],
            marker="*",
            s=55,
            zorder=3,
            label="Outlet local peak",
        )
    if references is not None or centerline_spike is not None:
        axes[1, 0].legend(loc="best", fontsize=8)
    axes[1, 0].set(
        xlabel="x [mm]",
        ylabel="Pressure [GPa]",
        title="Centerline pressure, y=0",
        xlim=(x_mm[0], x_mm[-1]),
    )
    axes[1, 1].plot(centerline_x_mm, center_film * 1e9, linewidth=1.0, label="Raw centerline")
    axes[1, 1].scatter(
        [0.0], [central_film * 1e9], marker="o", s=28, zorder=3,
        label=f"h_c={central_film * 1e9:.4g} nm at x=0",
    )
    axes[1, 1].scatter(
        [centerline_minimum_x * 1e3],
        [centerline_minimum * 1e9],
        marker="v",
        s=30,
        zorder=3,
        label=f"Centerline min={centerline_minimum * 1e9:.4g} nm",
    )
    axes[1, 1].text(
        0.02,
        0.98,
        f"Global h_min={minimum_film * 1e9:.4g} nm at "
        f"x={minimum_xy[0] * 1e3:.4g} mm, y={minimum_xy[1] * 1e3:.4g} mm",
        transform=axes[1, 1].transAxes,
        va="top",
        fontsize=8,
    )
    axes[1, 1].set(
        xlabel="x [mm]",
        ylabel="Film thickness [nm]",
        title="Centerline film thickness, y=0",
        xlim=(x_mm[0], x_mm[-1]),
    )
    centerline_film_clipped_below = bool(
        np.min(center_film * 1e9) < film_range[0]
    )
    centerline_film_clipped_above = bool(
        np.max(center_film * 1e9) > film_range[1]
    )
    if centerline_film_clipped_below or centerline_film_clipped_above:
        axes[1, 1].set_ylim(*film_range)
        axes[1, 1].set_title(
            "Centerline film thickness, y=0; "
            f"display clipped to {film_range[0]:g}-{film_range[1]:g} nm"
        )
    axes[1, 1].legend(loc="best", fontsize=7)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.86))
    profiles = {
        "x_m": center_y,
        "pressure_centerline_pa": center_pressure,
        "film_centerline_m": center_film,
    }
    metrics: dict[str, Any] = {
        "central_film_m": central_film,
        "minimum_film_m": minimum_film,
        "minimum_film_xy_m": minimum_xy,
        "minimum_film_locations_m": minimum_locations,
        "centerline_minimum_film_m": centerline_minimum,
        "centerline_minimum_x_m": centerline_minimum_x,
        "maximum_pressure_pa": maximum_pressure,
        "maximum_pressure_locations_m": maximum_locations,
        "centerline_outlet_peak": centerline_spike,
        "film_display_range_nm": film_range,
        "film_display_cap_nm": film_cap,
        "film_clipped_below_range": film_clipped_below,
        "film_clipped_above_range": film_clipped_above,
        "centerline_film_clipped_below_range": centerline_film_clipped_below,
        "centerline_film_clipped_above_range": centerline_film_clipped_above,
        "analytic_contact_references": references,
    }
    return fig, profiles, metrics


def write_axial_load_comparison(
    series: list[dict[str, Any]], *, directory: str | Path, stem: str
) -> dict[str, Any]:
    """Write pressure-integrated axial loads in SI and a comparison plot."""
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
    if not safe_stem or not series:
        raise ValueError("a filename-safe stem and at least one series are required")
    checked = []
    identifiers = set()
    for item in series:
        identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", item["id"]).strip("._")
        if not identifier or identifier in identifiers:
            raise ValueError("axial-load series require unique filename-safe identifiers")
        identifiers.add(identifier)
        y = np.asarray(item["y_m"], dtype=np.float64)
        load = np.asarray(item["line_load_n_per_m"], dtype=np.float64)
        if (
            y.ndim != 1
            or y.size < 2
            or load.shape != y.shape
            or not np.all(np.isfinite(y))
            or not np.all(np.isfinite(load))
            or np.any(np.diff(y) <= 0)
        ):
            raise ValueError("axial-load series must have finite matching ascending coordinates")
        checked.append((identifier, item["label"], y, load))
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    paths = {}
    try:
        for identifier, label, y, load in checked:
            path = output / f"{safe_stem}_{identifier}_axial_load.csv"
            np.savetxt(
                path,
                np.column_stack((y, load)),
                delimiter=",",
                header="y_m,axial_line_load_n_per_m",
                comments="",
            )
            paths[identifier] = path.name
            axis.plot(y * 1e3, load, label=label)
        axis.set(
            xlabel="Axial coordinate y [mm]",
            ylabel="Integrated pressure load [N/m]",
            title="Computed EHL axial load distribution",
        )
        axis.legend(fontsize=8)
        axis.grid(True, alpha=0.25)
        figure.text(0.5, 0.01, "Numerical result; not physical validation", ha="center", fontsize=8)
        figure.tight_layout(rect=(0, 0.04, 1, 1))
        figure_path = output / f"{safe_stem}_axial_load.png"
        figure.savefig(figure_path, dpi=200)
    finally:
        plt.close(figure)
    return {"plot": figure_path.name, "profiles": paths}


def write_run_summary(
    x_m: ArrayLike,
    y_m: ArrayLike,
    pressure_pa: ArrayLike,
    film_thickness_m: ArrayLike,
    *,
    directory: str | Path,
    case_name: str,
    load_n: float,
    formulation: str,
    status: str,
    force_audit: dict[str, Any] | None = None,
    newton_corrections: int | None = None,
    backend: str = "CPU",
    runtime_seconds: float | None = None,
    film_display_range_nm: tuple[float, float] | None = None,
    field_archive_path: str | Path | None = None,
    reference_case: PointContactCase | None = None,
) -> tuple[Path, Path]:
    """Save a standardized figure, raw centerline profiles, and run metadata."""
    case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_name).strip("._")
    formula = re.sub(r"[^A-Za-z0-9_.-]+", "-", formulation).strip("-.")
    if not case or not formula:
        raise ValueError("case_name and formulation must contain filename-safe characters")
    accepted = status in ("accepted", "accepted_numerical_root", "ACCEPTED")
    status_tag = "ACCEPTED" if accepted else "FAILED"
    load_tag = f"{load_n:g}N".replace(".", "p")
    grid = _final_field_numpy(pressure_pa).shape
    if len(grid) != 2:
        raise ValueError("pressure_pa must have shape (ny, nx)")
    stem = f"{case}_{load_tag}_{grid[1]}x{grid[0]}_{formula}_{status_tag}_summary"
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    figure_path = output / f"{stem}.png"
    profile_path = output / f"{stem}_profiles.csv"
    pressure_profile_path = output / f"{stem}_pressure_profile.csv"
    film_profile_path = output / f"{stem}_film_profile.csv"
    metadata_path = output / f"{stem}_metadata.json"
    figure, profiles, metrics = plot_run_summary(
        x_m,
        y_m,
        pressure_pa,
        film_thickness_m,
        load_n=load_n,
        formulation=formulation,
        status=status,
        force_audit=force_audit,
        newton_corrections=newton_corrections,
        backend=backend,
        runtime_seconds=runtime_seconds,
        film_display_range_nm=film_display_range_nm,
        reference_case=reference_case,
    )
    try:
        figure.savefig(figure_path, dpi=240)
    finally:
        plt.close(figure)
    profile_data = np.column_stack(
        (
            profiles["x_m"],
            profiles["x_m"] * 1e3,
            profiles["pressure_centerline_pa"],
            profiles["pressure_centerline_pa"] * 1e-9,
            profiles["film_centerline_m"],
            profiles["film_centerline_m"] * 1e9,
        )
    )
    np.savetxt(
        profile_path,
        profile_data,
        delimiter=",",
        header=(
            "x_m,x_mm,pressure_centerline_pa,pressure_centerline_gpa,"
            "film_centerline_m,film_centerline_nm"
        ),
        comments="",
    )
    np.savetxt(
        pressure_profile_path,
        np.column_stack(
            (
                profiles["x_m"],
                profiles["x_m"] * 1e3,
                profiles["pressure_centerline_pa"],
                profiles["pressure_centerline_pa"] * 1e-9,
            )
        ),
        delimiter=",",
        header="x_m,x_mm,pressure_pa,pressure_gpa",
        comments="",
    )
    np.savetxt(
        film_profile_path,
        np.column_stack(
            (
                profiles["x_m"],
                profiles["x_m"] * 1e3,
                profiles["film_centerline_m"],
                profiles["film_centerline_m"] * 1e9,
            )
        ),
        delimiter=",",
        header="x_m,x_mm,film_thickness_m,film_thickness_nm",
        comments="",
    )
    audit_metadata: dict[str, float] = {}
    if force_audit:
        for output_key, input_keys in (
            ("relative_force_error", ("force_relative_error", "relative_force_error")),
            ("force_residual_n", ("force_residual_n", "load_residual_n")),
        ):
            for input_key in input_keys:
                if input_key in force_audit:
                    audit_metadata[output_key] = float(force_audit[input_key])
                    break
    archive_reference = None
    if field_archive_path is not None:
        archive = Path(field_archive_path)
        try:
            archive_reference = os.path.relpath(archive, output.resolve())
        except ValueError:
            archive_reference = str(archive)
    metadata_json = {
        "schema_version": 1,
        "case_name": case,
        "load_n": float(load_n),
        "grid_ny_nx": [int(grid[0]), int(grid[1])],
        "formulation": formulation,
        "status": status,
        "status_label": "ACCEPTED" if accepted else "FAILED / NOT AN ACCEPTED SOLUTION",
        "backend": backend,
        "runtime_seconds": runtime_seconds,
        "newton_corrections": newton_corrections,
        "force_audit": audit_metadata,
        "metrics": metrics,
        "analytic_contact_references": metrics["analytic_contact_references"],
        "pressure_display_range_gpa": [
            float(np.min(_final_field_numpy(pressure_pa)) * 1e-9),
            float(np.max(_final_field_numpy(pressure_pa)) * 1e-9),
        ],
        "film_display_range_nm": list(metrics["film_display_range_nm"]),
        "film_display_cap_nm": metrics["film_display_cap_nm"],
        "full_field_archive": archive_reference,
        "outputs": {
            "summary_png": figure_path.name,
            "combined_profiles_csv": profile_path.name,
            "pressure_profile_csv": pressure_profile_path.name,
            "film_profile_csv": film_profile_path.name,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata_json, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return figure_path, profile_path


def plot_pressure_distribution(
    x_m: ArrayLike, y_m: ArrayLike, pressure_pa: ArrayLike
) -> tuple[Figure, Axes]:
    """Plot signed pressure in MPa with an explicitly labeled colorbar."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    pressure = np.asarray(pressure_pa, dtype=np.float64)
    if pressure.shape != (y.size, x.size):
        raise ValueError("pressure_pa must have shape (ny, nx)")
    if not np.all(np.isfinite(pressure)):
        raise ValueError("pressure_pa must contain only finite values")
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    minimum, maximum = float(pressure.min() / 1e6), float(pressure.max() / 1e6)
    # Automatic level locators can start at zero despite a small negative
    # roundoff value, leaving unfilled polygons. Include all supplied data.
    if minimum == maximum:
        span = max(abs(minimum), 1.0) * np.finfo(float).eps * 128
        minimum, maximum = minimum - span, maximum + span
    contour = ax.contourf(
        x * 1e3, y * 1e3, pressure / 1e6,
        levels=np.linspace(minimum, maximum, 101), cmap="coolwarm",
    )
    colorbar = fig.colorbar(contour, ax=ax)
    colorbar.set_label("Pressure [MPa]")
    ax.set_xlabel("Entrainment coordinate x [mm]")
    ax.set_ylabel("Transverse coordinate y [mm]")
    ax.set_title("Pressure distribution")
    return fig, ax


def plot_film_thickness_distribution(
    x_m: ArrayLike, y_m: ArrayLike, film_thickness_m: ArrayLike
) -> tuple[Figure, Axes]:
    """Plot film thickness in micrometres and mark its minimum location."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    film = np.asarray(film_thickness_m, dtype=np.float64)
    if film.shape != (y.size, x.size):
        raise ValueError("film_thickness_m must have shape (ny, nx)")
    minimum_j, minimum_i = np.unravel_index(np.argmin(film), film.shape)
    film_um = film * 1e6
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    contour = ax.contourf(x * 1e3, y * 1e3, film_um, levels=101, cmap="viridis")
    colorbar = fig.colorbar(contour, ax=ax)
    colorbar.set_label("Film thickness [µm]")
    minimum_x_mm = x[minimum_i] * 1e3
    minimum_y_mm = y[minimum_j] * 1e3
    ax.scatter([minimum_x_mm], [minimum_y_mm], color="red", marker="x", s=70)
    ax.annotate(
        f"min={film_um[minimum_j, minimum_i]:.4g} µm\n"
        f"(x,y)=({minimum_x_mm:.4g}, {minimum_y_mm:.4g}) mm",
        (minimum_x_mm, minimum_y_mm),
        xytext=(8, 8),
        textcoords="offset points",
        color="red",
    )
    ax.set_xlabel("Entrainment coordinate x [mm]")
    ax.set_ylabel("Transverse coordinate y [mm]")
    ax.set_title("Film-thickness distribution")
    return fig, ax


def plot_field_cross_section(
    x_m: ArrayLike,
    y_m: ArrayLike,
    field: ArrayLike,
    *,
    axis: str,
    coordinate_m: float,
    quantity: str,
) -> tuple[Figure, Axes]:
    """Plot an interpolated pressure or film cross section with SI-based axes."""
    coordinates, section = interpolate_cross_section(
        x_m, y_m, field, axis=axis, coordinate_m=coordinate_m
    )
    if quantity == "pressure":
        plotted_values = section / 1e6
        y_label = "Pressure [MPa]"
        title_quantity = "pressure"
    elif quantity == "film":
        plotted_values = section * 1e6
        y_label = "Film thickness [µm]"
        title_quantity = "film thickness"
    else:
        raise ValueError("quantity must be 'pressure' or 'film'")
    coordinate_name = "y" if axis == "x" else "x"
    coordinate_label = (
        "Entrainment coordinate x [mm]"
        if axis == "x"
        else "Transverse coordinate y [mm]"
    )
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(coordinates * 1e3, plotted_values, linewidth=1.8)
    if quantity == "pressure":
        ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", label="Zero pressure")
        ax.legend()
    ax.set_xlabel(coordinate_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        f"{title_quantity.capitalize()} section at "
        f"{coordinate_name}={coordinate_m * 1e3:.4g} mm"
    )
    return fig, ax


def plot_convergence_history(
    history: tuple[Any, ...],
) -> tuple[Figure, NDArray[Any]]:
    """Plot nonlinear updates, Reynolds residual, extrema and relaxations."""
    if not history:
        raise ValueError("history must contain at least one accepted iteration")
    iterations = np.array([entry.global_iteration for entry in history])

    def positive_or_gap(values: ArrayLike) -> NDArray[np.float64]:
        data = np.asarray(values, dtype=np.float64)
        return np.where(data > 0.0, data, np.nan)

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, constrained_layout=True)
    axes[0].semilogy(
        iterations,
        positive_or_gap([entry.pressure_update_relative for entry in history]),
        label="Relative pressure update",
    )
    axes[0].semilogy(
        iterations,
        positive_or_gap([entry.film_update_relative for entry in history]),
        label="Relative film update",
    )
    axes[0].semilogy(
        iterations,
        positive_or_gap([entry.reynolds_residual_relative for entry in history]),
        label="Relative Reynolds residual",
    )
    axes[0].set_ylabel("Normalized residual")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.25)

    axes[1].plot(
        iterations,
        [entry.minimum_film_thickness_m * 1e6 for entry in history],
        color="tab:green",
        label="Minimum film",
    )
    axes[1].set_ylabel("Minimum film [µm]", color="tab:green")
    pressure_axis = axes[1].twinx()
    pressure_axis.plot(
        iterations,
        [entry.maximum_pressure_pa / 1e6 for entry in history],
        color="tab:red",
        label="Maximum pressure",
    )
    pressure_axis.set_ylabel("Maximum pressure [MPa]", color="tab:red")
    axes[1].grid(True, alpha=0.25)

    axes[2].step(
        iterations,
        [entry.pressure_relaxation for entry in history],
        where="post",
        label="Pressure relaxation",
    )
    axes[2].step(
        iterations,
        [entry.film_relaxation for entry in history],
        where="post",
        label="Film relaxation",
    )
    axes[2].step(
        iterations,
        [entry.compliance_factor for entry in history],
        where="post",
        label="Compliance factor",
    )
    axes[2].set_xlabel("Accepted global outer iteration")
    axes[2].set_ylabel("Relaxation / continuation factor")
    axes[2].set_ylim(bottom=0)
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)
    return fig, axes


def plot_load_control_history(
    solution: FullFilmLoadSolution,
) -> tuple[Figure, NDArray[Any]]:
    """Plot converged signed load versus h0 and relative error per evaluation."""
    if not solution.evaluations:
        raise ValueError("load solution must contain at least one evaluation")
    evaluations_by_offset = sorted(
        solution.evaluations, key=lambda evaluation: evaluation.central_film_offset_m
    )
    evaluation_indices = np.arange(1, len(solution.evaluations) + 1)
    relative_errors = np.asarray(
        [evaluation.relative_load_error for evaluation in solution.evaluations],
        dtype=np.float64,
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(
        [item.central_film_offset_m * 1e6 for item in evaluations_by_offset],
        [item.calculated_signed_load_n for item in evaluations_by_offset],
        "o-",
        label="Converged signed load",
    )
    axes[0].axhline(
        solution.target_load_n, color="black", linestyle="--", label="Target signed load"
    )
    axes[0].axvline(
        solution.central_film_offset_m * 1e6,
        color="tab:red",
        linestyle=":",
        label="Root h0",
    )
    axes[0].set_xlabel("Central film offset h0 [µm]")
    axes[0].set_ylabel("Signed pressure integral [N]")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    positive_errors = np.where(relative_errors > 0.0, relative_errors, np.nan)
    axes[1].semilogy(evaluation_indices, positive_errors, "o-")
    axes[1].set_xlabel("Converged load-function evaluation")
    axes[1].set_ylabel("Relative signed-load error")
    axes[1].grid(True, which="both", alpha=0.25)
    fig.suptitle("Mathematical full-film load-control history")
    return fig, axes


def plot_snapshot(
    x_m: ArrayLike, y_m: ArrayLike, snapshot: CoupledSnapshot
) -> tuple[Figure, NDArray[Any]]:
    """Plot both signed pressure and film thickness for an accepted snapshot."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    pressure = np.asarray(snapshot.pressure_pa, dtype=np.float64)
    film = np.asarray(snapshot.film_thickness_m, dtype=np.float64)
    if pressure.shape != (y.size, x.size) or film.shape != pressure.shape:
        raise ValueError("snapshot arrays must have shape (ny, nx)")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    pressure_plot = axes[0].contourf(
        x * 1e3, y * 1e3, pressure / 1e6, levels=81, cmap="coolwarm"
    )
    fig.colorbar(pressure_plot, ax=axes[0], label="Pressure [MPa]")
    axes[0].set_title("Pressure [MPa]")
    film_plot = axes[1].contourf(
        x * 1e3, y * 1e3, film * 1e6, levels=81, cmap="viridis"
    )
    fig.colorbar(film_plot, ax=axes[1], label="Film thickness [µm]")
    axes[1].set_title("Film thickness [µm]")
    for ax in axes:
        ax.set_xlabel("Entrainment coordinate x [mm]")
        ax.set_ylabel("Transverse coordinate y [mm]")
    fig.suptitle(
        f"Accepted iteration {snapshot.global_iteration}, "
        f"compliance={snapshot.compliance_factor:.2f}"
    )
    return fig, axes


def save_coupled_figures(
    x_m: ArrayLike,
    y_m: ArrayLike,
    solution: CoupledReynoldsSolution,
    *,
    case_name: str,
    results_directory: str | Path = "results",
    transverse_y_m: float = 0.0,
    entrainment_x_m: float = 0.0,
) -> tuple[Path, ...]:
    """Save maps, central/transverse sections, history and snapshots as PNGs.

    Figures are written beneath ``results_directory/case_name`` with
    descriptive filenames. Central sections use y=0 and x=0 by default;
    arbitrary requested sections are linearly interpolated between grid
    nodes. The output directory is created if needed. Figures are closed
    after writing.
    """
    x, y, pressure, film = _validated_plot_fields(
        x_m, y_m, solution.pressure_pa, solution.film_thickness_m
    )
    case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_name).strip("._")
    if not case:
        raise ValueError("case_name must contain at least one safe filename character")
    output = Path(results_directory) / case
    output.mkdir(parents=True, exist_ok=True)
    figures: list[tuple[str, Figure]] = [
        ("pressure_distribution.png", plot_pressure_distribution(x, y, pressure)[0]),
        (
            "film_thickness_distribution.png",
            plot_film_thickness_distribution(x, y, film)[0],
        ),
        (
            "pressure_cross_section_x.png",
            plot_field_cross_section(
                x, y, pressure, axis="x", coordinate_m=transverse_y_m, quantity="pressure"
            )[0],
        ),
        (
            "film_cross_section_x.png",
            plot_field_cross_section(
                x, y, film, axis="x", coordinate_m=transverse_y_m, quantity="film"
            )[0],
        ),
        (
            "pressure_cross_section_y.png",
            plot_field_cross_section(
                x, y, pressure, axis="y", coordinate_m=entrainment_x_m, quantity="pressure"
            )[0],
        ),
        (
            "film_cross_section_y.png",
            plot_field_cross_section(
                x, y, film, axis="y", coordinate_m=entrainment_x_m, quantity="film"
            )[0],
        ),
        ("convergence_history.png", plot_convergence_history(solution.history)[0]),
    ]
    for snapshot in solution.snapshots:
        figures.append(
            (
                f"snapshot_iter_{snapshot.global_iteration:04d}_"
                f"gamma_{snapshot.compliance_factor:.2f}.png",
                plot_snapshot(x, y, snapshot)[0],
            )
        )
    paths: list[Path] = []
    for filename, figure in figures:
        path = output / filename
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    load_n = float(trapezoid(trapezoid(pressure, x, axis=1), y))
    summary_figure, summary_profiles = write_run_summary(
        x,
        y,
        pressure,
        film,
        directory=output,
        case_name=case,
        load_n=load_n,
        formulation="coupled-reynolds",
        status="accepted_numerical_root",
        newton_corrections=len(solution.history),
        backend="CPU (NumPy/SciPy)",
    )
    paths.extend((summary_figure, summary_profiles))
    return tuple(paths)


def plot_monolithic_newton_history(
    history: tuple[MonolithicIteration, ...],
    *,
    failure_diagnostics: dict[str, object] | None = None,
) -> tuple[Figure, NDArray[Any]]:
    """Plot Newton residuals, globalization, Krylov work and Schur diagnostics."""
    if not history:
        raise ValueError("history must contain at least one Newton iteration")
    iterations = np.asarray([entry.iteration for entry in history])
    fig, axes = plt.subplots(5, 1, figsize=(10, 15), constrained_layout=True)
    axes[0].semilogy(
        iterations,
        [
            max(abs(entry.reynolds_residual_scaled), 1e-16)
            for entry in history
        ],
        "o-",
        label="Scaled Reynolds residual",
    )
    axes[0].semilogy(
        iterations,
        [max(abs(entry.load_residual_scaled), 1e-16) for entry in history],
        "s-",
        label="Scaled load residual",
    )
    axes[0].semilogy(
        iterations,
        [max(entry.forcing_tolerance, np.finfo(float).tiny) for entry in history],
        "d--",
        label="Inexact Newton forcing tolerance",
    )
    axes[0].set_ylabel("Scaled residual")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.25)
    load_axis = axes[0].twinx()
    load_axis.semilogy(
        iterations,
        [max(abs(entry.load_residual_n), 1e-30) for entry in history],
        "^:",
        color="tab:purple",
        label="Load residual [N]",
    )
    load_axis.set_ylabel("Absolute load residual [N]")

    axes[1].plot(
        iterations,
        [entry.feasible_step_limit for entry in history],
        "o-",
        label="Feasible step limit",
    )
    axes[1].plot(
        iterations,
        [entry.accepted_step_length for entry in history],
        "s-",
        label="Accepted step length",
    )
    axes[1].set_ylabel("Newton step length")
    axes[1].set_ylim(bottom=0.0)
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    axes[2].step(
        iterations,
        [entry.krylov_iterations for entry in history],
        where="mid",
        label="Krylov iterations",
    )
    axes[2].set_ylabel("Krylov iterations")
    schur_axis = axes[2].twinx()
    schur_values = np.asarray(
        [entry.schur_condition_indicator for entry in history], dtype=np.float64
    )
    schur_axis.semilogy(
        iterations,
        np.where(schur_values > 0.0, schur_values, np.nan),
        "d--",
        color="tab:orange",
        label="Schur scale indicator",
    )
    schur_axis.set_ylabel("Schur scale indicator")
    axes[2].grid(True, alpha=0.25)

    axes[3].plot(
        iterations,
        [entry.minimum_film_thickness_m * 1e6 for entry in history],
        "o-",
        label="Minimum film [µm]",
    )
    pressure_axis = axes[3].twinx()
    pressure_axis.plot(
        iterations,
        [entry.minimum_pressure_pa / 1e6 for entry in history],
        "^-.",
        color="tab:purple",
        label="Minimum pressure",
    )
    pressure_axis.plot(
        iterations,
        [entry.maximum_pressure_pa / 1e6 for entry in history],
        "s--",
        color="tab:red",
        label="Maximum pressure [MPa]",
    )
    axes[3].set_ylabel("Minimum film [µm]")
    pressure_axis.set_ylabel("Pressure extrema [MPa]")
    film_handles, film_labels = axes[3].get_legend_handles_labels()
    pressure_handles, pressure_labels = pressure_axis.get_legend_handles_labels()
    axes[3].legend(
        film_handles + pressure_handles,
        film_labels + pressure_labels,
        loc="best",
        fontsize="small",
    )
    axes[3].set_xlabel("Newton iteration")
    axes[3].grid(True, alpha=0.25)
    axes[4].set_ylabel("Preconditioned GMRES residual")
    for entry in history:
        for diagnostic in entry.krylov_diagnostics:
            residual_history = np.asarray(
                diagnostic.preconditioned_residual_history, dtype=np.float64
            )
            if residual_history.size:
                valid_history = np.maximum(residual_history, np.finfo(float).tiny)
                label = f"{entry.iteration}: {diagnostic.label}"
                axes[4].semilogy(
                    np.arange(1, residual_history.size + 1),
                    valid_history,
                    label=label,
                    alpha=0.8,
                )
                axes[4].scatter(
                    [residual_history.size],
                    [max(diagnostic.true_relative_residual, np.finfo(float).tiny)],
                    marker="x",
                    color=axes[4].lines[-1].get_color(),
                    label=(
                        "True relative residual"
                        if not any(
                            collection.get_label() == "True relative residual"
                            for collection in axes[4].collections
                        )
                        else None
                    ),
                )
    axes[4].set_xlabel("Krylov iteration within each solve")
    axes[4].grid(True, which="both", alpha=0.25)
    if any(entry.krylov_diagnostics for entry in history):
        axes[4].legend(fontsize="x-small", ncol=2)
    fig.suptitle("Monolithic Newton convergence and linear-solve diagnostics")
    if failure_diagnostics:
        diagnostic_text = "\n".join(
            f"{key}: {value}"
            for key, value in failure_diagnostics.items()
        )
        fig.suptitle(
            "Monolithic Newton history (failed: "
            f"{failure_diagnostics.get('iteration', 'unknown')} iteration diagnostic)"
        )
        axes[0].text(
            0.01,
            0.02,
            diagnostic_text,
            transform=axes[0].transAxes,
            va="bottom",
            fontsize="small",
        )
    else:
        fig.suptitle("Monolithic Newton convergence history")
    return fig, axes


def plot_preconditioner_comparison(
    results: tuple[PreconditionerBenchmark, ...],
) -> tuple[Figure, NDArray[Any]]:
    """Compare bordered-solve timings, Krylov work and verified residuals."""
    if not results:
        raise ValueError("results must contain at least one preconditioner benchmark")
    labels = [item.preconditioner for item in results]
    positions = np.arange(len(results))
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].bar(positions, [item.elapsed_seconds for item in results])
    axes[0].set_ylabel("Elapsed time [s]")
    axes[1].bar(positions, [item.krylov_iterations for item in results])
    axes[1].set_ylabel("Total Krylov iterations")
    axes[2].bar(
        positions,
        [
            max(item.maximum_true_relative_residual, np.finfo(float).tiny)
            for item in results
        ],
    )
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Maximum independently evaluated true residual")
    for axis in axes:
        axis.set_xticks(positions, labels)
        axis.grid(True, axis="y", alpha=0.25)
    figure.suptitle("Frozen-film preconditioner comparison")
    return figure, axes


def plot_elastic_coupling_diagnostic(
    effective_modulus_pa: ArrayLike,
    deformation_to_rigid_gap_ratio: ArrayLike,
    *,
    converged: ArrayLike | None = None,
) -> tuple[Figure, Axes]:
    """Compare compliance strength using peak elastic gap change / rigid gap."""
    modulus = np.asarray(effective_modulus_pa, dtype=np.float64)
    ratio = np.asarray(deformation_to_rigid_gap_ratio, dtype=np.float64)
    if (
        modulus.ndim != 1
        or ratio.shape != modulus.shape
        or modulus.size == 0
        or np.any(~np.isfinite(modulus))
        or np.any(modulus <= 0.0)
        or np.any(~np.isfinite(ratio))
        or np.any(ratio < 0.0)
    ):
        raise ValueError("moduli and deformation ratios must be finite positive vectors")
    success = (
        np.ones(modulus.shape, dtype=bool)
        if converged is None
        else np.asarray(converged, dtype=bool)
    )
    if success.shape != modulus.shape:
        raise ValueError("converged must match the modulus vector shape")
    order = np.argsort(modulus)
    figure, axes = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    axes.plot(
        modulus[order][success[order]] / 1e6,
        ratio[order][success[order]],
        "o-",
        color="tab:green",
        label="Converged",
    )
    axes.scatter(
        modulus[order][~success[order]] / 1e6,
        ratio[order][~success[order]],
        marker="x",
        color="tab:red",
        label="Failed iterate",
        zorder=3,
    )
    axes.set_xscale("log")
    axes.set_xlabel("Effective elastic modulus E* [MPa]")
    axes.set_ylabel("Peak |elastic gap change| / minimum rigid gap")
    axes.grid(True, which="both", alpha=0.25)
    axes.legend()
    axes.set_title("Measured Reynolds-elasticity coupling strength")
    return figure, axes


def plot_monolithic_continuation_history(
    continuation: MonolithicLoadContinuation,
) -> tuple[Figure, NDArray[Any]]:
    """Plot attempted load steps and accepted h0/minimum-film branches."""
    steps = tuple(continuation.steps)
    if not steps:
        raise ValueError("continuation must contain at least one attempted load step")
    attempts = np.asarray([step.attempt for step in steps])
    loads = np.asarray([step.target_load_n for step in steps])
    accepted = np.asarray([step.accepted for step in steps], dtype=bool)
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), constrained_layout=True)
    axes[0].plot(
        attempts[accepted],
        loads[accepted],
        "o-",
        color="tab:green",
        label="Accepted load",
    )
    axes[0].scatter(
        attempts[~accepted],
        loads[~accepted],
        marker="x",
        color="tab:red",
        label="Rejected load",
        zorder=3,
    )
    axes[0].set_xlabel("Continuation attempt")
    axes[0].set_ylabel("Target signed load [N]")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(
        loads[accepted],
        [step.central_film_offset_m * 1e6 for step in steps if step.accepted],
        "o-",
        color="tab:blue",
    )
    axes[1].set_xlabel("Target signed load [N]")
    axes[1].set_ylabel("Central film offset h0 [µm]")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(
        loads[accepted],
        [step.minimum_film_thickness_m * 1e6 for step in steps if step.accepted],
        "o-",
        color="tab:purple",
    )
    axes[2].set_xlabel("Target signed load [N]")
    axes[2].set_ylabel("Minimum film thickness [µm]")
    axes[2].grid(True, alpha=0.25)
    fig.suptitle("Adaptive signed-load continuation history")
    return fig, axes


def plot_monolithic_conditioning(
    compliance_factor: ArrayLike,
    condition_number: ArrayLike,
    smallest_singular_value: ArrayLike,
    schur_denominator: ArrayLike,
) -> tuple[Figure, NDArray[Any]]:
    """Plot small-system bordered-Jacobian spectrum and Schur diagnostics."""
    gamma = np.asarray(compliance_factor, dtype=np.float64)
    condition = np.asarray(condition_number, dtype=np.float64)
    smallest = np.asarray(smallest_singular_value, dtype=np.float64)
    schur = np.asarray(schur_denominator, dtype=np.float64)
    if (
        gamma.ndim != 1
        or gamma.size == 0
        or condition.shape != gamma.shape
        or smallest.shape != gamma.shape
        or schur.shape != gamma.shape
        or np.any(~np.isfinite(gamma))
        or np.any(gamma < 0.0)
        or np.any(gamma > 1.0)
        or np.any(condition <= 0.0)
        or np.any(smallest < 0.0)
    ):
        raise ValueError("conditioning arrays must be aligned, finite and physically ranged")
    figure, axes = plt.subplots(3, 1, figsize=(8, 10), constrained_layout=True)
    axes[0].semilogy(gamma, condition, "o-")
    axes[0].set_ylabel("Scaled Jacobian condition number")
    axes[1].semilogy(
        gamma,
        np.maximum(smallest, np.finfo(np.float64).tiny),
        "s-",
        color="tab:orange",
    )
    axes[1].set_ylabel("Smallest singular value")
    axes[2].semilogy(
        gamma,
        np.maximum(np.where(np.isfinite(schur), np.abs(schur), np.nan),
                   np.finfo(np.float64).tiny),
        "d-",
        color="tab:green",
    )
    axes[2].set_ylabel("|Schur denominator|")
    axes[2].set_xlabel("Compliance factor γ")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.25)
    figure.suptitle("Bordered Jacobian conditioning diagnostics")
    return figure, axes


def plot_monolithic_compliance_continuation(
    steps: tuple[ComplianceContinuationStep, ...],
) -> tuple[Figure, NDArray[Any]]:
    """Plot accepted/rejected compliance attempts and per-step solver work."""
    if not steps:
        raise ValueError("compliance continuation must contain attempted steps")
    attempts = np.arange(1, len(steps) + 1)
    gamma = np.asarray([step.compliance_factor for step in steps])
    accepted = np.asarray([step.accepted for step in steps], dtype=bool)
    figure, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    axes[0].plot(
        attempts[accepted], gamma[accepted], "o-", color="tab:green",
        label="Accepted compliance",
    )
    axes[0].scatter(
        attempts[~accepted], gamma[~accepted], marker="x", color="tab:red",
        label="Rejected attempt", zorder=3,
    )
    axes[0].set_ylabel("Compliance factor γ")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(
        attempts, [step.newton_iterations for step in steps], "o-",
        label="Newton corrections",
    )
    axes[1].plot(
        attempts, [step.krylov_iterations for step in steps], "s-",
        label="Krylov iterations",
    )
    axes[1].set_xlabel("Continuation attempt")
    axes[1].set_ylabel("Iterations per attempt")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    figure.suptitle("Adaptive compliance continuation diagnostics")
    return figure, axes


def plot_pseudo_arclength_branch(
    branch: PseudoArclengthResult,
    *,
    state_component: int = -1,
    state_label: str = "State component",
) -> tuple[Figure, Axes]:
    """Plot accepted pseudo-arclength branch points and rejected correctors."""
    if not branch.steps:
        raise ValueError("branch must contain at least one attempted step")
    accepted = [step for step in branch.steps if step.accepted]
    rejected = [step for step in branch.steps if not step.accepted]
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    if accepted:
        axis.plot(
            [step.parameter for step in accepted],
            [step.state[state_component] for step in accepted],
            "o-",
            label="Accepted branch",
        )
    if rejected:
        axis.scatter(
            [step.parameter for step in rejected],
            [step.state[state_component] for step in rejected],
            marker="x",
            color="tab:red",
            label="Rejected corrector (last accepted state)",
        )
    axis.set_xlabel("Compliance factor γ")
    axis.set_ylabel(state_label)
    axis.grid(True, alpha=0.25)
    axis.legend()
    axis.set_title(f"Pseudo-arclength continuation ({branch.termination_reason})")
    return figure, axis


def plot_pseudo_arclength_diagnostics(
    branch: PseudoArclengthResult,
) -> tuple[Figure, NDArray[Any]]:
    """Plot accepted/rejected correctors, line-search feasibility and work."""
    if not branch.steps:
        raise ValueError("branch must contain at least one attempted step")
    attempts = np.asarray([step.attempt for step in branch.steps])
    accepted = np.asarray([step.accepted for step in branch.steps], dtype=bool)
    figure, axes = plt.subplots(3, 1, figsize=(8, 10), constrained_layout=True)
    axes[0].plot(
        attempts[accepted],
        [step.parameter for step in branch.steps if step.accepted],
        "o-",
        color="tab:green",
        label="Accepted compliance",
    )
    axes[0].scatter(
        attempts[~accepted],
        [step.parameter for step in branch.steps if not step.accepted],
        marker="x",
        color="tab:red",
        label="Rejected attempt",
    )
    axes[0].set_ylabel("Compliance factor γ")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(
        attempts,
        [step.newton_iterations for step in branch.steps],
        "o-",
        label="Dense Newton corrections",
    )
    axes[1].plot(
        attempts,
        [step.rejected_line_search_trials for step in branch.steps],
        "s-",
        label="Rejected Armijo trials",
    )
    axes[1].set_ylabel("Count per corrector")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    feasible_limits = np.asarray(
        [
            min(step.feasible_step_limits, default=np.nan)
            for step in branch.steps
        ]
    )
    accepted_lengths = np.asarray(
        [
            min(step.accepted_step_lengths, default=np.nan)
            for step in branch.steps
        ]
    )
    axes[2].plot(attempts, feasible_limits, "o-", label="Feasible step limit")
    axes[2].plot(attempts, accepted_lengths, "s-", label="Accepted step length")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel("Continuation attempt")
    axes[2].set_ylabel("Line-search fraction")
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)
    figure.suptitle("Pseudo-arclength corrector diagnostics (dense direct solves)")
    return figure, axes


def save_monolithic_figures(
    x_m: ArrayLike,
    y_m: ArrayLike,
    solution: MonolithicLoadSolution,
    *,
    case_name: str,
    results_directory: str | Path = "results",
    continuation: MonolithicLoadContinuation | None = None,
    preconditioner_comparison: tuple[PreconditionerBenchmark, ...] | None = None,
    effective_modulus_pa: ArrayLike | None = None,
    deformation_to_rigid_gap_ratio: ArrayLike | None = None,
    coupling_converged: ArrayLike | None = None,
) -> tuple[Path, ...]:
    """Save final fields, center sections, Newton and optional load histories."""
    x, y, pressure, film = _validated_plot_fields(
        x_m, y_m, solution.pressure_pa, solution.film_thickness_m
    )
    case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_name).strip("._")
    if not case:
        raise ValueError("case_name must contain at least one safe filename character")
    output = Path(results_directory) / case
    output.mkdir(parents=True, exist_ok=True)
    figures: list[tuple[str, Figure]] = [
        ("pressure_distribution.png", plot_pressure_distribution(x, y, pressure)[0]),
        (
            "film_thickness_distribution.png",
            plot_film_thickness_distribution(x, y, film)[0],
        ),
        (
            "pressure_centerline.png",
            plot_field_cross_section(
                x, y, pressure, axis="x", coordinate_m=0.0, quantity="pressure"
            )[0],
        ),
        (
            "film_centerline.png",
            plot_field_cross_section(
                x, y, film, axis="x", coordinate_m=0.0, quantity="film"
            )[0],
        ),
        ("newton_history.png", plot_monolithic_newton_history(solution.history)[0]),
    ]
    if continuation is not None:
        figures.append(
            (
                "load_continuation_history.png",
                plot_monolithic_continuation_history(continuation)[0],
            )
        )
    if preconditioner_comparison is not None:
        figures.append(
            (
                "preconditioner_comparison.png",
                plot_preconditioner_comparison(preconditioner_comparison)[0],
            )
        )
    if (effective_modulus_pa is None) != (deformation_to_rigid_gap_ratio is None):
        raise ValueError(
            "effective_modulus_pa and deformation_to_rigid_gap_ratio must be "
            "provided together"
        )
    if effective_modulus_pa is not None and deformation_to_rigid_gap_ratio is not None:
        figures.append(
            (
                "elastic_coupling_diagnostic.png",
                plot_elastic_coupling_diagnostic(
                    effective_modulus_pa,
                    deformation_to_rigid_gap_ratio,
                    converged=coupling_converged,
                )[0],
            )
        )
    paths: list[Path] = []
    for filename, figure in figures:
        path = output / filename
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    target_load_n = getattr(
        solution,
        "target_load_n",
        float(trapezoid(trapezoid(pressure, x, axis=1), y)),
    )
    load_residual_n = getattr(solution, "load_residual_n", None)
    relative_load_error = (
        abs(load_residual_n / target_load_n)
        if load_residual_n is not None and target_load_n != 0
        else None
    )
    force_audit = (
        {
            "force_residual_n": load_residual_n,
            "force_relative_error": relative_load_error,
        }
        if load_residual_n is not None
        else None
    )
    summary_figure, summary_profiles = write_run_summary(
        x,
        y,
        pressure,
        film,
        directory=output,
        case_name=case,
        load_n=target_load_n,
        formulation="signed-full-film",
        status="accepted_numerical_root",
        force_audit=force_audit,
        newton_corrections=len(solution.history),
        backend="CPU (NumPy/SciPy)",
    )
    paths.extend((summary_figure, summary_profiles))
    return tuple(paths)
