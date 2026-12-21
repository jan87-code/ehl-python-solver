"""Versioned, read-only access to portable contact result bundles."""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Mapping

import numpy as np
from scipy.integrate import trapezoid

RESULT_BUNDLE_SCHEMA = "ehl-solver.result-bundle"
RESULT_BUNDLE_VERSION = 1
_MANIFEST_TEMP_NAME = ".manifest.json.tmp"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHECKPOINT_RE = re.compile(r"^state_(\d+)\.npz$")
_CASE_TYPE = "circular_point_contact"
_LINE_CASE_TYPE = "classical_line_contact"
_UNITS = {
    "x_m": "m",
    "y_m": "m",
    "pressure_pa": "Pa gauge",
    "film_m": "m",
}


@dataclass(frozen=True)
class SavedResult:
    directory: Path
    schema_version: int | None
    case_type: str
    run_status: str
    classification: str
    qualification_status: str
    provenance_status: str
    case_configuration: Mapping[str, Any]
    provenance: Mapping[str, Any]
    archive_role: str | None
    integrity_status: str
    x_m: np.ndarray | None
    y_m: np.ndarray | None
    pressure_pa: np.ndarray | None
    film_m: np.ndarray | None
    engineering_metrics: Mapping[str, Any]
    report: Mapping[str, Any]
    manifest: Mapping[str, Any] | None
    diagnostic_history: tuple[Mapping[str, Any], ...] = ()
    diagnostic_history_status: str = "unavailable"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is missing or invalid JSON: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _relative_artifact_path(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("artifact path must be a non-empty portable relative path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"unsafe artifact path: {value!r}")
    path = root.joinpath(*relative.parts)
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise ValueError(f"artifact escapes the result directory or is missing: {value}") from exc
    if not path.is_file():
        raise ValueError(f"artifact is not a regular file: {value}")
    return path


def _read_case_configuration(root: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    case = report.get("case")
    case_path = root / "case.json"
    if case is None and case_path.is_file():
        case = _load_json(case_path, "case.json")
    if not isinstance(case, dict):
        raise ValueError("result is missing its case configuration")
    if case_path.is_file() and _load_json(case_path, "case.json") != case:
        raise ValueError("case.json does not match the saved run report")
    if case.get("type") == _LINE_CASE_TYPE:
        if (
            type(case.get("nx")) is not int or case["nx"] < 5
            or any(key in case for key in ("ny", "load_n", "force_n"))
        ):
            raise ValueError("line case configuration must declare nx >= 5 and no point inputs")
        return case
    nx, ny = case.get("nx"), case.get("ny")
    if type(nx) is not int or type(ny) is not int or nx < 2 or ny < 2:
        raise ValueError("case configuration must declare integer nx and ny >= 2")
    return case


def _classify(run_status: str, accepted: bool, archive_role: str | None) -> str:
    if accepted:
        return "accepted_root"
    if run_status == "interrupted":
        return "interrupted_run"
    if run_status == "cancelled":
        return "cancelled_run"
    if run_status == "rejected":
        return "rejected_run"
    if archive_role == "incomplete_checkpoint":
        return "incomplete_checkpoint"
    return "incomplete_run"


def _artifact_role(root: Path, path: Path, accepted: bool) -> str:
    relative = path.relative_to(root).as_posix()
    name = path.name
    if relative == "case.json":
        return "resolved_case"
    if relative == "summary.json":
        return "solver_report"
    if relative == "report.md":
        return "human_report"
    if relative == "diagnostics.jsonl":
        return "solver_diagnostics"
    if relative == "solution.npz":
        return "accepted_root" if accepted else "unqualified_final_state"
    if _CHECKPOINT_RE.fullmatch(name):
        return "iteration_checkpoint"
    if name == "engineering_summary.json":
        return "engineering_summary"
    if name.lower().endswith((".png", ".svg", ".html")):
        return "visualization"
    if name.lower().endswith((".csv", ".tsv")):
        return "profile_data"
    if relative.startswith("source/"):
        return "source_snapshot"
    return "supporting_artifact"


def write_result_manifest(directory: str | Path) -> dict[str, Any]:
    """Write a portable manifest for an already-saved application run."""
    root = Path(directory).resolve(strict=True)
    report = _load_json(root / "summary.json", "summary.json")
    case = _read_case_configuration(root, report)
    is_line = case.get("type") == _LINE_CASE_TYPE
    if report.get("case") is not None and report["case"] != case:
        raise ValueError("saved report case configuration is inconsistent")

    run_status = report.get("status")
    if not isinstance(run_status, str) or not run_status:
        raise ValueError("saved report is missing its run status")
    solution_path = root / "solution.npz"
    audit = report.get("independent_audit")
    audit_accepts = isinstance(audit, dict) and audit.get("numerically_accepted") is True
    accepted = run_status == "accepted_numerical_root" and audit_accepts
    if run_status == "accepted_numerical_root":
        if not solution_path.is_file() or not audit_accepts:
            raise ValueError("accepted run is missing its audited solution archive")
        expected_hash = report.get("state_sha256")
        if not isinstance(expected_hash, str) or not _SHA256_RE.fullmatch(expected_hash):
            raise ValueError("accepted run is missing its state archive checksum")
        if _sha256_file(solution_path) != expected_hash:
            raise ValueError("accepted solution archive does not match summary.json")

    checkpoints = sorted(
        (path for path in root.glob("state_*.npz") if _CHECKPOINT_RE.fullmatch(path.name)),
        key=lambda path: int(_CHECKPOINT_RE.fullmatch(path.name).group(1)),
    )
    archive_error = None
    if solution_path.is_file():
        selected_path = solution_path
        archive_role = "accepted_root" if accepted else "unqualified_final_state"
        if is_line and run_status == "interrupted":
            try:
                _read_line_fields(selected_path, case["nx"])
            except (ValueError, EOFError, zipfile.BadZipFile) as exc:
                archive_error = f"{type(exc).__name__}: {exc}"
                selected_path = None
                archive_role = None
    else:
        selected_path = None
        archive_role = None
        for checkpoint in reversed(checkpoints):
            try:
                if is_line:
                    _read_line_fields(checkpoint, case["nx"])
                else:
                    _read_fields(checkpoint, case["ny"], case["nx"])
            except ValueError:
                continue
            selected_path = checkpoint
            archive_role = "incomplete_checkpoint"
            break

    runtime = report.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    initialization = report.get("initialization")
    initialization = initialization if isinstance(initialization, dict) else {}
    execution_commit = runtime.get("git_revision")
    parent_hash = initialization.get("source_sha256")
    if execution_commit is not None and (
        not isinstance(execution_commit, str)
        or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", execution_commit)
    ):
        raise ValueError("execution provenance contains an invalid commit")
    if parent_hash is not None and (
        not isinstance(parent_hash, str) or not _SHA256_RE.fullmatch(parent_hash)
    ):
        raise ValueError("seed provenance contains an invalid parent-state checksum")
    provenance_recorded = (
        isinstance(execution_commit, str)
        and bool(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", execution_commit))
        and bool(initialization)
    )
    provenance = {
        "status": "recorded" if provenance_recorded else "incomplete",
        "execution_commit": execution_commit,
        "parent_state_sha256": parent_hash,
        "seed_initialization": {
            key: value
            for key, value in initialization.items()
            if key.lower() not in {"source", "directory", "path"}
        },
    }

    artifacts = []
    for path in sorted(root.rglob("*")):
        if path.name in {"manifest.json", _MANIFEST_TEMP_NAME} or not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f"result bundle cannot contain symlink artifacts: {path.name}")
        artifacts.append(
            {
                "path": path.relative_to(root).as_posix(),
                "role": _artifact_role(root, path, accepted),
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )

    selected_archive = None
    field_metadata = None
    if selected_path is not None:
        selected_archive = {
            "path": selected_path.relative_to(root).as_posix(),
            "role": archive_role,
            "sha256": _sha256_file(selected_path),
        }
        if is_line:
            field_metadata = _inspect_line_archive_metadata(selected_path, case["nx"])
        else:
            field_metadata = _inspect_archive_metadata(selected_path, case["ny"], case["nx"])

    manifest = {
        "schema": RESULT_BUNDLE_SCHEMA,
        "schema_version": 2 if is_line else RESULT_BUNDLE_VERSION,
        "case_type": _LINE_CASE_TYPE if is_line else _CASE_TYPE,
        "run_status": run_status,
        "classification": _classify(run_status, accepted, archive_role),
        "numerically_accepted": accepted,
        "provenance": provenance,
        "case_configuration": case,
        "grid": {"nx": case["nx"]} if is_line else {"ny": case["ny"], "nx": case["nx"]},
        "coordinate_convention": ({
            "array_order": "(nx,)",
            "x_direction": "mean entrainment (+x)",
            "x_unit": "m",
        } if is_line else {
            "array_order": "(ny,nx)",
            "x_direction": "mean entrainment (+x)",
            "x_unit": "m",
            "y_unit": "m",
        }),
        "field_units": {
            key: value for key, value in _UNITS.items() if not (is_line and key == "y_m")
        },
        "field_metadata": field_metadata,
        "field_archive": selected_archive,
        "engineering_metrics_source": (
            "summary.json#independent_audit" if audit else "derived_from_saved_fields"
        ),
        "artifacts": artifacts,
    }
    if archive_error is not None:
        manifest["field_archive_error"] = archive_error
    manifest_path = root / "manifest.json"
    temporary_path = root / _MANIFEST_TEMP_NAME
    temporary_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)
    return manifest


def _inspect_archive_metadata(path: Path, ny: int, nx: int) -> dict[str, Any]:
    _read_fields(path, ny, nx)
    with np.load(path, allow_pickle=False) as archive:
        required = ("x_m", "y_m", "pressure_pa", "film_m")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"field archive is missing required arrays: {', '.join(missing)}")
        expected = {"x_m": [nx], "y_m": [ny], "pressure_pa": [ny, nx], "film_m": [ny, nx]}
        metadata = {}
        for key in required:
            array = archive[key]
            if list(array.shape) != expected[key]:
                raise ValueError(f"{key} array dimensions do not match case grid")
            if array.dtype.kind != "f" or array.dtype.itemsize != 8:
                raise ValueError(f"{key} must be stored as float64")
            metadata[key] = {
                "shape": list(array.shape),
                "dtype": "float64",
                "unit": _UNITS[key],
            }
    return metadata


def _inspect_line_archive_metadata(path: Path, nx: int) -> dict[str, Any]:
    _read_line_fields(path, nx)
    return {
        key: {"shape": [nx], "dtype": "float64", "unit": _UNITS[key]}
        for key in ("x_m", "pressure_pa", "film_m")
    }


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema") != RESULT_BUNDLE_SCHEMA:
        raise ValueError("unsupported result manifest schema")
    version = manifest.get("schema_version")
    if type(version) is not int or version not in (RESULT_BUNDLE_VERSION, 2):
        raise ValueError(f"unsupported result schema version: {version!r}")
    case_type = manifest.get("case_type")
    if (version, case_type) not in ((RESULT_BUNDLE_VERSION, _CASE_TYPE), (2, _LINE_CASE_TYPE)):
        raise ValueError(
            f"unsupported result schema version or case type: {version!r}, {case_type!r}"
        )
    is_line = case_type == _LINE_CASE_TYPE
    required = (
        "run_status",
        "classification",
        "numerically_accepted",
        "provenance",
        "case_configuration",
        "grid",
        "coordinate_convention",
        "field_units",
        "field_metadata",
        "field_archive",
        "artifacts",
    )
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"result manifest is missing required metadata: {', '.join(missing)}")
    if not isinstance(manifest["run_status"], str) or not manifest["run_status"]:
        raise ValueError("manifest run_status must be a non-empty string")
    if not isinstance(manifest["classification"], str):
        raise ValueError("manifest classification must be a string")
    if type(manifest["numerically_accepted"]) is not bool:
        raise ValueError("manifest numerically_accepted must be a boolean")
    if not isinstance(manifest["provenance"], dict):
        raise ValueError("manifest provenance must be an object")
    provenance = manifest["provenance"]
    if provenance.get("status") not in {"recorded", "incomplete"}:
        raise ValueError("manifest provenance status is unsupported")
    commit = provenance.get("execution_commit")
    if commit is not None and not isinstance(commit, str):
        raise ValueError("manifest execution_commit must be a string or null")
    if isinstance(commit, str) and not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise ValueError("manifest execution_commit is invalid")
    parent_hash = provenance.get("parent_state_sha256")
    if parent_hash is not None and (
        not isinstance(parent_hash, str) or not _SHA256_RE.fullmatch(parent_hash)
    ):
        raise ValueError("manifest parent_state_sha256 is invalid")
    if not isinstance(provenance.get("seed_initialization"), dict):
        raise ValueError("manifest seed_initialization must be an object")
    case = manifest["case_configuration"]
    grid = manifest["grid"]
    if (
        not isinstance(case, dict)
        or type(case.get("nx")) is not int
        or (not is_line and type(case.get("ny")) is not int)
        or (is_line and (case.get("type") != _LINE_CASE_TYPE or "ny" in case))
    ):
        raise ValueError("manifest case_configuration must declare nx and ny")
    expected_grid = {"nx": case["nx"]} if is_line else {"ny": case["ny"], "nx": case["nx"]}
    if grid != expected_grid:
        raise ValueError("manifest grid does not match case_configuration")
    expected_coordinates = {
        "array_order": "(ny,nx)",
        "x_direction": "mean entrainment (+x)",
        "x_unit": "m",
        "y_unit": "m",
    }
    if is_line:
        expected_coordinates["array_order"] = "(nx,)"
        del expected_coordinates["y_unit"]
    if manifest["coordinate_convention"] != expected_coordinates:
        raise ValueError("unsupported or inconsistent coordinate convention")
    expected_units = {k: v for k, v in _UNITS.items() if not (is_line and k == "y_m")}
    if manifest["field_units"] != expected_units:
        raise ValueError("unsupported or missing field units")
    if not isinstance(manifest["artifacts"], list):
        raise ValueError("manifest artifacts must be a list")
    field_archive = manifest["field_archive"]
    field_metadata = manifest["field_metadata"]
    if field_archive is None:
        if field_metadata is not None:
            raise ValueError("field_metadata must be null when no field archive is present")
    else:
        if not isinstance(field_archive, dict) or not isinstance(field_metadata, dict):
            raise ValueError("field archive requires field metadata")
        if (
            not isinstance(field_archive.get("path"), str)
            or field_archive.get("role")
            not in {"accepted_root", "unqualified_final_state", "incomplete_checkpoint"}
            or not isinstance(field_archive.get("sha256"), str)
            or not _SHA256_RE.fullmatch(field_archive["sha256"])
        ):
            raise ValueError("manifest field_archive metadata is invalid")
        shapes = (
            (("x_m", [case["nx"]]), ("pressure_pa", [case["nx"]]), ("film_m", [case["nx"]]))
            if is_line
            else (
                ("x_m", [case["nx"]]),
                ("y_m", [case["ny"]]),
                ("pressure_pa", [case["ny"], case["nx"]]),
                ("film_m", [case["ny"], case["nx"]]),
            )
        )
        for key, shape in shapes:
            expected_metadata = {"shape": shape, "dtype": "float64", "unit": _UNITS[key]}
            if field_metadata.get(key) != expected_metadata:
                raise ValueError(f"manifest field metadata is invalid for {key}")


def _verify_artifacts(root: Path, artifacts: list[Any]) -> dict[str, Path]:
    verified = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("manifest artifact entries must be objects")
        relative = artifact.get("path")
        role = artifact.get("role")
        expected = artifact.get("sha256")
        size = artifact.get("size_bytes")
        path = _relative_artifact_path(root, relative)
        if not isinstance(role, str) or not role:
            raise ValueError(f"artifact role is missing: {relative}")
        if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
            raise ValueError(f"artifact checksum is missing or invalid: {relative}")
        if type(size) is not int or size < 0:
            raise ValueError(f"artifact size is missing or invalid: {relative}")
        if relative in verified:
            raise ValueError(f"duplicate artifact path: {relative}")
        if path.stat().st_size != size or _sha256_file(path) != expected:
            raise ValueError(f"artifact checksum or size mismatch: {relative}")
        verified[relative] = path
    on_disk = set()
    for path in root.rglob("*"):
        if path.name in {"manifest.json", _MANIFEST_TEMP_NAME} or not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f"result bundle cannot contain symlink artifacts: {path.name}")
        on_disk.add(path.relative_to(root).as_posix())
    if on_disk != set(verified):
        raise ValueError("manifest artifact inventory does not match files in result directory")
    return verified


def _read_fields(
    path: Path,
    ny: int,
    nx: int,
    field_metadata: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected_shapes = {"x_m": (nx,), "y_m": (ny,), "pressure_pa": (ny, nx), "film_m": (ny, nx)}
    arrays = {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in expected_shapes if key not in archive]
            if missing:
                raise ValueError(f"field archive is missing required arrays: {', '.join(missing)}")
            for key, shape in expected_shapes.items():
                array = np.array(archive[key], copy=True)
                if array.shape != shape:
                    raise ValueError(f"{key} shape {array.shape} does not match {shape}")
                if array.dtype.kind != "f" or array.dtype.itemsize != 8:
                    raise ValueError(f"{key} must be stored as float64")
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"{key} contains non-finite values")
                if field_metadata is not None:
                    metadata = field_metadata.get(key)
                    if metadata != {
                        "shape": list(shape),
                        "dtype": "float64",
                        "unit": _UNITS[key],
                    }:
                        raise ValueError(f"manifest field metadata is invalid for {key}")
                arrays[key] = array
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"cannot read field archive: {path.name}") from exc

    x, y = arrays["x_m"], arrays["y_m"]
    if x.size < 2 or y.size < 2 or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("coordinates must be strictly ascending with at least two points")
    if np.any(arrays["film_m"] <= 0):
        raise ValueError("film_m must be strictly positive")
    for array in arrays.values():
        array.setflags(write=False)
    return arrays["x_m"], arrays["y_m"], arrays["pressure_pa"], arrays["film_m"]


def _read_line_fields(
    path: Path, nx: int, field_metadata: Mapping[str, Any] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            for key in ("x_m", "pressure_pa", "film_m"):
                if key not in archive:
                    raise ValueError(f"field archive is missing required array: {key}")
                array = np.array(archive[key], copy=True)
                if array.shape != (nx,) or array.dtype.kind != "f" or array.dtype.itemsize != 8:
                    raise ValueError(f"{key} must be a float64 array of shape ({nx},)")
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"{key} contains non-finite values")
                if field_metadata is not None and field_metadata.get(key) != {
                    "shape": [nx], "dtype": "float64", "unit": _UNITS[key]
                }:
                    raise ValueError(f"manifest field metadata is invalid for {key}")
                array.setflags(write=False)
                arrays[key] = array
    except OSError as exc:
        raise ValueError(f"cannot read field archive: {path.name}") from exc
    if (
        nx < 5 or np.any(np.diff(arrays["x_m"]) <= 0)
        or not arrays["x_m"][0] < 0 < arrays["x_m"][-1]
    ):
        raise ValueError("line coordinates must ascend, span zero and have at least five points")
    if np.any(arrays["film_m"] <= 0):
        raise ValueError("film_m must be strictly positive")
    return arrays["x_m"], arrays["pressure_pa"], arrays["film_m"]


def _derive_line_metrics(x_m: np.ndarray, pressure_pa: np.ndarray, film_m: np.ndarray):
    peak = int(np.argmax(pressure_pa))
    minimum = int(np.argmin(film_m))
    return {
        "line_load_n_m": float(trapezoid(pressure_pa, x=x_m)),
        "peak_pressure_pa": float(pressure_pa[peak]),
        "peak_pressure_coordinate_m": [float(x_m[peak])],
        "minimum_film_m": float(film_m[minimum]),
        "minimum_film_coordinate_m": [float(x_m[minimum])],
        "central_film_m": float(np.interp(0.0, x_m, film_m)),
        "quadrature": "trapezoidal integration over saved x_m coordinates",
    }


def _derive_engineering_metrics(
    x_m: np.ndarray, y_m: np.ndarray, pressure_pa: np.ndarray, film_m: np.ndarray
) -> dict[str, Any]:
    min_index = np.unravel_index(int(np.argmin(film_m)), film_m.shape)
    peak_index = np.unravel_index(int(np.argmax(pressure_pa)), pressure_pa.shape)
    center_x = int(np.argmin(np.abs(x_m)))
    center_y = int(np.argmin(np.abs(y_m)))
    axial_load = trapezoid(pressure_pa, x=x_m, axis=1)
    force = float(trapezoid(axial_load, x=y_m))
    if force > 0:
        x_moment = float(trapezoid(trapezoid(pressure_pa * x_m[None, :], x=x_m, axis=1), x=y_m))
        y_moment = float(trapezoid(trapezoid(pressure_pa * y_m[:, None], x=x_m, axis=1), x=y_m))
        centroid = [x_moment / force, y_moment / force]
    else:
        centroid = None
    return {
        "minimum_film_m": float(film_m[min_index]),
        "minimum_film_coordinate_m": [float(x_m[min_index[1]]), float(y_m[min_index[0]])],
        "central_film_m": float(film_m[center_y, center_x]),
        "central_film_coordinate_m": [float(x_m[center_x]), float(y_m[center_y])],
        "peak_pressure_pa": float(pressure_pa[peak_index]),
        "peak_pressure_coordinate_m": [float(x_m[peak_index[1]]), float(y_m[peak_index[0]])],
        "integrated_force_n": force,
        "pressure_first_moment_x_n_m": x_moment if force > 0 else None,
        "pressure_first_moment_y_n_m": y_moment if force > 0 else None,
        "pressure_centroid_m": centroid,
        "axial_load_distribution_n_per_m": axial_load.tolist(),
        "quadrature": "nested trapezoidal integration over saved x_m and y_m coordinates",
    }


def _reject_nonfinite_diagnostic(value):
    raise ValueError(f"nonfinite diagnostic {value}")


def validate_diagnostic_record(record):
    if (
        not isinstance(record, dict)
        or type(record.get("sequence")) is not int
        or record["sequence"] < 1
        or not isinstance(record.get("stage"), str)
        or not record["stage"]
    ):
        raise ValueError("invalid diagnostic journal sequence or stage")
    for key, value in record.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"invalid diagnostic {key}")
    for key in (
        "run_elapsed_seconds", "correction_elapsed_seconds",
        "nonlinear_residual_l2", "gmres_residual_estimate", "gmres_true_relative_residual",
        "process_rss_bytes", "available_ram_bytes",
    ):
        value = record.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"invalid diagnostic {key}")
    for key in ("iteration", "gmres_solve_iteration", "gmres_restart_count"):
        value = record.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"invalid diagnostic {key}")
    freshness = record.get("gmres_true_residual_status")
    if freshness is not None and freshness not in {"current", "stale", "not_computed"}:
        raise ValueError("invalid diagnostic true-residual freshness")
    if freshness == "current" and record.get("gmres_true_relative_residual") is not None:
        if (
            record.get("stage") != "gmres_true_residual"
            or not record.get("gmres_rhs_kind")
            or record.get("gmres_rhs_kind") != record.get("gmres_true_residual_rhs_kind")
        ):
            raise ValueError("invalid diagnostic true-residual RHS identity")


def _read_diagnostic_history(path: Path, *, interrupted: bool):
    """Validate a checksummed journal; retain a bounded window without rewriting it."""
    events = deque(maxlen=20000)
    count = 0
    truncated = False
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                if interrupted:
                    truncated = True
                    break
                raise ValueError("diagnostic journal has an incomplete final record")
            try:
                record = json.loads(line, parse_constant=_reject_nonfinite_diagnostic)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError("invalid diagnostic journal record") from exc
            count += 1
            validate_diagnostic_record(record)
            if record["sequence"] != count:
                raise ValueError("invalid diagnostic journal sequence or stage")
            events.append(record)
    ended = bool(events) and events[-1]["stage"] == "run_end"
    if not interrupted and not ended:
        raise ValueError("diagnostic journal has no final record")
    if truncated:
        status = "truncated"
    elif interrupted and not ended:
        status = "interrupted"
    elif count > len(events):
        status = "windowed"
    else:
        status = "complete"
    return tuple(events), status


def _load_manifest_result(root: Path, manifest: dict[str, Any]) -> SavedResult:
    _validate_manifest(manifest)
    verified = _verify_artifacts(root, manifest["artifacts"])
    if "summary.json" not in verified:
        raise ValueError("manifest must checksum summary.json")
    report = _load_json(verified["summary.json"], "summary.json")
    if report.get("status") != manifest["run_status"]:
        raise ValueError("manifest run_status does not match summary.json")
    case = _read_case_configuration(root, report)
    if case != manifest["case_configuration"]:
        raise ValueError("manifest case_configuration does not match saved report")
    if report.get("case") is not None and report["case"] != case:
        raise ValueError("saved report case configuration is inconsistent")

    accepted = (
        manifest["run_status"] == "accepted_numerical_root"
        and isinstance(report.get("independent_audit"), dict)
        and report["independent_audit"].get("numerically_accepted") is True
    )
    if accepted != manifest["numerically_accepted"]:
        raise ValueError("manifest numerical acceptance conflicts with summary.json")
    field_archive = manifest["field_archive"]
    archive_role = None
    x = y = pressure = film = None
    metrics: dict[str, Any] = {}
    integrity = "verified"
    if field_archive is not None:
        if not isinstance(field_archive, dict):
            raise ValueError("manifest field_archive must be an object or null")
        archive_name = field_archive.get("path")
        if archive_name not in verified:
            raise ValueError("manifest field_archive is not a checksummed artifact")
        expected_artifact = next(
            item for item in manifest["artifacts"] if item["path"] == archive_name
        )
        if field_archive.get("sha256") != expected_artifact["sha256"]:
            raise ValueError("field archive checksum does not match artifact inventory")
        archive_role = field_archive.get("role")
        expected_role = {
            "accepted_root": "accepted_root",
            "unqualified_final_state": "unqualified_final_state",
            "incomplete_checkpoint": "iteration_checkpoint",
        }[archive_role]
        if expected_artifact["role"] != expected_role:
            raise ValueError("field archive role conflicts with artifact inventory")
        if accepted and archive_role != "accepted_root":
            raise ValueError(
                "accepted numerical result does not reference an accepted-root artifact"
            )
        if archive_role == "accepted_root" and not accepted:
            raise ValueError("unqualified run cannot claim an accepted-root archive")
        if manifest["case_type"] == _LINE_CASE_TYPE:
            x, pressure, film = _read_line_fields(
                verified[archive_name], case["nx"], manifest["field_metadata"]
            )
            if "domain_min_x_m" in case and "domain_max_x_m" in case:
                expected_x = np.linspace(case["domain_min_x_m"], case["domain_max_x_m"], case["nx"])
                if not np.array_equal(x, expected_x):
                    raise ValueError("line coordinates do not match the saved case domain")
            metrics["field_derived"] = _derive_line_metrics(x, pressure, film)
        else:
            x, y, pressure, film = _read_fields(
                verified[archive_name], case["ny"], case["nx"], manifest["field_metadata"]
            )
            metrics["field_derived"] = _derive_engineering_metrics(x, y, pressure, film)
    source_metrics = report.get("engineering_metrics")
    if source_metrics is None:
        source_metrics = report.get("independent_audit")
    if isinstance(source_metrics, dict):
        metrics["saved_report_metrics"] = source_metrics
    qualification = "numerically_accepted" if accepted else "not_accepted"
    provenance = manifest["provenance"]
    provenance_status = provenance.get("status", "incomplete")
    if provenance_status not in {"recorded", "incomplete"}:
        raise ValueError("manifest provenance status is unsupported")
    expected_classification = _classify(
        manifest["run_status"], accepted, archive_role
    )
    if manifest["classification"] != expected_classification:
        raise ValueError("manifest classification conflicts with run status and artifacts")
    history, history_status = (), "unavailable"
    if "diagnostics.jsonl" in verified:
        artifact = next(
            item for item in manifest["artifacts"] if item["path"] == "diagnostics.jsonl"
        )
        if artifact["role"] != "solver_diagnostics":
            raise ValueError("diagnostic journal has an invalid artifact role")
        history, history_status = _read_diagnostic_history(
            verified["diagnostics.jsonl"], interrupted=manifest["run_status"] == "interrupted"
        )
    return SavedResult(
        directory=root,
        schema_version=manifest["schema_version"],
        case_type=manifest["case_type"],
        run_status=manifest["run_status"],
        classification=expected_classification,
        qualification_status=qualification,
        provenance_status=provenance_status,
        case_configuration=case,
        provenance=provenance,
        archive_role=archive_role,
        integrity_status=integrity,
        x_m=x,
        y_m=y,
        pressure_pa=pressure,
        film_m=film,
        engineering_metrics=metrics,
        report=report,
        manifest=manifest,
        diagnostic_history=history,
        diagnostic_history_status=history_status,
    )


def _load_legacy_result(root: Path) -> SavedResult:
    report = _load_json(root / "summary.json", "legacy summary.json")
    case = _read_case_configuration(root, report)
    if report.get("case") is not None and report["case"] != case:
        raise ValueError("legacy case.json does not match summary.json")
    run_status = report.get("status")
    if not isinstance(run_status, str) or not run_status:
        raise ValueError("legacy summary is missing its run status")
    solution = root / "solution.npz"
    checkpoint_paths = sorted(
        (path for path in root.glob("state_*.npz") if _CHECKPOINT_RE.fullmatch(path.name)),
        key=lambda path: int(_CHECKPOINT_RE.fullmatch(path.name).group(1)),
    )
    if solution.is_file():
        expected = report.get("state_sha256")
        if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
            raise ValueError("legacy solution archive has no verifiable state_sha256")
        if _sha256_file(solution) != expected:
            raise ValueError("legacy solution archive checksum mismatch")
        selected, role, integrity = solution, "legacy_solution_archive", "verified"
    elif checkpoint_paths:
        selected, role, integrity = (
            checkpoint_paths[-1],
            "incomplete_checkpoint",
            "hash_not_recorded",
        )
    else:
        selected, role, integrity = None, None, "metadata_only"

    x = y = pressure = film = None
    metrics: dict[str, Any] = {}
    if selected is not None:
        x, y, pressure, film = _read_fields(selected, case["ny"], case["nx"])
        metrics["field_derived"] = _derive_engineering_metrics(x, y, pressure, film)
    source_metrics = report.get("engineering_metrics")
    if source_metrics is None:
        source_metrics = report.get("independent_audit")
    if isinstance(source_metrics, dict):
        metrics["saved_report_metrics"] = source_metrics
    return SavedResult(
        directory=root,
        schema_version=None,
        case_type=_CASE_TYPE,
        run_status=run_status,
        classification="legacy_provenance_incomplete",
        qualification_status="legacy_provenance_incomplete",
        provenance_status="legacy_provenance_incomplete",
        case_configuration=case,
        provenance={},
        archive_role=role,
        integrity_status=integrity,
        x_m=x,
        y_m=y,
        pressure_pa=pressure,
        film_m=film,
        engineering_metrics=metrics,
        report=report,
        manifest=None,
    )


def load_results(
    directory: str | Path, *, compatibility: Literal["strict", "legacy"] = "strict"
) -> SavedResult:
    """Load saved fields and metrics without importing or invoking solver code.

    Legacy bundles are opt-in. Their original run status is preserved, but they
    are always classified as provenance-incomplete and are never upgraded.
    """
    if compatibility not in {"strict", "legacy"}:
        raise ValueError("compatibility must be 'strict' or 'legacy'")
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("result path must be a directory")
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        return _load_manifest_result(root, _load_json(manifest_path, "manifest.json"))
    if compatibility == "legacy":
        return _load_legacy_result(root)
    raise ValueError(
        "result has no versioned manifest; pass compatibility='legacy' to read it "
        "without upgrading its qualification status"
    )
