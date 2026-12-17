"""Provenance and stable reporting for finite-roller EHL runs."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import trapezoid

PROVENANCE_SCHEMA_VERSION = 1
ENGINEERING_SUMMARY_SCHEMA = "ehl-solver.finite-roller-engineering-summary"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


def add_finite_roller_engineering_outputs(metrics, profiles, x_m, y_m):
    """Add axial line load and directional threshold support without changing fields."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    pressure = np.asarray(profiles["pressure_pa"], dtype=np.float64)
    if (
        x.ndim != 1
        or y.ndim != 1
        or x.size < 2
        or y.size < 2
        or pressure.shape != (y.size, x.size)
        or not np.all(np.isfinite(pressure))
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(y) <= 0)
    ):
        raise ValueError("finite roller fields require finite ascending (ny,nx) coordinates")
    bounds = {}
    for fraction in (0.01, 0.05, 0.10):
        support = pressure > fraction * pressure.max()
        rows = np.flatnonzero(np.any(support, axis=1))
        columns = np.flatnonzero(np.any(support, axis=0))
        if rows.size and columns.size:
            bounds[f"{fraction:g}_pmax"] = {
                "threshold_pa": float(fraction * pressure.max()),
                "x_min_max_m": [float(x[columns[0]]), float(x[columns[-1]])],
                "y_min_max_m": [float(y[rows[0]]), float(y[rows[-1]])],
                "inlet_clearance_m": float(x[columns[0]] - x[0]),
                "outlet_clearance_m": float(x[-1] - x[columns[-1]]),
                "negative_y_clearance_m": float(y[rows[0]] - y[0]),
                "positive_y_clearance_m": float(y[-1] - y[rows[-1]]),
                "inlet_clearance_cells": int(columns[0]),
                "outlet_clearance_cells": int(len(x) - 1 - columns[-1]),
                "negative_y_clearance_cells": int(rows[0]),
                "positive_y_clearance_cells": int(len(y) - 1 - rows[-1]),
            }
        else:
            bounds[f"{fraction:g}_pmax"] = None
    return (
        {
            **metrics,
            "h_c_coordinates_m": [float(x[x.size // 2]), float(y[y.size // 2])],
            "pressure_support_bounds_by_peak_fraction": bounds,
        },
        {
            **profiles,
            "rolling_x_m": x.copy(),
            "axial_y_m": y.copy(),
            "axial_line_load_n_per_m": trapezoid(pressure, x=x, axis=1),
        },
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_state(state: np.ndarray) -> str:
    canonical = np.asarray(state, dtype="<f8", order="C")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def capture_execution_context(
    repository_root: str | Path, command: list[str]
) -> dict[str, Any]:
    root = Path(repository_root).resolve()

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout

    commit = git("rev-parse", "HEAD").decode("ascii").strip()
    if not _GIT_COMMIT_RE.fullmatch(commit):
        raise RuntimeError("git returned an invalid execution commit")
    status = git("status", "--porcelain", "--untracked-files=all").decode(
        "utf-8", errors="replace"
    )
    diff = git("diff", "HEAD", "--binary")
    return {
        "execution_commit": commit,
        "working_tree_clean": not bool(status),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "untracked_paths": [
            line[3:] for line in status.splitlines() if line.startswith("?? ")
        ],
        "command": list(command),
        "python_version": platform.python_version(),
    }


def finite_roller_transfer_settings(
    source: dict[str, Any],
    target: dict[str, Any],
    *,
    mirror_seed: bool,
    implementation_sha256: str,
) -> dict[str, Any]:
    same_axes = (
        (source["nx"], source["ny"]) == (target["nx"], target["ny"])
        and source["domain_half_width_x_m"] == target["domain_half_width_x_m"]
    )
    return {
        "function": (
            "mirror_finite_roller_seed" if mirror_seed else "transfer_finite_roller_seed"
        ),
        "implementation_sha256": implementation_sha256,
        "source_grid_ny_nx": [source["ny"], source["nx"]],
        "target_grid_ny_nx": [target["ny"], target["nx"]],
        "source_domain_half_width_x_m": source["domain_half_width_x_m"],
        "target_domain_half_width_x_m": target["domain_half_width_x_m"],
        "source_tilt_rad": source["axial_tilt_rad"],
        "target_tilt_rad": target["axial_tilt_rad"],
        "interpolation": (
            "none; source and target axes are identical"
            if same_axes and not mirror_seed
            else (
                "reverse y rows"
                if mirror_seed
                else "linear RegularGridInterpolator on (y,x)"
            )
        ),
        "extrapolation": False,
        "boundary_pressure_zeroed": True,
        "pressure_renormalized_to_target_load": True,
        "theta_policy": (
            "reverse y rows"
            if mirror_seed
            else "copy on identical axes or linearly interpolate without clipping"
        ),
        "offset_policy": (
            "preserve source h0"
            if mirror_seed
            else "source h0 plus half_length*abs(tan(target_tilt)-tan(source_tilt))"
        ),
    }


def provenance_validation_errors(provenance: Any) -> list[str]:
    if not isinstance(provenance, dict):
        return ["provenance object is missing or is not an object"]
    errors = []
    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        errors.append("unsupported or missing provenance schema_version")

    execution = provenance.get("execution")
    if not isinstance(execution, dict):
        errors.append("execution provenance is missing")
    else:
        commit = execution.get("execution_commit")
        if not isinstance(commit, str) or not _GIT_COMMIT_RE.fullmatch(commit):
            errors.append("execution_commit is missing or invalid")
        if type(execution.get("working_tree_clean")) is not bool:
            errors.append("working_tree_clean must be a boolean")
        if not _is_sha256(execution.get("tracked_diff_sha256")):
            errors.append("tracked_diff_sha256 is missing or invalid")
        if not isinstance(execution.get("command"), list) or not execution["command"]:
            errors.append("execution command is missing")

    if not isinstance(provenance.get("case_configuration"), dict):
        errors.append("case_configuration is missing")
    if not isinstance(provenance.get("lineage_root"), str) or not provenance.get(
        "lineage_root"
    ):
        errors.append("lineage_root is missing")
    if not _is_sha256(provenance.get("initial_seed_state_sha256")):
        errors.append("initial_seed_state_sha256 is missing or invalid")

    seed = provenance.get("seed")
    if not isinstance(seed, dict):
        errors.append("seed provenance is missing")
    else:
        kind = seed.get("kind")
        parent = seed.get("parent")
        transfer = seed.get("transfer")
        if kind == "hertz_initial_guess":
            if parent is not None:
                errors.append("Hertz initial guess must not claim a parent state")
            if transfer is not None:
                errors.append("Hertz initial guess must not claim a state transfer")
        elif kind in ("accepted_state_transfer", "mirrored_accepted_root"):
            if not isinstance(parent, dict):
                errors.append("transferred seed is missing its parent artifact")
            else:
                for key in (
                    "state_path",
                    "state_archive_sha256",
                    "state_array_sha256",
                    "report_path",
                    "report_sha256",
                ):
                    value = parent.get(key)
                    if key.endswith("_sha256"):
                        if not _is_sha256(value):
                            errors.append(f"parent {key} is missing or invalid")
                    elif not isinstance(value, str) or not value:
                        errors.append(f"parent {key} is missing or invalid")
                if parent.get("report_status") != "accepted_audited_root":
                    errors.append("parent report is not an accepted audited root")
                if not isinstance(parent.get("case_configuration"), dict):
                    errors.append("parent case configuration is missing")
            if not isinstance(transfer, dict):
                errors.append("transferred seed settings are missing")
            else:
                if not isinstance(transfer.get("function"), str):
                    errors.append("seed transfer function is missing")
                if transfer.get("function") != seed.get("function"):
                    errors.append("seed and transfer function declarations differ")
                if not _is_sha256(transfer.get("implementation_sha256")):
                    errors.append("seed transfer implementation hash is missing or invalid")
                if type(transfer.get("extrapolation")) is not bool:
                    errors.append("seed transfer extrapolation setting is missing")
                if transfer.get("extrapolation") is True:
                    errors.append("seed transfer must not extrapolate")
                if transfer.get("boundary_pressure_zeroed") is not True:
                    errors.append("seed transfer boundary-pressure policy is missing")
                if transfer.get("pressure_renormalized_to_target_load") is not True:
                    errors.append("seed transfer load-normalization policy is missing")
                if not isinstance(transfer.get("interpolation"), str):
                    errors.append("seed transfer interpolation settings are missing")
                if not isinstance(transfer.get("theta_policy"), str):
                    errors.append("seed transfer theta settings are missing")
                if not isinstance(transfer.get("offset_policy"), str):
                    errors.append("seed transfer offset settings are missing")
                config = provenance.get("case_configuration")
                parent_config = parent.get("case_configuration")
                if isinstance(config, dict) and isinstance(parent_config, dict):
                    if transfer.get("source_grid_ny_nx") != [
                        parent_config.get("ny"),
                        parent_config.get("nx"),
                    ]:
                        errors.append("transfer source grid differs from parent configuration")
                    if transfer.get("target_grid_ny_nx") != [
                        config.get("ny"),
                        config.get("nx"),
                    ]:
                        errors.append("transfer target grid differs from case configuration")
                    ignored = {
                        "axial_tilt_rad",
                        "domain_half_width_x_m",
                        "maximum_physical_nodes",
                        "nx",
                        "ny",
                    }
                    for key in set(config) | set(parent_config):
                        if key not in ignored and config.get(key) != parent_config.get(key):
                            errors.append(
                                f"parent physical parameter differs: {key}"
                            )
                            break
                    if (
                        transfer.get("source_tilt_rad")
                        != parent_config.get("axial_tilt_rad")
                        or transfer.get("target_tilt_rad")
                        != config.get("axial_tilt_rad")
                    ):
                        errors.append("transfer tilt values differ from case configurations")
                    if (
                        transfer.get("source_domain_half_width_x_m")
                        != parent_config.get("domain_half_width_x_m")
                        or transfer.get("target_domain_half_width_x_m")
                        != config.get("domain_half_width_x_m")
                    ):
                        errors.append("transfer domain values differ from case configurations")
                source_domain = transfer.get("source_domain_half_width_x_m")
                target_domain = transfer.get("target_domain_half_width_x_m")
                if (
                        not isinstance(source_domain, (int, float))
                        or isinstance(source_domain, bool)
                        or not isinstance(target_domain, (int, float))
                        or isinstance(target_domain, bool)
                ):
                        errors.append("transfer source/target domains are missing")
                elif target_domain > source_domain:
                        errors.append("seed transfer target domain would require extrapolation")
                if kind == "mirrored_accepted_root":
                    if transfer.get("function") != "mirror_finite_roller_seed":
                        errors.append("mirrored seed must use the mirror transfer function")
                    if transfer.get("source_grid_ny_nx") != transfer.get(
                        "target_grid_ny_nx"
                    ):
                        errors.append("mirrored seed must use identical source/target grids")
                    if transfer.get("target_tilt_rad") != -transfer.get(
                        "source_tilt_rad"
                    ):
                        errors.append("mirrored seed tilts must be equal and opposite")
        else:
            errors.append("seed kind is unknown or missing")

    lineage = provenance.get("continuation_lineage")
    if not isinstance(lineage, list):
        errors.append("continuation_lineage must be a list")
    elif isinstance(seed, dict) and seed.get("kind") in (
        "accepted_state_transfer",
        "mirrored_accepted_root",
    ):
        parent = seed.get("parent")
        if lineage and isinstance(parent, dict):
            last = lineage[-1]
            if not isinstance(last, dict) or (
                last.get("state_archive_sha256")
                != parent.get("state_archive_sha256")
                or last.get("state_array_sha256")
                != parent.get("state_array_sha256")
                or last.get("report_sha256") != parent.get("report_sha256")
            ):
                errors.append("continuation lineage does not end at the declared parent")
        elif not lineage:
            errors.append("transferred seed has no continuation lineage")
    elif lineage:
        errors.append("initial Hertz seed cannot have a continuation lineage")
    return errors


def save_state_artifact(
    path: str | Path,
    state: np.ndarray,
    *,
    role: str,
    provenance: dict[str, Any] | None,
    checkpoint_iteration: int | None = None,
    extra_arrays: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if role not in (
        "accepted_root",
        "intermediate_newton_checkpoint",
        "unaccepted_final_state",
    ):
        raise ValueError(f"unsupported finite-roller state role: {role}")
    output = Path(path)
    values = np.asarray(state, dtype=np.float64)
    arrays: dict[str, Any] = {
        "state": values,
        "state_role": np.asarray(role),
        "state_array_sha256": np.asarray(sha256_state(values)),
        "provenance_json": np.asarray(
            json.dumps(provenance, sort_keys=True, allow_nan=False)
            if provenance is not None
            else ""
        ),
    }
    if checkpoint_iteration is not None:
        arrays["checkpoint_iteration"] = np.asarray(checkpoint_iteration, dtype=np.int64)
    if extra_arrays:
        arrays.update(extra_arrays)
    np.savez_compressed(output, **arrays)
    return {
        "role": role,
        "path": output.name,
        "archive_sha256": sha256_file(output),
        "array_sha256": sha256_state(values),
        "array_shape": list(values.shape),
        "dtype": "float64",
    }


def load_state_artifact(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        if "state" not in archive:
            raise ValueError(f"state archive has no 'state' array: {path}")
        state = np.array(archive["state"], dtype=np.float64, copy=True)
        metadata: dict[str, Any] = {}
        if "state_role" in archive:
            metadata["role"] = str(archive["state_role"].item())
        if "state_array_sha256" in archive:
            metadata["array_sha256"] = str(archive["state_array_sha256"].item())
        if "provenance_json" in archive:
            raw = str(archive["provenance_json"].item())
            metadata["provenance"] = json.loads(raw) if raw else None
        if "checkpoint_iteration" in archive:
            metadata["checkpoint_iteration"] = int(archive["checkpoint_iteration"])
    actual_hash = sha256_state(state)
    if metadata.get("array_sha256") not in (None, actual_hash):
        raise ValueError(f"state array checksum mismatch: {path}")
    metadata["array_sha256"] = actual_hash
    metadata["archive_sha256"] = sha256_file(path)
    return state, metadata


def make_engineering_summary(
    *,
    case_configuration: dict[str, Any],
    state_artifact: dict[str, Any],
    source_solver_status: str | None,
    provenance: dict[str, Any] | None,
    independent_cpu_audit: dict[str, Any],
    engineering_metrics: dict[str, Any],
    source_report_sha256: str | None,
    solver_configuration: dict[str, Any] | None = None,
    provenance_errors: list[str] | None = None,
) -> dict[str, Any]:
    errors = (
        provenance_validation_errors(provenance)
        if provenance_errors is None
        else list(provenance_errors)
    )
    role = state_artifact["role"]
    audit_passed = bool(independent_cpu_audit.get("numerically_accepted"))
    source_root = source_solver_status == "accepted_audited_root"
    execution = provenance.get("execution", {}) if isinstance(provenance, dict) else {}
    execution_clean = execution.get("working_tree_clean") is True
    if role == "intermediate_newton_checkpoint":
        status = "intermediate_checkpoint_not_an_accepted_root"
    elif role != "accepted_root" or not source_root:
        status = "not_an_accepted_root"
    elif not audit_passed:
        status = "independent_cpu_audit_failed"
    elif errors or not execution_clean:
        status = "independent_audit_passed_provenance_incomplete"
    else:
        status = "independently_requalified_accepted_root"

    return {
        "schema": ENGINEERING_SUMMARY_SCHEMA,
        "schema_version": 1,
        "case_configuration": case_configuration,
        "coordinate_convention": {
            "array_order": "(ny,nx)",
            "entrainment_direction": "+x",
            "length_unit": "m",
            "pressure_unit": "Pa gauge",
            "force_unit": "N",
            "moment_unit": "N m",
        },
        "physical_validation": {
            "status": "not_established",
            "scope": "Computed EHL fields and numerical audits are not experimental validation.",
        },
        "state_artifact": state_artifact,
        "solver_configuration": solver_configuration,
        "qualification": {
            "status": status,
            "source_solver_status": source_solver_status,
            "independent_cpu_audit_passed": audit_passed,
            "provenance_valid": not errors,
            "execution_tree_clean": execution.get("working_tree_clean"),
            "reproducible_execution": not errors
            and execution.get("working_tree_clean") is True,
            "provenance_validation_errors": errors,
        },
        "provenance": provenance,
        "independent_cpu_audit": independent_cpu_audit,
        "engineering_metrics": engineering_metrics,
        "source_report_sha256": source_report_sha256,
    }


def write_engineering_summary(path: str | Path, summary: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))
