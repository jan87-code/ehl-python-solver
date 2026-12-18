"""Recompute CPU qualification diagnostics from a saved finite-roller state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ehl_solver import finite_roller_ehl
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase, finite_roller_metrics
from ehl_solver.finite_roller_reporting import (
    add_finite_roller_engineering_outputs,
    finite_roller_transfer_settings,
    load_state_artifact,
    make_engineering_summary,
    provenance_validation_errors,
    sha256_file,
    sha256_state,
    write_engineering_summary,
)
from ehl_solver.limited_audit import audit_limited_state
from ehl_solver.limited_system import LimitedLoadProbe

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = (
    _SOURCE_ROOT
    if (_SOURCE_ROOT / "src" / "ehl_solver").is_dir()
    else Path.cwd()
)


def _case_from_report(report):
    grid = report.get("grid_nx_ny")
    if not isinstance(grid, list) or len(grid) != 2:
        raise ValueError("source report must contain grid_nx_ny=[nx,ny]")
    nx, ny = (int(value) for value in grid)
    saved_config = report.get("case_configuration")
    if isinstance(saved_config, dict):
        config = dict(saved_config)
        config["nx"], config["ny"] = nx, ny
        config_complete = True
        omitted_defaults = []
    else:
        legacy = report.get("case")
        if not isinstance(legacy, dict):
            raise ValueError("source report has no finite-roller case configuration")
        config = dict(legacy)
        config.update(nx=nx, ny=ny, maximum_physical_nodes=450000)
        config_complete = False
        omitted_defaults = [
            "domain_half_width_x_m",
            "maximum_physical_nodes",
        ]
    config.setdefault("maximum_physical_nodes", 450000)
    return FiniteRollerEHLCase(**config), config, config_complete, omitted_defaults


def _resolve_state_path(report_path, report, requested_path):
    if requested_path is not None:
        path = Path(requested_path)
        return path if path.is_absolute() else report_path.parent / path
    artifact = report.get("state_artifact")
    if isinstance(artifact, dict) and isinstance(artifact.get("path"), str):
        return report_path.parent / artifact["path"]
    stem = report_path.name.removesuffix("_report.json")
    accepted_path = report_path.parent / f"{stem}_accepted_state.npz"
    if accepted_path.is_file():
        return accepted_path
    raise ValueError("source report does not identify a saved state archive")


def _verify_provenance_chain(report_path, report, provenance, seen=None):
    seen = set() if seen is None else seen
    report_path = Path(report_path).resolve()
    report_hash = sha256_file(report_path)
    if report_hash in seen:
        raise ValueError("continuation provenance contains a report cycle")
    seen.add(report_hash)
    if report.get("provenance") != provenance:
        raise ValueError("report provenance changed during lineage validation")
    if report.get("case_configuration") != provenance["case_configuration"]:
        raise ValueError("report and provenance case configurations differ")

    stem = report_path.name.removesuffix("_report.json")
    checkpoint_path = report_path.parent / f"{stem}_checkpoint_000.npz"
    if not checkpoint_path.is_file():
        raise ValueError("initial seed checkpoint is missing")
    _, checkpoint = load_state_artifact(checkpoint_path)
    if (
        checkpoint.get("role") != "intermediate_newton_checkpoint"
        or checkpoint.get("checkpoint_iteration") != 0
        or checkpoint["array_sha256"] != provenance["initial_seed_state_sha256"]
        or checkpoint.get("provenance") != provenance
    ):
        raise ValueError("initial seed checkpoint does not match report provenance")

    seed = provenance["seed"]
    parent = seed.get("parent")
    if parent is None:
        return []
    root = Path(provenance["lineage_root"])
    if not root.is_absolute():
        root = REPOSITORY_ROOT / root
    state_path = root / parent["state_path"]
    report_path = root / parent["report_path"]
    if not state_path.is_file() or not report_path.is_file():
        raise ValueError("provenance parent files are missing from lineage_root")
    if sha256_file(state_path) != parent["state_archive_sha256"]:
        raise ValueError("provenance parent state archive hash does not match")
    if sha256_file(report_path) != parent["report_sha256"]:
        raise ValueError("provenance parent report hash does not match")
    parent_report = json.loads(report_path.read_text(encoding="utf-8"))
    if parent_report.get("status") != "accepted_audited_root":
        raise ValueError("provenance parent report is not an accepted audited root")
    parent_state, parent_artifact = load_state_artifact(state_path)
    declared_parent_artifact = parent_report.get("state_artifact")
    if (
        parent_artifact.get("role") != "accepted_root"
        or parent_artifact.get("provenance") != parent_report.get("provenance")
        or parent_artifact["array_sha256"] != parent["state_array_sha256"]
        or not isinstance(declared_parent_artifact, dict)
        or declared_parent_artifact.get("archive_sha256")
        != parent_artifact["archive_sha256"]
        or declared_parent_artifact.get("array_sha256")
        != parent_artifact["array_sha256"]
    ):
        raise ValueError("provenance parent report and state artifact are inconsistent")
    if parent_report.get("case_configuration") != parent.get("case_configuration"):
        raise ValueError("provenance parent case configuration does not match its report")
    parent_provenance = parent_report.get("provenance")
    parent_errors = provenance_validation_errors(parent_provenance)
    if parent_errors:
        raise ValueError(
            "provenance parent itself is incomplete: " + "; ".join(parent_errors)
        )
    if parent_provenance["case_configuration"] != parent_report["case_configuration"]:
        raise ValueError("parent provenance case configuration is inconsistent")
    expected_lineage = list(parent_provenance["continuation_lineage"]) + [
        {
            key: parent[key]
            for key in (
                "state_path",
                "state_archive_sha256",
                "state_array_sha256",
                "report_path",
                "report_sha256",
                "report_status",
            )
        }
    ]
    if provenance["continuation_lineage"] != expected_lineage:
        raise ValueError("continuation lineage does not match the saved parent report")
    transfer = seed["transfer"]
    expected_transfer = finite_roller_transfer_settings(
        parent["case_configuration"],
        provenance["case_configuration"],
        mirror_seed=seed["kind"] == "mirrored_accepted_root",
        implementation_sha256=transfer["implementation_sha256"],
    )
    if transfer != expected_transfer:
        raise ValueError("recorded seed transfer settings do not match the cases")
    if sha256_file(finite_roller_ehl.__file__) != transfer["implementation_sha256"]:
        raise ValueError("saved seed transfer implementation differs from audit code")
    source_case = FiniteRollerEHLCase(**parent["case_configuration"])
    target_case = FiniteRollerEHLCase(**provenance["case_configuration"])
    transfer_function = (
        finite_roller_ehl.mirror_finite_roller_seed
        if seed["kind"] == "mirrored_accepted_root"
        else finite_roller_ehl.transfer_finite_roller_seed
    )
    replayed_state = transfer_function(source_case, parent_state, target_case)
    replayed_hash = sha256_state(replayed_state)
    if replayed_hash != provenance["initial_seed_state_sha256"]:
        raise ValueError("replayed parent transfer does not match the initial seed hash")
    verified = _verify_provenance_chain(
        report_path, parent_report, parent_provenance, seen=seen
    )
    verified.append(
        {
            "parent_archive_sha256": parent["state_archive_sha256"],
            "parent_array_sha256": parent["state_array_sha256"],
            "parent_report_sha256": parent["report_sha256"],
            "transfer_implementation_sha256": transfer["implementation_sha256"],
            "replayed_seed_sha256": replayed_hash,
        }
    )
    return verified


def qualify_saved_state_with_profiles(report_path, state_path=None):
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    state_path = _resolve_state_path(report_path, report, state_path).resolve()
    state, archive_metadata = load_state_artifact(state_path)
    source_status = report.get("status")

    declared_artifact = report.get("state_artifact")
    declared_path = (
        report_path.parent / declared_artifact["path"]
        if isinstance(declared_artifact, dict)
        and isinstance(declared_artifact.get("path"), str)
        else None
    )
    if (
        archive_metadata.get("role") == "accepted_root"
        and report.get("provenance") is not None
        and declared_path is None
    ):
        raise ValueError("accepted root is missing its report state artifact")
    if isinstance(declared_artifact, dict) and (
        declared_path == state_path or archive_metadata.get("role") == "accepted_root"
    ):
        for key, actual in (
            ("archive_sha256", archive_metadata["archive_sha256"]),
            ("array_sha256", archive_metadata["array_sha256"]),
        ):
            expected = declared_artifact.get(key)
            if expected != actual:
                raise ValueError(f"source report {key} does not match the saved state")
        role = declared_artifact.get("role")
        if archive_metadata.get("role") != role:
            raise ValueError("source report role does not match the saved state archive")
    else:
        role = archive_metadata.get("role")
        if role is None:
            if "_checkpoint_" in state_path.name:
                role = "intermediate_newton_checkpoint"
            elif (
                state_path.name.endswith("_accepted_state.npz")
                and source_status == "accepted_audited_root"
            ):
                role = "accepted_root"
            else:
                role = "unaccepted_final_state"
    if role not in (
        "accepted_root",
        "intermediate_newton_checkpoint",
        "unaccepted_final_state",
    ):
        raise ValueError(f"unknown state artifact role: {role}")

    provenance = report.get("provenance")
    embedded_provenance = archive_metadata.get("provenance")
    verified_transfers = []
    if provenance is not None:
        if embedded_provenance != provenance:
            raise ValueError("report provenance does not match provenance in the state")
        errors = provenance_validation_errors(provenance)
        if errors:
            raise ValueError("source report provenance is inconsistent: " + "; ".join(errors))
        verified_transfers = _verify_provenance_chain(report_path, report, provenance)
    else:
        if embedded_provenance is not None:
            raise ValueError("state archive contains provenance missing from its report")
        errors = provenance_validation_errors(None)

    case, case_config, config_complete, omitted_defaults = _case_from_report(report)
    if not config_complete:
        errors = [*errors, "legacy report omits exact case configuration fields"]
    moment_target = report.get("moment_target_n_m")
    probe = LimitedLoadProbe(
        case,
        transport_fraction=float(report.get("transport_fraction", 0.0)),
        moment_target_n_m=moment_target,
        angle_scale_rad=(
            float(report["angle_scale_rad"])
            if report.get("angle_scale_rad") is not None
            else 5e-4
        ),
    )
    independent_audit = audit_limited_state(probe, state, direct=True)
    metrics, profiles = finite_roller_metrics(case, probe, state, independent_audit)
    metrics, profiles = add_finite_roller_engineering_outputs(
        metrics, profiles, probe.system.problem.x_m, probe.system.problem.y_m
    )
    state_artifact = {
        "role": role,
        "path": str(state_path),
        "archive_sha256": archive_metadata["archive_sha256"],
        "array_sha256": archive_metadata["array_sha256"],
        "array_shape": list(state.shape),
        "dtype": "float64",
    }
    summary = make_engineering_summary(
        case_configuration={
            **case_config,
            "configuration_complete_in_source_report": config_complete,
            "omitted_source_fields": omitted_defaults,
        },
        state_artifact=state_artifact,
        source_solver_status=source_status,
        provenance=provenance,
        independent_cpu_audit=independent_audit,
        engineering_metrics=metrics,
        source_report_sha256=sha256_file(report_path),
        solver_configuration=report.get("solver_configuration"),
        provenance_errors=errors,
    )
    summary["source_report_path"] = str(report_path)
    summary["audit_execution"] = {
        "kind": "independent_cpu_reaudit",
        "elasticity_method": independent_audit.get(
            "elasticity_reconstruction_method"
        ),
        "does_not_resume_or_modify_solver": True,
        "verified_parent_transfers": verified_transfers,
    }
    return summary, profiles


def qualify_saved_state(report_path, state_path=None):
    summary, _ = qualify_saved_state_with_profiles(report_path, state_path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report_path = args.report.resolve()
    summary = qualify_saved_state(report_path, args.state)
    output = args.output
    if output is None:
        output = report_path.with_name(
            report_path.name.removesuffix("_report.json") + "_qualification.json"
        )
    write_engineering_summary(output, summary)
    print(
        f"{summary['qualification']['status']}: "
        f"independent CPU audit={summary['qualification']['independent_cpu_audit_passed']}; "
        f"provenance valid={summary['qualification']['provenance_valid']}; "
        f"report={output}"
    )
    qualification = summary["qualification"]
    return (
        0
        if qualification["status"] == "independently_requalified_accepted_root"
        and qualification["reproducible_execution"]
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
