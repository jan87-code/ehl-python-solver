import json
from dataclasses import asdict

import pytest

from ehl_solver import finite_roller_ehl
from ehl_solver.finite_roller_ehl import (
    FiniteRollerEHLCase,
    finite_roller_hertz_seed,
    transfer_finite_roller_seed,
)
from ehl_solver.finite_roller_reporting import (
    finite_roller_transfer_settings,
    save_state_artifact,
    sha256_file,
    sha256_state,
)
from examples.qualify_finite_roller_saved_state import qualify_saved_state


def test_saved_checkpoint_audit_never_qualifies_it_as_a_root(tmp_path):
    case = FiniteRollerEHLCase(nx=17, ny=33, maximum_physical_nodes=20000)
    state = finite_roller_hertz_seed(case)
    case_dir = tmp_path / "small_case"
    case_dir.mkdir()
    report_path = case_dir / "small_case_report.json"
    state_path = case_dir / "small_case_checkpoint_001.npz"
    report_path.write_text(
        json.dumps(
            {
                "status": "accepted_audited_root",
                "case": case.physical_signature(),
                "grid_nx_ny": [case.nx, case.ny],
                "transport_fraction": 0.0,
            }
        ),
        encoding="utf-8",
    )
    save_state_artifact(
        state_path,
        state,
        role="intermediate_newton_checkpoint",
        provenance=None,
        checkpoint_iteration=1,
    )

    summary = qualify_saved_state(report_path, state_path)

    assert (
        summary["qualification"]["status"]
        == "intermediate_checkpoint_not_an_accepted_root"
    )
    assert summary["state_artifact"]["role"] == "intermediate_newton_checkpoint"
    assert summary["qualification"]["provenance_valid"] is False


def test_report_cannot_omit_provenance_embedded_in_accepted_state(tmp_path):
    case = FiniteRollerEHLCase(nx=17, ny=33, maximum_physical_nodes=20000)
    state = finite_roller_hertz_seed(case)
    case_dir = tmp_path / "accepted_case"
    case_dir.mkdir()
    report_path = case_dir / "accepted_case_report.json"
    state_path = case_dir / "accepted_case_accepted_state.npz"
    provenance = {
        "schema_version": 1,
        "lineage_root": str(tmp_path),
        "initial_seed_state_sha256": sha256_state(state),
        "execution": {
            "execution_commit": "a" * 40,
            "working_tree_clean": True,
            "tracked_diff_sha256": "b" * 64,
            "command": ["python", "runner.py"],
        },
        "case_configuration": {
            **case.physical_signature(),
            "nx": case.nx,
            "ny": case.ny,
        },
        "seed": {
            "kind": "hertz_initial_guess",
            "function": "finite_roller_hertz_seed",
            "parent": None,
            "transfer": None,
        },
        "continuation_lineage": [],
    }
    save_state_artifact(
        state_path,
        state,
        role="accepted_root",
        provenance=provenance,
    )
    report_path.write_text(
        json.dumps(
            {
                "status": "accepted_audited_root",
                "case": case.physical_signature(),
                "grid_nx_ny": [case.nx, case.ny],
                "transport_fraction": 0.0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="provenance missing from its report"):
        qualify_saved_state(report_path, state_path)


def test_alternate_accepted_archive_must_match_report_hash(tmp_path):
    case = FiniteRollerEHLCase(nx=17, ny=33, maximum_physical_nodes=20000)
    state = finite_roller_hertz_seed(case)
    original = tmp_path / "accepted_state.npz"
    artifact = save_state_artifact(
        original, state, role="accepted_root", provenance=None
    )
    report_path = tmp_path / "case_report.json"
    report_path.write_text(
        json.dumps(
            {"status": "accepted_audited_root", "state_artifact": artifact}
        ),
        encoding="utf-8",
    )
    modified = tmp_path / "modified_state.npz"
    modified.write_bytes(original.read_bytes() + b"modified")

    with pytest.raises(ValueError, match="archive_sha256 does not match"):
        qualify_saved_state(report_path, modified)

    report_path.write_text(
        json.dumps({"status": "accepted_audited_root", "provenance": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing its report state artifact"):
        qualify_saved_state(report_path, original)


@pytest.mark.parametrize("transfer_kind", ["tilt", "mirror", "grid"])
def test_continuation_reaudit_verifies_parent_hashes_and_lineage(
    tmp_path, transfer_kind
):
    parent_dir = tmp_path / "parent"
    child_dir = tmp_path / "child"
    parent_dir.mkdir()
    child_dir.mkdir()
    parent_case = FiniteRollerEHLCase(
        nx=17,
        ny=33,
        axial_tilt_rad=0.00025 if transfer_kind == "mirror" else 0.0,
        maximum_physical_nodes=20000,
    )
    child_case = FiniteRollerEHLCase(
        nx=17,
        ny=49 if transfer_kind == "grid" else 33,
        axial_tilt_rad=(
            -0.00025 if transfer_kind == "mirror"
            else 0.00025 if transfer_kind == "tilt"
            else 0.0
        ),
        maximum_physical_nodes=20000,
    )
    parent_state = finite_roller_hertz_seed(parent_case)
    mirror_seed = transfer_kind == "mirror"
    transfer_function = (
        finite_roller_ehl.mirror_finite_roller_seed
        if mirror_seed else transfer_finite_roller_seed
    )
    child_state = transfer_function(parent_case, parent_state, child_case)
    execution = {
        "execution_commit": "a" * 40,
        "working_tree_clean": True,
        "tracked_diff_sha256": "b" * 64,
        "command": ["python", "runner.py"],
    }

    parent_provenance = {
        "schema_version": 1,
        "lineage_root": str(tmp_path),
        "initial_seed_state_sha256": sha256_state(parent_state),
        "execution": execution,
        "case_configuration": asdict(parent_case),
        "seed": {
            "kind": "hertz_initial_guess",
            "function": "finite_roller_hertz_seed",
            "parent": None,
            "transfer": None,
        },
        "continuation_lineage": [],
    }
    parent_state_path = parent_dir / "parent_accepted_state.npz"
    save_state_artifact(
        parent_dir / "parent_checkpoint_000.npz",
        parent_state,
        role="intermediate_newton_checkpoint",
        provenance=parent_provenance,
        checkpoint_iteration=0,
    )
    parent_artifact = save_state_artifact(
        parent_state_path,
        parent_state,
        role="accepted_root",
        provenance=parent_provenance,
    )
    parent_report_path = parent_dir / "parent_report.json"
    parent_report = {
        "status": "accepted_audited_root",
        "case": parent_case.physical_signature(),
        "case_configuration": asdict(parent_case),
        "grid_nx_ny": [parent_case.nx, parent_case.ny],
        "transport_fraction": 0.0,
        "state_artifact": parent_artifact,
        "provenance": parent_provenance,
    }
    parent_report_path.write_text(json.dumps(parent_report), encoding="utf-8")
    parent_record = {
        "state_path": "parent/parent_accepted_state.npz",
        "state_archive_sha256": parent_artifact["archive_sha256"],
        "state_array_sha256": parent_artifact["array_sha256"],
        "report_path": "parent/parent_report.json",
        "report_sha256": sha256_file(parent_report_path),
        "report_status": "accepted_audited_root",
        "case_configuration": asdict(parent_case),
    }
    parent_lineage_entry = {
        key: parent_record[key]
        for key in (
            "state_path",
            "state_archive_sha256",
            "state_array_sha256",
            "report_path",
            "report_sha256",
            "report_status",
        )
    }
    child_provenance = {
        "schema_version": 1,
        "lineage_root": str(tmp_path),
        "initial_seed_state_sha256": sha256_state(child_state),
        "execution": execution,
        "case_configuration": asdict(child_case),
        "seed": {
            "kind": "mirrored_accepted_root" if mirror_seed else "accepted_state_transfer",
            "function": transfer_function.__name__,
            "parent": parent_record,
            "transfer": finite_roller_transfer_settings(
                asdict(parent_case),
                asdict(child_case),
                mirror_seed=mirror_seed,
                implementation_sha256=sha256_file(finite_roller_ehl.__file__),
            ),
        },
        "continuation_lineage": [parent_lineage_entry],
    }
    child_checkpoint_path = child_dir / "child_checkpoint_000.npz"
    save_state_artifact(
        child_checkpoint_path,
        child_state,
        role="intermediate_newton_checkpoint",
        provenance=child_provenance,
        checkpoint_iteration=0,
    )
    child_state_path = child_dir / "child_unaccepted_final_state.npz"
    child_artifact = save_state_artifact(
        child_state_path,
        child_state,
        role="unaccepted_final_state",
        provenance=child_provenance,
    )
    child_report_path = child_dir / "child_report.json"
    child_report = {
        "status": "nonlinear_or_audit_failure",
        "case": child_case.physical_signature(),
        "case_configuration": asdict(child_case),
        "grid_nx_ny": [child_case.nx, child_case.ny],
        "transport_fraction": 0.0,
        "state_artifact": child_artifact,
        "provenance": child_provenance,
    }
    child_report_path.write_text(json.dumps(child_report), encoding="utf-8")

    summary = qualify_saved_state(child_report_path, child_state_path)
    assert summary["qualification"]["provenance_valid"] is True
    assert summary["audit_execution"]["verified_parent_transfers"][0][
        "replayed_seed_sha256"
    ] == sha256_state(child_state)

    original_parent_bytes = parent_state_path.read_bytes()
    parent_state_path.write_bytes(original_parent_bytes + b"modified")
    with pytest.raises(ValueError, match="parent state archive hash does not match"):
        qualify_saved_state(child_report_path, child_state_path)
    parent_state_path.write_bytes(original_parent_bytes)

    def write_child_artifacts(seed_state):
        save_state_artifact(
            child_checkpoint_path,
            seed_state,
            role="intermediate_newton_checkpoint",
            provenance=child_provenance,
            checkpoint_iteration=0,
        )
        child_report["state_artifact"] = save_state_artifact(
            child_state_path,
            child_state,
            role="unaccepted_final_state",
            provenance=child_provenance,
        )
        child_report_path.write_text(json.dumps(child_report), encoding="utf-8")

    transfer_settings = child_provenance["seed"]["transfer"]
    original_offset = transfer_settings["offset_policy"]
    transfer_settings["offset_policy"] = "incorrect offset policy"
    write_child_artifacts(child_state)
    with pytest.raises(ValueError, match="transfer settings do not match"):
        qualify_saved_state(child_report_path, child_state_path)
    transfer_settings["offset_policy"] = original_offset

    implementation_hash = transfer_settings["implementation_sha256"]
    transfer_settings["implementation_sha256"] = "0" * 64
    write_child_artifacts(child_state)
    with pytest.raises(ValueError, match="implementation differs from audit code"):
        qualify_saved_state(child_report_path, child_state_path)
    transfer_settings["implementation_sha256"] = implementation_hash

    altered_seed = child_state.copy()
    altered_seed[-1] += 1e-8
    child_provenance["initial_seed_state_sha256"] = sha256_state(altered_seed)
    write_child_artifacts(altered_seed)
    with pytest.raises(ValueError, match="transfer does not match the initial seed hash"):
        qualify_saved_state(child_report_path, child_state_path)
    child_provenance["initial_seed_state_sha256"] = sha256_state(child_state)
    write_child_artifacts(child_state)

    parent_hash = child_provenance["seed"]["parent"].pop("state_archive_sha256")
    write_child_artifacts(child_state)
    with pytest.raises(ValueError, match="parent state_archive_sha256 is missing"):
        qualify_saved_state(child_report_path, child_state_path)
    child_provenance["seed"]["parent"]["state_archive_sha256"] = parent_hash
    write_child_artifacts(child_state)

    parent_report_path.write_text(
        parent_report_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="parent report hash does not match"):
        qualify_saved_state(child_report_path, child_state_path)
