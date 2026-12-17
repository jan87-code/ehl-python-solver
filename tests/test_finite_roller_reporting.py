import subprocess

import numpy as np
import pytest

from ehl_solver.finite_roller_reporting import (
    capture_execution_context,
    load_state_artifact,
    make_engineering_summary,
    provenance_validation_errors,
    save_state_artifact,
)


def _initial_provenance():
    return {
        "schema_version": 1,
        "lineage_root": "results/run",
        "initial_seed_state_sha256": "c" * 64,
        "execution": {
            "execution_commit": "a" * 40,
            "working_tree_clean": True,
            "tracked_diff_sha256": "b" * 64,
            "command": ["python", "run_finite_roller_ehl.py"],
        },
        "case_configuration": {
            "nx": 17,
            "ny": 33,
            "domain_half_width_x_m": 1.5e-4,
        },
        "seed": {
            "kind": "hertz_initial_guess",
            "function": "finite_roller_hertz_seed",
            "parent": None,
            "transfer": None,
        },
        "continuation_lineage": [],
    }


def test_execution_context_records_commit_and_worktree_changes(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "config",
            "user.email",
            "test@example.invalid",
        ],
        check=True,
    )
    tracked = tmp_path / "source.py"
    tracked.write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "source.py"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "test source"],
        check=True,
        capture_output=True,
    )

    clean = capture_execution_context(tmp_path, ["python", "source.py"])
    tracked.write_text("value = 2\n", encoding="utf-8")
    dirty = capture_execution_context(tmp_path, ["python", "source.py"])

    assert len(clean["execution_commit"]) == 40
    assert clean["working_tree_clean"] is True
    assert dirty["working_tree_clean"] is False
    assert clean["tracked_diff_sha256"] != dirty["tracked_diff_sha256"]


def test_initial_seed_provenance_requires_execution_and_case_configuration():
    provenance = _initial_provenance()
    assert provenance_validation_errors(provenance) == []

    provenance["execution"].pop("execution_commit")
    provenance.pop("case_configuration")
    errors = provenance_validation_errors(provenance)
    assert "execution_commit is missing or invalid" in errors
    assert "case_configuration is missing" in errors


def test_transferred_seed_requires_verified_parent_and_lineage():
    provenance = _initial_provenance()
    provenance["seed"] = {
        "kind": "accepted_state_transfer",
        "function": "transfer_finite_roller_seed",
        "parent": {
            "state_path": "parent/accepted_state.npz",
            "state_archive_sha256": "c" * 64,
            "state_array_sha256": "d" * 64,
            "report_path": "parent/report.json",
            "report_sha256": "e" * 64,
            "report_status": "accepted_audited_root",
            "case_configuration": {
                "nx": 17,
                "ny": 33,
                "axial_tilt_rad": 0.0,
                "load_n": 100.0,
                "domain_half_width_x_m": 1.5e-4,
            },
        },
        "transfer": {
            "function": "transfer_finite_roller_seed",
            "implementation_sha256": "f" * 64,
            "extrapolation": False,
            "boundary_pressure_zeroed": True,
            "pressure_renormalized_to_target_load": True,
            "interpolation": "none",
            "theta_policy": "copy",
            "offset_policy": "preserve",
            "source_grid_ny_nx": [33, 17],
            "target_grid_ny_nx": [33, 17],
            "source_domain_half_width_x_m": 1.5e-4,
            "target_domain_half_width_x_m": 1.5e-4,
            "source_tilt_rad": 0.0,
            "target_tilt_rad": 0.0,
        },
    }
    provenance["case_configuration"].update(
        axial_tilt_rad=0.0, load_n=100.0
    )
    provenance["continuation_lineage"] = [
        {
            "state_archive_sha256": "c" * 64,
            "state_array_sha256": "d" * 64,
            "report_sha256": "e" * 64,
        }
    ]
    assert provenance_validation_errors(provenance) == []

    parent_hash = provenance["seed"]["parent"].pop("state_archive_sha256")
    assert "parent state_archive_sha256 is missing or invalid" in (
        provenance_validation_errors(provenance)
    )
    provenance["seed"]["parent"]["state_archive_sha256"] = parent_hash
    provenance["continuation_lineage"][0]["report_sha256"] = "f" * 64
    assert "continuation lineage does not end at the declared parent" in (
        provenance_validation_errors(provenance)
    )


def test_checkpoint_archive_and_summary_never_promote_to_root(tmp_path):
    provenance = _initial_provenance()
    state = np.arange(12, dtype=np.float64)
    path = tmp_path / "checkpoint_003.npz"
    artifact = save_state_artifact(
        path,
        state,
        role="intermediate_newton_checkpoint",
        provenance=provenance,
        checkpoint_iteration=3,
    )
    recovered, metadata = load_state_artifact(path)

    np.testing.assert_array_equal(recovered, state)
    assert metadata["role"] == "intermediate_newton_checkpoint"
    assert metadata["checkpoint_iteration"] == 3
    assert metadata["array_sha256"] == artifact["array_sha256"]

    summary = make_engineering_summary(
        case_configuration={"nx": 3, "ny": 4},
        state_artifact=artifact,
        source_solver_status="accepted_audited_root",
        provenance=provenance,
        independent_cpu_audit={"numerically_accepted": True},
        engineering_metrics={},
        source_report_sha256=None,
    )
    assert (
        summary["qualification"]["status"]
        == "intermediate_checkpoint_not_an_accepted_root"
    )


def test_state_archive_rejects_an_inconsistent_embedded_state_hash(tmp_path):
    path = tmp_path / "bad_state.npz"
    np.savez_compressed(
        path,
        state=np.array([1.0, 2.0]),
        state_array_sha256=np.asarray("0" * 64),
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_state_artifact(path)
