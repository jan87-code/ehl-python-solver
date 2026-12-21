import hashlib
import json

import numpy as np
import pytest

from ehl_solver.results import load_results, write_result_manifest


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_bundle(directory, *, status="accepted_numerical_root", checkpoint=False):
    directory.mkdir()
    case = {"nx": 3, "ny": 3, "load_n": 10.0}
    x_m = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    y_m = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    pressure_pa = np.array(
        [[0.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    film_m = np.array(
        [[4.0, 3.0, 4.0], [3.0, 2.0, 3.0], [4.0, 3.0, 4.0]], dtype=np.float64
    )
    fields = {
        "x_m": x_m,
        "y_m": y_m,
        "pressure_pa": pressure_pa,
        "film_m": film_m,
    }
    if checkpoint:
        np.savez_compressed(directory / "state_002.npz", **fields)
    elif status == "accepted_numerical_root":
        np.savez_compressed(directory / "solution.npz", **fields)
    (directory / "case.json").write_text(json.dumps(case), encoding="utf-8")
    report = {
        "status": status,
        "case": case,
        "runtime": {"git_revision": "a" * 40},
        "initialization": {"method": "test_seed"},
        "independent_audit": {
            "numerically_accepted": status == "accepted_numerical_root"
        },
    }
    solution = directory / "solution.npz"
    if solution.is_file():
        report["state_sha256"] = _sha256(solution)
    (directory / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    return report, fields


def test_versioned_result_round_trip_is_read_only_and_reports_field_metrics(tmp_path, monkeypatch):
    output = tmp_path / "accepted"
    _write_bundle(output)
    write_result_manifest(output)

    def solver_must_not_run(*args, **kwargs):
        raise AssertionError(f"results loading invoked the solver: {args!r} {kwargs!r}")

    from ehl_solver import application

    monkeypatch.setattr(application, "run_application", solver_must_not_run)
    result = load_results(output)

    assert result.schema_version == 1
    assert result.case_type == "circular_point_contact"
    assert result.classification == "accepted_root"
    assert result.qualification_status == "numerically_accepted"
    assert result.provenance_status == "recorded"
    assert result.archive_role == "accepted_root"
    assert result.integrity_status == "verified"
    assert result.pressure_pa.shape == (3, 3)
    assert result.film_m[1, 1] == 2.0
    assert not result.pressure_pa.flags.writeable
    metrics = result.engineering_metrics["field_derived"]
    assert metrics["minimum_film_coordinate_m"] == [0.0, 0.0]
    assert metrics["peak_pressure_coordinate_m"] == [0.0, 0.0]
    assert metrics["central_film_m"] == 2.0
    assert metrics["integrated_force_n"] == pytest.approx(12.0)
    assert metrics["pressure_first_moment_x_n_m"] == pytest.approx(0.0)
    assert metrics["pressure_first_moment_y_n_m"] == pytest.approx(0.0)
    assert result.manifest["coordinate_convention"]["array_order"] == "(ny,nx)"
    assert all("\\" not in item["path"] for item in result.manifest["artifacts"])


def test_manifested_archive_tampering_is_rejected(tmp_path):
    output = tmp_path / "tampered"
    _write_bundle(output)
    write_result_manifest(output)
    with (output / "solution.npz").open("ab") as stream:
        stream.write(b"tamper")

    with pytest.raises(ValueError, match="checksum or size mismatch"):
        load_results(output)


def test_line_checkpoint_round_trip_preserves_one_dimensional_fields(tmp_path):
    output = tmp_path / "line"
    output.mkdir()
    case = {"type": "classical_line_contact", "nx": 5, "line_load_n_m": 2.0}
    x = np.linspace(-1, 1, 5)
    pressure = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    film = np.array([3.0, 2.0, 1.0, 2.0, 3.0])
    np.savez_compressed(output / "state_001.npz", x_m=x, pressure_pa=pressure, film_m=film)
    (output / "case.json").write_text(json.dumps(case), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps({"status": "interrupted", "case": case}), encoding="utf-8"
    )
    manifest = write_result_manifest(output)

    result = load_results(output)

    assert manifest["schema_version"] == 2
    assert result.case_type == "classical_line_contact"
    assert result.classification == "interrupted_run"
    assert result.qualification_status == "not_accepted"
    assert result.y_m is None
    np.testing.assert_array_equal(result.pressure_pa, pressure)
    assert not result.pressure_pa.flags.writeable
    metrics = result.engineering_metrics["field_derived"]
    assert metrics["line_load_n_m"] == 2.0
    assert metrics["minimum_film_coordinate_m"] == [0.0]
    with (output / "state_001.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checksum or size mismatch"):
        load_results(output)


def test_interrupted_line_bundle_reports_an_incomplete_solution_archive(tmp_path):
    output = tmp_path / "line-interrupted"
    output.mkdir()
    case = {"type": "classical_line_contact", "nx": 5, "line_load_n_m": 2.0}
    (output / "summary.json").write_text(
        json.dumps({"status": "interrupted", "case": case}), encoding="utf-8"
    )
    (output / "solution.npz").write_bytes(b"partial archive")

    manifest = write_result_manifest(output)
    result = load_results(output)

    assert manifest["field_archive_error"]
    assert result.classification == "interrupted_run"
    assert result.pressure_pa is None
    assert (output / "solution.npz").read_bytes() == b"partial archive"


@pytest.mark.parametrize(
    ("status", "tail", "expected"),
    [
        ("accepted_numerical_root", b"", "complete"),
        ("interrupted", b'{"sequence":2', "truncated"),
    ],
)
def test_diagnostic_journal_is_verified_and_interrupted_tail_is_recovered(
    tmp_path, status, tail, expected
):
    output = tmp_path / "journal"
    _write_bundle(output, status=status)
    journal = output / "diagnostics.jsonl"
    if status == "accepted_numerical_root":
        tail = b'{"sequence":2,"stage":"run_end"}\n'
    journal.write_bytes(b'{"sequence":1,"stage":"run_start"}\n' + tail)
    write_result_manifest(output)
    result = load_results(output)
    assert result.diagnostic_history_status == expected
    assert result.diagnostic_history[0] == {"sequence": 1, "stage": "run_start"}
    journal.write_bytes(journal.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum or size mismatch"):
        load_results(output)


@pytest.mark.parametrize(
    "content",
    [
        b'{"sequence":2,"stage":"gmres"}\n',
        b'{"sequence":1,"stage":"gmres","gmres_residual_estimate":-1}\n',
        (b'{"sequence":1,"stage":"gmres_true_residual","gmres_true_residual_status":"current",'
         b'"gmres_true_relative_residual":1e-10,"gmres_rhs_kind":"a",'
         b'"gmres_true_residual_rhs_kind":"b"}\n'),
        b'{"sequence":1,"stage":"gmres","value":1e400}\n',
        b'{"sequence":1,"stage":"gmres"',
        b'{"sequence":1,"stage":"gmres"}\nnot-json\n',
    ],
)
def test_invalid_or_incomplete_accepted_diagnostic_journal_is_rejected(tmp_path, content):
    output = tmp_path / "invalid-journal"
    _write_bundle(output)
    (output / "diagnostics.jsonl").write_bytes(content)
    write_result_manifest(output)
    with pytest.raises(ValueError, match="diagnostic"):
        load_results(output)


def test_missing_required_array_is_rejected_even_with_updated_archive_hash(tmp_path):
    output = tmp_path / "missing-field"
    _write_bundle(output)
    manifest = write_result_manifest(output)
    with np.load(output / "solution.npz", allow_pickle=False) as archive:
        fields = {key: archive[key] for key in archive.files if key != "film_m"}
    np.savez_compressed(output / "solution.npz", **fields)
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    report["state_sha256"] = _sha256(output / "solution.npz")
    (output / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    manifest["artifacts"] = [
        {
            **item,
            "sha256": _sha256(output / item["path"]),
            "size_bytes": (output / item["path"]).stat().st_size,
        }
        if item["path"] in {"solution.npz", "summary.json"}
        else item
        for item in manifest["artifacts"]
    ]
    manifest["field_archive"]["sha256"] = _sha256(output / "solution.npz")
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required arrays: film_m"):
        load_results(output)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda manifest: manifest.update(schema_version=2), "unsupported result schema version"),
        (lambda manifest: manifest.pop("field_units"), "missing required metadata"),
        (
            lambda manifest: manifest["coordinate_convention"].update(array_order="(nx,ny)"),
            "coordinate convention",
        ),
    ],
)
def test_incompatible_or_incomplete_manifest_is_rejected(tmp_path, mutation, message):
    output = tmp_path / "invalid-manifest"
    _write_bundle(output)
    manifest = write_result_manifest(output)
    mutation(manifest)
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_results(output)


@pytest.mark.parametrize(
    ("status", "expected_classification"),
    [("interrupted", "interrupted_run"), ("running", "incomplete_checkpoint")],
)
def test_checkpoint_bundles_are_never_classified_as_accepted(
    tmp_path, status, expected_classification
):
    output = tmp_path / status
    _write_bundle(output, status=status, checkpoint=True)
    write_result_manifest(output)

    result = load_results(output)

    assert result.classification == expected_classification
    assert result.run_status == status
    assert result.archive_role == "incomplete_checkpoint"
    assert result.qualification_status == "not_accepted"
    assert result.pressure_pa is not None
    assert not (output / "solution.npz").exists()


def test_legacy_result_requires_opt_in_and_is_never_upgraded(tmp_path):
    output = tmp_path / "legacy"
    report, _ = _write_bundle(output)

    with pytest.raises(ValueError, match="compatibility='legacy'"):
        load_results(output)

    result = load_results(output, compatibility="legacy")

    assert result.run_status == "accepted_numerical_root"
    assert result.classification == "legacy_provenance_incomplete"
    assert result.qualification_status == "legacy_provenance_incomplete"
    assert result.integrity_status == "verified"
    assert result.manifest is None
    assert report["independent_audit"]["numerically_accepted"]


def test_legacy_checkpoint_is_explicitly_unhashed_and_provenance_incomplete(tmp_path):
    output = tmp_path / "legacy-checkpoint"
    _write_bundle(output, status="interrupted", checkpoint=True)

    result = load_results(output, compatibility="legacy")

    assert result.classification == "legacy_provenance_incomplete"
    assert result.run_status == "interrupted"
    assert result.archive_role == "incomplete_checkpoint"
    assert result.integrity_status == "hash_not_recorded"
