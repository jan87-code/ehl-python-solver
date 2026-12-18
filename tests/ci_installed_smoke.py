"""Install built distributions outside the checkout and run CPU smoke checks."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import venv
from pathlib import Path, PurePosixPath

FIXTURE_FILES = {
    "tests/fixtures/cpu_release_validation/accepted_checkpoint_000.npz",
    "tests/fixtures/cpu_release_validation/accepted_report.json",
    "tests/fixtures/cpu_release_validation/accepted_state.npz",
}


def _run(command, *, cwd):
    print(f"\n$ {' '.join(map(str, command))}")
    completed = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    if completed.returncode:
        raise subprocess.CalledProcessError(
            completed.returncode, command, completed.stdout, completed.stderr
        )


def _venv_python(environment):
    scripts = "Scripts" if os.name == "nt" else "bin"
    executable = "python.exe" if os.name == "nt" else "python"
    return environment / scripts / executable


def _console_script(environment, name):
    scripts = "Scripts" if os.name == "nt" else "bin"
    executable = f"{name}.exe" if os.name == "nt" else name
    return environment / scripts / executable


def _extract_packaged_fixture(sdist, destination):
    destination.mkdir()
    extracted = set()
    with tarfile.open(sdist, "r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            relative_path = "/".join(path.parts[1:])
            if relative_path not in FIXTURE_FILES:
                continue
            if not member.isfile() or relative_path in extracted:
                raise ValueError(f"invalid or duplicate packaged fixture: {member.name}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"could not read packaged fixture: {member.name}")
            (destination / path.name).write_bytes(source.read())
            extracted.add(relative_path)
    if extracted != FIXTURE_FILES:
        raise ValueError(f"source distribution is missing fixtures: {FIXTURE_FILES - extracted}")
    return destination


def _smoke_distribution(artifact, *, case_path, fixture_dir, work_dir):
    work_dir.mkdir(parents=True, exist_ok=False)
    environment = work_dir / "venv"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = _venv_python(environment)

    _run([python, "-m", "pip", "install", "--disable-pip-version-check", artifact], cwd=work_dir)
    _run([python, "-m", "pip", "check"], cwd=work_dir)

    installed_check = (
        "import importlib.metadata as m, importlib.util, pathlib, ehl_solver; "
        "d=m.distribution('ehl-solver'); "
        "root=pathlib.Path(d.locate_file('ehl_solver')).resolve(); "
        "module=pathlib.Path(ehl_solver.__file__).resolve(); "
        "assert module.is_relative_to(root), (module, root); "
        "assert importlib.util.find_spec('torch') is None; "
        "assert importlib.util.find_spec('PySide6') is None; "
        "print('Installed package:', module); "
        "print('Optional PyTorch and PySide6 absent: yes')"
    )
    _run([python, "-c", installed_check], cwd=work_dir)

    _run([_console_script(environment, "ehl-check"), "--backend", "numpy"], cwd=work_dir)
    _run([_console_script(environment, "ehl-run"), "--help"], cwd=work_dir)
    _run([_console_script(environment, "ehl-qualify-finite-roller"), "--help"], cwd=work_dir)

    case_smoke = (
        "import json,sys,numpy as np; "
        "from ehl_solver.prototype import PointContactCase,hertz_guess,audit_root; "
        "case=PointContactCase(**json.loads(open(sys.argv[1],encoding='utf-8').read())); "
        "assert (case.load_n,case.ny,case.nx)==(50.0,33,33); "
        "system=case.system(); state,info=hertz_guess(case,system); "
        "assert state.dtype==np.float64 and info['accepted'] is False; "
        "audit=audit_root(case,system.solution(state)); "
        "assert not audit['numerically_accepted']; "
        "assert abs(audit['force_relative_error'])<1e-8; "
        "print('Loaded 50 N case; float64 Hertz seed and force audit passed')"
    )
    _run([python, "-c", case_smoke, case_path], cwd=work_dir)

    qualification_path = work_dir / "qualification.json"
    _run(
        [
            _console_script(environment, "ehl-qualify-finite-roller"),
            "--report",
            fixture_dir / "accepted_report.json",
            "--output",
            qualification_path,
        ],
        cwd=work_dir,
    )
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    result = qualification["qualification"]
    if (
        result.get("status") != "independently_requalified_accepted_root"
        or result.get("provenance_valid") is not True
        or result.get("independent_cpu_audit_passed") is not True
    ):
        raise RuntimeError(f"installed report-only qualification failed: {result}")
    print(f"Installed {artifact.name}: fixture CPU audit and provenance passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", required=True, type=Path)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    wheel = next(args.dist_dir.glob("ehl_solver-*.whl"))
    sdist = next(args.dist_dir.glob("ehl_solver-*.tar.gz"))
    fixture_dir = _extract_packaged_fixture(sdist, args.work_dir / "packaged-fixture")
    artifacts = (wheel, sdist)
    for artifact in artifacts:
        _smoke_distribution(
            artifact,
            case_path=args.case.resolve(),
            fixture_dir=fixture_dir,
            work_dir=args.work_dir / artifact.suffixes[-1].lstrip("."),
        )


if __name__ == "__main__":
    main()
