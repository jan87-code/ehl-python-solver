"""Verify required wheel/sdist contents for the CPU release workflow."""

import argparse
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

FIXTURE_FILES = {
    "tests/fixtures/cpu_release_validation/accepted_checkpoint_000.npz",
    "tests/fixtures/cpu_release_validation/accepted_report.json",
    "tests/fixtures/cpu_release_validation/accepted_state.npz",
}
EXCLUDED_DIRECTORIES = {
    ".git",
    ".kilo",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "cases",
    "docs",
    "dist",
    "examples",
    "results",
}
LICENSE_FILES = {"LICENSE", "THIRD_PARTY_NOTICES.md"}


def _check_excluded_directories(relative_files):
    unexpected = {
        name
        for name in relative_files
        if EXCLUDED_DIRECTORIES.intersection(PurePosixPath(name).parts[:-1])
    }
    if unexpected:
        raise ValueError(f"distribution includes excluded paths: {sorted(unexpected)}")


def _check_sdist_test_files(relative_files):
    missing = FIXTURE_FILES - relative_files
    if missing:
        raise ValueError(f"source distribution omits audit fixture files: {sorted(missing)}")
    unexpected = {name for name in relative_files if name.startswith("tests/")} - FIXTURE_FILES
    if unexpected:
        raise ValueError(
            f"source distribution includes development test files: {sorted(unexpected)}"
        )


def verify_artifacts(dist_dir):
    wheel_files = list(dist_dir.glob("ehl_solver-*.whl"))
    sdist_files = list(dist_dir.glob("ehl_solver-*.tar.gz"))
    if len(wheel_files) != 1 or len(sdist_files) != 1:
        raise ValueError("expected exactly one ehl-solver wheel and source distribution")

    with zipfile.ZipFile(wheel_files[0]) as wheel:
        names = set(wheel.namelist())
        _check_excluded_directories({name for name in names if not name.endswith("/")})
        if "ehl_solver/gui.py" not in names:
            raise ValueError("wheel omits the optional desktop GUI module")
        if "ehl_solver/finite_roller_qualification.py" not in names:
            raise ValueError("wheel omits the installed report-only CPU auditor")
        entry_points = next(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        if (
            "ehl-qualify-finite-roller = "
            "ehl_solver.finite_roller_qualification:main"
        ) not in wheel.read(entry_points).decode("utf-8"):
            raise ValueError("wheel omits the report-only qualification entry point")
        if "ehl-gui = ehl_solver.gui:main" not in wheel.read(entry_points).decode("utf-8"):
            raise ValueError("wheel omits the optional GUI entry point")
        metadata_path = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        if metadata.get("Name") != "ehl-solver" or metadata.get("Version") != "0.1.0":
            raise ValueError("wheel project name or version does not match the preview")
        if metadata.get("License-Expression") != "BSD-3-Clause":
            raise ValueError("wheel must declare the BSD-3-Clause project license")
        license_paths = {
            f"{metadata_path.rsplit('/', 1)[0]}/licenses/{name}" for name in LICENSE_FILES
        }
        if not license_paths <= names:
            raise ValueError(f"wheel omits required license/notice files: {license_paths - names}")
        if not LICENSE_FILES <= set(metadata.get_all("License-File", [])):
            raise ValueError("wheel metadata omits license/third-party notice file records")
        requirements = metadata.get_all("Requires-Dist", [])
        if any(
            requirement.lower().startswith("torch")
            and 'extra == "gpu"' not in requirement.lower()
            for requirement in requirements
        ):
            raise ValueError("PyTorch must not be a default CPU dependency")
        if not any(
            requirement.lower().startswith("torch") and 'extra == "gpu"' in requirement
            for requirement in requirements
        ):
            raise ValueError("PyTorch must remain available through the optional GPU extra")
        gui_requirements = [
            requirement.lower()
            for requirement in requirements
            if requirement.lower().startswith("pyside6-essentials")
        ]
        if not any('extra == "gui"' in requirement for requirement in gui_requirements):
            raise ValueError("PySide6 must remain available through the optional GUI extra")
        if any('extra == "gui"' not in requirement for requirement in gui_requirements):
            raise ValueError("PySide6 must not become a required CPU dependency")
        print(f"Verified wheel: {wheel_files[0].name}")

    with tarfile.open(sdist_files[0], "r:gz") as sdist:
        members = sdist.getmembers()
        names = {PurePosixPath(member.name).as_posix() for member in members}
        relative_files = {
            "/".join(PurePosixPath(member.name).parts[1:])
            for member in members
            if member.isfile()
        }
        _check_excluded_directories(relative_files)
        _check_sdist_test_files(relative_files)
        if not LICENSE_FILES <= relative_files:
            missing_license_files = LICENSE_FILES - relative_files
            raise ValueError(
                f"source distribution omits license/notice files: {missing_license_files}"
            )
        if not any(
            name.endswith("/src/ehl_solver/finite_roller_qualification.py")
            for name in names
        ):
            raise ValueError("source distribution omits the report-only CPU auditor")
        if not any(name.endswith("/src/ehl_solver/gui.py") for name in names):
            raise ValueError("source distribution omits the optional desktop GUI module")
        if any(
            PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
            for name in names
        ):
            raise ValueError("source distribution contains an unsafe archive path")
        print(f"Verified source distribution: {sdist_files[0].name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", required=True, type=Path)
    args = parser.parse_args()
    verify_artifacts(args.dist_dir)


if __name__ == "__main__":
    main()
