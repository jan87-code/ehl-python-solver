import importlib
import re
import tomllib
from pathlib import Path

import pytest
from verify_release_artifacts import (
    FIXTURE_FILES,
    _check_excluded_directories,
    _check_sdist_test_files,
)

from ehl_solver.finite_roller_qualification import qualify_saved_state

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _requirement_name(requirement):
    return re.split(r"[<=>!~;\[]", requirement, maxsplit=1)[0].strip().lower()


def test_cpu_dependencies_exclude_optional_torch():
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]

    assert project["requires-python"] == ">=3.11"
    assert project["license"] == "BSD-3-Clause"
    assert project["license-files"] == ["LICENSE", "THIRD_PARTY_NOTICES.md"]
    assert "torch" not in {
        _requirement_name(requirement) for requirement in project["dependencies"]
    }
    assert "pyside6-essentials" not in {
        _requirement_name(requirement) for requirement in project["dependencies"]
    }
    assert _requirement_name(project["optional-dependencies"]["gpu"][0]) == "torch"
    assert (
        _requirement_name(project["optional-dependencies"]["gui"][0])
        == "pyside6-essentials"
    )


def test_declared_console_entry_points_resolve_to_package_main_functions():
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    expected = {
        "ehl-check": "ehl_solver.cli:main",
        "ehl-run": "ehl_solver.prototype_cli:main",
        "ehl-qualify-finite-roller": "ehl_solver.finite_roller_qualification:main",
        "ehl-gui": "ehl_solver.gui:main",
    }

    assert project["scripts"] == expected
    for target in project["scripts"].values():
        module_name, function_name = target.split(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, function_name))


def test_checkout_audit_wrapper_uses_installed_package_implementation():
    wrapper = PROJECT_ROOT / "examples" / "qualify_finite_roller_saved_state.py"
    source = wrapper.read_text(encoding="utf-8")

    assert "from ehl_solver.finite_roller_qualification import" in source


def test_cpu_release_fixture_reaudits_as_provenance_complete_root():
    report = PROJECT_ROOT / "tests" / "fixtures" / "cpu_release_validation" / "accepted_report.json"

    qualification = qualify_saved_state(report)["qualification"]

    assert qualification["status"] == "independently_requalified_accepted_root"
    assert qualification["independent_cpu_audit_passed"] is True
    assert qualification["provenance_valid"] is True


def test_sdist_includes_only_qualification_fixture_from_tests():
    _check_sdist_test_files(FIXTURE_FILES | {"src/ehl_solver/__init__.py"})
    with pytest.raises(ValueError, match="omits audit fixture"):
        _check_sdist_test_files(set())
    with pytest.raises(ValueError, match="includes development test files"):
        _check_sdist_test_files(FIXTURE_FILES | {"tests/test_local.py"})


def test_distribution_rejects_local_result_and_environment_directories():
    _check_excluded_directories({"ehl_solver/results.py", "src/ehl_solver/__init__.py"})
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories({"results/private.npz"})
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories({"cases/ciulli_2008_figure13_s0_profiles.csv"})
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories(
            {"cases/ciulli_2008_figure13_s0_profiles.csv.attribution.md"}
        )
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories(
            {"results/ciulli_case/figure13_attribution.json"}
        )
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories({"examples/run_line_ehl_physical_diagnostics.py"})
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories({"docs/EXPERIMENTAL_VALIDATION.md"})
    with pytest.raises(ValueError, match="excluded paths"):
        _check_excluded_directories({"src/.venv/package.py"})
