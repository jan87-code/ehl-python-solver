"""Verify the installed optional GUI entry point and Qt runtime resources."""

import importlib.metadata
import os
import sysconfig
from pathlib import Path

import PySide6

import ehl_solver
from ehl_solver.gui import _load_qt, _qt_plugin_directory


def main():
    distribution = importlib.metadata.distribution("ehl-solver")
    package_directory = Path(distribution.locate_file("ehl_solver")).resolve()
    installed_module = Path(ehl_solver.__file__).resolve()
    if not installed_module.is_relative_to(package_directory):
        raise RuntimeError(
            "ehl_solver was not imported from the installed wheel: "
            f"{installed_module}"
        )

    entry_points = [
        entry_point
        for entry_point in distribution.entry_points
        if entry_point.group == "console_scripts" and entry_point.name == "ehl-gui"
    ]
    if len(entry_points) != 1 or entry_points[0].value != "ehl_solver.gui:main":
        raise RuntimeError("installed wheel does not declare the expected ehl-gui entry point")
    command_name = "ehl-gui.exe" if os.name == "nt" else "ehl-gui"
    console_command = Path(sysconfig.get_path("scripts")) / command_name
    if not console_command.is_file():
        raise RuntimeError(f"the installed ehl-gui console command is missing: {console_command}")

    QtCore, QtWidgets = _load_qt()
    plugin_directory = _qt_plugin_directory(
        QtCore, Path(PySide6.__file__).resolve().parent
    )
    platform_directory = plugin_directory / "platforms"
    if not platform_directory.is_dir():
        raise RuntimeError(f"Qt platform resources are missing: {platform_directory}")
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and not any(
        "offscreen" in path.name.lower() for path in platform_directory.iterdir()
    ):
        raise RuntimeError("Qt's offscreen platform plugin is missing")

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtCore.QTimer.singleShot(150, application.quit)
    if entry_points[0].load()() != 0:
        raise RuntimeError("installed ehl-gui entry point did not exit successfully")
    print(f"GUI imported from installed wheel: {installed_module}")
    print(f"Qt platform resources found: {platform_directory}")
    print("Installed ehl-gui entry point launched and shut down cleanly")


if __name__ == "__main__":
    main()
