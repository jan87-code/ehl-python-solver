# CPU installation and optional GPU support

## Supported Python and platform evidence

Package metadata requires Python **3.11 or newer**. This is the declared
minimum, not a claim that every Python release or operating system has been
qualified. A clean, non-editable wheel installation was exercised on Windows
11 with CPython 3.12.9 (64-bit). The later hosted CPU wheel/sdist smoke
matrix covers Windows Python 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12,
as detailed below. This is limited installation and smoke-test evidence,
not qualification of all Python versions, environments or desktop GUIs.

## Clean CPU installation

Create a fresh environment and install the wheel or source distribution.
PyTorch and GPU drivers are not required for CPU use.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
ehl-check --backend numpy
ehl-run --help
ehl-qualify-finite-roller --help
```

Linux/macOS shell:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
ehl-check --backend numpy
ehl-run --help
ehl-qualify-finite-roller --help
```

`ehl-run` accepts a caller-owned SI JSON case file and writes to a new result
directory. `ehl-qualify-finite-roller` independently audits a saved report and
state without running Newton; the report, state and any parent-lineage
artifacts must already be available to the user. The audit command does not
include sample EHL result archives in the package.

The wheel and source distribution exclude the repository's `cases/`,
`examples/`, `docs/`, and `results/` trees, including published-reference
digitizations and generated plots. The sdist retains only the small,
project-generated CPU qualification fixtures under `tests/`, not development
test scripts. The artifacts include the BSD-3-Clause project `LICENSE` and
`THIRD_PARTY_NOTICES.md`; dependencies are installed separately and are not
vendored. The private development checkout and its Git history still contain
research material and are not thereby cleared for public distribution. See
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md) before sharing either
the package artifacts or a repository snapshot.

The CPU installation requires NumPy, SciPy, Matplotlib and Plotly. Plotly is
currently a required dependency because the point-run CLI imports the optional
interactive-plot module at startup. `pytest` and Ruff are in the `dev` extra.
PyTorch is separate under the `gpu` extra; installing it alone does not install
a CUDA/ROCm driver or guarantee a compatible GPU build.

## Optional desktop GUI

The minimal PySide6 desktop interface is optional and is installed separately:

```powershell
python -m pip install ".\dist\ehl_solver-0.1.0-py3-none-any.whl[gui]"
ehl-gui
```

Replace the wheel path with the actual locally built or obtained artifact.
This does not assume the preview has been published to a package index.

It supports circular point and classical line cases, the shared
preflight and isolated worker workflow, cancellation/interruption reporting,
and opening version-1 point and version-2 line result bundles. Line elasticity
may use the optional CUDA backend described below. Saved-result plots show
pressure in GPa, film thickness in nm, and axes in mm; the Matplotlib toolbar
supports pan/zoom and the pointer readout reports coordinates and nearest
field values. The GUI extra is `PySide6-Essentials>=6.8`; it does not install
PyTorch or change the CPU dependency set.

The end-to-end GUI workflow has been tested on Windows 11 x64 / CPython 3.12.9
using a non-editable wheel install from outside the checkout, PySide6 6.12.1,
and the 50 N, 33x33 CPU case. The smoke verifies the installed `ehl-gui`
entry point, Qt platform resources, accepted version-1 result loading and
pressure/film rendering, plus worker completion, cancellation, failure and
cleanup.

The user subsequently confirmed satisfactory testing of the updated local
Windows GUI, including visualization and live diagnostics, using the
evaluation wheel built from `399f433d0431aa141419f6a6798149b9b513d769`.
This does not resolve distribution rights or qualify other desktop targets.
The evaluation wheel is not a published release.

The CPU wheel/sdist matrix remains the five-platform workflow documented
below. A separate bounded GUI job installs the built wheel with `[gui]` in a
fresh Ubuntu/Python 3.12 environment and runs Qt with `QT_QPA_PLATFORM=offscreen`.
It verifies the installed entry point and package resources and exercises the
same GUI/worker tests; this is headless CI coverage, not qualification of an
interactive Ubuntu desktop. The only supported desktop GUI environment is
Windows 11 x64 / CPython 3.12.9. Linux/macOS desktop use, Python 3.11/3.13,
packaged installers and GUI behavior on other platforms remain unverified.
The optional GUI extra does not change CPU-only installation or require Qt in
the five-platform CPU install matrix.

## Optional PyTorch GPU setup

CPU operation is the reference and needs no PyTorch. For a GPU, first check
the operating system, device, driver and supported PyTorch builds. Use the
official [PyTorch installation selector](https://pytorch.org/get-started/locally/)
to install the matching wheel. The project extra is available as
`python -m pip install ".[gpu]"`, but it does not select or validate a
hardware-specific CUDA/ROCm runtime; when the selector requires a special
index or wheel command, follow that command instead.

One clean non-editable wheel installation was tested outside the checkout on
Windows 11 x64, CPython 3.12.9, PyTorch 2.11.0+cu128, CUDA runtime 12.8,
NVIDIA driver 597.34 and an RTX A2000 Laptop GPU (4 GiB). The installed
PySide6 6.12.1 GUI, spawned worker and independent CPU audit accepted the
65-node, 1,000 N/m line example. A matching source-checkout test compared its
pressure, film and line load to CPU at the existing `2e-9` relative parity
criterion. The wheel tested was built from the development worktree; it is
not a published release or qualification of other platforms or cases.

For that exact environment the CUDA wheel was installed before the local
project wheel, for example (replace the local wheel path):

```powershell
python -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
python -m pip install ".\dist\ehl_solver-0.1.0-py3-none-any.whl[gui]"
```

In the GUI select **Classical line contact** and **CUDA**. CUDA performs the
line elasticity FFT only; Reynolds/JFO, load control and audits remain on CPU
and vectors cross the device boundary in the coupling loop. The FFT estimate
and free-memory guard do not guarantee sufficient total GPU memory. Explicit
CUDA failure is not silently retried on CPU. For circular point contact, the
GUI also offers the existing hybrid CUDA/CPU SuperLU donor correction. CUDA
executes the residual/JVP and GMRES; the nonlinear driver, SuperLU and
independent audits run on CPU, with transfers during preconditioning.
Arithmetic transport is unsupported by this adapter. On the same hardware,
the source-checkout 50 N, 33x33 donor case passed GUI/worker CPU/CUDA parity
and saved-result reopening; no clean-wheel point CUDA qualification is claimed.
The FFT/GMRES estimates do not guarantee sufficient device memory. There is
no claim of a fully GPU-resident JFO solver, physical validation or speedup.

## Verified clean-wheel smoke

For the packaging milestone, a fresh virtual environment outside the source
checkout installed the built `ehl_solver-0.1.0-py3-none-any.whl` and resolved
CPU dependencies without PyTorch. From a separate working directory, the
installed `ehl-check` smoke command, `ehl-run --help`, JSON-to-`PointContactCase`
configuration loading, and the report-only audits of the saved 65x129
finite-roller parent and child all passed. Their independent CPU audits and
provenance checks passed. The audit used report/state files from the existing
local results directory; those files are not included in the wheel.
The tested wheel SHA-256 was
`cd03d39b464e2194abb766860ec852f4409367d76cebc69fa0af9450aaf775d9`.

The new wheel console script makes the audit implementation available after
installation. The `examples/qualify_finite_roller_saved_state.py` path remains
a compatibility wrapper for source checkouts and tests. The saved-state
comparison/plotting script is still a checkout example, not an installed
console command.

At the time of this original smoke test, only a wheel build/install had been
tested. It did not qualify clean installation across all declared Python
versions or operating systems, a clean-machine Windows installer, GPU
installation, or physical EHL validation. Later source-distribution and
workflow checks are recorded below.

## CPU release-validation workflow

The repository workflow at
[`../.github/workflows/cpu-release-validation.yml`](../.github/workflows/cpu-release-validation.yml)
builds the wheel and source distribution on a clean Ubuntu checkout, checks
their contents, runs Ruff and focused packaging/audit tests, and installs
both artifacts non-editably into separate temporary environments outside the
checkout. Its matrix is Windows with Python 3.11/3.12/3.13, Ubuntu with 3.12,
and macOS with 3.12. It runs only CPU smoke checks and uses the small,
versioned accepted-root fixture extracted from the built source distribution;
it does not run a large EHL solve or install PyTorch. Build distributions and
per-platform qualification logs are uploaded as workflow artifacts for 14
days. Each job has a 30-minute timeout. Passing this workflow will qualify
those package/install checks only, not physical EHL validation or a desktop
installer.

The first hosted run found a test-discovery issue from invoking the `pytest`
console script; the workflow now uses `python -m pytest`. Run
[50246851746](https://github.com/jan87-code/ehl-python-solver/actions/runs/50246851746)
passed the Ubuntu build/check job and all five installation jobs: Windows
Python 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12. This qualifies the stated
CPU wheel/sdist smoke matrix only; it is not GPU, physical EHL, or installer
qualification.

The expanded workflow passed in run
[50279587761](https://github.com/jan87-code/ehl-python-solver/actions/runs/50279587761):
the build/source checks, all five CPU wheel/sdist installation jobs, and the
new Ubuntu/Python 3.12 GUI-extra job. That offscreen job installed the built
wheel outside the checkout, verified the `ehl-gui` entry point and Qt
resources, and passed 29 GUI/worker/packaging tests. Its first attempt exposed
the runner's missing `libEGL.so.1`; the workflow now installs the minimal Qt
offscreen runtime libraries on the ephemeral runner.
