# EHL Solver

A Python research solver for stationary, isothermal elastohydrodynamic
lubrication (EHL), with point-contact, line-contact and finite profiled-roller
research models. It combines lubricant flow, elastic deformation and load
balance with diagnostics for examining numerical solutions.

**Research software, not a validated engineering design tool.** The proposed
v0.1.0 research preview has not been released. Its application and GUI expose
bounded circular point and classical line cases on CPU; optional hybrid CUDA
point-donor and CUDA line-elasticity paths have bounded local qualification.
Other geometries and GPU paths remain separate research capabilities.

Public interfaces use SI units: length in metres, pressure in pascals and
force in newtons. A classical line-contact load is in N/m. Two-dimensional
arrays use `(ny, nx)` and entrainment is in the positive x direction.

## Features

- Load-controlled circular point-contact EHL and dry circular/elliptical
  Hertz contact; elliptical geometry is not a general elliptical EHL workflow.
- Classical line-contact and separate finite profiled-roller research solvers.
  Geometry primitives include cylindrical, parabolic, circular, logarithmic
  and tabulated axial profiles. The finite-roller EHL starter uses a specific
  blended parabolic profile; arbitrary profile selection is not exposed by
  the application.
- Prescribed roller tilt and experimental force/moment-controlled tilt.
- Mass-conserving JFO cavitation formulations and pressure-dependent
  viscosity and density models.
- Zero-padded FFT half-space elasticity, with NumPy CPU reference operations
  and optional PyTorch/CUDA experiments.
- Independent numerical audits, saved-state provenance checks, convergence
  diagnostics and an optional PySide6 point/line-contact GUI.

## Current status

| Capability | Evidence and scope |
| --- | --- |
| Hertz contact, FFT elasticity and discrete Reynolds operators | **Numerically verified** against analytical or independent discrete references for selected cases. |
| Circular point-contact EHL | **Numerically verified** for selected CPU roots and one hybrid CUDA donor case through the GUI. Grid, domain and operating-range accuracy remain limited. |
| Line-contact EHL | **Supported by published numerical benchmarks** for selected cases; one small case is qualified through the CPU and CUDA-assisted GUI workflows. Experimental validation and outlet/minimum-film details remain unresolved. |
| Circular experimental comparison | **Preliminary:** a development comparison with Ciulli et al. film profiles showed discrepancies exceeding estimated digitization uncertainty. Numerical and measurement uncertainties remain open; the reference dataset is not included in the public candidate. |
| Finite-roller EHL with prescribed tilt | **Numerically verified for selected cases** and refinement studies only, using half-space compliance. Not exposed through the point-contact GUI. |
| Moment-controlled tilt, finite-body FE compliance and GPU paths | **Experimental:** selected checks and CPU/CUDA parity exist, but broad convergence and physical qualification do not. |
| Transient and thermal EHL | **Planned**, not supported by the current steady isothermal application. |

Numerical acceptance is not evidence of universal physical validity, mesh
convergence or suitability for design. See the
[research-preview limitations](docs/RESEARCH_PREVIEW_0_1_0.md).

## Installation

Python 3.11 or newer is required. From a source checkout, for example on
Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
ehl-check --backend numpy --device cpu
```

The CPU installation does not require PyTorch. To add the optional GUI:

```powershell
python -m pip install ".[gui]"
```

The optional `gpu` extra installs PyTorch dependencies but does not install a
driver or guarantee a compatible CUDA build:

```powershell
python -m pip install ".[gpu]"
```

Choose a PyTorch build appropriate to the hardware separately when needed.
Only the documented Windows 11 / CPython 3.12 desktop workflow has local GUI
qualification; other desktops and GPU configurations are not generally
qualified. See [installation](docs/INSTALLATION.md) for platform evidence and
dependency details.

## Quick start

Launch the optional GUI:

```powershell
ehl-gui
```

Select the contact type and backend (CPU by default; Auto or CUDA for the
bounded supported paths) and use **Load case JSON** to choose a circular case
or the [line example](cases/line_1000n_per_m.json), select an output parent and
choose **Preflight and run**. Use **Open saved results** to inspect a
compatible bundle; the Results and Convergence tabs show available fields
and diagnostics.

Alternatively, run a CPU point-contact case from the source checkout:

```powershell
ehl-run --case cases\circular_50n.json --output my-first-run
```

The output directory must be new. Inspect `my-first-run\report.md`,
`summary.json` and the generated plots, or reopen the directory in the GUI.
Check the reported status before interpreting any field: a rejected or
interrupted state is not an accepted numerical root. The source case is a
starting input, not an experimental reference. Wheels and source
distributions do not include the `cases` directory; provide your own JSON
or retain a source-checkout copy.

See the [user guide](docs/USER_GUIDE.md) for inputs, results and diagnostics.

## Numerical verification

The code includes independent checks of mass balance, force, JFO
complementarity and elastic reconstruction, as applicable to each model.
Grid/domain studies, circular point-contact audits, a literature-motivated
line-contact benchmark and selected prescribed-tilt roller refinements
provide bounded numerical evidence. CPU/CUDA operator and solver parity has
been checked for specific cases, with CPU audits as reference; it does not
establish a generally validated GPU-resident JFO solver.

These checks assess the implemented discrete models. Physical validation
requires independent measurements and an uncertainty assessment; a
converged residual or agreement with a numerical benchmark is not sufficient.

## Limitations

- Sharp outlet pressure peaks remain unresolved in relevant line and roller
  cases; film minima and boundary effects can also be grid-sensitive.
- Experimental comparison is limited, and no general validated load,
  geometry, lubricant or speed range is established.
- Intermediate moment targets can fail to converge; the finite-body FE
  compliance model is an experimental reference, not a qualified replacement
  for half-space elasticity.
- GPU coverage is case- and environment-specific. Point CUDA supports donor
  transport only and uses CPU SuperLU; line CUDA offloads only elasticity.
  Both transfer data during iterations and have bounded local evidence on one
  NVIDIA GPU; large grids can require substantial RAM and GPU memory.

## Roadmap

Broaden parameter and experimental validation; integrate finite rollers into
the GUI only after their workflows are qualified; improve
moment-control robustness; assess finite-body elasticity; and develop
transient and thermal EHL in later milestones.

## Scientific references

- O. Reynolds (1886), lubrication theory,
  [DOI: 10.1098/rstl.1886.0005](https://doi.org/10.1098/rstl.1886.0005).
- H. G. Elrod (1981), *A Cavitation Algorithm*,
  [DOI: 10.1115/1.3251669](https://doi.org/10.1115/1.3251669).
- B. J. Hamrock and D. Dowson (1977), point-contact film correlations,
  [DOI: 10.1115/1.3453074](https://doi.org/10.1115/1.3453074).
- C. H. Venner and W. E. ten Napel (1990), line-contact numerical study,
  [DOI: 10.1002/ls.3010020404](https://doi.org/10.1002/ls.3010020404).
- E. Ciulli, T. Draexl and K. Stadler (2008), experimental film profiles,
  [DOI: 10.1155/2008/325187](https://doi.org/10.1155/2008/325187).

These citations identify scientific context; no publication figures or
digitized comparison datasets are included in the public candidate.

## License

Original project material is licensed under the [BSD-3-Clause license](LICENSE),
copyright 2026 Jan Hendrik Kehl. Dependencies and other third-party material
retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
