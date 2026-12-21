# V1 release-readiness assessment

**Scope update (2026-12-21):** the first public research preview now requires
both circular point and classical line contact. The shared CPU application and
GUI have a locally audited 65-node line-case workflow; see
[ROADMAP.md](ROADMAP.md#classical-line-contact-in-the-shared-application-2026-12-21).
Earlier hosted candidate CI does not qualify this later development change.
Physical-validation, final-candidate CI and release-approval gates remain open.

For the distinct, limited **v0.1.0 CPU research preview** decision, draft
notes and release checklist, see
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md). Its narrower scope
does not complete or supersede the V1 gates below.

The current limited-preview release candidate and its gate table are in
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md). On 2026-12-21 the
owner confirmed project ownership/authority, selected BSD-3-Clause, and
authorized commercial and public GitHub distribution. The project license is
in [LICENSE](../LICENSE); dependency and asset handling are in
[DEPENDENCY_LICENSE_INVENTORY.md](DEPENDENCY_LICENSE_INVENTORY.md) and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Wheel/sdist asset
exclusions do not clear the tracked GitHub repository/history. Exact-candidate
CI and final artifact verification remain separate gates.

**Preview follow-up (2026-12-18):** the user accepted the local Windows GUI,
including visualization and live diagnostics. All seven CPU release CI jobs
passed for runtime commit `399f433d0431aa141419f6a6798149b9b513d769`.
This is not CI for a later candidate. Project ownership and distribution terms
were unresolved at that time; the owner later confirmed them on 2026-12-21.
The current source-rights status and remaining blockers are recorded in the
scientific-source provenance gate below.

**Decision: blocked. Do not tag V1.** The capability and evidence assessment
began at solver revision `c2ede009726256a1454f42d48926443c5c8fa445` on
`develop`; the subsequent packaging milestone adds an installed audit command
without changing EHL physics or acceptance gates. Package `0.1.0` remains a
research prototype. The gate is the circular point-contact
product defined in [PRODUCT_ROADMAP.md](PRODUCT_ROADMAP.md), not a claim that
all research modes are ready to ship. Numerical root acceptance, spatial
accuracy, provenance and experimental physical validation are distinct.

**Follow-up (2026-12-18):** the CPU release-validation workflow passed its
clean Ubuntu wheel/sdist build, artifact verification, Ruff and focused tests,
plus non-editable wheel/sdist installs on Windows Python 3.11/3.12/3.13,
Ubuntu 3.12 and macOS 3.12. See hosted run
[50246851746](https://github.com/jan87-code/ehl-python-solver/actions/runs/50246851746).
The first run's pytest collection failure was fixed by invoking pytest as a
Python module. A minimal optional PySide6 GUI was subsequently implemented
and its end-to-end 50 N CPU workflow passed locally on Windows 11 x64 /
CPython 3.12.9. This does not qualify GUI behavior on the five CI platforms;
at that point, the CPU workflow did not install or test Qt. The later
GUI-packaging follow-up below adds a separate headless Qt job. Physical
validation and the incomplete application/data contract remain release
blockers.

**GUI follow-up (2026-12-18):** focused GUI/packaging tests passed (16), and
the full CPU suite passed 1,154 tests with one skip and three existing
PyTorch warnings. `ruff check . --exclude .kilo` passed; unrestricted Ruff
still reports the pre-existing E501 in the unrelated, untracked `.kilo` tree.
The shared application service forces Matplotlib Agg for summary generation
in both synchronous CLI and spawned-worker execution. The GUI uses its
explicit Qt canvas in the separate UI process.

**Result visualization follow-up (2026-12-18):** the existing summary plot is
embedded in the GUI with GPa/nm/mm axes, extrema markers, pan/zoom and
nearest-grid cursor inspection. Field-derived force and pressure first
moments are shown; legacy loading requires confirmation and tampered bundles
are rejected. Focused application/worker/GUI tests passed (32), and full
`pytest -q` passed 1,159 tests with one skip and 11 warnings (3 existing
PyTorch warnings and 8 Matplotlib/Qt deprecation warnings). Ruff passes
excluding `.kilo`; the pre-existing unrelated `.kilo` E501 remains in the
full-tree result. Evidence is local Windows 11 x64 / CPython 3.12.9 only.

**GUI packaging/CI follow-up (2026-12-18):** a fresh Windows 11 x64 /
CPython 3.12.9 virtual environment outside the checkout installed the built
wheel non-editably with `[gui]` (PySide6 6.12.1). The installed entry point
launched and shut down; Qt platform resources loaded; 29 installed-package
GUI/worker/packaging tests passed, including a numerically accepted,
provenance-recorded version-1 bundle displayed in the GUI. A separate
20-minute-bounded Ubuntu/Python 3.12 offscreen Qt job is now part of the
workflow; it does not qualify an interactive Linux desktop. Windows 11 x64 /
CPython 3.12.9 is the only supported desktop GUI target. The full CPU suite
passed 1,159 tests with one skip and 11 existing warnings; `ruff check .`
continues to report only the unrelated untracked `.kilo` E501.
Hosted run
[50279587761](https://github.com/jan87-code/ehl-python-solver/actions/runs/50279587761)
passed the wheel/sdist CI matrix and the offscreen installed-GUI job (29
tests); the initial attempt's missing `libEGL.so.1` was fixed with runner-only
Qt runtime libraries.

## Capability matrix

| Capability | Implemented | Qualified evidence | Experimental or unsupported boundary |
| --- | --- | --- | --- |
| Dry circular/elliptical point contact and FFT half-space elasticity | Yes | Finite-grid Hertz and direct/FFT checks for the specific cases below | Not a general accuracy bound or an EHL validation. |
| Circular steady isothermal JFO/EHL, force control | CPU prototype and donor/arithmetic formulations | Independently audited finite-grid roots for specified 50 N, 200 N and 15 N cases | Donor is a candidate; mesh/exit/side-lobe and experimental accuracy are open. No validated operating range is declared. |
| Prescribed-film Reynolds/JFO, signed full-film Newton/Picard/load continuation | Yes | Discrete and restricted mathematical reference benchmarks | Signed tensile-pressure models do not establish physical cavitation or EHL load closure. |
| Dry plane-strain line contact | Yes, separate 1-D operator and N/m load | Specific Hertz/datum/grid comparison below | Not a finite-body or coupled EHL validation. |
| Stationary line EHL/JFO | Yes, separate 1-D load-controlled formulation | `M=20,L=10` numerical reference, independently audited 257–4097-node roots | Bulk comparison is numerical, not experimental; outlet/minimum/spike remain unresolved. Outside V1 scope. |
| Finite-roller stationary EHL, prescribed tilt | Yes, bounded half-space research path | Specific 100 N states and refinement checks below; 65x129 provenance and reporting paths separately qualified | No general roller/tilt range, finite-body compliance, resolved spike or experimental validation. Outside V1 scope. |
| Finite-roller force/moment control | Yes, including opt-in globalization experiments | Three discrete moment targets at 769x577, CPU-audited | Intermediate root and nested continuation unresolved and memory-gated; no general moment envelope. |
| GPU | Optional signed full-film NVIDIA path; hybrid CUDA JFO with CPU residual/audit and SuperLU in documented paths | Operator/solver parity for the cited cases and environments | Not a generally verified GPU-resident JFO solver; CPU is the reference. ROCm and broader platforms remain unqualified. |
| GUI, shared application service, cancellation, portable cross-install bundles | Shared CPU point-contact service with spawn-based worker, bounded cancellation, version-1 circular result reader, and minimal optional PySide6 GUI; legacy CLI remains synchronous | Accepted 50 N, 33x33 root end-to-end through a clean installed wheel, GUI/worker/result loading and read-only plotting on Windows 11 x64 / CPython 3.12.9; a separate Ubuntu offscreen job tests the installed GUI package | Interactive desktop support is limited to Windows 11 x64 / CPython 3.12.9; Ubuntu CI is headless smoke coverage only. Comparison/export and the fuller case workflow remain open. Geometry-wide orchestration, versioned case schemas, finite-roller result reading and migrations remain open. |
| Transient, thermal, shear-thinning and general roughness EHL | Not supported as a validated product | None claimed | Outside V1; geometry composition alone is not a time-dependent solver. |

## Evidence-limited geometry envelope

Grid dimensions below are `(nx,ny)` unless stated otherwise; arrays use
`(ny,nx)`, entrainment is positive x, pressure is Pa, length m, force N,
moment N m, and plane-strain line load N/m. These are isolated evidence
points, **not** interpolation ranges or physical-validation guarantees.

* **Dry point:** at 5 N and `E*=113 GPa`, the circular case uses `R=15 mm`
  on 33² and 65² grids; the elliptical case uses `Rx=15 mm`, `Ry=60 mm`
  on 65². Finite-grid error and KKT evidence are in
  [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md#hertz-verification-evidence).
* **Circular EHL:** the 50 N and 200 N examples use `R=15 mm`,
  `E*=113 GPa`, `eta0=0.04 Pa s`, `rho0=850 kg/m³`, `Ue=2 m/s` and
  ambient viscosity slope `2.21e-8 Pa^-1`, with distinct declared Roelands
  reference parameters. Their numerical roots and limited directional
  grid/domain comparisons are in [PROTOTYPE_VALIDATION.md](PROTOTYPE_VALIDATION.md).
  The 200 N minimum film, side lobes and outlet pressure remain sensitive.
  Ciulli's 15 N, 0.2 m/s case has separately audited donor roots through
  513² and limited domain checks, not demonstrated full mesh convergence.
  The Figure 13 comparison was made on 129², with longitudinal/transverse
  RMSE 40.8/37.4 nm; it exceeds estimated digitization RMS and is not
  physical validation. The paper did not apply the pressure-dependent
  refractive-index correction. See
  [EXPERIMENTAL_VALIDATION.md](EXPERIMENTAL_VALIDATION.md) and
  [VALIDATION_REPORT.md](VALIDATION_REPORT.md).
* **Dry line:** the recorded plane-strain Hertz case is `W=1000 N/m`,
  `R=10 mm`, `E*=113 GPa`, with a stated logarithmic displacement datum;
  33, 65 and 129 nodes were checked. See
  [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md#dry-plane-strain-line-contact).
* **Line EHL:** a literature-motivated case has accepted numerical roots at
  257, 513, 1025, 2049 and 4097 nodes. Comparison data and mixed examples are
  excluded pending rights clearance; the original evidence is private. This
  is not experimental validation. See [PHYSICS.md](PHYSICS.md#literature-motivated-line-contact-numerical-study).
* **Finite roller:** for `F=100 N`, `Rx=10 mm`, `L=1 mm`, 2 µm parabolic
  relief with outer-10% C1 blend, `eta0=0.04 Pa s`, `rho0=850 kg/m³`,
  `Ue=2 m/s` and slope `2.21e-8 Pa^-1`, accepted prescribed tilts include
  0 and ±0.25 mrad on 65x129, 129x257 and 193x385; 0 and +0.25 mrad
  were refined to 769x513. A documented +0.05 mrad continuation reaches
  +0.5 mrad, with 769x513 to 769x577 axial comparison and a mirrored
  -0.5 mrad audit. The 769x577 force/moment roots cover only `Mx=0` and
  approximately `±0.00274413 N m`. The outlet spike is unresolved and the
  low-pressure axial tail is boundary-adjacent. The +0.25 mrad 769x577
  root and intermediate moment target remain unqualified. Full conditions,
  histories and limits: [ROADMAP.md](ROADMAP.md#stationary-isothermal-finite-roller-jfoehl-starter-2026-11-20)
  and [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md).

## Workflow check and reproducibility

| Stage | Available evidence | Remaining release boundary |
| --- | --- | --- |
| Configuration | Tracked 50 N/200 N JSON files parse as `PointContactCase`; explicit SI validation and budgets exist. The GUI edits these SI fields through the same validated case model. The roller has a separate case adapter. | A common versioned application schema and migration are not qualified. |
| Preflight | Roller geometry, grid, boundary, configured workspace and host-memory findings are advisory except existing hard workspace guards. The tested default case returned a host-memory warning; other findings passed. | Sampling thresholds and SuperLU estimates are heuristics, not EHL support predictions. Live checks do not measure free commit or CUDA memory. Point CLI has input/workspace checks, not the same roller preflight. |
| Execute | The tracked 200 N CLI case ran at `(ny,nx)=(33,49)` and reported an accepted numerical root with 104.878/436.669 nm minimum/central film. The 50 N, 33x33 CPU workflow also completed via the GUI's isolated worker and reopened its version-1 bundle. A clean-commit 65x129 roller run and same-grid parent transfer are recorded in [ROADMAP.md](ROADMAP.md#reproducible-finite-roller-execution-and-saved-state-qualification-2026-12-17). | Results are finite-grid roots, not physical accuracy. GUI desktop execution is supported only on Windows/Python 3.12.9; Ubuntu CI is offscreen smoke coverage, not desktop qualification. |
| Independent audit | Point `load_run` re-audits accepted seeds; installed `ehl-qualify-finite-roller` rechecks CPU physics, roles, hashes and parent-transfer replay. Both saved 65x129 roots were requalified from outside the checkout with valid provenance. | Historical larger roller roots may lack complete provenance. Transfer replay requires matching source and may depend on platform/dependencies. |
| Postprocess | Both small saved roots were re-audited together and produced JSON, axial load CSV and comparison plots. Numerical/provenance status and `physical_validation: not_established` remain explicit. | Thresholded support is diagnostic, not a converged boundary prediction. Bundled portable cross-install reopening is not established. |

Tracked inputs, scripts, tests and documentation are available in a checkout;
the small roller reports and archives used here are **local ignored outputs**,
not shipped portable fixtures. Two other historical Ciulli output files are
tracked; do not assume all `results` are ignored. Without the referenced
local reports and parent artifacts, the roller report commands below cannot
reproduce the audit. Details, archive hashes and exact clean execution
commits are recorded in [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md#clean-commit-65x129-execution-and-independent-requalification).

From the repository root in an environment with the project and dependencies
already installed, the following PowerShell example runs the small CPU point
case and re-audits existing roller results without a roller solve. Choose a
new output directory; the explicit guard avoids overwriting existing results.
The point example is a finite-grid numerical check, not a validated prediction.

```powershell
$out = 'results\v1-readiness-reproduction'
if (Test-Path -LiteralPath $out) { throw 'Choose a new output directory' }
New-Item -ItemType Directory -Path $out | Out-Null
python -m ehl_solver.cli --backend numpy
python -m ehl_solver.finite_roller_preflight
python -m ehl_solver.prototype_cli --case cases\circular_200n.json --output "$out\point" --no-plots
$parent = 'results\finite_roller_provenance_e2e_20261217_1421\A_symmetric_65x129\A_symmetric_65x129_report.json'
$child = 'results\finite_roller_provenance_e2e_20261217_1421\B_plus_parent_transfer_65x129\B_plus_parent_transfer_65x129_report.json'
ehl-qualify-finite-roller --report $parent --output "$out\parent_qualification.json"
ehl-qualify-finite-roller --report $child --output "$out\child_qualification.json"
python -m examples.postprocess_finite_roller_saved_states --report $parent --report $child --output-dir "$out\roller_comparison"
```

The point run should report `accepted_numerical_root` under the existing
gates; `(ny,nx)=(33,49)` reference central/minimum film is approximately 436.669/104.878
nm. The roller qualifications should report
`independently_requalified_accepted_root` and valid provenance. Each command
must succeed; a warning or absent artifact must not be interpreted as an
accepted result. The installed audit command is available from the package;
the postprocessing comparison module remains a source-checkout example.

Packaging verification used a fresh non-editable wheel installation outside
the checkout, with PyTorch absent. `ehl-check --backend numpy`,
`ehl-run --help`, JSON case construction, a 33x33 50 N `ehl-run` accepted
root, and `ehl-qualify-finite-roller` re-audits of the saved 65x129 parent
and child all passed. The root passed its independent numerical audit;
`physical_validation_complete` remained false. See
[INSTALLATION.md](INSTALLATION.md) for scope and platform limitations.
At the time of this original packaging smoke, Python 3.11/3.13, Linux,
macOS and release CI had not been tested; later CI evidence is recorded
above. Clean-machine desktop installers and GPU installation remain
unqualified.
The full suite passed 1116 tests with one skip and three PyTorch warnings;
Ruff passed excluding the unrelated untracked `.kilo` E501.

Validation in this worktree: `pytest -q` passed 1142 tests with one skip and
three PyTorch warnings. Full `ruff check .` reported a pre-existing E501 in
the unrelated, untracked `.kilo` tree; `ruff check . --exclude .kilo` passed.

## Release-blocking gates and next actions

1. **R1 — numerical and physical evidence:** define accuracy targets and a
   defensible circular operating/material envelope; resolve the relevant
   mesh/domain/exit/minimum uncertainty and compare against independent
   experimental data with numerical, constitutive and measurement
   uncertainties separated. A correlation or accepted residual alone is
   insufficient. The preliminary circular baseline remains frozen until the
   reopening conditions in [VALIDATION_REPORT.md](VALIDATION_REPORT.md) hold.
2. **R2 — application/data contract:** extend the tested circular point-contact
   service to geometry-wide workflows, a full versioned case/result contract,
   migration and portable finite-roller results. Version-1 circular result
   bundles and their read-only field service are now implemented. Spawn
   isolation and bounded cancellation are qualified only for the small CPU
   point-contact workflow; cancellation is polled between Newton states, not
   inside a Krylov solve.
   The in-process preflight and result models carry `schema_version=1`;
   request/progress/error objects are typed but not individually versioned,
   and the legacy flat case JSON and saved reports remain unversioned.
3. **R3 — GUI (partially implemented):** the optional GUI supports validated
   SI case editing, shared preflight, isolated CPU execution, cancellation,
   version-1 result loading and interactive read-only field visualization.
   The installed-wheel 50 N end-to-end path is qualified on Windows 11 x64 /
   Python 3.12.9, with bounded Ubuntu/offscreen CI coverage. Support remains
   Windows-only; complete comparison/export, CLI parity and the everyday
   workflow before treating R3 as complete.
4. **R4 — installation and user evidence (partially addressed):** the 0.1.0
   CPU wheel and entry points pass a fresh Windows 11 / CPython 3.12.9
   installation smoke, including a small accepted CPU case and installed
   report-only audit. CPU release CI covers five package-install combinations;
   a separate Ubuntu offscreen job covers the optional GUI extra. Windows
   11/3.12.9 remains the only supported desktop GUI target. A desktop
   installer, portable qualification artifacts and the final CLI/GUI
   walkthrough remain open.
5. **R5 — release checks:** the required five-platform CPU build/install
   workflow and clean-runner Ruff/focused tests pass. Add remaining cancellation,
   migration and broader reproducibility checks, reviewed release notes and
   artifacts. The unrelated untracked local `.kilo` tree causes a local
   full-tree Ruff E501 and is not part of the clean CI checkout.

Do not reopen the intermediate roller solve as a V1 prerequisite. The
historical resource assessment sets conservative planning floors of 42 GiB
free physical RAM and 60 GiB free commit for the deferred 769x577 +0.25 mrad
case; extrapolation and temporary allocations are uncertain. A current
roller preflight warning does not supersede that gate. Do not change solver
tolerances, physical inputs or acceptance gates to satisfy release criteria.
# Scientific-source provenance gate (current assessment)

The repository-wide provenance and copyright review is recorded in
[SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md)
and linked from the
[release-rights inventory](DEPENDENCY_LICENSE_INVENTORY.md). No paper PDFs,
scanned publication figures, or original MATLAB source files are tracked.
The project owner confirms the original MATLAB EHL prototype was developed
privately by Jan Hendrik Kehl with Microsoft Copilot, not obtained from an
external researcher, institution, publication, or software repository. The
prototype and Python reproduction are therefore treated as
project-developed material, subject to any evidence of copied third-party
expressions.

**Ciulli Figure 13: cleared with attribution, subject to the stated evidence
limit.** The article's first-page copyright notice applies a Creative Commons
Attribution License; Crossref records CC BY 3.0 for the version of record;
and the Figure 13 caption has no separate credit or exclusion. The accessible
article text presents the figure as sample results from the authors'
measurements. The complete citation, CC BY 3.0 link, and digitization/change
notice are now in the CSV sidecar and
[experimental-validation documentation](EXPERIMENTAL_VALIDATION.md). Wiley's
DOI landing page returned 403, so this review could not inspect the publisher
PDF directly; the conclusion is evidence-based, not legal advice.

Generated Figure 13 comparison outputs in three ignored local `results/`
directories now have an adjacent `figure13_attribution.json` notice. The
analysis generator writes the same metadata for future outputs; keep that
sidecar with the comparison figures and tables when redistributing them. The
current wheel/sdist contain no such assets (`MANIFEST.in` prunes the relevant
directories). The tracked Git history retains older CSV snapshots and was
not rewritten; do not distribute detached historical snapshots without the
attribution notice.

**Status: public GitHub source distribution remains blocked** by the
uncleared historical Venner/ten Napel digitizations, paper-specific
prose/comparison review, and full reachable-history review. Excluding `cases/`, `examples/`,
`docs/`, and `results/` from wheel/sdist does not clear tracked Git files,
source archives, or history. The MATLAB prototype itself is not an unknown
third-party-authorship blocker. This assessment changes no scientific
implementation or qualification result.

**Venner/ten Napel follow-up (2026-12-21): blocked for public source.**
The [rights and exclusion review](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md#vennerten-napel-figures-56-rights-and-exclusion-review-2026-12-21)
identifies the exact article and Wiley's publisher-terms metadata, but not a
copyright holder, open reuse license, or permission to redistribute its
digitizations. The publisher page and terms returned 403; the accessible
institutional copy does not itself grant reuse rights. Figure 5 arrays,
Figure 6/Table 1 reference points and mixed comparison examples have been
removed from the current tracked tree; mixed prose and tables were replaced
with independent numerical summaries. Original files and ignored results
were hash-verified into a separate private evidence folder. Historical
objects still contain the excluded material. This is a conservative gate,
not a finding of infringement.

The two formerly example-dependent test modules now use synthetic inputs
against existing APIs. Historical `.venv/` content and other publication
prose still need separate privacy/rights review. The audit proposes a
separately reviewed public-safe snapshot without the private Git history,
**only after owner approval**; no history was rewritten and no public
repository was created.

Cleanup checks: the rewritten test modules, synthetic spike regression and
packaging metadata checks passed together (14 tests). A fresh temporary
wheel and sdist passed the artifact verifier, including license, entry-point,
dependency-extra and excluded-directory checks. On Python 3.12.9, the full
local `pytest -q` run reported **1,188 passed, 1 skipped, 11 warnings** with
the removed examples absent and thread counts limited to one. Unfiltered
`ruff check .` still fails on a pre-existing, untracked `.kilo` E501; Ruff
passes with that directory excluded. The candidate's exact-commit CI and the
remaining source/prose and reachable-history reviews are still required
before public release.
