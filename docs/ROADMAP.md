# Development roadmap

## Product and release direction

The [product/GUI plan](PRODUCT_ROADMAP.md) records the product direction.
The owner now requires both circular point contact and classical line contact
in the first public research release. Transient and thermal modes remain
future work. See [V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md) for the
separate full-V1 assessment.

### Bounded CPU/CUDA point performance characterization

The existing 50 N donor case was run from the same Hertz initializer at
33x33 and 65x65, with the original nonlinear, Krylov and independent CPU
audit gates. All eight CPU/CUDA cold/warm runs were accepted. No kernel,
physics, tolerance or acceptance change was made. This is a finite-grid
performance observation, not physical validation or a grid-convergence claim.

The source-checkout benchmark uses separate processes for each grid/backend,
then executes a second run in each process. Cold means a new process, **not**
a cold OS driver/device; warm reuses that process's initialized libraries and
CUDA context but recreates the application solver and its output. Each row
below is one observation, not a statistical distribution. Windows 11,
CPython 3.12.9, NumPy 2.5.4, SciPy 1.18.1, PyTorch 2.11.0+cu128, CUDA 12.8,
driver 597.34, RTX A2000 Laptop GPU (4 GiB), Intel Family 6 Model 141 and
single-threaded OpenBLAS/OMP were used. At the 65x65 preflight, approximately
23 GiB host RAM and 3.3 GiB GPU memory were free; the GPU FFT plus GMRES
estimate was 13,292,880 bytes, not a complete working-set guarantee.

| Grid | Backend | Cold application [s] | Warm application [s] | Launch to cold completion [s] | Host peak cold/warm [MiB] | GPU peak allocated/reserved [MiB] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 33x33 | CPU | 2.910 | 2.612 | 5.625 | 194.6 / 210.2 | n/a |
| 33x33 | CUDA | 6.889 | 3.562 | 9.344 | 1208.5 / 1232.0 | 9.81 / 22 |
| 65x65 | CPU | 5.678 | 5.490 | 8.203 | 176.9 / 221.9 | n/a |
| 65x65 | CUDA | 10.906 | 8.360 | 13.860 | 1239.6 / 1347.7 | 14.77 / 24 |

These are instrumented application timings, including report/figure creation
and data transfers but not GUI/worker startup. Launch-to-cold includes the
child process and imports. Host RSS is sampled every 50 ms and can miss
short-lived peaks; GPU values are PyTorch process allocator peaks, not total
GPU usage. The warm GPU peak statistics were reset before each warm run.
Warm process memory can include libraries and allocations retained after the
cold run. The previously recorded GUI timings measure a different boundary.

Representative **warm** phase times in seconds are below. Wall-time phases
are inclusive and overlap: GMRES includes JVPs and preconditioning; residuals
include elasticity; FFT event times can occur inside JVPs. They must not be
summed. CUDA event profiling and memory sampling add overhead. CPU donor-flux
figures cover the application donor operators, not every CPU reference
evaluation in the hybrid path. Allocation work is included in initialization
and state/transfer timings; exclusive allocator time is not measured.

| Phase | 33 CPU | 33 CUDA | 65 CPU | 65 CUDA |
| --- | ---: | ---: | ---: | ---: |
| CPU cached FFT elasticity, inclusive wall | 0.229 | 0.056 | 1.217 | 0.336 |
| CUDA FFT elasticity, GPU events | n/a | 0.076 | n/a | 0.370 |
| Application CPU JFO residual, inclusive wall | 0.016 | 0.016 | 0.066 | 0.076 |
| CUDA JFO residual, synchronized wall | n/a | 0.051 | n/a | 0.110 |
| CPU donor flux / donor flux JVP | 0.006 / 0.111 | 0.006 / 0.006 | 0.020 / 0.362 | 0.022 / 0.020 |
| CPU SuperLU factorization | 0.029 | 0.026 | 0.225 | 0.275 |
| CPU / CUDA GMRES wall | 0.471 | 1.216 | 2.202 | 4.555 |
| CUDA JVP, synchronized wall | n/a | 0.899 | n/a | 2.821 |
| CUDA transfers, measured subtotal | n/a | 0.047 | n/a | 0.404 |
| Independent final CPU audit | 0.006 | 0.006 | 0.069 | 0.069 |

CUDA/PyTorch preflight and initialization took 2.698 s and 2.941 s in the
two cold processes, versus 0.0005 s and 0.0010 s warm. Initializing the
device operator took another 0.077/0.079 s cold and 0.004/0.010 s warm.
Those quantities overlap other process/application timings. At 33 and 65,
the CPU/CUDA relative L2 differences were `1.01e-15` / `1.52e-15` for
pressure, `4.08e-17` / `2.77e-17` for film, and `1.02e-16` / `6.75e-17`
for film content; cold and warm results agreed. Both CPU audits accepted
every case under the existing gates.

No crossover was observed at these two sizes. Initialization dominates much
of the cold CUDA penalty; the largest measured warm CUDA subphase is GMRES,
including JVPs. The JVP wall time substantially exceeds its FFT event
subtotal, but also contains non-FFT device work, Python/dispatch and
synchronization: the present measurements do not separate these causes.
Investigating JVP dispatch/synchronization and initialization reuse is the
most promising next profiling target, not a demonstrated optimization.

Reproduce on a suitable NVIDIA system, with a new output directory outside
the repository:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m examples.benchmark_point_application --output C:\temp\ehl-point-perf-new
```

The script limits grids to 33 and 65, requires 4 GiB available host RAM,
checks the existing backend resource preflight, and times out each child after
180 s. It does not impose a hard process-memory cap, and preflight cannot
guarantee sufficient device memory. It stops rather than comparing rejected
or unaudited roots; field parity uses a `5e-7` relative L2 comparison bound.
Results are not committed. Separate preflight and authorization are required
before any 257x257 or larger investigation.

Verification: the full regression run passed 1,228 tests with one skip and
11 warnings. The final benchmark-specific tests passed separately (5 tests),
including the later grid and nonfinite-field guards. Ruff passed excluding
the pre-existing untracked `.kilo` tree; unrestricted Ruff still reports its
existing E501.

### Hybrid CUDA point application

The shared point application and GUI use the existing nonlinear Newton
driver and independent CPU audits with the existing hybrid donor JFO
correction. CUDA executes float64 residuals, JVPs and GMRES; sparse
preconditioning and SuperLU remain on CPU, with host/device transfers on
preconditioner applications. Each complete correction is also checked with
the application CPU Jacobian and its existing true-residual gate. Arithmetic
transport is not supported on CUDA: explicit requests are blocked; Auto
warns and uses CPU. CUDA execution errors do not fall back silently.
The FFT and GMRES workspace estimates are not a complete memory estimate.

On Windows 11 / CPython 3.12.9, RTX A2000 Laptop GPU (4 GiB), driver 597.34,
PyTorch 2.11.0+cu128 / CUDA 12.8, the 50 N 33x33 donor case passed through
the GUI, spawned worker, CPU audit and version-1 result/journal reopening.
CPU/CUDA pressure and film relative L2 differences were `1.01e-15` and
`4.08e-17`, respectively, below a `5e-7` comparison bound matching the
existing correction-parity bound. One end-to-end GUI/worker observation, including setup and
transfers, took 11.52 s CPU versus 18.94 s CUDA; it is not evidence of
acceleration. The CUDA worker's process peak allocated/reserved memory was
10,289,152 / 23,068,672 bytes. These are single-run, hardware-specific
observations, not a general operating envelope or physical validation.
Cancellation is cooperative at Newton-state boundaries, not within GMRES.
No CUDA claim is made for arithmetic transport, ROCm, other GPUs or large
grids. No physics or acceptance gate was changed.

The full regression run passed 1,222 tests with one skip and 11 warnings.
After two simulated device-failure cases were added during that run, the
current application test module passed all 22 tests separately. The existing
PyTorch non-writable-array warning remains. Ruff passes excluding the
pre-existing untracked `.kilo` tree; unrestricted Ruff reports its existing
E501.

### CUDA-assisted line application (2026-12-21)

The shared service and GUI now offer CPU (default), Auto and CUDA selection.
The existing line solver offloads only its float64 elasticity FFT to CUDA;
CPU Reynolds/JFO and load control exchange vectors with the GPU each coupling
iteration. Independent final flux, N/m load and direct elasticity audits
remain CPU-only. Explicit CUDA blocks on missing/incompatible hardware or
insufficient preflight memory; Auto warns and falls back before execution.
The guard estimates FFT workspace, not the complete working set. Runtime OOM
is reported as an error, not a numerically rejected root.

On Windows 11 / CPython 3.12.9, NVIDIA RTX A2000 Laptop GPU (4 GiB), driver
597.34, PyTorch 2.11.0+cu128 / CUDA 12.8, the 65-node 1,000 N/m case passed
the GUI, spawned CUDA worker, independent audit, journal and saved-result
reopening. Pressure, film and load matched a CPU run at the existing `2e-9`
relative criteria. An independently installed wheel in a new environment
outside the checkout also accepted this case: relative load error `8.64e-10`,
mass maximum `2.71e-11`, local/global balance `7.03e-11` / `8.82e-11`,
and direct elasticity discrepancy `2.42e-16`. The tested development-worktree
wheel SHA-256 was
`3d42da246d86acb0ba5b46174f6ddf99afeb41943ae8bb9863593d6604ce2dd7`.
This is one numerical case, not an operating envelope, physical validation,
or a speedup claim.

The final full suite passed 1,215 tests, with one skip and 11 warnings.
CPU/CUDA worker cancellation, fallback, incompatible builds, memory
preflight and simulated GPU allocation failure were also exercised.
`ruff check .` reports the existing E501 in the unrelated untracked `.kilo`
tree; excluding that tree passes.

GPU path inventory:

| Existing path | Scope and application status |
| --- | --- |
| Point signed full-film CUDA Newton | Mathematical verification path, not a cavitating application solver. |
| Point limited JFO hybrid CUDA/CPU SuperLU | Donor-only correction exposed through the shared application/GUI, with bounded evidence above. MC-limited research paths remain separate. |
| Line Picard with CUDA elasticity | Exposed in the shared application and GUI for the bounded case above; Reynolds, load control and audits remain on CPU. |
| Line hybrid CUDA JFO Newton/CPU SuperLU | Separate research solver, not the shared application path. |
| Finite-roller hybrid CUDA/CPU SuperLU | Separate research workflow, not exposed by the shared point/line application or GUI. |

### Classical line contact in the shared application (2026-12-21)

The GUI and spawned CPU worker now use the existing load-controlled 1-D
line EHL solver, with a separate typed SI case and N/m load. The point CLI
and version-1 point bundles remain unchanged. Version-2 line bundles retain
1-D SI fields, checksums, journal and source snapshot. Final line acceptance
also independently recomputes flux, line load and direct elasticity. A worker
terminated before its final summary is conservatively interrupted rather than
recovering an uncommitted line solution.

The 65-node case in [line_1000n_per_m.json](../cases/line_1000n_per_m.json)
passed GUI case loading, preflight, spawned NumPy worker, independent audit
and saved-bundle reopening on Windows 11 / CPython 3.12.9. Its audited line
load was 999.9999991 N/m, relative load error `8.64e-10`, maximum mass
residual `2.72e-11`, local/global balance `7.03e-11` / `8.83e-11`, and
direct elasticity relative discrepancy `1.52e-16`. The sampled minimum film
was 180.787 nm and maximum pressure 12.326 MPa. These are rounded results
from one discrete case, not an operating envelope or physical validation.
Cancellation is cooperative between coupling iterations, not inside a
Reynolds/property solve. Large grids can be expensive; GUI line inputs are
bounded to 4,097 nodes. GUI platform and exact-release-candidate CI for this
new path remain unqualified. No equations or solver tolerances were changed.
The focused point/line application, worker, results, GUI and solver regression
passed 85 tests; the final full suite passed 1,205 tests with one skip and
11 warnings. `ruff check .` reports the existing E501 in the unrelated,
untracked `.kilo` tree; `ruff check . --exclude .kilo` passes.

The circular point-contact validation phase is **frozen at a
preliminary-evidence level** as of 2026-11-19. This closes the bounded
donor/JFO numerical and Ciulli Figure 13 assessment, not design-grade physical
validation. Use this evidence as a regression baseline while moving forward
with the shared contact/geometry framework, line-contact verification mode,
crowned/profiled roller geometry and tilt. Reopen circular physical
validation only against the evidence gates at the end of
[VALIDATION_REPORT.md](VALIDATION_REPORT.md), not through automatic uniform
refinement or physical-parameter tuning.

### Historical release blockers (2026-12-18)

The user accepted the tested Windows evaluation GUI, including visualization
and live diagnostics. All seven release CI jobs passed for `399f433`, not
automatically for later commits. The limited preview remains blocked by
unresolved ownership/license questions, third-party and fixture distribution
rights, and exact-final-candidate checks at that date; see
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md).

The CPU GUI convergence view now records correction, GMRES, line-search and
sampled-memory events in a checksummed worker journal. Independent true GMRES
residuals are available only after each RHS solve; estimates have different
scaling. Journal replay is bounded in the GUI, and forced termination can lose
an incomplete last record. See [USER_GUIDE.md](USER_GUIDE.md) for limitations.
The 50 N, 33x33 automated GUI/worker and saved-history tests are a limited
local check, not large-grid overhead, desktop portability or physical-validation
evidence. On Windows 11 / Python 3.12.9, the focused diagnostics, worker,
results and Newton tests passed (77 tests); the full suite passed earlier in
the same development run (1,184 passed, one skipped), before final focused
journal-validation refinements. Instrumented and uninstrumented 50 N fields
were identical. Repository-wide Ruff reports an existing error in the
untracked `.kilo` directory; excluding that unrelated directory passes.

The optional PySide6 desktop GUI now exercises the shared circular CPU
point-contact workflow end to end on Windows 11 / CPython 3.12.9 with the
inexpensive 50 N, 33x33 case, including a clean non-editable GUI-extra wheel
install outside the checkout. The release workflow now has bounded Ubuntu
offscreen GUI/worker tests; this does not qualify a Linux desktop. It does not
complete R3: comparison, exports and the broader everyday-use workflow remain
open. V1 remains blocked by physical validation and the incomplete
application/data contract; see
[V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md).

### V1 readiness assessment

[V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md) assesses the solver at
`c2ede009726256a1454f42d48926443c5c8fa445`. V1 remains **blocked** by
circular numerical/physical evidence and the incomplete shared
application/data contract. The specified CPU release-CI matrix passed for
that historical assessment. Subsequent bounded line application evidence is
recorded above; it does not qualify the earlier release candidate. Roller
results remain separate research workflows.

The CPU backend smoke check and tracked point-case configuration parsing
passed. The 200 N `(ny,nx)=(33,49)` CPU CLI example accepted a root with
minimum/central film 104.878/436.669 nm and independent force 200 N. The default
finite-roller preflight reported a host-memory warning;
the other findings passed. A focused CPU suite covering the small standalone
point run and roller preflight, saved-state qualification and postprocessing
passed 20 tests. The saved 65x129 Hertz-seeded and parent-transfer roots were
independently re-audited and postprocessed; both retained valid provenance,
and physical validation remained `not_established`. No new large solve was
run. The assessment also corrects outdated line-EHL status, point-prototype
node/correction budgets, plot behavior and a machine-specific guide path.
Existing local ignored reports remain necessary to reproduce the roller
re-audit and are not portable release artifacts.

Full validation: `pytest -q` passed 1113 tests with one skip and three
PyTorch warnings. `ruff check .` reported the pre-existing E501 in the
untracked `.kilo` tree; `ruff check . --exclude .kilo` passed. No solver
physics or acceptance gates changed.

### Clean CPU wheel installation and report-only audit (2026-12-18)

The package metadata already separated CPU requirements (NumPy, SciPy,
Matplotlib and Plotly) from optional PyTorch under the `gpu` extra, and
declared Python `>=3.11`. A fresh CPython 3.12.9 environment revealed that
the report-only finite-roller qualification utility was only an
`examples/` checkout script and had no installed command. The implementation
now lives in `ehl_solver.finite_roller_qualification`; a compatibility wrapper
preserves the source example and tests, and `ehl-qualify-finite-roller` is a
packaged entry point. CPU physics and acceptance are unchanged.

A non-editable `ehl_solver-0.1.0-py3-none-any.whl` was built and installed
into a new Windows 11 / CPython 3.12.9 virtual environment outside the source
tree. Pip resolved NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and Plotly
7.2.0; PyTorch was absent. From a separate working directory:

- `ehl-check --backend numpy`, `ehl-run --help` and
  `ehl-qualify-finite-roller --help` passed.
- The tracked 50 N `(ny,nx)=(33,33)` JSON loaded as a `PointContactCase`.
- Installed `ehl-run` accepted the small 50 N root at 241.738 nm minimum
  and 484.818 nm central film; its independent numerical audit passed.
  The report correctly retained `physical_validation_complete=false`.
- Installed report-only audits of the saved 65x129 symmetric parent and
  +0.25 mrad child each returned
  `independently_requalified_accepted_root`, with passing CPU audits and
  provenance checks.
- `tests/test_packaging_metadata.py`, qualification and reporting tests
  passed 14 cases; this test asserts the Python floor, optional dependency
  boundary, entry-point targets and checkout wrapper.
- Full `pytest -q` passed 1116 tests with one skip and three PyTorch warnings.
  `ruff check . --exclude .kilo` passed; the unrestricted command still
  reports the unrelated pre-existing untracked `.kilo` E501.

Python 3.11/3.13, Linux, macOS, clean-machine installer distribution,
GPU-install compatibility, source-distribution build/install and release CI
were untested at that milestone. The source comparison/plotting example
remains checkout-only. See
[`INSTALLATION.md`](INSTALLATION.md) for the install steps and explicit
support evidence. No expensive finite-roller solve, physics/tolerance change,
or release tag was made.

### CPU release-validation workflow (2026-12-18)

Added `.github/workflows/cpu-release-validation.yml` for a clean-checkout
wheel/sdist build and artifact-content verification on Ubuntu, followed by
non-editable installs and CPU smoke checks outside the checkout on Windows
Python 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12. The installed checks cover
console commands, case loading, float64 Hertz initialization, optional-Torch
dependency separation and report-only CPU qualification using fixture files
extracted from the built sdist. Ruff and focused packaging/qualification tests
run in the build job; distributions and logs are retained as Actions
artifacts for 14 days. CUDA and large EHL solves are not part of this
workflow; each job is capped at 30 minutes.

On the development Windows CPython 3.12.9 environment, wheel and sdist builds,
artifact checks, and isolated external installs of both artifacts passed. Both
installed auditors requalified the packaged fixture with valid provenance;
CLI, CPU backend and lightweight case checks also passed. This local build
used the active worktree, not a clean checkout. The clean-runner results are
recorded in the hosted follow-up below.

The changed Python helpers pass Ruff and compile checks.
`ruff check . --exclude .kilo` passes locally; unrestricted `ruff check .`
still finds one E501 in the unrelated, untracked local `.kilo` tree. That tree
is not part of the clean GitHub checkout. Full local `pytest -q` passed 1117
tests with one skip and three existing PyTorch warnings.

**Hosted follow-up:** the first run exposed a test collection failure because
the `pytest` console script did not put the checkout root on `sys.path`; using
`python -m pytest` fixed it. Hosted run
[50246851746](https://github.com/jan87-code/ehl-python-solver/actions/runs/50246851746)
passed all six jobs: Ubuntu wheel/sdist build, artifact verification, Ruff and
10 focused tests, plus installed-artifact checks on Windows Python
3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12. Distribution and log artifacts
uploaded successfully. The qualified boundary is this CPU package smoke
matrix; GPU installation, a desktop installer and physical EHL validation
remain outside it.

## Shared point-contact application workflow

The orchestration for the existing CPU circular point-contact runner now lives
in `ehl_solver.application`, and `ehl-run` is a thin compatibility adapter
that preserves its existing arguments and helper exports. The service uses
the validated SI `PointContactCase`, existing FFT workspace guard,
accepted-seed re-audit, solver acceptance rules, independent CPU audit and
standard run-summary writer. It returns typed preflight, progress, result and
error data; iteration progress remains `running` and cannot imply an accepted
root. `schema_version=1` is currently present on the in-process preflight and
result models only, not the existing flat case JSON or saved-summary formats.

The accepted 50 N `(ny,nx)=(33,33)` case passes through this service to an
independently audited numerical result; this is numerical acceptance, not
physical validation. Focused tests also cover resource and output-directory
blockers, progress-callback errors, numerical rejection and the CLI failure
adapter. No EHL physics, numerical tolerance or acceptance gate changed, and
no large solve was launched.

`ehl_solver.application_worker.ApplicationWorker` now runs this same service
in a spawned process and returns typed progress, completion, cancellation,
interruption and error events. It cooperatively cancels before setup or at
the state-observer boundary between Newton iterations. If the worker does
not stop within the 30-second grace period, terminate and kill fallbacks each
have a bounded 3-second wait. GUI/event-loop clients use nonblocking
`request_cancel()` and continue polling; `cancel()` is the blocking equivalent.
Interrupted artifacts retain checkpoints but lose accepted-root hashes/audits;
an accepted summary is checksum-verified and independently CPU re-audited.
If the worker exits between saving the final solution archive and committing
its summary, recovery independently audits the archive before writing a
recovery checksum, and records missing history/postprocessing evidence.
Finalized cancelled/rejected summaries remain distinguishable if a terminal
event is lost. The legacy CLI remains synchronous and unchanged.

The worker's tested envelope is the inexpensive 50 N `(ny,nx)=(33,33)` CPU
case. Cancellation is not polled within an active Krylov solve. The focused
application/CLI/worker regression set passed 16 tests. Full `pytest -q`
passed 1132 tests with one skip and three existing PyTorch warnings;
`ruff check . --exclude .kilo` passed. Unrestricted `ruff check .` reports
the pre-existing E501 in the unrelated, untracked `.kilo` tree.

### Versioned point-contact result bundles

New circular point-contact application runs write `manifest.json` using
`ehl-solver.result-bundle` schema version 1. It records portable relative
artifact paths and SHA-256 hashes, artifact roles, case/grid metadata, SI
units, coordinate order and entrainment direction, source run status,
numerical acceptance, provenance and the selected accepted-state or
checkpoint archive. The manifest does not claim physical validation.

`ehl_solver.results.load_results()` is a read-only service. It validates the
manifest version and required metadata, inventory paths and hashes, case/grid
agreement, archive dimensions, float64 fields, units and coordinate ordering.
It returns saved pressure, film and coordinates as read-only arrays, along
with report metrics and derived minimum/central film, peak pressure,
pressure centroid, integrated force and axial load distribution. Loading
does not construct a solver or rerun an audit.

The classifications distinguish accepted numerical roots, rejected runs,
cancelled runs, interrupted runs and checkpoint-only incomplete states. A
legacy folder without a manifest is rejected by default; callers must opt in
with `compatibility="legacy"`. Legacy saved status is retained but its
classification and qualification remain `legacy_provenance_incomplete`;
historical checkpoint files with no digest are explicitly marked
`hash_not_recorded`. Existing finite-roller state-vector qualification
archives and engineering summaries remain separate and are not treated as
point-contact field bundles.

The focused application/worker/results regression set passed 26 tests,
including actual saved 50 N CPU runs and synthetic tampering, missing-field,
version, legacy and interruption fixtures. Full `pytest -q` passed 1142 tests
with one skip and three existing PyTorch warnings.
`ruff check . --exclude .kilo` passed; unrestricted `ruff check .` still
reports the unrelated untracked `.kilo` E501.

This milestone is qualified only for the inexpensive 50 N `(ny,nx)=(33,33)`
CPU application workflow and synthetic schema fixtures. Finite-roller
execution/results, GUI integration, migrations and the full R2 data contract
remain open, so V1 readiness remains blocked.

## Shared contact geometry and dry-contact foundation (2026-11-19)

The frozen circular EHL baseline is tagged
`circular-point-contact-frozen-2026-11-19` at commit
`c8b1577320c5473b61e4d1b500dcb1c0c959e2b2`. The circular geometry now enters
through the shared `h_geom(x,y)` interface, with bitwise geometry/film
regression tests. Geometry models also describe elliptical point contact,
classical line-contact curvature, and caller-supplied axial profile `g(y)`;
only circular point-contact geometry is part of the frozen EHL reference
case.

Geometry selection is centralized in a configuration factory for circular
point, elliptical point, classical infinite-line and finite profiled-roller
geometries. The roller uses a common axial `g(y)` protocol, including
cylindrical, parabolic, circular, capped generic logarithmic and bounded
tabulated profiles; arbitrary callable profile laws remain supported. Axial tilt is a separate
additive `y*tan(alpha)` component, and the sum can accept future time-varying
surface or roughness components. The geometry factory does not itself
implement a GUI/CLI solver dispatcher or transient EHL; the separately
implemented bounded stationary finite-roller solver is described below.

A separate dry elastic-contact foundation uses the verified zero-padded FFT
half-space operator and matches circular and elliptical Hertz references at
the recorded test resolutions. It remains a finite 2-D point-contact solver.
The portable test suite now collects without the POSIX `resource` module;
peak-RSS telemetry remains available through `getrusage` where supported and
is `null` where it is not.

### Finite profiled-roller dry-contact milestone (2026-11-20)

Five accepted line-contact fields and their metadata remain private numerical
evidence. Load, conservation, complementarity, elasticity and bulk-grid
contraction were audited; outlet and minimum film, spike width and exact
spike amplitude remain unresolved. The mixed literature-comparison examples
and data are excluded from the public-facing tree pending rights clearance.
See [PHYSICS.md](PHYSICS.md) and the
[source audit](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md). This is not
experimental validation.

The new bounded finite-roller dry mode uses the shared profile/tilt geometry,
the existing 2-D half-space FFT and force in N. The full axial cell span
equals the specified roller length; x-boundary contact is rejected. Built-in
cylindrical, parabolic, circular, capped generic logarithmic and bounded
tabulated profiles are documented in [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md).
The logarithmic cap is explicitly not a manufacturer formula.

For the reproducible 100 N, 1 mm long, parabolically crowned case, CUDA
17x17, 33x33 and 65x65 approach is `1811.132, 1807.218, 1803.707 nm`;
peak pressure is `958.19, 1246.95, 1685.32 MPa`. Force closure,
complementarity at the existing KKT tolerance, independently reconstructed
elasticity and symmetry pass; CPU/CUDA tilted pressure relative L2
difference is `7.65e-15`. A wider rolling-direction domain changes pressure
by `0.0173%` relative L2. The increasing end peak is explicitly unresolved,
not a validated edge-stress prediction.

At prescribed tilt `+/-0.003 rad`, reflected pressure fields agree to
`7.75e-15` relative L2 and moment reverses at `+/-0.028053 N m`; the
100 N load still closes. At positive tilt, `39.31% / 0%` of load falls in
the negative/positive outer 10% length bands and the footprint no longer
reaches the positive end. Edge fractions are grid-dependent. NumPy was
`0.836 s` versus CUDA `0.886 s` for this small tilted case. The parabolic
interior-contact limit agrees with elliptical Hertz to `0.0197%` in peak
and `0.0315%` in approach. Detailed audits, plots and limitations are in
[PHYSICS.md](PHYSICS.md).

The CUDA-enabled Windows full suite reported `1018 passed, 1 skipped` in
303.86 s, with three existing PyTorch warnings. After that run began, a
large-radius solved-pressure comparison was added to an existing test; the
updated finite-roller and geometry tests passed (`28 passed`). Unfiltered
`ruff check .` reports the unrelated untracked `.kilo` E501 described below;
`ruff check . --exclude .kilo` passes.

**Remaining beyond the qualified finite-roller half-space cases:** independently
assess finite-body end compliance and realistic end geometry before making
design-grade edge-load claims; establish grid/edge convergence for any local
stress target; and obtain relevant experimental pressure/film data for
physical validation. Prescribed-tilt roots alone do not solve moment
equilibrium; the later contact-moment milestone qualifies only its three
discrete targets and not the intermediate branch. The dry-contact study does
not validate transient, roughness, thermal or EHL behavior.

### Matched roller end-loading decision

The 54-case CUDA profile/grid/tilt comparison and independent CPU audits are
recorded in [PHYSICS.md](PHYSICS.md); crown definitions and the compliance
interface are in [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md). All noncylindrical
profiles match 125 nm end relief; the cylinder is the zero-relief control.
The hard logarithmic cap, C1 blend, and bounded tabulated reproduction are
generic, not manufacturer-specific.

For a transparent conservative screening gate, compare both successive grid
pairs, at zero and both prescribed tilts: approach change <=1%; footprint
area change <=5%; each fixed end-band load change <=1 N; centroid change
<=10 micrometres; moment change <=0.001 N m; each outermost axial row load
<1 N; and each load-bearing end feature has at least five cells in its
within-band half-peak span. These are engineering screening criteria for
this study, not established error bounds or universal acceptance standards.
Every field must also pass load, complementarity and elasticity audits.

**Gate: fails.** The smooth logarithmic profile has stable approach,
footprint, window loads and moment by those checks, but at the finest grid
the loaded end's single row carries 6.80 N under positive tilt, while the
half-peak feature has only one cell. The nodal peak rises about 41% on the
last refinement. At zero tilt each end row still carries 2.25 N. Neither
the smooth profile nor other matched profiles establishes adequately
resolved end loading. Hard log has the lowest 10% end load in this set,
but no profile can be declared generally best from an unresolved local peak
or one window. Similar peaks with a cylinder and C1 blend argue against the
hard-cap kink as the sole cause; truncation and grid resolution remain
implicated. Half-space end compliance is not independently validated.

The CUDA-enabled full test run reported `1024 passed, 1 skipped` with three
existing PyTorch warnings. The final focused finite-roller tests passed
(`19 passed`). Unfiltered `ruff check .` reports the unrelated pre-existing
untracked `.kilo` E501; `ruff check . --exclude .kilo` passes.

At that dry-contact stage, finite-roller EHL and moment equilibrium remained
deferred. Subsequent prescribed-tilt and contact-moment milestones are
recorded below; transient, roughness and thermal modeling remain deferred.
Before relying on half-space end loads for physical claims, compare with
finite-body/FE compliance.

### Bounded relief/tilt follow-up

The requested smooth-relief matrix now has a **conditional dry-contact
gate pass**, not a blanket validation for every tilt. At 0, 0.0001, 0.00025
rad, the smallest sampled relief passing the extended peak-trend check is
2000 nm. At 0.0005 rad the best two-grid candidate has a persistent
increasing end-window peak over four grids, so the gate is unresolved. At
0.001 and 0.003 rad no tested profile/zone/relief passes. These are sampled,
coarse-screened minima, not continuous thresholds or proof that every
unsampled profile fails.

At 0.00025 rad a parabolic 10%-length C1 end blend with 2000 nm end relief
passes the stated force, KKT, edge-clearance, end-load and stability
criteria on four axial grids. Its final clearances are 62.5/80.5
micrometres, with no load in either outer 2% band. The global peak remains
unresolved under the requested strict increasing-`p_max` rule. The explicit
peak-change and trend checks and all data are in
[PHYSICS.md](PHYSICS.md). A 1500 nm near-threshold profile and the best
2000 nm high-tilt profiles remain boundary-attached under refinement.

Relief scale controls the observed attachment transition; profile and
blend-zone shape still affect local pressure and acceptance. The 3 mrad
tilt creates a 1.5 micrometre centre-to-end gap difference, much larger
than the earlier 125 nm relief. Half-space elasticity is a viable
**conditional numerical starting point** for the detached low-tilt case,
but its finite-body accuracy, realistic geometry and experimental relevance
remain unproven. Do not start finite-roller EHL in this milestone; for
boundary-attached high-tilt cases, compare finite-body/FE compliance rather
than treating the half-space end peak as validated.

The CUDA-enabled full suite reported `1034 passed, 1 skipped` with three
existing PyTorch warnings; focused relief/tilt tests reported `10 passed`.
Unfiltered `ruff check .` still reports the unrelated untracked `.kilo`
E501; the repository check excluding `.kilo` passes.

The later bounded stationary finite-roller EHL starter below supersedes the
preceding "do not start" recommendation only for the specified 100 N,
2000 nm-relief, zero and +/-0.00025 rad cases; it does not close the
finite-body or experimental-validation limitations.

### Stationary isothermal finite-roller JFO/EHL starter (2026-11-20)

The starter reuses the established donor/JFO load Newton, Roelands viscosity,
Dowson-Higginson density, zero-padded half-space elasticity, hybrid CUDA
float64 operators and CPU SuperLU preconditioner. No solver physics changed.
Because no separate lubricant/speed was supplied, it uses the existing
`PointContactCase` values (`eta0=0.04 Pa s`, `rho0=850 kg/m^3`,
`Ue=2 m/s`, ambient viscosity slope `2.21e-8 Pa^-1`). It is isothermal.
The geometry is `Rx=10 mm`, `L=1 mm`, 100 N, 2,000 nm end relief with a
C1 parabolic blend over the outer 10% at each end (`Ry=62.5 mm`).

Cases A (`alpha=0`), B (`+0.00025 rad`) and its reflected
`-0.00025 rad` case were accepted on `(nx,ny)=65x129,129x257,193x385`.
One additional axial-only refinement to `193x513` was justified by the
boundary-adjacent pressure tail. At that grid:

- Case A: `h_c=488.078 nm`, `h_min=359.242 nm`,
  `p_max=786.030 MPa`; zero moment and symmetric fields.
- Cases B: `h_c=488.115 nm`, `h_min=343.973 nm`,
  `p_max=786.157 MPa`; `y` pressure centroids `-13.727/+13.727 um` and
  moments `-0.00137266/+0.00137266 N m` for positive/negative tilt.
- The positive-tilt global minimum is about `(x,y)=(29.26,-404.30) um`,
  95.70 um from the loaded physical end; the negative case reflects it.
  The pressure/film/theta mirror check passed to roundoff.
- The positive-tilt outer 2% band loads are `0.01758/0.01155 N`
  (negative/positive y ends); outermost pressure rows are zero, and
  endpoint film remains positive. `p>=1% p_max` support clears the loaded
  and unloaded ends by 7 and 11 axial cells. A sub-1% pressure tail persists
  on the nearest interior row but its pressure and integrated row load
  decrease under axial refinement.
- From 65x129 to 129x257, bulk pressure/film relative L2 changes contract
  from 6.67%/0.365% to 3.83%/0.182% on the next 193x385 refinement.
  Axial-only 193x385 to 193x513 changes are 0.249% in bulk pressure L2 and
  0.00116% in film L2; `h_c`, `h_min`, centroid and moment are stable.
- Worst final relative load error is below `3e-16`, local/global mass
  balance below `1e-13/2e-15`, complementarity below `7e-28`, and
  independent film reconstruction error below `3e-21 m`. CPU/CUDA residual
  parity is below `2e-15`; field errors are at roundoff.

**Starter-case gate: passes, with a sharp-feature limitation.** This is
numerical verification of the exact modeled low-tilt cases, not experimental
validation or a claim that half-space compliance is physically exact. The
downstream local pressure peak is only 0.56-0.83 x-cells wide and its
prominence increases under x refinement; it is unresolved and its amplitude
must not be treated as converged. The full tabulated audits and standardized
plots are in [PHYSICS.md](PHYSICS.md) and the ignored outputs
[`../results/finite_roller_ehl_debug_20261120_145111/`](../results/finite_roller_ehl_debug_20261120_145111/),
[`../results/finite_roller_ehl_eng_20261120_145218/`](../results/finite_roller_ehl_eng_20261120_145218/)
and
[`../results/finite_roller_ehl_axial_20261120_150009/`](../results/finite_roller_ehl_axial_20261120_150009/).

### Rolling-direction refinement and prescribed 0.5 mrad continuation

The bounded `Nx` refinement is complete at fixed `Ny=513` for the symmetric
and `+0.00025 rad` cases, through `193x513`, `385x513` and `769x513`. Bulk
pressure/film, `h_c`, `h_min`, outlet constriction and fixed-window integrated
spike pressure contract; 769 is the highest justified `Nx`. The pressure
spike remains unresolved at only 2.3-2.5 cells wide, so no additional
uniform x-refinement was run. See [PHYSICS.md](PHYSICS.md) for the numerical
sequence and exact fixed-window definition.

A direct `+0.0005 rad` solve made insufficient progress. Bounded
`0.00005 rad` continuation from the accepted `+0.00025 rad` root produced
accepted, CPU-audited and CUDA-parity-passing roots through `+0.0005 rad`;
the mirrored `-0.0005 rad` CPU audit confirms pressure/film/theta symmetry
and moment sign reversal. At 769x513, the positive case has
`h_c=476.465 nm`, `h_min=328.466 nm` 89.844 um inside the loaded end,
`p_max=845.517 MPa`, physical `Mx=+0.0027441 N m`, zero outermost-row load and
0.02220/0.00947 N in the negative/positive outer 2% bands. Its main
`1% p_max` pressure support clears the loaded/unloaded ends by 5/15 axial
cells, although a low-threshold sub-1% pressure tail is one cell from the
boundary. The result passes root, conservation, complementarity, elasticity,
parity, mirror and detachment checks on this grid.

### Axial qualification of prescribed +0.5 mrad (2026-11-20)

The accepted 769x513 positive-tilt state was transferred to 769x577
(443,713 physical nodes) with only `Ny` changed. The 100 N load, 2 um
parabolic crown, smooth outer-10% blend, +0.0005 rad tilt, half-space
elasticity, donor/JFO model, Roelands/Dowson-Higginson laws, domain,
boundaries and acceptance tolerances were preserved.

The qualification passes all specified engineering criteria for this
modeled half-space case:

- `h_c` changes by `0.0000560%` (476.464706 to 476.464973 nm);
  `h_min` by `0.006477%` (328.465748 to 328.487023 nm). The refined minimum
  is at `(30.307,-411.458) um`, 88.542 um (51 axial cells) inside the loaded
  end. Rolling-centreline minimum-film change is `0.000280 nm`.
- Bulk pressure relative L2/RMS change is `0.32584% / 0.982 MPa`;
  bulk-film change is `0.000673% / 0.02047 nm`. Pressure centroid changes
  by less than `0.0003 um`; `Mx` changes by `0.000595%`.
- The `1% p_max` pressure-support edge is 6/17 axial cells
  (10.417/29.514 um) from loaded/unloaded ends. The 1 kPa low-pressure tail
  remains within about one cell of the boundary, as in the source solution;
  no new axial boundary feature appears. Outermost-row load is zero.
  Negative/positive-y outer-2% loads are 0.022202/0.009473 N, totaling
  0.03167% of 100 N; outer-5% and outer-10% integrated loads remain small
  and stable.
- The fixed outlet window `[89.506,119.506] um` integrates to 5.359039 N
  at 769x513 and 5.358971 N at 769x577. The downstream pressure spike is
  still unresolved at about 2.037 x-cells; `p_max` moves from 845.517 to
  845.441 MPa, but nodal peak amplitude is deliberately not an axial
  qualification criterion. The outlet constriction is stable at 122.272 um
  and about 415.731 nm.
- Load closes to 100 N; local/global mass balance is
  `3.905e-11 / 9.718e-16`, complementarity `3.317e-22`, and independent CPU
  FFT-elasticity reconstruction error `2.12e-21 m`. CUDA/CPU residual and
  field parity pass. The mirrored negative-tilt CPU audit passes with
  pressure/film/theta reflection errors `4.23e-16 / 1.92e-14 / 0`,
  scalar-film relative difference `2.01e-15`, and exact moment sign reversal.

The 769x577 solve took 226.54 s end-to-end (221.53 s solver), with 4 Newton
corrections, 6 linear-model attempts, 233 GMRES iterations and maximum
recomputed true relative residual `3.532e-10`. CPU SuperLU setup/application
wall totals were 110.71/37.90 s; GMRES was 55.33 s; CUDA JVP/FFT and residual
were 10.58/1.41 s. Seed transfer, checkpointing, CPU audit, parity and
summary output took 1.84/1.08/0.75/1.41/2.31 s. Timings overlap; no matched
CPU-only wall-time measurement exists, so no end-to-end GPU speedup is
claimed. Full reports and fields are in the ignored
[`../results/finite_roller_ehl_axial_20261120_184013/`](../results/finite_roller_ehl_axial_20261120_184013/)
output.

**Provenance audit:** the accepted +0.5 mrad root was reached on 769x513
from the accepted +0.25 mrad root through five audited +0.05 mrad tilt steps,
then transferred to 769x577 for axial refinement. Saved checkpoint-000
states are reproduced exactly by the repository's seed-transfer helper,
including the failed direct +0.25-to-+0.50 mrad jump and the interrupted
reverse-seeded +0.25 mrad attempt. The successful path used sequential
accepted roots; failed intermediate attempts used different, now-identified
seeds (moment target solves from the zero-moment root or endpoint blend;
prescribed +0.25 mrad from the +0.50 endpoint). This establishes a useful
local initialization path, not intermediate-branch robustness. Exact parent
path/hash and execution commit are absent from old stage reports, and
active-set changes were reconstructed from checkpoints rather than logged.

**Same-tilt axial transfer tested; nonlinear solve deferred:** the accepted
+0.25 mrad 769x513 state was transferred to 769x577 with the existing
`transfer_finite_roller_seed` helper, preserving `Nx`, physical inputs and
tilt. The parent `accepted_state.npz` equals its final checkpoint 005; the
parent and transferred-state array hashes, execution commit
`32514ab90336d1cebd13c25d4d9965d382b4454c`, and full CPU audit are recorded
in [`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md). The transferred seed passes
field feasibility, force closure and independent film/elasticity consistency,
and improves initial mass residual L2 from `2.7186` to `0.14751` versus the
previous reverse-seeded checkpoint. Its JFO residual is nevertheless
nonzero (`1.954e-4` L2), and the independent final-root audit rejects it.
One bounded SuperLU probe at 257x193 used the saved transfer seed and measured
7.41M `L+U` nonzeros / 89.7 MB storage, with 0.171 GiB sampled working-set
growth during factorization. The 769x577 factors remain unmeasured; the
coarse `N^1.5` extrapolation is uncertain. Current physical/commit headroom
is below the conservative 42 GiB / 60 GiB planning targets, based on the
historical 26.6 GiB RSS / 49.7 GiB private peak, worst-case retained-history
copies and the factor-phase allowance. Do not launch the bounded solve yet.
The +0.25 mrad, 769x577 root remains unqualified, and no moment-control
evaluation is authorized.

### Reproducible finite-roller execution and saved-state qualification (2026-12-17)

The existing finite-roller runner already saved root/checkpoint fields,
solver histories, independent CPU audits, CUDA/CPU parity and standardized
plots/profiles. Its provenance did not identify the execution commit, exact
parent artifact hashes, transfer settings or continuation lineage. Checkpoint
archives also lacked an explicit non-root role, and there was no common
machine-readable qualification summary that could be regenerated from a
saved field.

Added versioned execution provenance and a stable engineering-summary schema
to new prescribed-tilt runs. Reports record the full case and solver
configuration, Git commit/worktree state, seed-transfer function/settings,
parent state and report hashes, and continuation lineage. New state archives
carry an explicit accepted-root, unaccepted-final-state or
intermediate-checkpoint role. Parent hash/status mismatches are rejected.
The report-only `examples/qualify_finite_roller_saved_state.py` independently
reconstructs the CPU qualification audit and validates new provenance without
running Newton or changing EHL physics. It is now also available as the
installed `ehl-qualify-finite-roller` entry point; packaging evidence is
recorded in the clean-install milestone above.

The existing accepted `+0.5 mrad`, 769x577 root passes the repeated CPU
audit, but its original report lacks commit, parent hashes and full case
configuration. It is therefore recorded as independently re-audited with
incomplete legacy provenance, not as fully reproducible. Focused tests and
the saved-root audit pass; the full suite reports 1096 passed and 1 skipped.
Ruff passes excluding the unrelated untracked `.kilo` tree; the full check
still reports its existing E501 there. No nonlinear solve was launched.
This milestone's reporting implementation is verified, while complete case
provenance remains unqualified until a root is generated from a clean
committed revision. Keep the +0.25 mrad 769x577 solve and intermediate
moment control deferred until the documented resource gate is met.

#### Clean-worktree end-to-end qualification (2026-12-17)

The smallest previously accepted starter, symmetric 100 N at 65x129, was
executed once from a clean detached worktree at
`d1735e5073975fa614177219e9181eaf86e5f0ab`, using the existing
`solve_case` prescribed-tilt runner, CUDA float64 operators and CPU SuperLU.
It took 10 Newton corrections and 20.88 s complete wall time. The unaccepted
Hertz seed has no parent or transfer; its canonical array SHA-256 is
`14bae091335d44ee9aa07528fca639cd29f02c12199bf9b74bea9b2d059ae4af`.
The accepted root's archive SHA-256 is
`c248537658fe00d2d56230359e66a35eb3b46da3400045bc7f51820d25d3fcb8`,
and its canonical array SHA-256 is
`ad67362dd15e5d1fe7e3af42e2e950cd1a76bb98c000641e20b0f41b31e27a7e`.
The complete command, configuration, artifact roles and provenance are in
the saved case report; no earlier results were modified.

The report-only CPU audit independently passes unchanged gates, including
force relative error `2.22e-16`, local/global mass balance
`1.56e-14 / 9.61e-16`, complementarity `3.00e-28`, and direct-convolution
film reconstruction error `9.74e-21 m`. The qualification report records
`independently_requalified_accepted_root`, clean execution and valid
provenance. `h_c`, `h_min` and `p_max` match the earlier 65x129 reported
values. This qualifies the Hertz-seeded prescribed-tilt execution/report
path, not a parent-transfer continuation execution or physical validation.
The existing synthetic lineage tests cover parent hashes and missing parent
hashes; no additional EHL continuation was run.

The tamper check revealed that a modified archive passed when supplied under
an alternate `--state` path. Qualification now checks an accepted archive
against the report's hashes regardless of path and requires a report state
artifact for provenance-bearing accepted roots. The modified archive is
rejected; the final Newton checkpoint remains explicitly non-root even when
its independent audit passes. The EHL equations and tolerances are unchanged.
The full suite passed (1097 passed, 1 skipped). Ruff passed excluding the
unrelated untracked `.kilo` tree; the full check still reports its existing
E501 there.
Evidence and reproducible commands are in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

#### Clean parent-transfer execution qualification (2026-12-17)

The qualified Hertz-seeded 65x129 symmetric root was reused as the parent
of one previously accepted same-grid `+0.25 mrad` prescribed-tilt case.
The child ran from clean execution commit
`1cf2135ff406dd40c12ed27944c19a1f25b52de6` and reached an accepted root in
seven corrections without changing numerical gates. Independent CPU audit
passed: force relative error `2.22e-16`, relative local/global mass balance
`2.49e-13 / 8.61e-16`, complementarity `4.97e-25`, and direct-convolution
film reconstruction error `9.32e-21 m`. The separately replayed transfer
exactly matches checkpoint 000. The qualification report records the full
parent archive, array and report hashes, transfer settings, execution commit
and replayed seed hash.

Parent-transfer qualification now checks transfer settings against the case
configurations, requires the audit source to match the recorded transfer
implementation hash, and replays each saved transfer before comparing the
seed hash. Focused tests cover tampered parent artifacts, incorrect transfer
settings and consistently modified seed/checkpoint hashes for same-grid,
mirror and grid-transfer cases. Replay is CPU-only but has grid-dependent
resource cost; use the matching source revision and preflight large grids.
The single small parent-transfer execution/reporting path is qualified, not
general continuation or physical validation. Do not launch the deferred
769x577 intermediate-tilt or moment-controlled solves.

Validation: the full suite passed `1099` tests with one skip; the focused
post-edit suite passed `22`. Full Ruff reported one pre-existing E501 in
the untracked local `.kilo` directory; Ruff excluding that directory passed.

#### Bounded stationary finite-roller preflight (2026-12-17)

Before prescribed-tilt solver allocation, the runner now records and prints
geometry/grid, nominal boundary, resource and numerical-envelope findings.
It reuses the Hertz/profile calculations and existing FFT/GMRES guards;
host free RAM is sampled using the shared OS helper. Only a configured
workspace guard violation blocks. The selected exact-case envelope, simple
8/4-cell and 25%-of-film-correlation screening rules and single-point
SuperLU extrapolation are not general convergence or memory guarantees.
The live preflight does not measure free commit or CUDA memory. It does not
weaken the existing 42 GiB physical/60 GiB commit planning floor for the
deferred 769x577, +0.25 mrad solve.

The saved accepted 65x129 symmetric and +0.25 mrad configurations passed
nominal-geometry, sampling and selected-case checks with a host-memory
warning; their saved roots were not rerun. The deferred grid reports the
correct existing workspace estimates but warns about both memory and the
unqualified root. Coarse synthetic cases exercise advisory geometry and
gradient warnings; tests exercise the hard guard and runner behavior.
Preflight is qualified only for the tested diagnostics/configurations and
does not establish physical validation. Details and command syntax:
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).
The full suite passed `1107` tests with one skip; Ruff excluding the
pre-existing untracked `.kilo` E501 passed.

#### Saved-root engineering postprocessing (2026-12-17)

The existing finite-roller metrics, independent CPU audit, provenance
qualification, standard field plots and centerline CSVs already covered
film/pressure extrema, force, moments, centroid and end-band loads. Added
explicit central-film coordinates, per-boundary pressure-support clearances
and axial pressure-integrated load CSVs and comparison plots. Summaries
explicitly distinguish numerical results from physical validation.
The new saved-root comparison accepts one to eight distinct reports,
re-audits each state without solving, retains incomplete-provenance status,
and refuses checkpoints or unaccepted roots and existing output directories.
The existing transfer implementation file remained byte-identical so the
qualified parent-transfer replay is not weakened.

The previously qualified zero and +0.25 mrad 65x129 roots both pass
independent CPU re-audit and provenance replay. Independent quadrature of
the saved fields reproduces line-load CSVs, force, moments, centroid,
extrema, end-band loads and 1%-peak clearance. An additional small legacy
root passes CPU audit but remains explicitly provenance-incomplete and exits
with status 2. Detailed values and
reproduction command: [`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).
This qualifies reporting only for the tested roots; pressure thresholds,
unresolved spikes, larger-grid resource use and physical validation remain
limitations. No nonlinear solve or acceptance-gate change was made.
The full suite passed `1112` tests with one skip; after a headless-plotting
adjustment the focused suite passed `23`. Ruff excluding the pre-existing
untracked `.kilo` E501 passed.

**Completed next milestone:** simultaneous force-and-contact-moment closure
at 769x577, using the existing donor/JFO model and hybrid CUDA/CPU backend.
The zero target and the positive/negative moments from the prescribed
`+/-0.0005 rad` roots all have accepted independent CPU-audited roots. The
positive root reproduces the prescribed-tilt baseline; the mirrored roots
reverse pressure centroid and physical contact moment, with scalar film
metrics unchanged. The exact moment scaling, acceptance tolerances, physical
metrics, parity and performance evidence are in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

**Qualification boundary:** moment-controlled equilibrium is qualified for
those three discrete targets only. The optional 50%-moment target was not
accepted: a feasible endpoint-field blend closed force and moment initially,
but relative local mass balance remained about `9.5e-2` after four accepted
corrections and complementarity worsened. Direct and one bounded target
continuation also stagnated. A follow-up reused the accepted endpoints and
attempted a 1.5625%-of-endpoint target (`4.2877e-5 N m`). Six damped
line-search updates reached `alpha=2.194 urad`, but moment closure remained
off by `30.82 uN m` and local mass balance deteriorated to `3.61e-5`
(required `1e-10`). Accurate Krylov residuals and the measured zero-root
Schur indicator do not point to a singular bordered system; the evidence
continues to implicate positivity/active-set globalization. A one-correction
replay from the saved zero-moment seed found three accurate recovery solves,
but 25 complementarity branches changed at the selected `0.0625` step. Its
aggregate merit fell while nonlinear mass-residual L2 rose from `1.27e-11` to
`1.40e-4`; the frozen JVP predicted a mass response near `1e-11`. The
CPU/GPU residual/JVP parity remained within `8.6e-15`/`8.6e-17`. Thus the
current merit permits scalar moment improvement to mask nonlinear local-mass
deterioration during branch changes. The independent CPU relative local-mass
audit was `1.89e-7` at the smallest tested fraction (`0.0078125`) and
`1.24e-5` at the selected `0.0625` step, against the unchanged `1e-10` gate;
no smaller fraction was evaluated. No filter had yet been tested at that
stage. No intermediate root was accepted, no lower target was attempted, and
the partial run was preserved
under ignored results. Treat the response as discrete endpoint qualification
only; do not infer a continuous branch or implement external angular
stiffness yet. An opt-in mass-filter line search has since been tested while
retaining Armijo as the default. On replay it reduced local mass balance from
`1.238e-5` for the old `0.0625` step to `9.636e-9` at step `0.00176644`, with
only small moment progress. A bounded four-correction solve from the accepted
zero root did not qualify: local balance reached its `1e-8` intermediate cap,
step lengths shrank to about `8e-5`, and normalized moment residual remained
`-8.50665e-4` (required `2e-7`). Force, global balance, complementarity and
film remained acceptable, but local mass and moment gates failed. The filter
does not supply a useful equilibrium path; establish a mass-preserving,
useful descent or globalization method before further continuation or
structural coupling.
Detailed trial, boundary-localization, and JVP diagnostics are in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md) and
[`PHYSICS.md`](PHYSICS.md). The unresolved rolling-direction pressure spike
remains separate from this gate.

**JVP diagnosis update:** finite-difference sweeps on saved 769x577 states
show that the CPU directional derivative, guide-frozen matrix-free product
and CUDA JVP agree locally by residual block. The JFO secant differs from
the base derivative only while a finite step crosses complementarity
branches; it matches once the active branch is unchanged. The mass
discrepancy decreases with step size and is not concentrated near those
switches, so an incorrect JVP or a semismooth-row correction is not
demonstrated. The latest saved Newton direction worsens mass at its accepted
step but reduces both mass and moment residual blocks at one-quarter step.
This is not an accepted root and does not qualify repeated damping or a
continuous branch. Keep the intermediate target unqualified. The later
scale-aware filter follow-up below supersedes the hold on one bounded solve,
but does not alter this qualification boundary.

**Scale-aware filter follow-up:** a bounded progress refinement on the saved
checkpoint-005 correction selected a step 31% larger than the legacy
`mass_filter` step while improving local/global mass and moment residuals
together; it changed no JFO branches and remained field-feasible. One
four-correction-capped solve was then attempted from the accepted zero-moment
root with the hybrid CUDA/CPU path. It accepted only one tiny step
(`alpha=0.00184675`), then exhausted bounded recovery. The best state had
relative local/global mass balance `9.64e-9 / 8.07e-12`, force error
`2.22e-16`, complementarity `4.79e-27`, minimum film `351.877 nm`, and
normalized moment residual `-8.5603e-4`. Local mass missed `1e-10` by about
96x and moment missed `2e-7` by about 4,280x; moment error improved only
0.18%. No accepted root or independent final elasticity audit resulted.
Therefore the filter's improvement is limited to the saved local replay and
does not qualify the intermediate branch. Stop continuation and structural
coupling. A different Newton direction or a bounded trust-region method is
now justified for a future investigation; further damping is not. Detailed
trial data and limitations are in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

**Projected trust-region follow-up:** the next bounded experiment used the
existing JVP in a scaled four-block projected Gauss-Newton trust region
(pressure, content, `h0/Href`, and scaled tilt). It replayed the saved
checkpoint-005 correction and compared against Armijo and
`mass_filter_progress`; it did not rerun Newton/Krylov. Five radius trials
produced no acceptable correction. The smallest candidate had positive
weighted model reduction ratio (`0.384`) and improved normalized moment
error by 3.18%, but relative local mass worsened 1.41%, global balance rose
from `2.74e-8` to `2.05e-6`, and JFO complementarity worsened 6.58%, beyond
the allowance. Its mass-residual L2 was `3.86e-4` versus the model prediction
`3.65e-4`; two support cells changed with no complementarity branch changes.
The trial took `12.05 s` locally, including four block JVPs and actual
residual/audit evaluations. Per-method timings are not equal-work benchmarks:
Armijo does not audit every feasible trial. The saved-state gate failed, so the
conditional nonlinear solve was not launched; no hybrid CUDA/SuperLU run,
continuation, or gate relaxation was made. Armijo remains default and this
experimental globalization remains opt-in.

This does not prove a specific alternative formulation, but it shows neither
further scalar damping nor this block trust model resolves the nonlinear
mass/pressure-support response. Keep intermediate moments unqualified and
investigate that residual/support coupling before another solver attempt.

**Nested prescribed-tilt moment follow-up:** reused the accepted 769x577
zero and `+0.5 mrad` roots and independently recomputed
`Mx=1.73e-18 / 0.0027441305566574 N m`. One force-controlled
`+0.25 mrad` inner solve, seeded from the accepted positive endpoint, was
started for the 50%-moment target. The user stopped it for low system-memory
headroom after about 91 minutes, 14 accepted Newton corrections and
`checkpoint_014`; its next correction had reached a `9.89e-14` Krylov true
relative residual and was in line search. The final force/mass/JFO/film/
elasticity root acceptance checks and final independent CPU audit were not
completed, so there is no accepted interior `Mx(alpha)` sample and no Brent
solve. Never use these checkpoints as moment-function values. The run is
inconclusive about whether the prescribed-
tilt inner solver can converge; it was stopped for resources, not numerical
failure. At the last resource snapshot the process used about 26.6 GB resident
and 49.7 GB private memory, with 4.6 GB system RAM free. A separate CPU
preflight confirms checkpoint 014 is finite and field-feasible as an initial
guess, but it is not an exact solver-session resume and is far from accepted:
local mass error is `1.60e-1`, maximum complementarity is `5.99e-2`, and the
14 accepted corrections reduced aggregate residual L2 by only 26.2% while
local mass worsened. The restart-60 GMRES basis is `410.5 MiB`, the retained
history vector/mask payload is about `1.03 GB`, and SuperLU factor memory was
not measured; a later idle snapshot had only 3.9 GB more free RAM than the
observed process RSS. Do not resume yet. Before reconsidering, instrument
sparse factor fill and peak RSS and reduce retained history copies without
losing scalar failure diagnostics. Preserve only the accepted zero and
endpoint roots as qualified; any future retry must use the same equations
and full independent gates, and no checkpoint may be used as a
moment-function value. Detailed restart, convergence and memory evidence:
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

**Endpoint-interpolated seed assessment:** an affine midpoint of the accepted
zero and `+0.5 mrad` roots was evaluated at prescribed `+0.25 mrad`. The
interpolated `P`, `D=1-theta`, `h0`, and tilt were used to form the state;
film and elasticity were reconstructed consistently. The seed is field
feasible, closes 100 N, and its independent elasticity error is
`2.12e-21 m`. However, scaled mass residual L2 is `1.886` (versus `0.939`
for the zero-root seed), relative local mass error is `9.95e-2` (versus
`1.32e-2`), and maximum complementarity is `5.96e-5` (versus `4.64e-27`).
It improves checkpoint 014's local mass and complementarity but not enough
to qualify as a materially better starting point than the zero-root seed.
Therefore the conditional prescribed-tilt solve was not launched; no new
SuperLU/RSS measurement or accepted intermediate root is available. Keep
nested moment control blocked until an intermediate prescribed-tilt root
passes every existing gate. Reproduce the comparison with
[`../examples/analyze_finite_roller_endpoint_interpolation.py`](../examples/analyze_finite_roller_endpoint_interpolation.py);
full metrics are in [`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

**Saved-state residual-map diagnosis:** the CPU-only analyzer
[`../examples/analyze_finite_roller_residual_maps.py`](../examples/analyze_finite_roller_residual_maps.py)
reconstructed mass/JFO residual fields for 62 saved states; no nonlinear
solve or new moment evaluation was performed. Accepted zero and +/-0.5 mrad
endpoint histories reduce mass residual L2 by about 9-10 orders of magnitude,
unlike the failed intermediate paths. On the 1.5625%-target solve, total
residual L2 decreases only 13% over six accepted corrections while mass L2
grows from `1.27e-11` to `4.21e-4`; at the final checkpoint an inferred
68.2% of total residual energy remains in the scalar moment-row remainder.
This remainder is derived from the archived total norm and reconstructed
mass/JFO/force blocks, not from evaluating checkpoint moments.

The spatial maps do not support a universal moving-front explanation.
In the failed simultaneous-target state, mass-error energy is negligible
within four cells of pressure-support/cavitation interfaces, although JFO
error is concentrated at the cavitation interface. In the interrupted
`+0.25 mrad` prescribed-tilt trajectory, mass and JFO errors instead remain
large in the loaded interior as accepted steps shrink to `0.0012`-`0.0036`;
the largest JFO defect is near 285 MPa and lies about 31 cells from the
cavitation interface. The evidence supports a mass/JFO nonlinear-progress
blocker, with scalar moment merit obscuring field residuals in simultaneous
solves, but does not establish one cause across all paths or justify a
specific solver change. Keep the intermediate moment and nested-tilt roots
unqualified; do not start another nonlinear solve or alter the equations,
physics, tolerances, or gates on this evidence alone. Full spatial,
boundary-band, and history comparisons are in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md).

**Finite-body reference milestone:** a bounded CPU 3-D sparse tetrahedral
operator and frozen-pressure comparison have now been implemented for the
100 N, `+0.5 mrad` roller case. The assumed solid-cylinder model, conservative
pressure mapping, force/reaction and free-residual checks, mesh sensitivity,
half-space comparison and matrix-free delta-range probe are documented in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md) and
[`PHYSICS.md`](PHYSICS.md). The modeled combined displacement differs from
half-space by about 46-54% on the tested fields; radial refinement of the
17x17 accepted-pressure case changes by 0.0275% from 10 to 12 layers.

**Qualification boundary:** this does not establish actual finite-body
compliance. Separate material constants, the roller/shaft construction and
bearing/support constraints are unavailable; `nu=0.30` and a perfectly bonded
rigid centerline are explicit surrogates. A bounded opposing-pressure model
now closes force and moment with six rigid-mode pins. For the tested fields,
removing a best-fit displacement plane reduces the rigid-support ~49-53%
relative-L2 discrepancy to 4.9-8.9% (an 83-90% reduction in relative-L2
magnitude, not an additive decomposition); aligned rigid-versus-balanced
shape changes are below 0.05%. The near-end balanced case changes 1.55% from
medium to fine and remains the least converged. These results separate
datum/support effects numerically but do not validate actual finite-body
compliance. No independent displacement benchmark exists, and the
frozen-pressure film adjustment was not re-solved for force, Reynolds or JFO
closure. A rank-16 matrix-free range probe still has 42% mean / 85% maximum
held-out error, so there is no evidence for a useful low-rank
`Delta_C_finite`. Do not couple the reference to production EHL or change
accepted baselines.

**Next justified physical work:** obtain actual roller, shaft and bearing
geometry/material data, including the supported contact region and load path.
Replace the optimized broad-wrap pressure surrogate with that measured or
specified support condition and independently verify displacement before
considering `C_total=C_halfspace+Delta_C_finite`. Preserve the production
half-space backend until this gate passes. External angular-stiffness coupling
remains deferred: the intermediate moment branch is still unaccepted, and
structural stiffness/rest-angle data are not specified. The next solver
investigation should target feasible pressure active-set/globalization
behavior and preserve the strict local-mass gate; do not use unaccepted
iterates as continuation seeds.

The compliance interface supports dense `MatrixCompliance` for small validated
operators (capped at 1024 pressure cells), and matrix-free `RankOneCompliance`
updates to any `ContactCompliance` reference. The synthetic axial-end probe
now uses this matrix-free form with the FFT half-space reference. Its bounded
dry-contact campaign covers frozen `0, +/-0.5 mrad` geometries on 33x65 and
65x129 grids (8,385 cells at the larger grid), with 18 accepted roots. The
largest relative load error is `2.84e-15`, largest KKT residual is
`1.999e-6` against `2e-6`, and mirrored pressure fields agree below
`1.53e-14` relative L2. At 65x129 and +0.5 mrad, arbitrary 10%/50% updates
change the dry pressure by `2.17%/5.94%` relative L2 and contact moment by
`-1.03%/-3.46%`. This tests scalable operator plumbing and dry-contact
sensitivity only; it is not finite-body evidence or an EHL comparison. Full
results and reproduction command are in [CONTACT_GEOMETRY.md](CONTACT_GEOMETRY.md).

The synthetic update remains only a dry-contact software sensitivity probe;
it is not an FE approximation. A conditional FE reference now exists, but it
has not passed independent displacement validation and does not represent
documented shaft/bearing hardware. Do not infer actual finite-body physics or
alter frozen EHL baselines from either the synthetic sensitivity study or the
current assumed-support FE comparison. See the finite-body qualification
boundary above.

The distinct dry classical line-contact mode is implemented and verified: it
uses a 1-D cell-integrated logarithmic plane-strain operator, explicit N/m
line-load conventions, and Hertz pressure/width/approach references. The
33x33, 65x65 and 129x129 study contracts pressure-profile, sampled half-width,
peak-pressure and approach errors; direct influence quadrature and
NumPy/Torch CPU/CUDA parity pass.

A separate prescribed-film 1-D line-contact JFO prototype now uses
per-unit-width Reynolds flux, zero pressure at both x boundaries, prescribed
west inlet content, east outflow and a sparse pressure/content active set.
On the converging-diverging wedge, its 21/41/81-node pressure integrals are
`3.23123e-4`, `3.34919e-4` and `3.35950e-4`; the independent 41-node
full-film matrix comparison passes, as do recomputed local mass and boundary
flux audits and a dimensional N/m pressure-integral audit. This remains a
prescribed-film flow reference and remains independently tested.

The bounded stationary isothermal line-contact EHL/JFO path is now
implemented in `src/ehl_solver/line_ehl.py`. It couples that conservative
1-D JFO flow to the verified plane-strain logarithmic FFT operator using
`h=h0+h_geom+w`, pressure-dependent properties from the existing
`IsothermalFluid`, compliance continuation, and a bracketed target
`line_load_n_m` [N/m] root. Its configuration rejects point-contact total
loads [N]. The pressure/content active set and final original-SI flux audit
remain CPU references; the available CUDA path accelerates the 1-D elasticity
FFT and has an independent NumPy/direct-convolution audit.

The reproducible fixed-domain refinement runner is
`examples/run_line_ehl_refinement.py`; it defaults to the verified CUDA
elasticity path and prints per-grid load, mass, film, pressure, constriction,
spike, correlation and direct-elasticity diagnostics. The accepted
2026-11-19 sequence used `W_line=1000 N/m`, `Rx=10 mm`, `E*=113 GPa`,
`eta0=0.04 Pa s`, `rho0=850 kg/m^3`, `alpha=2.21e-8 Pa^-1`, `Ue=0.1 m/s`,
and the existing Roelands/Dowson-Higginson laws on a fixed `+/-20b` domain.
Analytical Hertz references are `b=10.61490 um`, `p0=59.97418 MPa`;
the domain is `+/-212.298 um`. Each listed solve used the CUDA elasticity
backend and retained CPU SI-mass-flux and direct-elasticity audits.

| Nodes | h_c (nm) | h_min (nm) | p_max (MPa, x um) | Outlet constriction (nm, x um) | Spike location/width/integral | Relative load error |
|---:|---:|---:|---:|---:|---|---:|
| 257 | 182.5130 | 182.3777 | 12.25543, -26.5372 | 183.6194, 6.6343 | legacy search only | 1.02e-8 |
| 513 | 182.5804 | 182.4452 | 12.25343, -27.3665 | 183.3072, 5.8050 | legacy search only | 9.92e-9 |
| 1025 | 182.5973 | 182.4621 | 12.25421, -26.9519 | 183.1603, 5.3904 | legacy search only | 1.76e-8 |
| 2049 | 182.6029 | 182.4676 | 12.25398, -26.9519 | 183.1659, 5.3904 | legacy search only | 1.10e-8 |
| 4097 | 182.6039 | 182.4687 | 12.25395, -26.9519 | 183.1669, 5.3904 | none at corrected search | 1.10e-8 |

Over the full sequence, `h_c` and `h_min` change by about `0.091 nm`
(`0.050%`); the final 2049-to-4097 change is `0.00106 nm` (`0.00058%`).
The finest-grid `h_min` is at `x=1.6586 um`. Interpolated pairwise relative
L2 changes over `|x|<=5b` contract for pressure/film as follows:
257-to-513 `1.80e-4 / 2.89e-4`, 513-to-1025 `4.51e-5 / 7.25e-5`,
1025-to-2049 `2.19e-5 / 2.38e-5`, and 2049-to-4097
`2.83e-6 / 4.55e-6`. These are measured grid sensitivities, not
Richardson/GCI error estimates. `p_max` varies by less than `0.017%` across
the sequence, but its non-monotone behavior is not used as a validation
surrogate. The outlet-constriction location stabilizes at about `5.390 um`
from 1025 nodes, while its coarser value shifts by about `1.24 um`.

The original spike detector searched only at `x>b`, so the 257–2049 entries
above are legacy results and cannot support an absence or convergence claim.
The detector now searches at `x>=0.5b`, including possible features inside
the Hertz contact. Reanalysis of the accepted 4097-node field still found
no local maximum meeting the 0.1%-of-global-peak prominence threshold.
Petrusevich location, width, and integrated pressure remain unresolved, not
converged-to-zero; the coarser fields have not yet been reanalyzed with the
corrected search. The
minimum-film proximity correlation gives `105.40 nm`, versus the computed
`182.47 nm`; this is only a scale comparison because its fluid law and
assumptions are not a matched independent benchmark. The solve closes load
to at most `1.76e-8` relative error; maximum normalized mass residual is
`3.46e-11`, local/global flux-balance errors are below `1e-10`, complementarity
is zero, and direct-vs-FFT displacement discrepancies are below `7.3e-16`
relative. Per-grid CUDA solve times ranged from 54 to 430 seconds, with
189-199 accepted coupling iterations. These results verify the coupled
numerical equations and audits for this case, not its physical accuracy.

The accepted 4097-node root has `M=0.23518` and `L=6.85088`, versus the
independent Venner and ten Napel (1990) reference case at `M=20,L=10`.
Accordingly, its `p_max=12.254 MPa` (`0.2043 p_H`) and upstream location
`x/b=-2.539` do not by themselves indicate a scaling error: a lower-M case
can have a broader, lower pressure distribution while closing the same
integrated load. Its `h_c=182.604 nm` and `h_min=182.469 nm` differ by
`0.135 nm` (`0.074%`); the outlet-window minimum is `183.167 nm` at
`x/b=0.5078` and is a regional minimum, not a local constriction detector.
This physical interpretation remains a hypothesis until supported by a
matched pressure/film benchmark.

A literature-motivated line-contact case was computed on five grids.
The saved roots and independent CPU audits are project-generated numerical
results; they do not establish experimental physical validation. The sharp
outlet spike remains grid-sensitive. Publication-derived digitizations,
comparison tables and mixed examples are excluded pending rights clearance.
The citation and preservation details are recorded in `docs/PHYSICS.md` and
`docs/SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md`.

At 513 nodes, an independent NumPy-vs-CUDA prescribed-offset correction
differs by `2.72e-14` relative in pressure, `1.74e-16` in film, and
`1.33e-15` in calculated line load. CUDA took `9.84 s` versus `10.69 s` for
NumPy (`1.09x` speedup) in this run. The sparse JFO system remains CPU-based,
so no material GPU speedup is assumed beyond this measured case.

The accepted line-contact fields remain private numerical regression
evidence; they are not a portable public fixture. This is not design-grade
or experimental validation: outlet/minimum film and sharp spike metrics
remain unresolved. Finite profiled-roller dry-contact development is documented
above; additional verification remains before coupled roller EHL. Do not
infer crowned-roller, tilt, transient or thermal performance from this mode.
Further local-resolution work is conditional on requiring sharp-feature
outputs; do not start another uniform solve automatically.

For this five-grid analysis, the final CUDA-enabled Windows full suite
reported `1000 passed, 1 skipped` in 224.18 s with three non-failing PyTorch
warnings. An earlier CPU-environment full run had one timing-sensitive
heartbeat test failure; that test passed on immediate rerun and in both
CUDA-enabled full suite runs.
`ruff check .` still reports the unrelated untracked `.kilo` E501 described
below; `ruff check . --exclude .kilo` passes.

Verification for this milestone: on Windows, `pytest -q` completed with
`995 passed, 1 skipped` in 301.34 s, with three non-failing PyTorch sparse
tensor warnings. `ruff check . --exclude .kilo` passed.
Unfiltered `ruff check .` reports one pre-existing E501 in the unrelated,
untracked `.kilo/skills/jupyter-notebook/scripts/new_notebook.py`; that local
tooling file is not part of this milestone.

The preserved 1025x1025 checkpoint 6 itself is accepted: its SHA-256 matches
the retry-3 state byte-for-byte, and the retry-3 runner independently
re-audited it before returning `accepted_numerical_root`. Zero additional
Newton corrections were needed because checkpoint 6 already contained the
accepted full step from Newton iteration 5; its initial audit met the original
mass/force/feasibility gates and its final independent elasticity audit
passed. This re-audit is not a new nonlinear solve.

The accepted donor/JFO roots on 65x65 through 1025x1025 now provide a
five-level fixed-domain sequence. The 513-to-1025 changes are `-0.971%` in
`h_c`, `-0.799%` in `h_min`, `2.678%` relative L2 in main-contact pressure,
and `0.883%` relative L2 in main-contact film. Midplane film RMS differences
and a fixed physical outlet-corridor pressure integral also contract at the
last refinement. Earlier scalar changes are not consistently monotone, so
these are observed grid sensitivities, not Richardson/GCI estimates or
formal continuum uncertainty. The local pressure maximum rises from
`739.669 MPa` at 257x257 to `896.066 MPa` at 1025x1025, and the connected
Petrusevich-type feature remains represented by fewer than three cells in
parts of its tracked locus. Keep `p_max` and feature width as unresolved
sharp-feature diagnostics; do not launch another automatic uniform mesh.
The reproducible saved-field analysis and figures are documented at the end
of [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

The region-resolved Figure 13 follow-up (2026-11-18) finds 1025-grid
longitudinal-bulk RMSE/bias/max deviation of `4.05/+0.23/7.50 nm` and
transverse-bulk values of `13.70/+11.24/22.30 nm`. Central film is
`461.13 nm`, `+1.13 nm` from the digitized `460 +/- 20 nm`. The longitudinal
outlet region remains discrepant (RMSE `92.45 nm`), and the transverse side
constrictions only partially lie within digitization estimates (RMSE
`35.81 nm`, 5/8 points within their per-point bars). The 513-to-1025
profile changes at measured points are below digitization RMS in all four
regions, but neither this nor the broader five-grid sequence supplies formal
continuum uncertainty. The global `h_min` is not directly sampled by either
Figure 13 midplane cut, and pressure has no Figure 13 comparison. Use `h_c`
and longitudinal bulk film only for preliminary screening under declared
inputs; do not claim design-grade physical validation. Do not start a
uniform 2049x2049 solve. If sharp-feature outputs are required, define a
separate targeted-resolution study. The final regional figures and tables are
listed in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

Final classification: equation closure and saved-root audits are verified;
`h_c` and longitudinal bulk film are strongly supported by Ciulli Figure 13
within the available read-off estimate; transverse bulk film is reasonable in
aggregate but positively biased; the longitudinal outlet is not validated;
transverse side constrictions are only partially supported; global `h_min`,
pressure peaks, Petrusevich width and local outlet pressure remain unresolved.
The approximately 10 nm uncorrected optical effect can alter the
transverse-bulk bias and marginal side-point coverage, but not the strong
longitudinal-bulk/central agreement or the large outlet discrepancy. Keep
grid, digitization/optical, constitutive-input and donor-versus-near-MC
sensitivities separate; no combined uncertainty is claimed.

MC continuation is stopped. The highest accepted blended diagnostic remains
`tau=0.999359130859375`; the one authorized smaller target
`tau=0.9994659423828125` was rejected by the existing stagnation gate. No
further target was started. Use donor/JFO as the current production
formulation; the accepted blended root is transport-discretization
sensitivity evidence, not an exact MC result. Exact `tau=1` remains
experimental and unresolved. Preserve the existing heartbeats, retries,
equations, tolerances and acceptance gates; do not resume MC continuation
without a separately approved numerical strategy. See
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) for the accepted hash, failure
diagnostics and same-grid transport comparison.

A separate bounded 513x513 rejected-state correction profile accounted for
99.89% of 431.126 s: GMRES occupied 264.635 s inclusive, with JVP the largest
exclusive phase at 173.856 s. Eight recovery models caused repeated linear
solves; the old per-model counters had obscured their accumulated cost. The
GMRES estimate jump crossed different right-hand sides and was displayed with
a stale true residual; it is not itself evidence of a Krylov failure. CPU
heartbeats now identify each right-hand side and distinguish current, stale
and not-yet-computed true residuals. The callback estimate is explicitly
identified as a left-preconditioned norm divided by the unpreconditioned RHS
norm. A bounded optimization reuses the already computed donor-direction
flux only within blended JVP evaluations for `0 < tau < 1`; tau=0 retains its
original path, tau=1 is unchanged, and no flux is cached across directions.
JVP parity was exact on saved continuation states. On the same saved rejected
state at tau `0.99951171875`, the one-correction profile fell from 431.126 s
to 382.252 s (48.874 s, 11.3%); measured JVP time fell from 173.856 s to
133.528 s (23.2%). This is a bounded performance result, not a converged
continuation stage or an exact-MC result. See
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) for the full breakdown and limits.

The requested post-processing diagnosis is complete: transverse symmetry is
preserved to roundoff, common-grid sampling can miss the narrow peak, but
fixed-neighborhood pressure averages/integrals and the peak on a nested
513-grid still change. A smooth full-film flux test confirms the expected
first-order donor-advection and second-order pressure-diffusion behavior; an
independent smooth elasticity test converges at nearly second order. Neither
test identifies a discrete defect or establishes a continuous physical ridge.
Two accepted 513x513 solves, seeded by direct prolongation from the accepted
129x129 and 257x257 roots, now converge to the same nodal fields within
floating-point roundoff. Their pressure relative-L2 difference is
`6.36e-15`; their pressure maxima, fixed-neighborhood means/integrals, film
scalars and active/cavitation endpoint states agree. The ridge forms and moves
during Newton correction in both paths, so the 129-to-513 result makes seed
dependence less likely for these initializations, not impossible in general.
This closes the planned seed-path discriminator; it does not demonstrate mesh
convergence or resolve the ridge. The targeted full-film-core pressure/flux
stencil review is complete using the saved 65x65 through 513x513 diagnostics:
the sampled core remains fully flooded, donor selection stays westward, and
there is no clipping, limiter, or unexpected branch switch. The production
flux agrees with its expected first-order donor-advection / second-order
pressure-diffusion orders; no implementation defect was found to block
refinement. The donor scheme's expected low-order error and the grid-sensitive
ridge still preclude a convergence claim. Retain the elastic-operator audit as
supporting evidence rather than treating it as proof against a coupled
elasticity effect. See the run and its compact comparison metadata in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) and
[`cases/ciulli_513_seed_sensitivity_summary.json`](../cases/ciulli_513_seed_sensitivity_summary.json).
The separate 50 N endpoints through 223x223 and their directional probes
remain sensitivity evidence, not a pressure-mesh or physical-accuracy pass.
See [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md) for those measurements and
caveats.

Use the strict three-level evidence hierarchy in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md): **Level 1, equation closure**
(independent load/Reynolds/mass/JFO/film-coupling/nonlinear audits);
**Level 2, numerical convergence** (fixed-domain mesh refinement separately
from fixed-spacing domain expansion); and **Level 3, experimental validation**
(comparison against independent measurements only after Levels 1 and 2 for
the same case/model). Successful closure is not evidence of resolved film
heights or experimental validity. The numerical report also defines a
three-region pressure comparison and an independent outlet-spike diagnostic;
do not include an unresolved, shifting spike in a global pointwise L2 penalty.

Three experimental-paper candidates have now been recorded in
[EXPERIMENTAL_VALIDATION.md](EXPERIMENTAL_VALIDATION.md) and
[`cases/experimental_validation_candidates.json`](../cases/experimental_validation_candidates.json).
Ciulli et al. (2008) Figure 13's `S=0`, `u_e=0.2 m/s` transverse and
longitudinal profiles have now been digitized into
[`cases/ciulli_2008_figure13_s0_profiles.csv`](../cases/ciulli_2008_figure13_s0_profiles.csv),
with explicit project-estimated plot read-off uncertainty. The figure is
assessed as covered by the article-wide CC BY 3.0 license; the complete
attribution and digitization-change notice is in
[`EXPERIMENTAL_VALIDATION.md`](EXPERIMENTAL_VALIDATION.md) and the CSV's
[adjacent notice](../cases/ciulli_2008_figure13_s0_profiles.csv.attribution.md).
The paper reports the ambient
viscosity, density, pressure-viscosity coefficient, temperature, load, and
geometry needed for an initial isothermal case; neither original interferograms
nor pressure-dependent refractive-index correction is a prerequisite. The
reported profiles were not optically pressure-corrected, which belongs in the
experimental-reference uncertainty budget. The current case uses Roelands
viscosity with `z=0.6269990432` matched to the reported zero-pressure
log-viscosity slope, and assumed pressure-dependent Dowson-Higginson density
coefficients; neither choice is a measured full-pressure SN500 law. Barus and
Roelands are alternative models, and constant-density and pressure-dependent
density are separate assumptions. The shared slope-conversion helper
preserves the existing Roelands model; it does not change the EHL equations.
A quantitative comparison against both digitized Figure 13 profiles has now
been repeated using the accepted 1025x1025 donor-flux field. RMSE is
35.47 nm longitudinally and 24.59 nm transversely, versus estimated
digitization RMS of 24.20 and 24.69 nm. This improves the earlier 129x129
comparison but is not a physical-validation pass; the paper did not apply
pressure-dependent optical correction, and the constitutive laws remain
model assumptions. See the final uncertainty assessment and reproducible
comparison at the end of [VALIDATION_REPORT.md](VALIDATION_REPORT.md).
Cameron-Gohar (1966) dimensionless curves and Gohar (1971) fringe observations
remain useful later trend checks without direct point datasets.

The separate numerical-reference milestone remains to reproduce a published
fully flooded point-contact benchmark with matched definitions and inputs.
First verify the benchmark's SI conversions, constitutive laws and
derivatives, geometry, and supply/boundary conditions against their source
equations. Then run a bounded CPU reference case and compare its reported
minimum/central film metrics with published numerical results, keeping
nonlinear residual, load balance, boundary/domain error, and mesh error
separate. NASA TN D-8049 and TN D-8317 are the current candidate formulation
and target table; see
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) for the known readiness gaps.
Do not call this physical validation if the benchmark assumptions or
acceptance tolerances are not matched. Separately, the digitized Ciulli
profiles now enable an initial experiment comparison; they remain distinct
from the NASA numerical benchmark and carry the stated digitization and
uncorrected-optics uncertainty.
An initial NASA Table I inspired 5.62401 N probe now reaches independently
audited donor roots on 33x33, 65x65 and 129x129, with minimum films
47.175, 53.959 and 54.408 nm versus the 50.505 nm table value. The last
central-film change is -2.927%, and the NASA fluid law and rupture boundary
are not fully matched. A separate limited-MC path exhausted its 24 attempts
just short of the exact endpoint; its blended stage is not an MC root.
These results do not establish benchmark or experimental validation. A
source audit has since recovered historical fluid inputs in NASA TN D-8166,
but a reported material-group inconsistency and the different D-8317 load
prevent treating them as an exact match. A conditional MacLaren PAO4
experimental-case probe now closes numerically through 129x129, but its final
minimum/central film changes are +50.32%/+3.28% on refinement, and its
pressure-viscosity input is fitted from the same film measurements. Neither
the case nor its correlation comparison is independent experimental validation.
See sections 36-37 of [VALIDATION_REPORT.md](VALIDATION_REPORT.md) for
reproducible inputs, audits, assumptions and unresolved limitations.

Accepted donor-flux roots now have archived full fields and independent
equation audits for the 65x65, 129x129, 257x257, 513x513 and 1025x1025
fixed-domain mesh sequence, the 33x33 root, and the fixed-spacing
65x65/81x81/97x97 domain sequence (65x65 is shared). Reproduction and
reanalysis are defined by
[`cases/ciulli_15n_donor.json`](../cases/ciulli_15n_donor.json),
[`examples/run_ciulli_donor_grid.py`](../examples/run_ciulli_donor_grid.py)
and
[`examples/analyze_ciulli_donor_grid.py`](../examples/analyze_ciulli_donor_grid.py).
The local result archives are intentionally not committed; the runner stores
complete physical fields, checksums, solver settings, inputs and runtime
metadata.

On the five-level fixed-domain sequence, main-contact pressure relative-L2
differences contract from 5.71% to 2.68%, and longitudinal/transverse film
profile RMS differences contract to 4.38/3.67 nm on the final pair. The
central-film sequence decreases from 492.246 to 461.126 nm, but adjacent
changes do not contract monotonically throughout; `h_min` is also
nonmonotone. The fixed outlet-corridor pressure integral changes by 1.52%
from 513x513 to 1025x1025. These measurements do not establish an asymptotic
mesh regime or a formal uncertainty estimate. Separately, fixed-spacing
domain expansion still changes contact-region pressure relative L2 by 0.30%
then 0.18%, and film by 0.33% then 0.14%; tested boundary movement was small
at about 12.5 um spacing.

At 129x129 a separate outlet local peak is identified at x=81.25 um and
617.8 MPa. Its interpolated half-prominence width is about 3.59 um, only
0.575 of a 6.25 um cell; it is under-resolved. No peak is identified on
33x33 or 65x65, which is not evidence that the physical spike is absent.
The failed 193x193 attempt remains a failed nonlinear iterate: its available
audit cannot attribute the failure specifically to Krylov, active-set or
line-search behavior. Do not use its field or blindly increase iteration
limits.

Regional reanalysis of the accepted 65x65 and 129x129 fields localizes about
54.7% of the full-contact squared pressure difference to `x=[-100,60] um`
and 45.3% to `x=[60,100] um`; the downstream release region contributes
only 0.044%. Main-region pressure remains different by 5.71% relative L2
(31.71 MPa RMS), so the gap is not solely an outlet-spike artifact. The
outlet region differs by 18.50% (59.06 MPa RMS), and its 237.48 MPa Linf
occurs near `(75,31) um`. The coarse centerline has no strict local outlet
peak, while the fine field has one at 81.25 um; its displacement cannot be
measured from these two grids. Full regional metrics and common-coordinate
difference maps are generated from the existing fields; the compressed maps
remain in ignored `results/`.

The Hertz-radius partition (`a_H=100 um`) assigns 99.787% of the main
pressure-error energy to the core footprint; the remaining outer transition
contains 0.213%. The largest difference near `(50,-56.5) um` is mirrored and
associated with an x-displaced pressure ridge, not cavitation: both grids
have zero cavitated area and zero cavitation-mask mismatch in the main
region. The ridge maximum over `x=[0,60] um` shifts from 12.5 to 44 um at
`y=-56.5 um`, indicating broad full-film pressure reshaping.

The 257x257 donor-flux run seeded from the accepted 129x129 root completed
with unchanged physical/numerical acceptance gates. The 65 -> 129 -> 257
sequence is nested at refinement ratio 2. The accepted 257 result passes
independent force, local/global mass, JFO complementarity, film
reconstruction and direct-elasticity audits; the full fields and diagnostic
history remain in the local ignored results archive. The run used an
explicit 70,000-node budget for 66,049 nodes and recorded 4-thread OpenBLAS
configuration; the GMRES/SuperLU, matrix-vector and FFT solver paths were
not configured as parallel solvers. See the detailed measurements in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md).

Mesh convergence is still not established. Main-contact pressure RMS
differences contract only from 31.71 to 24.83 MPa (descriptive difference
order about 0.35), while main-region Linf increases from 233.23 to
275.09 MPa. Main-contact film RMS changes from 9.59 to 10.47 nm; `h_c`
changes by -6.98 then -11.64 nm, and `h_min` is nonmonotone. The scalar
`p_max` sequence admits a conditional order/GCI estimate, but its maximizing
location moves on the finest grid and this does not establish field
convergence. The analysis also corrected an earlier double unit conversion
in the midplane comparison coordinates; corrected values are in the report.

The 513x513 donor-flux run completed in 1,383.96 s with seven Newton
corrections, seeded from the accepted 257x257 root. It used the same domain,
equations, material model and acceptance gates; only the explicitly supported
node budget increased to 300,000. The final state passed the independent
force, local/global mass, JFO complementarity, film-reconstruction and
direct-elasticity audits. Eight checkpoints and seven detailed diagnostic
records, including active-set snapshots, and complete final fields are in
the local ignored result archive. The solver source revision is
`e067f9c3389a0de5a8c181f5ec1bd828fbf70a52`; the reanalysis command and
findings are in [VALIDATION_REPORT.md](VALIDATION_REPORT.md). Four threads
were reported by NumPy and SciPy OpenBLAS, but GMRES/SuperLU, FFT and
matrix-free operations were not configured as parallel solvers. The monitor
tracked the Python launcher rather than its spawned solver, so its process
peak-memory value is unavailable; the observed system-available RAM minimum
was 23.81 GiB and no storage or memory threshold was crossed.

The four-grid sequence contracts in area-weighted pressure RMS differences
(31.71, 24.83, 19.07 MPa), with descriptive difference-norm orders 0.35 and
0.38, but main-contact pressure Linf grows (233.2, 275.1, 296.0 MPa) and the
largest difference moves to `(48.5,-61) um`. The error energy is not
exclusively an outlet issue: the main/outlet shares are 54.7/45.3%,
48.1/51.9%, and 45.8/54.2%; more than 99.78% of each main-region error lies
inside the dry-Hertz core. The 513-grid `p_max` rises to 812.88 MPa at
`(51.56,59.375) um`, with `theta=1` in its neighborhood; it is an unresolved
non-cavitating core feature, separate from the outlet peak.

Film RMS differences are 9.59, 10.47 and 7.12 nm, so they are not monotone,
although film Linf contracts. `h_c` decreases through 492.25, 485.27, 473.63
and 465.65 nm, but its signed changes do not contract monotonically;
`h_min` is nonmonotone. The sequence therefore does not justify full-field
Richardson/GCI or a numerical-uncertainty estimate. The outlet peak reaches
689.50 MPa at 85.94 um; its estimated width is 2.70 um, only 1.73 cells, and
its grid-dependent local pressure integral changes from 0.11479 N at 129²
through 0.10245 N at 257² to 0.06080 N at 513². It remains unresolved. Do
not start 1025² automatically: diagnose the core ridge, grid-dependent
pressure/flux and elastic-convolution treatment first, then decide whether a
targeted or nonuniform refinement is needed. The failed 193² iterate remains
rejected and is not repeated.

The digitized-profile comparison and remaining priorities are documented in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md). Keep the donor-flux formulation
as the declared initial validation target. The missing exact
limited-capacity `transport_fraction=1` Ciulli root is not a blocker to a
donor-specific claim and must not be conflated with donor results. The
strongest current claim is equation closure plus demonstrated contact-region
domain insensitivity; neither mesh convergence nor physical validation is
complete. Controlled 65x65 and 129x129 input sensitivities now show material
viscosity/density model effects; establish a defensible SN500 constitutive
range and a convergence estimate on the measured film profiles. Resolve the
outlet spike separately before making a pressure-field accuracy claim.
Original interferograms, calibration files and pressure-dependent optical
properties remain optional improvements, not prerequisites for this initial
comparison.
In parallel, reconcile the NASA source discrepancy and develop bounded
higher-accuracy transport or multilevel methods to reduce mesh error, with
unchanged conservation and acceptance gates; do not make a larger uniform
grid or further outlet-spike study the sole next step.
The bounded nonlinear adapter and its recovery/acceptance checks remain
experimental. The existing CLI already has an
[everyday guide](USER_GUIDE.md); the packaged GUI and physical release gate
remain planned. Detailed implementation history and evidence follow below.

## Windows executable readiness

The Python CLI is usable from source. A local Windows executable was built on
Windows 11 with Python 3.12.9 and PyInstaller 6.22.3; its size is 72,677,183
bytes. The builder checks native exit codes, verifies `--help`, and runs the
bundled 50 N example case. It reported `accepted_numerical_root` and produced
`report.md`, `fields.png`, `summary.json` and `solution.npz`. The archive
inspection found no Torch modules; this is a CPU-only executable.

This only verifies the local build environment, not a clean Windows machine.
The later clean CPU wheel check is recorded in the V1 readiness/package
milestone above, but did not re-test this bundled executable. Before
distribution, repeat the build in a clean supported Python environment and
test the executable on a clean Windows installation. This runtime/package
gate is separate from the scientific v1 gate; an executable does not validate
the physical model.


- [x] Python packaging, Codex guidance and optional GPU backend
- [x] Non-editable CPU wheel install and CLI/audit smoke on Windows 11,
  CPython 3.12.9; see the clean-install milestone above.
- [x] CPU release-validation CI: clean Ubuntu wheel/sdist build, Ruff,
  focused tests and non-editable install smoke passed on Windows Python
  3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12; see run
  [50246851746](https://github.com/jan87-code/ehl-python-solver/actions/runs/50246851746).
- [x] Analytical Hertz reference and unit tests
- [x] FFT linear convolution parity with direct CPU reference (generic kernel)
- [x] Half-space elasticity: singularity-aware cell-integrated DC-FFT kernel
- [x] Dry-contact Hertz pressure discretization / displacement benchmark
- [x] Nondimensional isoviscous-incompressible Reynolds residual and manufactured solutions
- [x] Prescribed-film full-film Reynolds solver, parabolic point-contact verification, domain/grid sensitivity, and sparse-solver diagnostics
- [x] Prescribed-h0 weak Reynolds-elasticity coupling with compliance continuation and zero-compliance regression
- [x] Coupled pressure/film visualization, interpolated cross sections, convergence histories, optional accepted-iteration PNG snapshots, and a standardized per-run 2x2 pressure/film/centerline summary with raw profile CSVs
- [x] Prescribed-film JFO cavitation prototype with wedge mass-conservation,
  front-refinement and uniform inlet-starvation verification
  - Regressions cover local/global flux balance, the full-film limit, repeated
    rupture/reformation fronts on refined smooth wedges, and reduced inlet
    supply. This is numerical verification of a fixed-film model, not
    experimental validation; arbitrary front behavior, feed geometry, and
    experimental comparison remain planned. Separate coupled JFO/elasticity
    and positive-load numerical benchmarks are now recorded below.
- [ ] Coupling of Reynolds + elasticity + film thickness + physical load control
  - Monolithic JFO pressure/content/offset coupling closes positive force on
    limited isoviscous and pressure-dependent cases, including the registered
    200 N benchmark on three grids. Physical film-height validation, resolved
    mesh/domain accuracy and broad material robustness remain open.
  - A signed full-film h0 root finder and bordered Newton-Krylov solver with
    an analytic matrix-free discrete JVP, Schur correction, verified sparse
    preconditioners, directional-derivative Armijo line search with bounded
    tighter-Krylov retries, and adaptive load stepping converge on the weak
    and moderate numerical benchmarks. A residual-based Jacobian audit and
    small-grid spectrum analysis find a near-turning region in the exploratory
    1 MPa branch. An experimental dense pseudo-arclength corrector follows the
    branch through a shallow local maximum, but advances maximum compliance
    only from 0.179175 to 0.179191 and does not reach full compliance. A bounded
    100 kPa probe still cannot accept compliance 0.05 from the rigid reference,
    while making the full-compliance initial film feasible requires a large
    explicit h0 raise. This remains a mathematical verification model: strong
    coupling, arbitrary load branches, cavitation, and physical load validation
    are incomplete.
- [ ] Stable continuation/load stepping and convergence / energy diagnostics
  - Adaptive Newton load steps, retry records, and Newton/continuation plots
    are implemented and verified over short weak/moderate signed-load cases;
    frozen-film ILU/Jacobi/identity Krylov comparisons and failed-state
    diagnostics are available. Small-grid Jacobian conditioning and
    pseudo-arclength branch diagnostics/plots are experimental and do not
    resolve strong coupling. Broad continuation robustness and energy
    diagnostics remain unfinished.
- [x] Pressure-dependent density and viscosity: verified SI laws, conservative
  prescribed-film JFO and initial uniform elastic numerical cases.
  - Limited variable-property positive-load control now closes 200 N.
    Published classical-EHL agreement, resolved mesh accuracy and broad
    physical-load validation remain open; see the latest milestones below.
- [ ] Shear thinning and thermal EHL when isothermal validation passes
- [ ] Optional CUDA / ROCm benchmarks, parity tests and profiling
  - [x] Explicit PyTorch CUDA cached DC-FFT elasticity, full-film Reynolds
    residual and rigid film geometry with float64 CPU/direct/Hertz/flux checks.
  - [x] Device-resident signed full-film residual and complete analytic JVP
    evaluation audit, including compliance and force row; CPU solver unchanged.
  - [x] Synchronized 33/65/129/257/513 CUDA timings, transfers and PyTorch
    memory peaks on the Windows RTX A2000 Laptop GPU.
  - [x] Resident float64 GMRES, verified frozen-film surrogate/Jacobi,
    Schur/full-bordered recovery and complete signed full-film Newton/load
    stepping on documented mathematical cases, including 513x513 execution.
  - [x] Hybrid CPU-residual/CPU-SuperLU and CUDA-JVP donor/JFO corrections
    and accepted-root parity at 257x257 and 513x513; this is not a
    GPU-resident preconditioner.
  - [ ] Fully device-resident active-set preconditioning, broad
    strong-coupling, physical EHL validation, ROCm coverage and Linux GPU
    execution remain open.

Do not check off a box without reproducible evidence (tests or documented benchmark output).

Strong-coupling follow-up: fixed-load adaptive compliance continuation now
retains rejected trials and the last converged state, with independent
acceptance checks and a reproducible `run_compliance_continuation.py` probe.
The probe records per-stage nonlinear, load, Krylov, line-search, and
bordered-correction diagnostics. Armijo failure retries a correction only
when its independently measured true linear residual exceeds the configured
accuracy target. The 100 MPa and 10 MPa cases reach full compliance; the
1 MPa branch remains stalled near factor 0.179175 and the bounded 100 kPa
probe fails before factor 0.1. The new `run_pseudo_arclength_diagnostic.py`
audits the small-grid Jacobian, compares exact Schur and bordered corrections,
measures spectra along the accepted 1 MPa branch, and exercises a dense
pseudo-arclength corrector. The latter detects a tangent reversal at
gamma `0.179191378` but reaches only that maximum before following the branch
back down; its final gamma after 20 steps is `0.168947605`. ILU remains the
most effective of the tested frozen-film preconditioners at gamma `0.175`
(14 Krylov iterations versus 82 for Jacobi and 134 without preconditioning).
These diagnostics do not establish a physical fold or full-compliance
solution. Neither strong coupling nor physical load control is checked off
by this increment.


## Autonomous development increment (2026-10-25)

Audited `develop` at `0e8a44c` in an isolated worktree because the original
`feature/hip-backend` checkout contains pre-existing staged changes. Those
files are preserved. The current priority remains conditioning and robust
continuation of the signed full-film mathematical branch, before physical
load/cavitation coupling or GPU work. Baseline CPU verification: 123 passed,
4 optional GPU tests skipped.

Implemented an analytic compliance column and augmented state/compliance JVP,
and replaced the pseudo-arclength finite-difference parameter column.
Independent endpoint/interior residual-difference tests, a joint directional
check, and a near-film-floor regression pass. Added Copilot guidance pointing
to AGENTS.md rather than duplicating its requirements. Final checks: `ruff check .` clean; `pytest -q` 128 passed, 4 optional
GPU skips, with BLAS/OpenMP threads limited to one. No strong-compliance
or physical-validation milestone is marked complete.

## Exact continuation endpoint increment (2026-10-25)

Corrected pseudo-arclength termination: predictor crossings now use a
fixed-parameter endpoint corrector, and corrector-only crossings are
re-corrected before acceptance. Initial-target roots return without stepping.
Scalar increasing/decreasing, bounded-domain and curved-branch checks cover
these paths. The E*=10 MPa coupled regression reaches compliance exactly 1
and agrees with an independent fixed-compliance Newton solve; this remains
a signed mathematical benchmark. This fixes the target/boundary limitation
identified in the previous increment, without resolving the 1 MPa branch.
Final checks: `ruff check .` clean; `pytest -q` 133 passed, 4 optional
GPU skips, with BLAS/OpenMP threads limited to one.

Next development action: run a bounded grid/domain sensitivity study of the
1 MPa turning region using the analytic compliance column and exact endpoint
semantics. Compare residual roots, film feasibility, conditioning and tangent
reversal across meshes before drawing physical conclusions or changing
preconditioners. Continue to preserve the original staged HIP checkout.

## Grid/domain branch sensitivity increment (2026-10-25)

Added a bounded, reproducible 1 MPa branch study at one fixed signed load,
with direct-convolution elasticity and independently differenced face-flux
state audits. Three same-domain grids and one enlarged domain all detect
positive-film tangent reversals; largest sampled compliance factors are
0.182129572 (7x9), 0.179202822 (13x17), 0.178327919 (19x25) and
0.176400509 (17x21 expanded at baseline spacing). All 48 accepted states
pass independent Reynolds/load/coupling/edge/flux checks. See PHYSICS.md
for the physical inputs, negative target load, measured residuals and run
recipe. Attempt states, metadata and optional plots are preserved in new
untracked result directories. No existing baseline was overwritten.
Verification: `ruff check .` clean; `pytest -q` 140 passed, 4 optional
GPU skips; the four-case benchmark with all plots completed.

The observed mesh and domain dependence precludes claiming a converged
fold or physical instability. Next action: quantify the exact gamma/E*
compliance scaling before treating the 100 kPa case as a distinct failure;
then localize tangent reversals and extend the grid/domain study with a
common dimensional load. Strong coupling, physical load closure, and coupled
cavitation remain unfinished.

## Modulus-invariant compliance scaling increment (2026-10-25)

Verified the exact gamma/E* dependence of the current linear-elastic
full-film equations at fixed load and scales, including state fields,
residuals, state/parameter derivatives, bordered corrections and separately
converged Newton solutions. The 100 kPa small-grid branch can be followed
through a tangent reversal near gamma=0.0179; earlier rejected 0.05/0.1
trials were beyond the corresponding 1 MPa turning region.

Added an optional normalized-compliance arclength metric with SI reference
modulus, preserving default behavior and actual gamma in returned states.
Exact-fold and coupled regressions cover branch tracking, tangent orientation,
strict feasibility, exact endpoints and invalid weights. With E_ref=1 MPa,
the 13x17 1 MPa and 100 kPa runs match all 12 accepted state vectors to
6.67e-16 and normalized gammas to 1.95e-16. Independent state audits pass;
maximum sampled gammas are 0.179202822 and 0.017920282. Neither run reaches
its requested full compliance. See PHYSICS.md for reproduction and limits.
Verification: `ruff check .` clean; `pytest -q` 158 passed, 4 optional
GPU skips. Both default-metric and normalized modulus studies completed with
independent audits and plots; single-thread resource limits were retained.

Next action: localize the tangent reversal using the normalized parameter,
then quantify grid/domain changes with a fixed signed load and a tighter
sampling/localization error. Distinguish discretization dependence from
branch-conditioning and globalization failures before changing the primary
Newton preconditioner. Physical cavitation/load coupling and independent
film-height validation remain unimplemented.

## Bracketed turn localization increment (2026-10-25)

Implemented bounded localization using the existing pseudo-arclength
corrector, strict feasibility/Armijo checks, tangent-sign bracketing and a
contraction guard. Both bracket and normalized parameter-tangent tolerances
are required. Failed predictors, correctors, noncontracting probes and
budget exhaustion preserve the last bracket and full attempted history.
Analytical quadratic/cubic turns, reparameterization, failure recovery and
an independently audited coupled-state regression cover the implementation.

The fixed-load four-case study now localizes gamma at 0.182176253504 (7x9),
0.179225816365 (13x17), 0.178395632035 (19x25), and 0.176425633616 (expanded
17x21 at baseline spacing). All 64 refinement probes pass independent
Reynolds/load/elasticity/film/boundary/flux checks. All final weighted brackets
are below 7.64e-7 and normalized tangents below 4.38e-7. A tighter baseline
bracket changes gamma by only 1.67e-13. Reproducible settings, numerical
limits, timings and plots are described in PHYSICS.md; result directories
were newly created and remain untracked.
Verification: `ruff check .` clean; `pytest -q` 170 passed, 4 optional
GPU skips. The four-case localized study and tighter-baseline restart completed.

The mesh/domain shifts remain larger than continuation-sampling corrections.
No continuum fold or physical EHL instability is established; the model still
has signed pressure and a negative target load. Full-compliance convergence
and physical load control remain unresolved, and those boxes stay open.

Next development action: independently test nullity, transversality and
curvature at the localized discrete turn before labeling it a simple fold.
Use the retained brackets for such diagnostics rather than repeating the
expensive failed continuation. Then prioritize a positive-load prescribed-film
cavitation/elasticity benchmark; the negative signed-load stress branch cannot
validate nonnegative-pressure physical EHL. Preserve the original staged HIP
checkout and keep CPU verification ahead of GPU work.

## Discrete turn nondegeneracy audit increment (2026-10-25)

Added a saved-root diagnostic for singular-value isolation, parameter
transversality and quadratic branch curvature. It checks the complete
analytic Jacobian against residual finite differences and tests second
residual differences at three step sizes. Scalar and multi-state analytical
regressions include degenerate counterexamples and failed feasibility.
The coupled integration test replays a saved root without repeating
continuation. Existing callback construction is shared with the benchmark.

All four localized 1 MPa roots pass the documented numerical evidence
thresholds: smallest/next singular ratios 5.03e-8 to 1.30e-7, normalized
transversality 0.307 to 0.347, stable predicted normalized parameter
curvatures -1.078 to -1.285, and analytic/FD Jacobian relative errors below
1.40e-11. These support nondegenerate discrete local maxima, not a continuum
fold proof or a physical EHL instability. Root/field audit tolerances remain
explicit, and full-compliance/physical-load milestones stay open.
Verification: `ruff check .` clean; `pytest -q` 176 passed, 4 optional
GPU skips. All four saved-root condition audits completed successfully using
single-thread CPU execution.

Next development action: stop treating the signed negative-load branch as a
physical target. Establish a positive-load prescribed-offset cavitation /
elasticity benchmark, beginning with zero-compliance and weak-compliance
limits, independently checked mass/complementarity/film residuals, and
feasibility. Retain the signed Newton, nested and Picard references; integrate
load control only after that coupled cavitation benchmark is verified.

## Positive-load prescribed-offset JFO/elasticity reference (2026-10-25)

Implemented and benchmarked a separate CPU reference coupling the existing
JFO active-set solver and half-space elasticity at prescribed h0. Only the
film iterate is relaxed; final pressure/saturation pairs retain
complementarity. Acceptance includes mass conservation on the exact
pressure-coupled film, feasibility, complementarity and update defects.
Independent direct-convolution and opposing-face flux audits pass. Failure
exceptions retain history and last candidates without claiming convergence.

Zero compliance matches the fixed-film JFO solver exactly. Small cases at
100, 10 and 1 MPa pass; the 10 MPa benchmark has positive force ranging from
0.00221020 N to 0.00235702 N on 9x13 through 25x37 grids, decreasing force
changes under refinement, and positive film with downstream reduced content.
The 0.99-inlet case reduces force and preserves mass. See PHYSICS.md for
settings, measured residuals, source limitations and reproduction.
Verification: `ruff check .` clean; `pytest -q` 195 passed, 4 optional
GPU skips; all four benchmark cases and plots completed under single-thread
CPU limits.

Next: retain this reference while implementing and independently verifying
an analytic monolithic pressure/saturation Jacobian, fixed-film sparse
preconditioning and strict globalized Newton iteration. Add simultaneous
positive-load/h0 control only after that pressure/saturation solve agrees
with the reference. Physical-load equilibrium and full EHL validation are
still unchecked.

## Monolithic cavitation and positive-load closure (2026-10-25)

Added analytic pressure/content/elasticity JVPs and a semismooth min(P,1-theta)
constraint, with optional simultaneous SI force/h0 closure. Frozen-film
active-set sparse LU preconditions matrix-free GMRES. Force mode uses an
explicit Schur correction, complete reconstructed-residual checks and full
bordered recovery. Fraction-to-boundary/Armijo globalization preserves stated
primal tolerances and positive film without clipping. Failed candidates,
true linear residuals, histories and Krylov traces remain inspectable.

Complete finite-difference Jacobians include load and h0; dense bordered
comparison and forced Schur/Krylov recovery regressions pass. Prescribed-h0
Newton agrees with the independent reference at 100/10/1 MPa. At a fixed
positive 0.002 N on 9x13/17x25/25x37 grids, h0 converges to approximately
20.9358/21.4899/21.5506 um, with independent mass/complementarity, direct
elasticity, film, boundary, inlet and force checks passing. An independent
nested fixed-point h0 root matches the coarse pressure to 8.25e-13 relative.
See PHYSICS.md for caps, parameter conventions, measured data and limitations.

This implements numerical positive-load closure for the documented low-load
cases. The broad physical-load/EHL validation box remains open: domain
sensitivity, independent film-height references, material/rheology range,
and general nonlinear/continuation robustness are unfinished. The earlier
signed full-film solvers are retained unchanged.
Verification: `ruff check .` clean; `pytest -q` 213 passed, 4 optional
GPU skips. Three fixed-force grid benchmarks, the nested reference comparison
and plots completed; raw Krylov trace recording was also exercised.

Next: adaptive positive-load continuation with independently checked accepted
states, explicit retries and preservation of the last converged root. Then
extend the physically admissible benchmark range before adding pressure-
dependent properties or any GPU work.

## Adaptive admissible positive-load continuation (2026-10-25)

Added bounded force continuation with independently recomputed root checks,
last-accepted-only warm starts, adaptive step growth/halving, explicit retry
budgets and full rejected-candidate/Newton/Krylov retention. Rejected shortened
final steps are genuinely reduced, and numerically identical targets do not
trigger roundoff-sized continuation. Tests cover both force directions,
recovery, exhaustion and false-success/corrupted-return rejection.

At 13x17 and E*=10 MPa, paths from 0.002 N reach 0.001, 0.005 and 0.020 N
in six accepted stages each. All 18 accepted roots pass independent direct
elasticity and conservation/film/complementarity/force checks. At 0.020 N,
h0 is 4.62029 um, minimum film 7.81880 um and peak displacement 4.10269 um;
a separate fixed-point solution matches pressure to 1.46e-12 relative.
PHYSICS.md records full inputs, iteration counts, residuals, plotting and
reproduction. Synthetic tests exercise rejection paths even though these
bounded benchmark paths require no rejected load stages.
Verification: `ruff check .` clean; `pytest -q` 221 passed, 4 optional
GPU skips. All three continuation paths and plots completed; the stronger
final root also passed the independent fixed-point reference comparison.

Next: domain sensitivity at fixed positive force, followed by more demanding
mesh/material ranges and independently sourced film-height references.
Pressure-dependent viscosity/density need separate constitutive benchmarks
before integration. Full EHL validation and GPU work remain open; the existing
signed reference implementations and original staged HIP work are preserved.

## Positive-force domain sensitivity and recovery (2026-10-25)

Added a fixed-force domain study with constant baseline spacing and matched
physical inputs. Direct cold starts on larger domains exhausted the existing
Newton cap; verified coupled reference roots plus adaptive force continuation
reach Q=0.002 N on 13x17, 21x25 and 29x33 without raising iteration limits.
All 20 accepted load roots pass independent state audits. Three real rejected
29x33 trials retain their candidates and diagnostics; smaller warm-started
steps recover and reach the target.

Offsets change substantially with the domain: 21.3005, 46.3684 and 76.9021 um.
Individual boundary flux budgets are now reported, making the changing
inlet/outlet/lateral flows visible alongside their small net imbalance.
The largest direct-audited grid has 957 nodes. PHYSICS.md records extents,
flow budgets, residuals, failure/recovery evidence and reproduction; no result
baseline was overwritten.
Verification: `ruff check .` clean; `pytest -q` 225 passed, 4 optional
GPU skips. All three domain cases reached the target with independent audits
and plots, using the existing bounded solver and single-thread CPU settings.

**Current physical limitation:** the coupled positive-load model is not
domain-independent on these extents. Same-domain grid convergence and exact
force closure must not be presented as validated physical film heights.
Next: independently audit inlet/far-field consistency using an analytical
rigid parabolic cavitation limit, then use controlled domain expansion or
appropriate verified far-field conditions before material/film comparisons.
Pressure-dependent properties need their own benchmarks and must not be used
to conceal this boundary/domain sensitivity. GPU work remains deferred.

## Desktop GPU implementation audit (2026-10-25)

Built and tested an isolated copy of the staged native HIP feature on the
RX 6600 XT (gfx1032), using the existing SDK. Host GPU access is required;
the sandbox hides the device nodes. Forty selected tests pass, including
all seven native HIP regressions; five optional PyTorch tests skip in the
CPU environment. Extended direct/invalid-buffer/repeated-call checks and
129/257/513/1025-grid parity/benchmarks complete. Native displacement errors
are below 4.88e-21 m. CPU and device/transfer-inclusive timings are separated.

Temporary native-convolution hooks in the current 9x13 positive-load Newton
solver reproduce NumPy roots at 10/1 MPa to roundoff, with independent audits.
They slow the small solver by about 35-39 times because every convolution
allocates/plans/transfers host arrays. Large isolated convolutions benefit,
but no device-resident iterative solver or automatic GPU enablement is
claimed. The staged selector chooses NumPy at 129 and HIP at 513 in fresh
full-workload checks. The staged GPU sources/index are preserved; binaries
and result data are not tracked.

The separate installed PyTorch GPU environment terminates its isolated probe
with SIGILL. Native HIP works independently; no driver/system/package changes
were made. A 48-shape sweep hit its 180 s bound (planning/compilation suspected); a checkpointed
12-case sweep and all subsequent benchmarks completed. See PHYSICS.md for
complete evidence and the reproducible validation command.

Continue the CPU inlet/far-field roadmap check. GPU optimization cannot
resolve the already observed domain dependence; any future cached-plan or
device-resident work needs separate numerical/performance verification.

## Independent rigid parabolic inlet/rupture benchmark (2026-10-25)

Following the desktop GPU audit (including the unusable PyTorch probe),
continued the CPU roadmap with an analytical finite-inlet, infinite-width
parabolic JFO reference. It returns SI pressure/film, mean-speed flux and
force per transverse width, with a smooth p=dp/dx=0 rupture. Independent
quadrature checks pressure, rupture and force; regressions also cover flux,
complementarity, admissibility, inlet sensitivity and invalid inputs.

The wide rigid 2-D JFO centerline approaches this independent limit on
17x33/65/129 grids: pressure errors fall from 3.174% to 0.642% to 0.163%,
and force-per-width errors from 3.341% to 0.646% to 0.165%. Local mass
residuals remain below 8.59e-13 and content error decreases under refinement.
The exact reference itself shows strong finite-inlet load sensitivity;
PHYSICS.md documents formulas, units, measurements, sources and reproduction.

This verifies the finite-inlet/smooth-rupture treatment in a distinct rigid
limit. It does not close the elastic point-contact domain problem. Next:
separate inlet/outlet/transverse extent studies at matched force/material
and interior resolution, using flow budgets and the new reference to guide
boundary verification. Do not transfer infinite-width boundary formulas to
point contacts without independent justification. Physical film-height
validation, pressure-dependent properties and resident-device GPU iteration
remain open.
Verification: `ruff check .` clean; `pytest -q` 233 passed, 4 optional
GPU skips. The analytical quadrature checks, three wide JFO grids and plotted
reference/inlet study completed with single-thread CPU settings.

## Separate boundary sensitivity at positive force (2026-10-25)

Completed seven matched-input cases: baseline plus inlet, outlet and both
transverse edges extended independently by four/eight original cells. All
original nodes and spacings are preserved. Each case has an independent
rigid/coupled prescribed-offset reference and adaptive continuation to
Q=0.002 N. All 42 accepted load roots pass direct elasticity and conservative
flux audits, with maximum local mass residual 6.68e-9; no retries are needed.

Inlet expansion changes h0 from 21.3005 to 32.9531/40.7640 um; transverse
expansion gives 27.0191/29.7132 um. Outlet expansion leaves h0 unchanged and
shared-node pressure differs by less than 4.90e-16 relative. Added outlet
cells remain cavitated with conserved row flux; a regression checks this
root invariance independently. Rigid reference forces also have strong
inlet/transverse sensitivity. The effect is therefore present before
elastic coupling. PHYSICS.md records matched inputs, limits, histories,
flow budgets and reproduction. New output directories preserve prior data.

The point-contact model remains domain-dependent; physical film heights are
not validated. Next: a bounded rigid point-contact far-field study that
separates physical extent and interior resolution, with explicit scaling
and thin-film applicability, before material/constitutive extensions.
The CPU reference, signed mathematical solvers and staged HIP sources are
preserved. GPU audit findings above remain applicable.
Verification: `ruff check .` clean; `pytest -q` 244 passed, 4 optional
PyTorch skips. All seven independent CPU runs and comparison plots completed.

## Rigid far-field linear accuracy repair (2026-10-25)

The next bounded rigid-domain probe exposed poorly scaled active-set sparse
systems: H cubed grows far from the minimum gap while constraints have unit
coefficients. Original unscaled local mass residuals reach 1.41e-6 on a
257x153 grid. Added positive row/column equilibration with exact recovery of
the original pressure/content coordinates. The unscaled direct path remains
available explicitly; diagnostics always evaluate original mass fluxes.
No stencil, physical boundary, clipping or regularization change is made.

The same largest probe now has max mass residual 4.70e-11 with integrated
pressure unchanged to 3.4e-14 relative. Independent dense-system and
whole-face divergence regressions cover recovery and original equations;
bad scales/invalid options raise. PHYSICS.md records formulas and measured
scaled/unscaled comparisons. Next: complete the controlled rigid extent /
resolution / dimensional-similarity study using this accurate linear path.
Verification: `ruff check .` clean; `pytest -q` 249 passed, 4 optional
PyTorch skips. Bounded single-thread rigid probes complete through 39,321
nodes; the regression also checks the independently recomputed mass stencil.

## Optional CUDA operator milestone (2026-10-26)

The explicit CUDA request supersedes earlier GPU deferrals for this increment.
Added object-owned cached DC-FFT elasticity, optional device Reynolds/rigid
geometry operations and a separate signed full-film evaluator. The latter
ports the complete scaled nonlinear residual and analytic state/compliance
JVP, including load quadrature. It does not bridge transferred vectors into
SciPy inner iterations or modify the reference Newton algorithm. Kernel
construction/upload occurs once; arrays remain resident between calls.
Workspace estimates are limited to 1 GiB and half of free VRAM by default.

Independent spatial convolution, edge/no-wrap/signed/zero cases, Hertz
refinement, whole-face flux divergence, full Jacobian columns, CPU residual
differences, strict feasibility, device residency and propagated FFT failures
cover the new paths. The complete CPU suite is also exercised with PyTorch
imports disabled. Windows CUDA execution is verified here; Linux execution
remains for CI/another host. Physical and domain limitations are unchanged.

All requested grids through 513x513 fit. Against cached NumPy at 513x513,
DC-FFT is 9.43x faster, Reynolds 16.65x, nonlinear residual evaluation 9.70x,
and JVP evaluation 9.97x. At 33x33 all are slower on GPU. Peak allocated/
reserved memory is 166.94/202 MiB. Maximum peak-normalized elasticity and
coupled-residual errors are 8.46e-16 and 3.51e-15. PHYSICS.md records full
timings, transfer/setup costs, methodology and reproduction. No full GPU
solver milestone is checked off.

Next CUDA work: profile scalar validation/launch overhead and design a
verified device preconditioner/Krylov path only with complete bordered,
Schur, true-residual, feasibility and dual-line-search regressions. Do not
replace SciPy with repeated full-vector transfers. The physical roadmap
still needs the controlled rigid far-field extent/resolution study before
material or physical film-height claims.

Final verification: `ruff check .` clean; `pytest -q` 279 passed with CUDA
available (31.17 s). With torch imports blocked, 259 passed and 20 optional
tests skipped (28.00 s). With CUDA hidden but torch installed, the selected
backend/elasticity/device suite has 30 passed and 10 skipped. The initial
sandbox run could not access pytest's existing Windows temporary directory;
the final complete CUDA run used approved host access. Generated results and
pre-existing tracked egg-info modifications are excluded from this milestone.

## Resident Newton/Krylov mathematical milestone (2026-10-26)

Starting from 97a35f1, added optional torch float64 restarted GMRES with
CGS2 reorthogonalization, device Hessenberg/Givens/triangular operations,
true unpreconditioned residual checks, explicit breakdown/budget/failure
diagnostics and a basis-memory guard. max_iterations counts Arnoldi steps,
unlike SciPy's maxiter restart cycles. No field/basis exports or CPU fallback
occur in inner iterations. A frozen state linearization reuses state fields.

GPU Jacobi exactly matches the reference frozen-film diagonal. The separate
DST inverse exactly solves a documented mobility-scaled Dirichlet Laplacian
surrogate, independently checked by dense solves. It is not an ILU clone or
the exact variable-coefficient Reynolds inverse. Device Schur reconstruction
and full-bordered recovery retain the CPU mathematical equations and accuracy
ceilings. The resident Newton path retains inexact forcing, strict film
feasibility, directional Armijo, bounded tighter-Krylov recovery and adaptive
signed-load retries, with failed diagnostics and last accepted states retained.
The original NumPy/SciPy numerical solver is unchanged.

Complete CUDA signed-load calculations converge through 513x513 in four
Newton corrections, with independently recomputed original CPU residuals.
Final pressure agreement on matched CPU-reference 33/65/129 runs is within
1.90e-11 relative L2; largest h0 difference is 2.29e-16 m. Both nonlinear/load
tolerances are 1e-10. At 513x513 the independent scaled Reynolds RMS is
9.82e-14 and scaled load error below 2.04e-14. This does not establish physical
nonnegative-pressure EHL or cure the existing branch/domain limitations.

Reference-solver setup-inclusive speedups at 65/129 are 7.32x/20.87x;
33 is slower on GPU. Failed bounded CPU 257/513 linear attempts have no
claimed speedup or full CPU Newton comparison. PHYSICS.md separates reference
and identical-algorithm comparisons, iteration counts, transfers and memory.
GPU preconditioning, kernel caching and state-linearization caching contribute
to the reference speedups; they are not hardware-only speedups.

Next: expand strong-coupling/failure and continuation coverage on larger
meshes, profile launch/scalar synchronization, test Linux CUDA/ROCm, and
independently benchmark device JFO before claiming GPU physical EHL support.
The controlled rigid far-field physical verification remains a separate open
roadmap task; this GPU increment does not close it.

The identical cached algorithm on PyTorch CPU/CUDA at 513x513 measures
6.947/2.103 s (3.30x solve time, 2.78x including device setup/transfers in
a warmed process); first tested setup-inclusive win is 257x257. Matched
pressure parity is within 3.11e-16 relative L2 and peak allocated/reserved
memory is 329.85/390 MiB. Reference-solver and identical-algorithm crossover
sizes are deliberately distinguished. Final checks: Ruff clean; complete
suite 321 passed, including CUDA. With torch imports blocked: 259 passed,
62 optional skips. With CUDA hidden, selected backend tests: 51 passed,
31 skipped. No drivers/packages were installed; pre-existing egg-info changes
and generated benchmarks remain outside the commit.

## Scientific audit, physical interpretation and reproducible figures (2026-10-26)

Audited the latest develop state, including the optional resident signed
full-film NVIDIA path, and retained all numerical physics unchanged.
`docs/VALIDATION_REPORT.md` now states the exact conservative SI/scaled JFO
equations, constraints, deformation/Hertz conventions, finite boundaries,
solver assumptions and reasons the weak-domain pressure/film shapes cannot
be compared directly with classical piezoviscous EHL. Accessible NASA target
tables are identified with precise model/readiness limitations; no reference
agreement is manufactured for missing viscosity/density laws.

Added a single CPU runner for the independent Hertz/parabolic references,
rigid point extent/resolution study, monolithic/nested load comparison,
three loaded grids and seven separate boundary cases. It generates annotated
field/centerline, conservation/load/Krylov, grid/domain and active-region
figures with portable SI NPZ fields and finite JSON histories/provenance.
Fresh-directory and failure checkpoints preserve existing data and distinguish
failure from converged domain-sensitive behavior. A plotting-only defect
(automatic contour levels omitting tiny negative roundoff values) is fixed
without clipping fields; the generic full-film title is corrected.

The 25x37 loaded case independently closes 0.002 N with max mass residual
2.96e-13, hmin=21.8446984 um at (0.0208333,0) mm and pmax=0.00792941974
MPa at (-0.222222,0) mm. Coarse monolithic/nested pressure discrepancy is
8.25e-13 relative. Dry Hertz force/displacement errors and wide analytical
JFO pressure/content errors decrease under their documented refinements.

The distinct fixed-gap rigid probe separates extent and resolution on nine
grids through 257x257, using a 70,000-node cap and one BLAS/OpenMP thread.
All states pass a separate SI flux audit (largest max residual 1.03e-10),
but doubling extent from 16 to 32 natural lengths still changes force by
5.51%. Similarity tests independently verify pressure/force/length units.
No domain-independent physical film-height result is claimed. The maximum
far-corner rigid slope reaches 0.1753, so unlimited parabolic-domain expansion
is not automatically a physical remedy.

Next scientific action: quantify the rigid and coupled far-field error
budget with independently justified boundary treatment and resolved inner
meshes. Then benchmark SI viscosity/density laws and their derivatives
before adding them to the conservative monolithic JFO system. Keep the
existing CPU references and signed full-film CUDA path; a device JFO port
remains a separate verification milestone. No new drivers/packages or
simulation output baselines are introduced.

Final acceptance: `ruff check .` clean; `pytest -q` 269 passed, 62 optional
PyTorch/device skips (63.77 s). The complete runner finishes all five stages
and produces 96 figures plus 75 SI NPZ files under
`results/scientific_validation_20261026_final/`; representative field,
convergence, boundary and matched-reference figures were visually checked.
No new GPU execution or full physical EHL validation is claimed.

## Far-field/domain error-budget milestone — partial, open (2026-10-26)

Starting at b0e8347, audited pressure/content/supply/outflow/lateral and
elastic free-space boundary conventions. The flooded west content is fixed;
the integrated inlet volume flow is an outcome that changes with inlet gap
and domain placement. No content parameter is altered to force agreement.
Density remains constant and unspecified, so flow budgets are SI volume
flows, with mass flows equal to rho0 times those values.

Added a separate rectilinear prescribed-film JFO CPU reference with the same
arithmetic face coefficients, upwind content and active constraints. It
matches uniform-grid flooded/starved roots and converges toward the independent
analytical parabolic limit on nonuniform grids. A bounded direct midpoint-
cell elasticity audit verifies source units/singular integration and uniform
FFT padding/cropping/zero-support embedding. Graded displacements are diagnostic
postprocessing; no graded coupled elasticity or GPU JFO solver is claimed.

The reproducible 27-case study separates four fixed-domain mesh resolutions,
outer grading, nested all-boundary extensions, individual inlet/outlet/side
extensions and five unchanged uniform coupled cases. Every prior graded
domain node is retained; actual snapped SI extents are recorded. The runner
declares 1% engineering changes, 1e-8 original max continuity, 1e-10 relative
local/global flow and complementary/admissibility criteria before calculation.
It preserves states that fail those tests instead of silently accepting them.

Observed progress and remaining limitations:

- Accepted fine-core domain load changes decrease to about 1.17%, compared
  with the previous 5.51%; the target is not reached. Larger fine candidates
  at labels 192/256 fail the original continuity threshold (1.53e-8/3.99e-8).
- A coarse sequence has final changes 0.393%/0.210%, but matched core mesh
  refinement shifts load by 1.73% and pressure by about 2.6%. No coarse
  plateau is treated as combined accuracy. Fixed-domain final mesh changes
  are 0.533% load and 0.646% peak pressure; outer-grading refinement changes
  load by another 0.366%. No asymptotic order or rigorous total bound is claimed.
- Extending only the inlet from label 32 to 128 shifts load by 2.074%,
  transverse extension by 0.333%, and outlet extension only by roundoff.
  Simultaneous effects need not add linearly.
- The largest uniform coupled case (129x129, prescribed h0=0.1 um, E*=1 GPa)
  has Q=0.002328762465 N, hmin=0.112047199 um, pmax=0.162668923 MPa,
  max mass residual 8.39e-12 and net volume flow 3.24e-27 m^3/s. Nevertheless,
  its load changes about 13.3% from extent 8 to 16. It is not a fixed-load
  domain-independent benchmark.
- A fine 65x65 cold Newton case exhausts the existing cap. Its failed fields
  and 30-step history are saved; the separate prescribed-offset Picard
  reference, with tighter mass convergence for the study's relative criterion,
  recovers it within existing per-stage budgets. No iteration caps or acceptance
  thresholds are relaxed. Larger-domain far-corner slopes are also inconsistent
  with blindly assuming a small-slope lubrication far field.

`docs/VALIDATION_REPORT.md` section 5 gives complete assumptions, grids,
boundary flows, source-truncation and error-budget tables, front brackets,
failure/recovery evidence and reproduction. The final run is in
`results/farfield_budget_20261026_final/`: 25 accepted states, 2 explicitly
residual-rejected candidates, 11 figures and portable SI NPZ/JSON data.
Representative load/error-budget figures were inspected; source hashes match.

Next action: resolve far-field linear accuracy against the original flux
residual, and independently justify coupled outer boundary / graded elastic
treatment with a physical applicability and mesh/domain error budget. Keep
this milestone open. Pressure-dependent viscosity/density are subsequent
work only after appropriate domain verification; none is added here.

Verification: `ruff check .` clean; `pytest -q` 282 passed, 62 optional
PyTorch/device skips (63.66 s). Optional signed full-film CUDA/HIP work and
the original uniform CPU numerical solver remain preserved. No drivers,
system packages, result baselines or published history were modified.

## Reservoir/flux conditioning milestone (2026-10-26)

Starting from 78f83143cdeaebf5d86029b19d8ac102d0615a89, the new
`examples.run_flux_conditioning` analyzes all 27 preserved far-field states
and runs bounded same-grid controls, physical-flux corrections and independently
matched boundary tests. No domain, tolerance or iteration cap is increased.

Completed and numerically verified:

- Separate SI Couette/Poiseuille/net inlet and outward outlet/side budgets,
  contribution maxima, cancellation, original continuity, wider evaluation
  and pressure-ULP sensitivity. Point inlet cancellation stays about 3.46,
  unlike the strongly cancelling analytical 1-D limit. Large h^3 contrast
  and pressure-state accuracy matter; wider reporting alone is insufficient.
- Exact nested-cell force identity: the old 1.174% rigid and 13.259% coupled
  changes comprise about 38%/39% added-area load and 62%/61% shared-domain
  readjustment, principally peripheral. A same-grid rigid control grows
  12.904%, showing the large sensitivity already without elasticity.
- Up to three optional physical-flux corrections lower label-192 continuity
  from 1.53e-8 to 4.76e-9 under the original 1e-8 criterion; label 256 still
  fails at 1.71e-8. Default behavior stays unchanged, and raw rejected states
  are retained separately. Wider residual precision is explicitly checked;
  states/corrections remain float64. Load changes are only at roundoff.
- Prescribed-film pressure-edge matching passes an exact nonuniform test,
  a mesh-refined independent 1-D analytical window and a finite rigid point
  restriction checked additionally against the original uniform solver.
  Matched 1-D force errors are below 0.1% on the three 129-node windows;
  the point trace recovers its reference to roundoff. Neither is a new
  standalone point far-field law; known exterior load is accounted for.
- Documented reservoir, supply/starvation and computational-cut distinctions.
  Preserved coupled CPU, free-space FFT and optional signed full-film GPU code.

Evidence: `results/flux_conditioning_20261026_complete/`, with 41 SI NPZ
files, 17 figures, raw source-budget JSON/input hashes and current source
provenance. Existing results are untouched. Report section 6 gives exact
units, conditions, corrections, controls and reproduction. The original
section-5 rejections remain historical evidence, not silently relabeled.

Still open: the combined mesh/domain target and physically justified point
outer response. One recovered sub-1% increment does not establish two
successive resolved increments; the next candidate remains residual-rejected.
Large far-field slopes also limit the physical interpretation. Known-trace
matching borrows exterior information rather than deriving it. No graded
coupled elasticity or infinite-domain physical validation has been added.

Next development action: derive and benchmark a point-specific outer response
for explicit physical reservoir/geometry assumptions, including exterior
pressure/load and free-space elastic sources. Verify mesh effects and
original SI flux independently before coupling it. Keep the label-256
algebraic limitation visible. Constitutive laws and GPU JFO remain deferred.

Final checks: `ruff check .` clean; complete `pytest -q` 294 passed,
62 optional PyTorch/device skips (67.36 s). Twelve new regressions and all
benchmark stages pass their stated checks; the largest corrected candidate
remains explicitly rejected rather than counted as domain-validation success.
Representative final figures and source provenance were inspected.

## Finite-reservoir response milestone (2026-10-26)

Implemented a prescribed-film 2-D exterior response beginning at e666ff9.
The full pressure/content constraints are condensed per active set; exterior
pressure, supply and cavitation are computed without importing the larger
reference trace. The fixed physical ambient reservoir is +/-8L,+/-8Ly,
65x65 with dX=0.25 and the established h0=0.1 um point geometry/fluid.
Cuts at labels 1/2/3 recover independent uniform JFO pressure/load to roundoff,
with maximum original mass defect 1.79e-12. Source-cell partitions retain
exterior force and selected-target elastic deformation, independently checked
against uniform FFT. No coupled solve or driver/system change is made.

Evidence: `results/exterior_response_20261026/`, four SI field files, four
figures and a provenance/audit/history JSON. Numerical cut independence is
verified for this finite problem; continuum/physical far-field validation
remains open. Cost is bounded by 20,000 nodes, 100 active sets, 256 response
columns and 64 MiB estimated dense response work, plus sparse factor storage.
No acceleration claim is made; an exterior system is still factored.

Next action: retain the same physical reservoir and inner nodes while testing
controlled graded exterior approximations against an independently resolved
uniform reference. Measure mesh, pressure/load, supply/front and exterior
source errors separately. Do not integrate into coupled JFO until these pass.

Milestone verification: Ruff clean; full pytest 298 passed, 62 optional
device skips (70.66 s). Four new regressions pass; all three benchmark cuts
pass original SI and independent-reference criteria. Source hashes and final
figures were checked. This verified finite-reservoir step precedes the next
outer-mesh approximation study.

## Fixed-reservoir graded exterior milestone (2026-10-26)

Continued after f5ab34f with independent uniform references at dX=.5,.25,
.125,.0625 on the same +/-8L,+/-8Ly physical reservoir, then nine graded
response candidates with separate core spacing and outer-growth controls.
The finest 139x139 candidate, within the unchanged 20,000-node/64 MiB dense
work caps, differs from the independent 257x257 reference by 0.129% load,
0.056% shared-core pressure, 0.065% total center deformation, 0.177% exterior
source force and 0.139% exterior center deformation. A fixed physical supply
section differs by 0.00611%; 65 shared core rows have overlapping matching
front brackets. Original SI mass/constraint checks pass on all nine cases,
but five fail the separate field-error criteria and remain explicitly flagged.

Evidence: `results/exterior_mesh_20261026_verified/`, 13 raw SI states,
five figures and complete audit/history/source/mesh data. Report section 8
separates original conservative faces from the fixed-section diagnostic and
records reference mesh uncertainty. The last uniform load change is 0.4905%,
not a rigorous continuum error bound. Existing results, including incomplete
development checkpoints, are preserved. No coupled JFO/FFT/GPU code changed.

Next development action: independently verify displacement at all required
inner targets and the film-dependent exterior response/derivatives against a
full uniform coupled finite-reservoir reference before integrating it. Keep
reference, exterior/core mesh and nonlinear errors distinct. A further uniform
halving needs 263,169 nodes, beyond the 70,000-node reference-study budget;
use a verified bounded alternative rather than increasing limits silently.
Physical infinite-domain validation and the old large-domain label-256 issue
remain open. Constitutive physics and GPU JFO remain deferred.

Milestone verification: Ruff clean; complete pytest 300 passed, 62 optional
device skips (70.68 s). Independent reference/outer-refinement and diagnostic
flow/front regressions pass. All source hashes and 13-state/five-figure
manifest checks pass; coarse field-error failures remain visible.

## Exterior coupling prerequisites (2026-10-26)

Continued from 97e38db. Added a conditional prescribed-film exterior tangent
with the actual recorded wet/dry set, independently checked by paired
nonlinear solves for inner and upstream exterior film perturbations on uniform
and graded grids. Analytic force directions are also independently integrated
and compared. Added bounded direct retained/exterior source evaluation at
every inner target: 2048-target and 20-million-pair caps, batches of 32,
no dense kernel and no unequal-cell FFT.

Evidence: `results/exterior_coupling_audit_20261026_verified/`, 13 raw SI
archives, two figures, perturbed roots/audits, source/runtime hashes and an
independently rerun unchanged full coupled reference with its histories.
Uniform direction pressure errors at the last amplitude are 8.29e-8 and
8.16e-11. At the full coupled reference's frozen film the exterior pressure
error is 4.36e-15 relative, load matches to reported precision, and all 289
inner direct displacements match coupled FFT within 7.28e-23 m.

Still unimplemented: a new nonlinear exterior-coupled root and a consistent
graded source/target film map throughout the exterior. Fixed-active-set
derivatives do not cover front switches. These are prerequisites, not a
claim of coupled domain independence or an infinite reservoir formulation.

Next justified action: first verify a bounded, globalized exterior nonlinear
iteration on uniform finite reservoirs against the full coupled reference.
Independently audit original flux, load, film positivity and full source
coupling through active-set changes. Only then port to a verified graded
full film map, including exterior-target displacements/derivatives. Preserve
existing coupled/GPU code and all prior numerical limitations. No new
constitutive law or GPU JFO work is justified by these partial checks.

Milestone verification: Ruff clean; full pytest 304 passed, 62 optional
device skips (79.99 s). Four new uniform/graded derivative configurations
pass. All final benchmark acceptance flags, original perturbed-root audits,
recorded active sets, source hashes and 13-state/two-figure checks pass.
No nonlinear condensed-exterior coupled root is claimed from this evidence.

## Uniform exterior nonlinear coupling milestone (2026-10-26)

Continued from 39b8703 with a separate bounded prescribed-h0 Picard
experiment. Every step recomputes exterior pressure/content and full-source
uniform FFT film throughout the physical reservoir. The original monolithic
solver is unchanged and independently cold-started on each physical mesh.
33x33 cut-1/cut-2 probes give identical load to reported precision; 65x65
and 129x129 probes independently converge within existing caps. All physical
local/global/continuity/complementarity and film-feasibility criteria remain
unchanged. Full histories, last-candidate failure retention and all-inner
source/FFT audits are retained. No performance acceleration is claimed.

Evidence: producer `results/uniform_exterior_coupling_20261026_refined/`,
eight SI states and two figures. Its fine monolithic reference passes the
old solver's stopping tolerances but fails the stricter independent local
flow audit (3.50e-10 vs 1e-10), and remains explicitly rejected. A separate
reaudit uses only that independent reference as a warm start, tightens its
mass solve to 1e-10, and recovers it with one additional Newton correction.
No exterior root is used to seed the reference, no candidate is recomputed
or altered, and no tolerance is relaxed. Original rejected data/histories
are preserved. Authoritative reaudit:
`results/uniform_exterior_coupling_20261026_checked/`, with nine SI states,
a reference-comparison figure and input/source hashes.

All four exterior roots pass comparison against the audited independent
references (pressure/load errors below 4e-10). Total outer iterations are
108/108/107/103 across five compliance stages, at most 28 in a stage.
The fine case remains within 20,000 nodes and response work limits; it is
computationally expensive, not a production acceleration. Mesh load changes
shrink from 6.06% to 1.58%; the 1% coupled mesh target is still not met.
Finite-reservoir cut independence does not establish a physical infinite
point-domain limit or classical EHL accuracy.

Next justified action: verify a bounded full graded source/target film map
and its nonlinear derivatives, preserving source-cell force and displacement,
before graded coupling. The finest graded rigid grid has 19,321 nodes;
a naive complete direct map would need 373,301,041 source-target pairs,
exceeding the 20-million-pair direct budget and 2,048-target cap. Develop and
independently benchmark a mapped/multilevel alternative instead of silently
raising limits or applying the uniform FFT to unequal cells. Coupled mesh
accuracy needs its own budget; another uniform exterior halving exceeds the
20,000-node cap. Keep physical-reservoir dependence, old label-256 precision
limitations and generalized front/globalization work visible. Piezoviscous
physics and GPU JFO remain deferred.

Final milestone verification: Ruff clean; complete pytest 306 passed,
62 optional device skips (75.11 s). Independent-root and failure-retention
regressions pass. All four final candidates and three audited references
pass original criteria; the original fine reference rejection, raw fields
and its one-correction recovery remain separately preserved. Producer and
reaudit hashes/field counts/figures were verified and representative final
plots inspected. No graded nonlinear or infinite-domain validation claim
is made from this uniform finite-reservoir experiment.

## Pressure-dependent properties: authorized priority change (2026-10-27)

The user explicitly reprioritized the next three milestones after abf2a25:
(1) independently benchmarked SI density/viscosity laws and derivatives;
(2) conservative pressure-dependent prescribed-film JFO with independent
mass/constraint/derivative checks; (3) initial coupled pressure-dependent
uniform finite-reservoir cases with continuation and independent field/load
checks. Graded elasticity remains deferred. The existing 1.58% coupled mesh
uncertainty and physical reservoir assumptions stay documented; constitutive
work does not claim to resolve them or to match classical EHL data already.

Current action: verify original-source constants/units, implement/test the
standalone laws first, then commit/push each independently verified milestone.
Use bounded single-thread NumPy/SciPy runs and preserve every baseline. If
interrupted, resume the first unfinished milestone here rather than restarting
the far-field investigation. Weekly account allowance is not visible to the
agent; no quota-fit guarantee is made.

Milestone 1 complete: SI constitutive laws, analytic derivatives, independent
high-precision/finite-difference checks and source-unit resolution are in
`docs/CONSTITUTIVE.md`. Evidence: `results/constitutive_20261027_verified/`.
Ruff clean; full pytest 308 passed, 62 optional device skips (85.23 s).
Next: conservative variable-property prescribed-film mass flow, including
an independent pressure-driven reference and constant-property JFO parity.

Milestone 2 implemented and benchmarked: pressure-dependent prescribed-film
JFO now conserves SI mass using rho in both mobility and entrainment. The
independent potential-integral channel converges with final pressure/flux
errors 6.41e-10/4.10e-8. Point cases reach 24.3 MPa and eta/eta0=1.70;
physical audits pass, while the last 8.63% load and 14.75% peak mesh changes
remain open. Evidence: `results/property_reynolds_20261027_verified/`.
Next action after final regression/commit: coupled uniform variable-property
cases, independent constant-property monolithic parity, full source/film and
mass/load checks. Keep publication matching as subsequent verification.

Milestone-2 final checks: Ruff clean; full pytest 314 passed, 62 optional
device skips (87.60 s). All channel/reference and original physical audits
pass; point mesh accuracy is separately flagged false. Proceed to milestone 3.

Milestone 3 implemented: uniform elastic/material continuation now updates
full-source FFT film around the pressure-dependent JFO solve. Constant-law
monolithic parity and a separate complete nonlinear small-grid reference
pass (pressure disagreement 1.60e-10 relative). Full pytest 316 passed,
62 optional skips (94.98 s); Ruff clean. Completed 17/33 coupled runs are
preserved in `results/property_coupling_20261027_verified/`; a bounded 65
case is being added in `results/property_coupling_20261027_fine/` before
final documentation/commit. No published-table or mesh-accuracy claim yet.
If interrupted, finish that benchmark's audits and record its limitations;
all three physics components are now implemented, independently checked.

All three authorized material milestones are complete as initial numerical
components. The final 65x65 coupled run in
`results/property_coupling_20261027_fine/` passes original physical audits:
pmax=19.7907 MPa, eta/eta0=1.54673, rho/rho0=1.011488,
Q=.2191838031 N and hmin=.113147175 um. Seven SI archives and seven
figures retain fields, histories, independent references and a failure probe.
The last load/peak mesh changes are 7.34%/10.19%; the 1% target is false.
No publication/strong-load accuracy claim is made. Source hashes/manifests
and representative final plots were verified. Full pytest 316 passed,
62 optional device skips (94.98 s); Ruff clean.

Next justified action: benchmark-matched material/geometry/supply selection,
then independently verified positive-load control and bounded continuation
for the pressure-dependent coupled model toward a published classical EHL
case. Keep finite-reservoir and mesh errors separate. Graded elasticity and
GPU JFO stay off this critical path until measured benchmark errors justify
them. Do not restart the completed isoviscous far-field investigation or
require another user prompt between already-authorized increments.

## Pressure-dependent load control (2026-10-27, complete)

Authorized next milestone: prescribe positive force and solve the gap offset
for the new pressure-dependent JFO/elastic model. Start with a bounded nested
scalar root around independently converged prescribed-offset solutions,
holding SI domain/scales/fluid fixed. Every force evaluation must pass fresh
mass, complementarity, film/source and force-integration checks; failures
must retain diagnostics and never become successful root evaluations.
Benchmark known-offset recovery against the separate complete nonlinear
reference, then a distinct imposed force and bracket/failure/budget checks.
Current prescribed-offset solver cold-starts from positive rigid gaps, so
this first load controller will explicitly require positive offset brackets;
negative-offset/strong-load branches remain subsequent work, not silently
clamped. Preserve previous results and commit/push after complete checks.

The milestone is complete: `solve_property_at_load` uses bounded bracketed
force control with fresh physical audits and retained failed candidates.
A separate complete nonlinear reference recovers the known 100 nm offset
(relative error 1.57e-10). Two brackets independently reach 0.10 N at
h0=123.885855 nm on 9x13; the same force on 13x17 gives h0=160.621945 nm.
All final relative force errors are below 5.77e-12. The 29.65% offset mesh
change remains an accuracy limitation; force closure is not mesh validation.
Evidence: `results/property_load_20261027/`, 35 accepted force probes,
41 SI NPZ archives, three figures and a separately retained failed probe.
Source hashes and representative plots were checked. Ruff is clean; full
pytest: 327 passed, 62 optional device skips (188.72 s).

Next justified action: use the user's selected physical benchmark to match
fluid law, geometry, load, entrainment and supply, then perform bounded
fixed-force mesh/domain studies. Positive offset brackets are currently
required; signed-offset or strongly loaded branches need separate verified
continuation if the benchmark requires them. No classical EHL or physical
film-height accuracy claim follows from the present load-control milestone.

## User circular 200 N benchmark readiness (2026-10-27, complete; target open)

Use the user's 113 GPa contact-modulus convention explicitly: U=eta0 Ue/(E R),
W=Q/(E R^2), G=alpha E. Physical inputs are Q=200 N, Rx=Ry=15 mm,
E=113 GPa (alternative E'=226 GPa), Ue=2 m/s, eta0=.04 Pa s and
alpha=2.21e-8/Pa. Supplied correlation estimates are hmin=.278495 um and
hcentral=.477353 um, not independent numerical reference fields.

`Circular200N` records SI inputs, both dimensionless conventions and exact
Hertz scales. The assumed Roelands index is derived from the supplied
ambient logarithmic viscosity slope (z=.6713666711); it is not silently
left at the previous .68. Density uses the existing Dowson-Higginson law
and assumed rho0=850 kg/m^3; these choices remain unconfirmed lubricant
assumptions. No temperature or Barus law is inferred from alpha alone.

Run bounded positive-offset readiness probes before attempting a 200 N
scalar root. Keep physical bounds +/-3a and Hertz-based scales fixed;
independently vary mesh and retain every failed nested state. Do not claim
200 N closure or compare film errors to the correlation unless the full
mass/film/complementarity/force gates pass. If the positive-offset probes
fail to bracket 200 N, implement verified feasible signed-offset continuation
next, without treating low-force film values as a physical comparison.

Readiness assessment completed and independently audited on 17x25 and 33x49
nested grids, fixed +/-3a domain. Seven prescribed-offset roots pass original
mass/complementarity/film checks. At h0=.5 um, Q changes 1.69805->1.97006 N
(16.02%) on refinement; at .1 um the coarse Q is 3.33222 N and the fine
cold rigid/material solve overflows. The latter's exception chain, last
available partial fields and 123 property iterations are retained and
explicitly rejected. No audited bracket for 200 N exists in these probes,
so no scalar force solve or film-height accuracy claim is made.

Evidence: `results/circular_200n_readiness_20261027_final/`,
`results/circular_200n_readiness_20261027_refined/` and
`results/circular_200n_comparison_20261027/`; eight SI archives and one
inspected comparison figure. Seven saved-state audits independently check
mass, full-source film, sampled direct displacement and SI load. Source
hashes match. Seven new regressions verify supplied Hertz numbers, both
modulus conventions, ambient-alpha derivative and fixed-domain scale/grid
behavior. The case-registration/readiness milestone is complete; reaching
200 N remains open.

Next development action: implement warm-start signed-offset continuation
with positive total film, bounded load/material steps and retained retries.
First verify independent small-case parity/recovery, then attempt this
200 N case and separate mesh and physical-reservoir effects. The current
cold positive-offset limitation must be removed by verified solver changes,
not pressure clipping, force scaling or relaxed acceptance criteria.

Final readiness checks: Ruff clean; complete pytest 334 passed, 62 optional
device skips (205.30 s). All retained accepted states and comparison inputs
were independently re-audited; the overflow candidate remains rejected.

## Warm signed-offset continuation (2026-10-27, verified reference complete)

Roelands is now confirmed by the user. Retain the explicitly matched ambient
slope and the 113 GPa convention. Density parameters remain assumptions.
Implement a separate bounded analytic full-material/full-compliance Newton
reference on at most 400 interior nodes; leave the cold solver unchanged.
Include pressure-law and full-source FFT derivatives, independently checked
linear corrections, feasibility and true directional Armijo globalization.
Require a fresh physical/film audit of every warm seed and accepted root.
Follow signed offsets with film-limited steps and bounded rollback/retries;
measure force rather than rescaling pressure. First positive-offset parity
and a numerical-Jacobian signed-root comparison pass. A verified branch has
crossed zero offset and exceeded 8 N; the next step encounters a retained
line-search limitation. Complete the bounded final run and full tests,
document exact accepted/rejected states and commit/push the verified scope.
If interrupted, the checkpoints under `results/signed_200n_20261027_final/`
retain the last accepted root and each failed trial; do not label this 200 N
closure or physical film-height validation.

Signed-offset reference milestone complete: analytic material/elastic Newton,
seed auditing, positive total film, true correction and directional Armijo
checks, bounded rollback/retry continuation and independent signed-root
agreement are implemented. Full pytest 341 passed, 62 optional device skips
(267.32 s); Ruff clean. The numerical-Jacobian reference differs by 1.737e-11
in relative pressure on a saved negative-offset root.

Final evidence: `results/signed_200n_20261027_final/` and
`results/signed_local_reference_20261027/`. Fifteen accepted steps, nine
retained failed/retried proposals, 26 total SI archives including the
independent reference and one inspected figure. Source hashes match.
The final root is h0=-.3014203907 um, Q=8.9655393334 N, hmin=.1142840090 um,
pmax=713.916834 MPa; original mass/constraint/source checks pass. The declared
24-attempt budget ends with seven consecutive accepted small steps after
line-search retries. It does not reach -5 um or close 200 N. No physical
branch limit, mesh accuracy or film-height agreement is inferred.

Next action: continue from the audited signed root, independently improve
active-constraint step handling and replace dense corrections with a bounded
matrix-free/sparse route for finer-grid checks. Then use audited load-directed
steps/brackets toward 200 N, keeping force, mesh and physical-domain errors
separate. The current dense reference is limited to 400 interior nodes;
33x49 and larger grids are deliberately rejected rather than allocated.

## Scalable load-directed continuation (2026-10-27, verified bounded path)

Build on commit 08d64ce using the preserved 8.9655393334 N signed root as
coarse-grid input and the preserved 1.9700562924 N refined prescribed-offset
root. Input SI axes and archive hashes are checked; existing arrays are not
modified. Implement matrix-free material/elastic/offset Jacobian products,
sparse frozen-film JFO preconditioning and verified bordered Schur/GMRES
corrections. Preserve the dense reference's default cap and all original
physical/force criteria. Add bound-aware Armijo and selected active-constraint
recovery without clipping or lowering the film floor.

Small-grid finite differences, independent dense correction parity, forced
Schur fallback, known-offset recovery and Krylov/retry failure retention pass.
The authoritative run is checkpointing under
`results/load_directed_200n_20261027_final/`. Both 17x25 and 33x49 grids close
10 and 20 N with fixed physical bounds; the refined grid continues higher.
The coarse branch approaches the film floor on larger proposals. Retain its
rejected histories and compare only independently force-closed shared loads;
no matched-offset comparison or failed state may substitute for these gates.
Finish the bounded run, independent saved-field audits and full regression
suite, then document exact progress, remaining resolution/continuation limits,
commit and push. An earlier exploratory run is preserved separately.

Scalable load-directed milestone complete as a bounded CPU numerical path.
Matrix-free bordered material/elastic JVPs, sparse frozen-film preconditioning,
verified Schur/GMRES plus fallback, affine pressure/content/film bound steps,
original-directional Armijo and bounded force-step rollback are implemented.
Full pytest 347 passed, 62 optional skips (263.68 s); Ruff clean. The old
dense reference remains available with its default 400-interior-node cap.

Authoritative evidence: `results/load_directed_200n_20261027_final/` and
`results/load_directed_200n_20261027_audit/`. All 41 accepted states pass
independent original mass/film/boundary and SI force audits; 14 rejected
partial states retain full available nonlinear/Krylov/globalization data.
Four actual bordered fallbacks and 116 accepted shortened steps pass
independent history checks. Input archives are unchanged and source hashes
match. Two unsmoothed figures were inspected.

Coarse 17x25 closes 10/20 N and reaches 20.62890625 N before larger proposals
approach the film floor and exhaust Newton budgets. Refined 33x49 closes
2/4/8/10/20/40/80 N and reaches an accepted adaptive target of
100.4423828125 N (h0=-2.76927325835 um, hmin=.1375437173 um,
pmax=1406.190560 MPa). Larger proposals fail the unchanged true bordered
Krylov check; smaller retries recover progress until the declared attempt
budget for 120 N ends. The 200 N target remains unachieved.

Matched-force comparisons reveal large resolution error: at 10 N, coarse/
refined hmin=.105371/.280550 um; at 20 N, .00546368/.254703 um. The 1%
mesh criterion is false. The strongest refined contour has visible cell-scale
pressure variation, retained without smoothing. No physical film-height or
pressure accuracy is inferred from equation convergence.

Next justified action: strengthen pressure-law/elastic preconditioning and
scaling against the archived high-load true-Krylov failures, and independently
verify finer-grid warm-transfer/repair. Resume from audited accepted roots,
compare grids at force-closed shared targets, and investigate the pressure
variation/resolution error before a physical 200 N comparison. Do not relax
force/mass/complementarity/film tolerances, raise the floor, or change fluid
laws to bypass the measured limitations.

## Pressure-law/local-elastic preconditioning (2026-10-27, complete)

Keep the earlier frozen-property option as the default and add explicit
material and local-elastic sparse pressure tangents. Independent SI face
finite differences and dense bordered parity pass; complete equations/JVPs
are identical across modes. An archived failed 106.375 N correction still
fails with the old preconditioner, but passes the same true-residual check
with both new modes. Full-model continuation, restarted only from the
preserved accepted 100.442 N root, closes 120, 160 and 200 N on 33x49,
with 11 accepted steps and no rejected force proposals. This establishes
200 N equation/force closure on that grid, not mesh/physical accuracy.
The independent saved-state audit passes; full regression verification is
running. Finish reporting, commit/push this milestone, then independently
verify finer-grid transfer/repair and a matched 200 N refinement.

Final milestone checks: Ruff clean; full pytest 352 passed, 62 optional
device skips (261.86 s). Eleven independent archive audits, recorded source
hashes and raw pressure/film/restart figures pass inspection. The 200 N
force target now closes; the coarse pressure variation and film-height
accuracy remain open. Continue with verified finer-grid initialization.

## Finer-grid warm initialization/repair (2026-10-27, verified on 65x97)

The 200 N sparse-tangent milestone is committed/pushed as f04a7c5. Add an
explicit unaccepted interpolation type, audit the source root, preserve its
SI force on nested fixed-reservoir grids, and solve the full target equations
before accepting any transferred state. Existing root-seed auditing remains
strict. Source pressure/content and signed offset are not clipped or lifted.

Direct 65x97 repair initially exhausts 30 corrections; its guess and failed
partial fields/histories are saved separately. A 10 N initialization attempt
also stalls with tiny feasible steps near active fronts. Safeguarded active
lookahead now keeps those feasible steps as backups while trying novel active
models under original merit/feasibility checks. It reaches 200 N on 65x97 in
nine corrections/18 linear models. Independent saved-field audit passes.
The original failures remain rejected and are reproducible with
`--no-active-lookahead`; their partial states are never reused as roots.

Evidence: `results/load_refinement_200n_20261027_final/` and its `_audit/`.
The same source is also being tested with factor-three nested refinement,
97x145 (14,065 physical nodes, below 20,000). Finish that bounded run, archive
audits, final full tests and matched-load reporting, then commit/push.
The minimum-film change from 33x49 to 65x97 is still +730.9%; equation
closure is not mesh accuracy. Pressure variation remains visible.

The independently verified transfer/active-repair milestone is complete on
65x97: 200 N closes in nine corrections/18 linear models, with max original
mass 1.188e-15, relative local defect 4.447e-15 and true linear error below
8.243e-10. Five new regressions pass; full pytest 357 passed, 62 optional
skips (299.96 s), Ruff clean. Source hashes and independent saved-state,
force/source/globalization audits pass; two raw figures were inspected.

At the same 200 N and physical reservoir, hmin changes .0196093->.162938 um,
central film .332082->.442995 um and peak pressure 1725.25->1741.10 MPa.
The 1% mesh target is false and cell-scale pressure variation persists.
No physical validation claim is made. Preserve the failed pre-lookahead
repairs and every unaccepted initialization; only the fully audited repaired
root may seed subsequent calculations.

The separately bounded factor-three 97x145 case remains in progress under
`results/load_refinement_200n_20261027_factor3/`; its initialization is saved,
but no final root is claimed yet. Complete its existing solver budget and
retain the result/failure history. Next assess that matched-load resolution
change and investigate conservative transport/discrete stability of the
pressure pattern before modifying physics or interpreting film correlation
agreement. Do not silently increase the node or iteration caps.

## Recovery and independent transport consistency (2026-10-27)

Recovered GitHub develop at b6daed0 in a separate worktree, preserving the
original staged HIP work. The production 200 N archives and pending 97x145
checkpoint are absent from this workspace; that run cannot be resumed or
its saved-state audit reproduced here. No third-grid root is claimed.

Added an independent smooth SI continuum-source check of the existing
pressure-dependent face-flux stencil and a uniform alternating-pressure
linear probe. Full-film convergence approaches order two; smooth variable
content approaches order one. Centered density transport has an alternating
null response, while diffusion matches its nonzero analytic symbol. This
is limited stencil evidence, not coupled stability or physical validation.
Four regressions cover both orders and the separate tangent responses.
See PHYSICS.md for inputs, evidence, reproduction and limits.

Next: recover the original source/checkpoint archives, complete the bounded
97x145 repair and audit all accepted matched-force fields. Then assess the
complete coupled transport/elastic tangent and active fronts at those roots,
and separate reservoir sensitivity from mesh error. Do not change transport
or infer pressure-pattern causality from the smooth probe alone.

Final verification: Ruff clean; full pytest 361 passed, 62 optional device
skips (269.22 s), with BLAS/OpenMP limited to one thread. The standalone
four-grid probe completed with runtime/source provenance under
`/tmp/ehl-transport-consistency-verified/`; no simulation output is committed.
Production refinement and archive-dependent audits remain unfinished.

## Fresh 200 N source regeneration (2026-10-27)

The previously missing 33x49 source and 65x97 refinement have now been
regenerated from a cold prescribed-offset solve, rather than inferred from
documented numbers. All 44 accepted load-continuation roots and the repaired
65x97 root pass independent saved-state and globalization audits. Fresh
200 N film/offset values reproduce the earlier reports; pressure variation
and the failed 1% mesh criterion remain. Source/field hashes and reproduction
scripts are copied to `results/recovered_200n_20261027/` in the original
project checkout, preserving the staged HIP work and existing baselines.
See VALIDATION_REPORT.md section 20 for the exact bounded path and scope.

The fresh 97x145 repair has now exhausted its unchanged 30-correction
budget and remains rejected: mass_maximum=.0643674, relative local mass
defect=.440414 and complementarity=.107005, despite exact 200 N force.
All 240 linear models pass the true correction check (max 2.607e-10),
but accepted steps repeatedly collapse toward roundoff. Its initialization,
failed partial fields, full history and independent failure audit are saved.
A third-grid mesh-convergence claim is therefore still unavailable.

Next: independently verify active-constraint/roundoff stagnation handling
against this saved failure before tuning preconditioning or transport.
Preserve the original reference and unchanged physical acceptance gates.
Only accepted force-closed roots may enter subsequent mesh/domain studies.
Final verification: Ruff clean; full pytest 361 passed, 62 optional device
skips (285.51 s). No production numerical changes were made.

## Active-lookahead candidate selection (2026-10-27)

The archived 97x145 failure reveals a candidate-selection defect: iteration
zero defers an original-model step reducing merit 4.413396e-5 -> 4.294239e-5,
then accepts a final model at 4.413396e-5 instead. That final acceptance
prevents the existing fallback from restoring the better verified candidate.
The best policy now compares both candidates, marks superseded acceptances,
and rejects state/merit equality caused by rounding. Six targeted cases
cover selection, no-progress rejection and the explicit legacy reference.
Original physical gates, Jacobians, correction accuracy and caps are retained.

The 65x97 200 N replay remains bitwise identical in pressure/film, with
nine corrections/18 models and a passing independent saved-state audit.
The 97x145 replay supersedes 16 worse final candidates, accepts 17
strictly merit-decreasing corrections and then rejects its partial state
when four tried active models have zero feasible fraction-to-boundary
steps. Its 112 linear models remain accurate (max true error 2.181e-10).
Final merit improves from the legacy 4.091610e-5 to 2.756063e-5, but original
mass_maximum=.0495271 and complementarity=.0941517 still fail; no third-grid
root or mesh accuracy is claimed. Input arrays are identical to the legacy
run. Both failures remain preserved; independent history checking verifies
the minimum verified merit candidate wins at every accepted correction.

Next: localize the pressure/content constraint blocking all final directions
and benchmark targeted active pivots at that bound, including roundoff and
cycling cases. Preserve the legacy and best-candidate references, original
acceptance gates and existing budgets; do not bypass the failure by clipping.
Final checks: Ruff clean; full pytest 367 passed, 62 optional device skips
(310.29 s). Evidence and code snapshots are saved under
`results/lookahead_selection_20261027/` in the original project checkout.

## Targeted content-bound recovery (2026-10-27)

The final best-candidate 97x145 failure is blocked at physical (y,x) index
(62,86): theta reaches -1e-10, P=.0167591, and the original accurate Newton
direction has dD=.354948 (outward across D<=1+1e-10). The old recovery only
handles proposed negative P/D and therefore misses this upper-D bound.
A diagnostic single-cell full-film pivot removes the zero step while
retaining the original slope/true-JVP checks; another nearby content bound
then becomes limiting. The saved failed state is used only for diagnosis.

Explicit repair now optionally prioritizes earliest affine content blockers
within the original content tolerance, solves the selected full-film model,
and retains the previous best-candidate/legacy policies via explicit flags.
Five analytic cases verify targeted root recovery, simultaneous blockers,
competing bounds, nonempty-content exclusion and failed-cycle retention.
No equation, floor, physical gate or iteration budget is changed.

The 65x97 replay remains bitwise identical, with nine corrections/18 models,
no content pivots and a passing independent archive audit. The 97x145 repair
now closes 200 N in 28 corrections/141 models within the unchanged budget,
with nine content-bound pivot proposals. Its independent field/history/
force/source audit passes: max original mass 2.643e-15, relative local
balance 6.225e-15, complementarity 1.493e-28 and max true correction error
9.754e-10. Input arrays are identical to both preserved failed baselines;
neither rejected partial was reused as an accepted seed.

Matched 65x97->97x145 changes are hmin .162938->.187512 um (+15.08%),
central film .442995->.396128 um (-10.58%) and peak pressure
1741.100->1716.684 MPa (-1.402%). Raw centerlines retain cell-scale pressure
variation. The 1% mesh gate is still false; no continuum order, physically
resolved pressure spike or film-height accuracy is claimed.

Next: benchmark conservative transport/discrete stability at these accepted
high-load roots before changing the stencil. Separate reservoir sensitivity
from mesh error and retain both older recovery policies. Physical validation
remains open. Evidence/code snapshots, both accepted replays, independent
audits and the unsmoothed three-grid plot are preserved under
`results/content_bound_pivots_20261027/` in the original project checkout.
Final checks: Ruff clean; full pytest 372 passed, 62 optional device skips
(307.78 s), one BLAS/OpenMP thread. Production equations and budgets are
unchanged; only bounded model selection has been extended.

## Windows recovery and loaded-root transport audit (2026-10-28)

Starting at 5c9d723, the missing archives were regenerated with the registered
R=15 mm, E*=113 GPa, G=2497.3, 200 N case. New reusable recovery orchestration
cold-starts the 33x49 prescribed-offset source and reproduces 44 accepted
local-preconditioned load steps. Every accepted state is checkpointed. The
existing factor-two/three repairs then recover 65x97 and 97x145 roots within
the original nine/28 correction and 18/141 model counts. Separate archive
audits pass for all 46 accepted roots. Reproduced film values match the
reported values; no missing root was reconstructed from a correlation or
accepted by interpolation. Production solvers, stencils and budgets are unchanged.

Added an independent seven-term SI directional flux decomposition, tested
against flux finite differences and an analytical alternating-pressure symbol.
At all three accepted 200 N roots, five zero-force, zero-edge pressure probes
exercise density/viscosity, diffusion, advection and full-source elastic film.
The independent mass action agrees with the analytic JVP within 1.62e-14
relative; best feasible centered residual differences are below 9.41e-9.
Both global and centerline raw alternating projections are reported because
opposite transverse phases can cancel in a global projection. The finer-grid
x-centerline projections remain .33518/.30067, versus .001987/.001042 for
the sampled dry Hertz reference. The latter is an aliasing reference, not an
EHL solution. These are diagnostics, not a stability or causality proof.

Elastic film contributions remain non-negligible: for alternating x probes,
their action norm relative to frozen-film material action is .889/.250/.109;
for smooth x probes it is 5.15/2.80/1.81. The earlier uniform frozen-film
density null mode therefore cannot stand in for the loaded coupled analysis.
The production pressure pattern remains unresolved; no transport change,
filtering, clipping or physical film-height claim is introduced.

The optional CUDA cross-check uses the RTX A2000 only for deformation of
accepted pressure fields and five pressure directions per grid. Float64 root
displacement differences are below 2.55e-21 m; direction differences below
1.45e-24 m. The production material/JFO continuation remains CPU-only.

Evidence: `results/recovered_200n_20261028*` and separate `_audit` directories;
`results/loaded_transport_20261028_final` contains all diagnostic arrays,
source hashes and the inspected raw three-grid plots. Recovery source
snapshots and SHA-256 manifests retain provenance; generated data are not
committed. New output directories are required. Validation report section 23
and README document reproduction without the lost archives.

Next: compare resolved pressure wavelengths and feasible active-front
directions at these accepted roots, then perform separately verified
fixed-spacing inlet/outlet/transverse extent changes. Do not infer temporal
stability from a steady Jacobian or change the stencil solely to suppress
the plotted pattern. The next integer nested mesh would exceed the existing
20,000-node cap; plan and verify resource/scaling changes before raising it.
Mesh/domain and physical validation remain open.

Checks: Ruff clean; complete Windows CPU/CUDA pytest 439 passed, one skipped
(237.00 s), BLAS/OpenMP threads one. The skip is the wider-longdouble diagnostic:
Windows does not provide extra precision over float64. Six new diagnostic
regressions pass. Pre-existing tracked packaging metadata changes are preserved.
An explicit simulated interruption at the accepted 186.375 N root resumes
through four newly audited steps to 200 N; final pressure differs by
6.65e-12 relative L2 and offset by 1.27e-18 m from the cold path. The
loaded-root audit also passes with torch imports deliberately blocked.

Recovery package: `results/recovery_20261028_verified.zip` (7,887,923 bytes),
343 files verified against its SHA-256 manifest and ZIP CRCs, including exact
source snapshot at 47f70c2ae19b64d5cc065846a3ce4698347bacb2. Archive SHA-256:
`10c55aab7b0f963d9713db798f57fc80bfa22ecf40924510c9c5a9abb39beaf6`.
The package is local/Git-ignored; only the reproducible code, evidence and
archive identity are committed. No off-machine synchronization is asserted.

## Resolved carriers, fronts and material reservoir budget (2026-10-28)

Starting at 9afbd68, added fixed physical sine/cosine pressure carriers at
wavelengths a, a/2 and a/4, with explicit four-cell sampling omissions and
separate Nyquist references. These are not a convergence fit.
Added one-sided bound-feasible rupture/content probes
and an exact min(P,D) directional derivative check. Production fields are
not rounded into ties, filtered or changed. All 43 accepted-root probe checks
pass: complete mass decomposition error <8.94e-15, best feasible residual
differences <9.66e-9, front-only <1.09e-10. No reformation/exact tie is present
in these roots; analytic/reflected tests cover those paths separately.

The checked x-Nyquist mass gains are .169/.225/.371 times the corresponding
windowed a-wavelength cosine gains on the three meshes. This quantifies the
selected static responses; it does not establish a Jacobian spectrum,
instability or the cause of the pressure pattern. All accepted fields and
the pressure pattern remain intact.

Added an explicitly unaccepted same-spacing reservoir extension initializer;
existing fixed-reservoir interpolation and source-audit rules remain strict.
Six independent 200 N repairs use four/eight-cell inlet, outlet and transverse
extensions of the same 65x97 root. All pass original field/force and independent
saved-state/history/source audits within existing 30-correction/eight-model
budgets. The node cap remains 20,000; maximum tested target is 81x97.
Initializer tests verify exact coordinate/force preservation and independent
cold-root parity; no offset lift, pressure/content projection or new boundary
condition is introduced.

Largest tested minimum/central-film changes are .058302%/.156815%, versus
the earlier 15.08%/-10.58% finer-grid changes. Largest peak-pressure change
is .062652%; outlet extensions are invariant to roundoff here. Individual
boundary mass flows vary substantially. Thus the tested finite-reservoir
range is a smaller inner-field effect than the measured mesh error, not a
proof of infinite-domain or physical film-height accuracy.

Evidence: `results/wavelength_front_20261028_final`,
`results/material_reservoir_20261028` and `_cells8`, with separate
`_audit_final` directories and raw shared-node difference figures. Source
hashes are unchanged. Production residual/JVP, force/field criteria,
constitutive laws, preconditioners and nonlinear budgets are unchanged;
GPU work remains secondary and the material/JFO model stays CPU-only.

Next: independently benchmark a conservative transport alternative against
smooth source/symbol/constant-law limits before any adoption; retain the
current stencil as the reference. Continue matched-force mesh comparisons
only with verified resource/scaling changes before exceeding the node cap.
These diagnostics prioritize the unresolved discrete pressure pattern; they
do not justify tuning material laws or interpreting correlation agreement
as physical validation. Larger-domain and additional-mesh verification remain open.

Verification: Ruff clean; complete Windows CPU/CUDA suite 453 passed, one
skipped (237.98 s). The existing wider-longdouble diagnostic skips because
Windows supplies no extra precision. Fourteen new CPU regressions cover the
diagnostics and reservoir initialization/repair; optional torch remains optional.

## Isolated transport alternative and resource measurements (2026-10-28)

Starting at 6ff85dc, independently checked a conservative donor-capacity
candidate and analytic smooth flux JVP. Production stencils and Newton paths
remain unchanged. Nonuniform telescoping, scalar faces, constant-capacity
parity, stationary h*theta, discrete symbols, full/zero-material JVPs and
manufactured continuum-source tests pass. Forty-three loaded elastic/front
directions pass; no candidate root or physical improvement is established.
The candidate adds first-order numerical diffusion and loses the reference's
second-order full-film smooth capacity transport. A nonzero alternating
density-advection response is insufficient grounds for adoption.

Measured the existing local preconditioner block and bordered fallback at
the three accepted meshes. Finest sparse LU payloads are about 14/60 MiB;
81 float64 state vectors require 16.8 MiB. Payloads exclude peak workspaces;
they do not validate larger meshes or CUDA memory use. Matrix-free storage
remains essential: the finest dense full Jacobian would require 5.50 GiB.
No node cap or nonlinear budget is raised.

The existing cached FFT-friendly ElasticityOperator reproduces accepted
deformation to <4.9e-16 relative error. Isolated timings identify reusable
spectra and FFT padding as a promising CPU improvement before a GPU port.
These timings are not an integrated solver speedup. Material/JFO remains
CPU-only, while existing optional CUDA tests retain their prior scope.

Next bounded milestone: integrate the already verified reusable elastic
operator behind an explicit reference/cached CPU comparison, verify full
bordered products/corrections/globalization and matched-force roots, and
measure actual peak process memory and Krylov work before any >20,000-node
trial. Separately investigate a conservative higher-order transport option
with smooth-source and front/positivity checks; retain the donor candidate
as a diagnostic baseline. Mesh/domain and physical film accuracy remain open.

## Optional cached CPU material elasticity (2026-10-28)

Starting from 69b6a54, reused the existing verified ElasticityOperator behind
an explicit `elasticity_mode="cached"` option in material force Newton,
load continuation and unaccepted-guess repair. Default reference execution,
the original flux, constitutive laws, sparse preconditioning, physical gates,
30-correction/eight-model budgets and 20,000-node cap are retained. This is
CPU optimization, not a GPU material/JFO port or a new transport scheme.

Independent small-grid tests check the full elastic/material bordered product,
dense-reference correction, Schur fallback, strict film rejection, both
globalization checks, rejected trials, active backup, Krylov failure and
continuation retry mode/seed preservation. Matched-force saved 200 N roots
on all three existing meshes undergo identical perturbed-offset repair in
both modes, then independent original field/force/history/direct-source audits.
See validation report section 26 for actual timings, parity and OS memory.

Three measured repairs per mode after warm-up give reference/cached speedups
2.93x, 2.44x and 2.27x on 33x49, 65x97 and 97x145. Pressure differences are
<1e-14 relative, total-film differences <6.8e-21 m, h0 <8.5e-22 m. Finest
worker-lifetime resident peaks are 162.32/164.27 MiB, including startup,
warm-up and audits. This is measured local repair performance, not a cold-
continuation speedup or peak estimate for a larger grid. Complete CPU/CUDA
suite: 470 passed, one Windows longdouble skip (208.07 s); Ruff clean.
Seventeen new tests also pass with torch blocked.

Remaining accuracy work: investigate a higher-order conservative transport
candidate with independent smooth/front tests before adoption; reproduce
matched-force mesh trends using explicitly bounded resource controls before
attempting the next 129x193 mesh above the current cap. Peak-memory evidence
from local repairs does not validate that larger mesh or cold continuation.
Physical film accuracy and full material/JFO CUDA solving remain open.

## Bounded fourth-mesh attempts and multigrid foundation (2026-10-28)

Starting at 4b1c55c, added an explicit 30,000-node allowance, preserving the
20,000-node default and every original physical/nonlinear gate. The 129x193
target retained the same 200 N case and +/-3a reservoir. Two independent
initializations (65x97 factor two and 33x49 factor four) passed resource/
factor preflights but exhausted 30 Newton corrections. Rejected states and
full histories are preserved; neither is a converged fourth mesh. Independent
audits find scaled mass defects .002841 and .079187 despite force closure.
No convergence order or new film-height prediction is established.

The accepted three-grid comparison quantifies shared-node pressure L2
differences 31.44% and 29.90%. Minimum film changes decrease, but central film
and peak pressure are nonmonotone over all three grids. Provisional unequal-
spacing fits are explicitly unqualified; no stencil is changed to smooth
the profiles. Numerical accuracy and the origin of the pressure pattern remain open.

Implemented and independently tested CPU geometric Galerkin V-cycles for
the prescribed/frozen-film SPD Reynolds operator: bilinear interpolation,
transpose restriction, Galerkin coarse matrices, symmetric damped Jacobi,
bounded exact Cholesky and true-residual checks. Smooth 33..513 square-grid
tests take eight preconditioned CG iterations across the range. Frozen
material-mobility surrogates converge in 21-22 iterations, with separate
known-pressure forward-error checks; full material derivatives are absent.

Optional MG also enters the existing signed full-film mathematical bordered
Newton solver through its pressure preconditioner, retaining nonsymmetric
GMRES, Schur/fallback, inexact forcing, dual line search and convergence
criteria. Zero/weak/moderate compliance and recovery tests pass. Small-grid
timings do not justify replacing default ILU: MG is slower on two tested
grids and only modestly faster on the largest. These are mathematical tests,
not physical 200 N material/JFO validation.

Next: develop and independently verify a pressure/content block preconditioner
that incorporates MG while preserving the material/JFO active constraints,
full elastic/material JVP and load border. Revisit 129x193 only with explicit
resource/iteration diagnostics and original gates. Nonlinear FAS, robust
anisotropic/high-contrast scaling, material/JFO MG and CUDA MG remain open.
Do not infer nonlinear convergence or mesh accuracy from elliptic MG speedups.

Verification: complete CPU/CUDA suite 490 passed, one Windows precision skip
(243.33 s); Ruff clean. Sixty-five resource/MG/monolithic tests also pass
with torch imports blocked. Validation report sections 27-28 retain actual
failed-refinement residuals and both useful and slower MG timings.

## Active pressure/content multigrid prototype (2026-10-28)

Continued from `1ab27ba` on `develop`.

Added a diagnostic-only `PropertyBlockMultigrid` inverse for the frozen
material/JFO pressure-content block. Boolean active pressure constraints enter
the SPD hierarchy before Galerkin coarsening. Known complementarity corrections
are eliminated exactly; projected pressure V-cycles and exact lower-triangular
cavitated donor-content solves form a fixed nonsymmetric block inverse. It
omits unknown cavitated-content coupling into full-cell mass rows. The complete
elastic/material Jacobian and force border remain outer Krylov operators.

Independent tests cover full, cavitated, front and disconnected active sets;
masked SPD/Galerkin structure; known-pressure recovery; linearity and exact
constraint rows; dense surrogate parity at the exact coarse level; material
JVP finite differences; and true-residual/dense-reference checks for both
Schur-reconstructed and full bordered GMRES corrections on a small material
case. This is algebraic verification of a prototype, not nonlinear JFO MG,
129x193 convergence, timing/scaling evidence or physical film validation.
Production solver selection, stencils, line searches, fallback paths and
resource/nonlinear acceptance budgets remain unchanged.

Next: compare this block inverse with existing frozen/material/local sparse
preconditioners on accepted and rejected loaded states, recording true Krylov
residuals, iterations, setup/application time and memory. Only after that
comparison should an explicit production option be considered, with complete
nonlinear feasibility, dual-globalization, recovery and continuation tests.
Do not infer material/JFO scalability from the masked SPD tests.

Verification on Linux CPU: repository-wide `ruff check .` and `git diff
--check` pass. With `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src`,
`.venv/bin/pytest -q` reports 440 passed, 62 optional GPU/backend skips
(332.47 s). The final targeted prototype run reports 13 passed (19.42 s),
including two transport-rejection tests added after full-suite collection.
The MG/prototype combined run before those last two cases reports 19 passed.
No GPU execution or loaded-state performance is asserted by these checks.

## Loaded-state block-MG comparison (2026-10-28)

Continued from `1432462`: added an isolated-process comparison runner for
frozen/material/local sparse full-border inverses and the active block-MG
prototype. It uses the complete material/elastic JVP, matched CPU caching,
independent true-residual checks and a known-direction probe. Accepted roots
and rejected partials retain separate source audits/classifications; reports
preserve hashes, raw vectors, Krylov failures, setup/action/solve timings and
worker-lifetime resident-memory measurements. Production equations, nonlinear
paths, acceptance gates and resource caps are unchanged.

Reproducible CPU command, from repository root with the optional GPU runtime
unneeded (the output directory must be new):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.benchmark_property_block \
  --input-directories \
    results/block_mg_inputs_20261028/accepted_33x49 \
    results/block_mg_inputs_20261028/accepted_65x97 \
    results/block_mg_inputs_20261028/accepted_97x145 \
    results/block_mg_inputs_20261028/rejected_97x145 \
  --output-directory results/block_mg_comparison_REPRODUCE \
  --repeats 3 --restart 60 --cycles 4
```

Input snapshots were extracted without alteration from preserved commit
`a4bee767fe01fc79793c20aec70ae359ea5d13c3`. The accepted 33x49 source is
`results/recovered_200n_20261027/regenerated_load_33x49` (last accepted state
`attempt_043/solution.npz`); the accepted 65x97 and 97x145 sources are
`results/content_bound_pivots_20261027/content_pivot_refinement_factor2` and
`content_pivot_refinement_factor3`; the rejected 97x145 source is
`results/lookahead_selection_20261027/best_candidate_refinement_factor3`.
Each input copy includes its original summary and selected state; the local
input manifest retains original Git paths and SHA-256 hashes. Inputs and
measurement outputs are Git-ignored, and no prior results are overwritten.

Measured outcome (three observations per worker, four states): material and
local full-border preconditioning pass both complete-JVP RHS checks in all
repeats. Local Newton iterations are 22/29/33 on accepted 33x49/65x97/97x145
roots and 31 on the rejected 97x145 partial; material takes 108/95/85/85.
Frozen and block MG exhaust 240 iterations on both RHS vectors throughout,
with true residuals near one. The current prototype is therefore not selected
for production. Lower MG payload/RSS does not compensate for failure to solve.
Exact timing, memory, forward-error and correction-parity results are in
validation report section 30; raw traces, source/vector hashes and inspected
plots are retained in `results/block_mg_comparison_20261028_final`.

Next bounded step: investigate a diagnostic pressure/content inverse that
retains material and local elastic tangent information, comparing it against
this measured reference with complete-JVP/force checks before considering
production integration. Keep existing local sparse preconditioning and every
nonlinear, physical and resource gate unchanged. No additional mesh is accepted
and no physical film-height or GPU material/JFO claim is added.

A separate original-FFT/SI-flux audit of all 32 saved directions confirms the
reported passing/exhausted classification; maximum independent mass-action
error is 5.22e-15 relative. Evidence and its reproduction script are retained
in `results/block_mg_comparison_20261028_audit`.

To recover the four input snapshots on a fresh clone, fetch the preserved
archive branch, then extract only the original summaries and selected states:

```bash
git fetch origin feature/hip-backend
python - <<'PY'
import json
import subprocess
from pathlib import Path

commit = "a4bee767fe01fc79793c20aec70ae359ea5d13c3"
root = Path("results/block_mg_inputs_20261028")
root.mkdir(parents=True, exist_ok=False)
paths = {
    "accepted_33x49": "results/recovered_200n_20261027/regenerated_load_33x49",
    "accepted_65x97": "results/content_bound_pivots_20261027/content_pivot_refinement_factor2",
    "accepted_97x145": "results/content_bound_pivots_20261027/content_pivot_refinement_factor3",
    "rejected_97x145": "results/lookahead_selection_20261027/best_candidate_refinement_factor3",
}
for name, source in paths.items():
    summary = subprocess.check_output(["git", "show", f"{commit}:{source}/summary.json"])
    data = json.loads(summary)
    accepted = [e for e in data["grids"]["refined"]["attempts"]
                if e.get("accepted") and abs(e.get("load_n", 0)/200-1) <= 1e-8]
    state = accepted[-1]["state_file"] if accepted else "failed_partial.npz"
    for relative, content in (
        ("summary.json", summary),
        (state, subprocess.check_output(["git", "show", f"{commit}:{source}/{state}"])),
    ):
        target = root / name / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
PY
```

This reads preserved Git objects without switching branches or replacing source
code. The benchmark recomputes original field/force/film audits and records
input hashes before accepting any classification. No generated state is
reconstructed from correlations or promoted by interpolation.

Verification: repository-wide Ruff and whitespace checks pass. Complete Linux
CPU suite: 459 passed, 62 optional backend/GPU skips (312.52 s), with
BLAS/OpenMP/MKL threads one. Thirty benchmark/prototype regressions also pass
as a targeted run (19.95 s). The 17 new benchmark regressions independently
check dense full-border parity, exact active/force rows, true-JVP corrections,
false-success/exhaustion reporting, source mutation/film/force gates, setup
rejection and retained worker failures. No GPU execution is asserted.

Local evidence archive: `results/block_mg_evidence_20261028_verified.zip`,
12,078,003 bytes, 151 files; every manifest member SHA-256 and ZIP CRC verified.
Archive SHA-256:
`a73459777143a34dd204f2210ff0cd946054ee8310593d32be0495a0279a8b44`.
It contains exact original inputs/provenance, raw comparison vectors/traces,
measured source snapshot, inspected plots, independent audit and published
validation source. The archive is Git-ignored; no off-machine copy is asserted.

## Tangent-preserving active reduction and nonsymmetric MG (2026-10-28)

Continued from `9150695`: independently implemented exact active-row
elimination with all material/local pressure and content mass couplings.
The n-unknown reduced block supports two explicitly selected diagnostics:
exact sparse LU, and a fixed nonsymmetric geometric Galerkin V-cycle with
ILU smoothing and bounded coarse LU. Neither is wired into production Newton.
Original frozen block MG, SPD Reynolds MG, residual/JVP, material laws, force
row, nonlinear budgets/gates and physical node caps remain unchanged.

The diagnostic runner retains its four historical default modes. To compare
new tangent hierarchies and exact-reduction controls with both sparse references:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.benchmark_property_block \
  --input-directories \
    results/block_mg_inputs_20261028/accepted_33x49 \
    results/block_mg_inputs_20261028/accepted_65x97 \
    results/block_mg_inputs_20261028/accepted_97x145 \
    results/block_mg_inputs_20261028/rejected_97x145 \
  --output-directory results/tangent_block_comparison_REPRODUCE \
  --modes local material local-reduced material-reduced local-mg material-mg \
  --repeats 3 --restart 60 --cycles 4
```

Use the existing unchanged input recovery instructions above; every output
directory must be new. Failed setup, exhausted solves and rejected physical
input classifications remain explicit. No coarse correction is interpreted as
a new physical state, and no failing MG inverse invokes the reduced-LU control.

Measured outcome: exact reduced LU retains both sparse references' iteration
counts on all four states and both RHS vectors. At the accepted 97x145 grid,
local inverse setup/application are 3.93x/4.61x faster, worker-lifetime RSS falls
271.97 -> 164.32 MiB, and factor payload falls 60.31 -> 5.79 MiB. This is an
isolated full-border diagnostic, not an integrated nonlinear speedup or a
validated larger-grid memory allowance. All original force/mass/film gates
and the rejected input's classification are unchanged.

Local tangent MG passes the 33x49 case (47/41 Newton/known-vector iterations),
but stalls at 240 on 97x145 and has coarse ILU failure on 65x97 and the rejected
partial. Material-only MG stalls on 33x49 and has coarse setup failures on the
other inputs. No regularization or fallback hides those outcomes. Exact
active-row algebra is verified independently; the mixed geometric hierarchy
is not robust enough for production.

A separate audit rechecks all 38 saved directions, confirms 34 passing/four
exhausted classifications, and retains five setup rejections. Independent SI
mass-action error is <=7.05e-15 relative; eight full/reduced inverse comparisons
also pass with sparse-surrogate residual <=1.85e-16. See validation report
section 31 for timings, memory scope, action differences and limitations.
Raw outputs/source snapshots and audit scripts are retained in new
`results/tangent_block_comparison_20261028_final` and `_audit` directories.

Next: introduce exact reduced LU as an explicit optional field preconditioner
with complete Newton feasibility/globalization/recovery/continuation tests and
independent matched-force audits. Retain the current production default and
fallback behavior until those checks pass. Treat phase-aware coarse spaces
and robust nonsymmetric MG as separate research work; neither unresolved mesh
accuracy nor physical film-height validation is advanced by linear speedups.

Verification: complete Linux CPU suite 499 passed, 62 optional backend/GPU skips
(333.63 s), with BLAS/OpenMP/MKL threads one. The targeted tangent/benchmark
run reports 57 passed (15.86 s), covering 36 new tangent tests and extended
benchmark paths. Repository-wide Ruff and whitespace checks pass; both raw
cost/status figures were visually inspected. No GPU execution is asserted.

Local evidence archive: `results/tangent_block_evidence_20261028_verified.zip`,
13,233,407 bytes, 162 files; all SHA-256 manifest entries and ZIP CRCs verified.
SHA-256: `939061f061cf1679bf65a1e1c450ea1dce13cdd0d0b4e46972e39db4da48a514`.
It retains unchanged inputs/provenance, exact measured sources, all worker
reports/vectors, inspected plots, independent audit and validation source.
Generated data/archive remain Git-ignored; no off-machine copy is asserted.

## Optional reduced field LU in actual material Newton (2026-10-29)

Continued from `5726ff8`: integrated exact active-row reduction as
`field_factorization="reduced"` in the material force Newton, continuation and
unaccepted-guess repair APIs. The default remains `"full"`. Frozen/material/
local sparse tangent and reference/cached elasticity selections are independent.
One already assembled sparse mass/constraint matrix supplies the reduced
factorization. Experimental MG is not selected by production.

Original true-JVP Krylov checks, both Schur solves, full-border recovery,
complete bordered correction check, strict total-film feasibility, both
line-search stages, active backups and continuation seed/retry rules remain.
Factor failures and failed true residuals are now retained in success/error
and nonlinear model diagnostics, including recovery through full bordered LU.
No physical equation, load/field gate, nonlinear budget or node cap changes.

Reproduce matched-force repairs on the existing three accepted inputs (fresh
output directory required). Both modes use cached CPU elasticity and the same
unaccepted +0.01 Href offset perturbation of each 200 N source:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.benchmark_reduced_material \
  --input-directories \
    results/block_mg_inputs_20261028/accepted_33x49 \
    results/block_mg_inputs_20261028/accepted_65x97 \
    results/block_mg_inputs_20261028/accepted_97x145 \
  --output-directory results/reduced_field_repairs_REPRODUCE --repeats 3
```

Each isolated worker warms once and measures complete repair calls, not just
linear inverse actions. Every returned state/history is independently checked
against the original SI mass/force/film and direct-source deformation gates;
all measured histories and pressure/content/film hashes are retained. The
parent verifies output identity and matched-force parity. Timings exclude
independent post-call audits; worker-lifetime RSS includes them and warm-up.
Historical linear timings are not substituted for actual Newton measurements.

Measured actual full/reduced median repair ratios are 0.927/1.140/0.997 on
33x49/65x97/97x145: slower on the coarsest case, modestly faster in the middle,
and effectively unchanged on the finest. Original Newton normally solves two
field blocks plus a load Schur response; prior isolated full-border inverse
speedups do not predict whole-repair performance. The default stays unreduced.
The reduced finest run includes a 13.124 s sample; all samples/ranges are kept.
No integrated memory improvement is claimed.

Both modes pass original physical/numerical gates and take 4/4/5 Newton
corrections; pressure differences are <=6.12e-15 relative and film differences
<=6.78e-21 m. Finest Krylov totals differ by one (332/331). A separate audit
reloads all six saved states and 18 measured histories, checks unchanged
source/output hashes and original mass/force/film/direct-source diagnostics.
Maximum mass defect is 1.85e-13 and direct displacement discrepancy 4.24e-21 m.
See validation report section 32 and the new `_final`/`_audit` directories for
actual timings, scopes and inspected cost/convergence plots.

Next bounded work: return to nonlinear conditioning/globalization and rejected
mesh diagnostics with original gates and existing resource controls. Preserve
the default; use reduced LU only as an explicit comparison. Experimental MG,
unresolved 129x193 convergence and physical film-height validation remain open.

Verification: repository-wide Ruff and whitespace checks pass. Complete Linux
CPU suite: 525 passed, 62 optional backend/GPU skips (321.72 s), with
BLAS/OpenMP/MKL threads one. Targeted integration/benchmark/globalization checks:
37 passed (8.80 s), including 26 new regression cases. Both raw timing and
mass-convergence figures were visually inspected. No GPU execution is asserted.

Local archive: `results/reduced_field_evidence_20261029_verified.zip`,
3,041,195 bytes and 133 files; all manifest SHA-256 entries and ZIP CRCs verified.
SHA-256: `acf02d4af362a397bc666a11e3d90ce6962d8228435a93bd5b4aeb42cce7e872`.
It preserves source inputs/provenance, exact measured sources, all audits,
histories/output hashes, raw timings, inspected plots and validation source.
Data/archive remain Git-ignored; no off-machine copy is asserted.

## Bounded fourth-mesh Newton diagnosis (2026-10-29)

Continued from `79a2b74`: added isolated read-only state observation, exact
internal-state/selected-row snapshots, SI feasibility-limit diagnostics and
replay tools. The default numerical path has no observer. Public repair and
instrumented runs share original guess-field validation. Observer failures are
reported separately from convergence failures. No residual, JVP, line-search
choice, active-pivot rule, physical gate, node cap or nonlinear budget changes.

Reproduce from the existing accepted 65x97 source, using new output directories:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.diagnose_mesh_newton \
  --input-directory results/block_mg_inputs_20261028/accepted_65x97 \
  --output-directory results/mesh_newton129_REPRODUCE \
  --maximum-physical-nodes 30000

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.analyze_mesh_newton \
  --input-directory results/mesh_newton129_REPRODUCE \
  --output-directory results/mesh_newton129_REPLAYS --iterations 0 15 17 29

# Separately inspect every alternative at the smallest accepted step.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/ehl-mpl-cache PYTHONPATH=.:src .venv/bin/python \
  -m examples.analyze_mesh_newton \
  --input-directory results/mesh_newton129_REPRODUCE \
  --output-directory results/mesh_newton129_ALTERNATIVES --iterations 15 --all-models
```

The 129x193 run passes preflight (3.51e-13 factor residual; about 196 MiB RSS)
but exhausts the original 30 corrections. Force remains 200 N; mass defect
ends at .0028407992 versus the 1e-8 gate, with local/global balance also failing.
This is still NOT an accepted fourth mesh. It records 31 exact states,
118 active models and 8,236 Krylov iterations. All returned linear models pass
true residual checks (maximum 8.71e-10); no field setup failure, block Krylov
failure or full-border recovery is recorded in this run.

Of 118 directions, 79 are non-descending for the original merit and therefore
receive no line-search trial. The 39 descending models yield 30 accepted
steps plus nine deferred alternatives. Recorded nonaccepted trial reasons are
38 pressure/content infeasibilities and nine deferred feasible Armijo steps;
there are no recorded Armijo-only rejections. At iteration 15, a weak-pressure
outer-reservoir content-upper limiter restricts the chosen safe alpha to
8.70e-7. A 147-row alternative is more pressure-limited (alpha 1.19e-7) and
less effective; the remaining two alternatives are non-descending. The original
best verified backup is reproduced. Iteration 17 takes alpha .798 and the final
iteration takes a full step and makes substantial progress: this is budget
exhaustion with restricted intermediate progress, not proof of a nonexistent
root or complete stagnation.

All four accepted-step replays reproduce their stored next states and slopes
exactly on this environment. All four models at iteration 15 are separately
checked. Seven distinct directional products agree with the independent SI
flux decomposition within 1.89e-16 relative error. No field smoothing or
pressure/content clipping is introduced. Validation report section 33 records
full terminal gates, coordinates, alternative-model checks and limitations.

Next bounded hypothesis: independently prototype prioritizing only the earliest
content-upper (D-lower) blocker before broad whole-step active flips, retaining
the current reference/default and all true-JVP/merit/feasibility checks. Verify
manufactured active-bound cases and existing physical benchmarks before any
adoption. Do not increase the iteration budget or relax bounds to accept this
partial. Mesh/domain and physical film-height validation remain open.

Verification: complete Linux CPU suite 542 passed, 62 optional backend/GPU
skips (337.33 s), BLAS/OpenMP/MKL threads one. The 17 new CPU regressions cover
SI bounds, observational isolation, terminal/failure capture and raw model
replay/classification. Ruff and whitespace checks pass. Both raw convergence/
spatial figures were visually inspected. No GPU execution is asserted.

Local evidence archive: `results/mesh_newton_evidence_20261029_verified.zip`,
32,913,819 bytes and 477 files; every manifest SHA-256 and ZIP CRC verified.
SHA-256: `035f719ae23a2477362a8d2d81793f68cab1eea6e892e7fe412b034f9a4424ad`.
It retains unchanged inputs, exact solver/replay sources, all states/histories,
alternative checks, independent SI-flux directions/audit and inspected plots.
The archive is Git-ignored; no off-machine copy is asserted.

### Supplied MATLAB reference checkpoint (2026-10-29)

Prioritize same-case MATLAB reference comparison before further fine-grid
active-set tuning. The independently reconstructed 50 N N33 alpha=0.8978125
checkpoint passes its saved pressure-only FB/load gates. Full target viscosity,
Python JFO parity and physical/grid validation remain unverified. See
[MATLAB_REFERENCE.md](MATLAB_REFERENCE.md); the diagnostic evaluator is not a
new production solver or a MATLAB runtime reproduction.

### Pressure-only MATLAB Newton recovery reproduced (2026-10-29)

Implemented a separate diagnostic N33 finite-difference bordered Newton and
adaptive viscosity replay, retaining the supplied source's reduced active-set,
Schur/direct/LM competitors, pressure projection, relative-decrease line search
and unchanged gates/budgets. A 1.94359 nm offset perturbation is recovered in
11 corrections; pressure changes by 3.96e-6 relative L2 and minimum film by
3.69e-13 m from the original checkpoint. This is nontrivial solver recovery,
not just re-evaluation of an already accepted state.

The exact source continuation schedule rejects alpha 0.9 and 0.89890625 after
20 corrections apiece, then reaches its minimum increment stop; full viscosity
remains unachieved. An independent SI direct-convolution/face-flux verifier
accepts the recovered reference root and rejects both failed trials. It also
quantifies the pressure-only cavitation mass defect; none of these states is
promoted to a JFO/physical benchmark. See [MATLAB_REFERENCE.md](MATLAB_REFERENCE.md)
for reproduction commands, numerical results and known MATLAB-runtime limits.

Final verification of this increment: 556 passed, 62 optional skips (333.77 s),
Ruff/whitespace checks clean. Fourteen focused audit/reproduction checks pass.
Runtime-source snapshots, checkpoint, accepted/failed physical fields, histories,
independent SI audits and inspected plots are preserved locally under the
Git-ignored reproduction results directory; no simulation datasets are staged.

### Controlled reference globalization investigation (2026-10-29)

Isolated the first pressure-only MATLAB replay stall through a four-way
ablation: directional Armijo alone exactly reproduces the failed sequential
baseline, while competing the original active/Schur/LM candidates solves
alpha=0.9 in two corrections under either decrease test (baseline fails after
20). Added an analytic one-sided projected-merit derivative with nonlocal
elasticity, material laws, Reynolds scaling, FB kinks and force border; the
compatibility solver default remains unchanged.

Both competition policies advance the original schedule to verified
alpha=0.9189712524414063 (six accepted, four rejected stages), then stop at the
minimum increment. Full viscosity is still unachieved. Lower-damping probes
at a later stalled state do not establish a cure. SI direct-convolution/flux
checks audit every attempted state. The last reference-accepted state has
large mass imbalance, including at positive-pressure nodes: the coarse scaled
FB/load gates are insufficient for physical Reynolds acceptance. Do not relax
production mass gates or promote these reference states to physical/JFO roots.
See [MATLAB_GLOBALIZATION.md](MATLAB_GLOBALIZATION.md) for commands, ablation,
limitations and the next conservative 50 N comparison.

Verification: 563 passed, 62 optional skips (371.67 s); 21 focused reference
checks passed; Ruff/whitespace clean. Production JFO and all result baselines
remain unchanged. Raw states, source snapshots, histories, SI re-audits and
inspected plots are retained in Git-ignored results.

### Matching conservative 50 N roots and Hamrock–Dowson benchmark (2026-10-29)

Added a tested SI Hamrock–Dowson minimum/central correlation helper with
explicit E'=2 E_contact, mean entrainment and ellipticity conventions. The
user's linked calculator and primary NASA definitions are documented. Existing
supplied 200 N references use E_contact in the E' expressions and are retained
as historical data, not silently rebaselined.

The existing conservative solver closes the matching N33 50 N case in nine
corrections at both alpha=0.8978125 and full viscosity. Legacy/best lookahead
policies produce identical roots, so this case does not demonstrate a new
selection advantage; no solver change is adopted. Nested full-viscosity N65
and N129 repairs also pass original force/mass/film/complementarity criteria
in ten and nine corrections. All remain within the 20,000-node default.
N129 film is 282.97/455.25 nm against HD 284.15/497.97 nm.

The physical comparison does not close the validation milestone: pressure
shows alternating cells, and shared-node pressure changes 33.60% then 41.93%
across refinements. Film changes and finite-domain independence remain open.
Next numerical work should isolate the transport/elastic coupling's
alternating mode with benchmarks before changing the stencil/Jacobian; retain
HD comparison and strict mass/load gates. See
[HAMROCK_DOWSON_VALIDATION.md](HAMROCK_DOWSON_VALIDATION.md).

Verification of this increment: 578 passed, 62 optional skips (337.88 s),
15 focused checks passed, Ruff/whitespace clean. Independent history audit
verifies all 55 accepted corrections and true linear residuals <=8.995e-10.
All raw states, separate SI/elastic audits, source snapshots, correlation
comparisons and the inspected figure are retained under Git-ignored results.

### Coupled donor-capacity transport comparison (2026-10-30)

Implemented a separate experimental donor load system using the already
benchmarked conservative donor flux and analytic JVP. Added the complete
elastic/material/offset coupling, donor-consistent sparse preconditioning,
independent SI audit and original bounded Newton/force acceptance. The default
arithmetic system is preserved through a warm-system factory hook; a fresh
N33 baseline is bitwise unchanged. Driver selection is explicit via
`--transport donor`, with same-stencil nested-transfer checks.

Verified the full-film arithmetic transport null at exactly alternating
capacity before physical runs. Full-viscosity 50 N donor roots pass original
gates at N33,65,129, reducing pressure mesh changes to 11.71% and 7.106%
(arithmetic: 33.60%,41.93%). The N129 centerline-x raw alternating projection
falls from 21.913% to 0.2721%. Donor film is 302.699/504.294 nm, +6.53%/+1.27%
from HD, with last-grid film changes +0.581%/-1.812%. No field filter, new
acceptance threshold or node-cap increase is applied.

This is not production adoption or completed physical validation: remaining
pressure change, first-order donor diffusion, finite-domain sensitivity and
another load must be assessed. Next priority is domain sensitivity at fixed
spacing and continued resolution/exit-region checks. Detailed evidence and
commands: [DONOR_TRANSPORT.md](DONOR_TRANSPORT.md).

The first fixed-spacing domain test also passes: donor N65 +/-4a expanded to
N97 +/-6a changes minimum/central film by +0.415%/+0.517%, pressure on the
common rectangle by 0.7823%, with original mass/load/film/complementarity
gates intact. Further domains/spacings, sharper-exit resolution and another
load still precede default adoption or broad physical-validation claims.

Verification: 588 passed, 62 optional skips (359.78 s); 21 focused donor checks
passed; Ruff/whitespace clean. Five loaded N129 complete-JVP checks have best
finite-difference errors below 5.74e-9. All 23 accepted donor/domain corrections
pass independent original globalization/true-residual history checks. Exact
states, source snapshots, baselines, domain initialization, SI audits and
inspected plots are retained in Git-ignored results.

### Standalone prototype and second-load validation (2026-10-30)

Implemented bounded SI case inputs and a standalone CPU CLI with Hertz-based
initialization, spatial/domain transfer, independent final audits, immutable
output directories, exact state/source snapshots and readable plots/reports.
Reproduced the 50 N donor sequence without MATLAB. At 200 N, completed mesh,
x/y directional, exit-pressure and fixed-spacing directional domain studies.
Two explicit 27,985-node experiments passed bordered-factor/memory preflights;
the standalone default remains capped at 20,000 nodes.

The conditional default decision is to preserve the established library
arithmetic reference and retain donor as the explicit prototype candidate.
At 200 N, minimum film is strongly discretization sensitive (104.878 to
222.014 nm across the transverse sequence); HD is 256.801 nm. Pressure and
central film improve, but this does not close minimum-film accuracy. Next:
controlled joint x/y refinement, side-lobe/minimum-location and exit studies,
then benchmark any proposed reduction in transport diffusion before adoption.

Verification: 604 passed, 62 optional skips (347.70 s), including 16 prototype
tests; Ruff passes. Original numerical/globalization gates are unchanged.
See [PROTOTYPE.md](PROTOTYPE.md) and
[PROTOTYPE_VALIDATION.md](PROTOTYPE_VALIDATION.md) for inputs, results,
discretization uncertainty and the reproducible evidence package.

### Controlled joint refinement and minimum sampling (2026-10-30)

Added reproducible bounded joint-refinement and independent analysis drivers.
Both axes are refined at dx/dy=2/3, fixed +/-3a domain and unchanged 200 N
fluid/equations/gates. New 113x169,129x193,141x211 roots all close in six
corrections; the last two use the existing explicit 30k allowance after
factor/memory preflights. Public prototype defaults remain unchanged.

Raw minima 207.699/210.640/210.750 nm and raw/fitted minimum locations now
separate sampling diagnostics from coupled discrete-solution changes. The
finest raw minimum changes 0.0523%, but exit pressure changes 3.645%; HD is
256.801 nm. This is not completed mesh/physical validation. Next: benchmark
transport-diffusion/exit-resolution improvements and independently audit
correlation/material coefficient conventions before assigning the HD gap.
See [JOINT_REFINEMENT.md](JOINT_REFINEMENT.md) for reproducible evidence.

Verification of this increment: 609 passed, 62 optional skips (361.10 s);
five final focused checks passed (4.71 s), including rejected-Krylov history
preservation. Ruff and whitespace checks pass. All 18 new accepted corrections
pass independent history checks; all original mass/load/film gates are retained.

### Isolated less diffusive transport benchmark (2026-10-30)

Implemented bounded MC reconstruction of transported mass capacity, a
consistent bounded west closure and an analytic selected-branch flux JVP.
Independent scalar/nonuniform conservation, manufactured consistency, bounded
sharp-front, stationary capacity, material/film/content and alternating-mode
checks cover this isolated primitive. Smooth monotone orders approach two
versus donor one; trigonometric extrema expose limiter phase sensitivity.

The loaded 200 N flux probes pass smooth-branch differentiation but reveal
1.22%/25.25%/11.02% global pressure/content/offset discrepancies from the
selected linearization at limiter switches. The candidate residual on the
donor root is 1.77e-3, not an accepted root. Retain this benchmark; do not adopt
it in Newton or change the prototype default. Next: establish switching-aware
directional derivatives/globalization, then complete coupled Jacobian,
preconditioner, bordered correction and original independent acceptance
checks before physical runs. See [LIMITED_TRANSPORT.md](LIMITED_TRANSPORT.md).

Verification: 620 passed, 62 optional skips (358.80 s); all 11 focused candidate
checks pass (2.82 s), Ruff/whitespace clean. Exact benchmark/loaded diagnostics,
including the global switching discrepancies, are retained under ignored
results with reproducible source snapshots. Coupled adoption remains unfinished.

### Switching-aware directional and merit probes (2026-10-30)

Implemented exact one-sided minmod/capacity differentiation and a separately
frozen guide-selected flux map. Tests distinguish true derivative non-additivity
from Krylov-map linearity, cover exact ties/zero slopes and prevent near-zero
snapping. A complete mathematical residual probe includes mass, min(P,D),
relative force, full-source elasticity and the copied-content boundary derivative.
Weak smooth finite differences independently check every residual block.

At the 200 N donor seed, all six signed probes have exact guide agreement and
frozen linearity errors <=2.10e-16. Three descending feasible diagnostic
trials satisfy the directional Armijo inequality. They are not Newton steps
or accepted candidate roots. Near-tie loaded finite-step derivative differences
persist; next work remains loaded derivative verification and consistent
coupled/preconditioner/bordered/globalization/recovery tests before candidate
physical runs. See [LIMITER_SWITCHES.md](LIMITER_SWITCHES.md).

Verification: 645 passed, 62 optional skips (342.75 s); 36 final focused
checks pass (2.23 s), Ruff/whitespace clean. The complete weak residual check
passes independently per block, and loaded trial/finite-difference histories
remain available under ignored results. Candidate physical validation is open.

### Limited frozen linear model and correction checks (2026-10-30)

Moved the unchanged mathematical probe into an experimental library module
and added a frozen-state/guide matrix-free correction adapter. Its sparse
material/local preconditioner includes the wider capacity stencil, copied
outlet content and exact load/offset borders. The original correction engine,
solver defaults, state budgets and true residual gates are unchanged.

Weak full-film 5x7/9x13/17x25 cases pass complete Schur corrections with
residuals <=2.51e-9, tiny dense oracles, actual directional merit slopes and
full-step-rejection/affine-bound trial comparisons. Forced bordered fallback
passes; intentional Krylov exhaustion and singular setup retain diagnostics.
This verifies a linear component, not physical load, nonlinear convergence,
active-front recovery or load-step retries. Next: rebuild/manage these models
inside a bounded nonlinear adapter, then independently audit candidate roots.
See [LIMITED_LINEAR_CORRECTIONS.md](LIMITED_LINEAR_CORRECTIONS.md).

Verification of this increment: 652 passed, 62 optional skips (345.07 s);
43 final focused checks pass (2.36 s), Ruff/whitespace clean. Exact states,
guides, corrections, trial/failure histories and reproducible sources are
retained under ignored results. No limited-flux physical root is claimed.

### Everyday workflow and product/GUI release plan (2026-10-30)

Added [USER_GUIDE.md](USER_GUIDE.md) for the current JSON-input/CLI/report/plot
workflow, parameter units, accepted-versus-partial status, refinement and raw
results. Added [PRODUCT_ROADMAP.md](PRODUCT_ROADMAP.md) for the proposed v1
core/application/GUI/documentation gates, subsequent `develop` to `main`
release, and separately benchmarked line-contact, transient and TEHL extensions.
The final GUI walkthrough/screenshots are a release deliverable; the GUI and
future physical modes remain planned. Numerical implementation status is
unchanged by this documentation increment.

Verified the documented copied-JSON input with automatic domain bounds through
an actual cold 200 N prototype run, checking its accepted numerical status,
report, PNG and raw array keys/shape. That smoke check is not new physical
validation. Relative guide links and whitespace checks pass; Ruff passes;
full suite: 652 passed, 62 optional skips (341.92 s).

### Bounded limited nonlinear adapter and rollback paths (2026-10-31)

Implemented separate experimental Newton, SI audit and transport/load path
modules with explicit operator identity at every continuation stage. The
adapter independently measures full corrections and actual directional
Armijo slopes, preserves bounds/strict film feasibility, and retains failed
Krylov/model diagnostics. Structural free-content recovery and optional nearby
linearizations remain model choices; the original nonlinear acceptance gates
and prototype default are unchanged. Force retries preserve physical fields
and restart from the last audited state. Observer snapshots are isolated.

Complete derivative/preconditioner and donor-endpoint equivalence checks,
actual nonlinear replay, failure injection, both line-search stages and
independent direct-elasticity closure are covered by self-contained tests.
Cold 200 N donor closure matches the existing 104.878/436.669 nm film result
in eight corrections. Direct loaded limited solves remain fragile; bounded
transport continuation is investigated without promoting blended/partial
states. See [LIMITED_NONLINEAR.md](LIMITED_NONLINEAR.md) for equations, budgets,
commands, exact final endpoint evidence and remaining R1 work. No GUI/main
release or expanded physical validation envelope is claimed.

Verification: Ruff and whitespace checks pass; full CPU suite **674 passed,
62 optional skips** (356.72 s). The final focused adapter/flux/linear suite
passes all 65 checks (8.46 s). GPU physical validation is not added.

### Guarded secant initialization of the exact limited endpoint (2026-10-31)

Added one guarded secant prediction per accepted transport stage, using only
two independently audited roots of the same case. Exact MC directional Armijo,
original feasibility and independent SI gates precede a separate zero-Newton
final audit with direct elasticity. Failed final verification rolls back to
the last accepted blended root; the path retains all prediction diagnostics.
No equations, acceptance tolerances or correction budgets are relaxed.

The registered cold 50 N 33x33 case now reaches an exact tau=1 root in 11
stage attempts, with local mass balance 1.872e-12 and exact 50 N force.
Film remains 159.402/296.593 nm, with unresolved physical/coarse-grid error.
This closes a finite-grid endpoint, not R1 or a release gate. See
[LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md) for reproduction, failure-injection
regressions and subsequent mesh/load evidence.

The controlled 50 N sequence now includes exact MC roots on 65x65 and
129x129: minimum/central films 257.963/428.588 and 281.506/462.814 nm.
At 129x129 the minimum is 0.93% below HD, but the last film changes remain
9.126%/7.986%, shared-node pressure L2 changes 4.770% and maximum differences
20.828%. Minimum locations also shift, so physical mesh convergence remains
open. The coarse 200 N path exhausts 24 stages at accepted blended fraction
0.96890625 and remains rejected for the full MC equation.

Verification: 681 passed, 62 optional skips (400.96 s); Ruff/whitespace clean.
A fresh full run completed after an earlier concurrent run ended with SIGTERM.
All seven new predictor regressions are included; no GPU physical claim is added.

### Experimental MC spatial comparison and 141x141 follow-up (2026-10-31)

Added a portable comparison reader that rechecks exact MC root metadata,
checksums, SI fields and direct elasticity before comparing two grids. Its
report now includes matched Hamrock–Dowson minimum/central estimates and
per-grid relative film differences without turning the correlations into
numerical acceptance gates. Nested and non-nested sampling remain explicit;
`mesh_convergence_assessed` stays false.

An exact 50 N 141x141 MC root (19,881 nodes) passes the unchanged independent
closure checks. Against 129x129, minimum/central films change +0.627%/+0.416%,
while non-nested pressure differences are 1.805% L2 and 8.911% maximum.
The 141-grid minimum is 0.309% below Hamrock–Dowson, but central film remains
6.673% below. The sampled minimum also moves. Thus the close minimum correlation
is not a convergence certificate; pressure, central film and location still
need resolution/domain evidence. The 141 grid is near the existing 20,000-node
budget. Any larger uniform mesh requires a separate cost assessment; no node
limit or solver acceptance gate was raised. Reproduction evidence and limits
are recorded in [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md).

Verification for the comparison increment: 20 focused comparison/continuation
tests passed; full CPU suite **694 passed, 62 skipped** (424.49 s); `ruff check .`
and `git diff --check` passed. No GPU physical validation was run or claimed.

### Opt-in high-resolution limited-path refinement

The limited solver case now carries explicit resource budgets (20,000 default,
30,000/40,000/50,000 opt-ins), and the experimental continuation runner can
seed from a re-audited exact MC path on a coarser mesh. Larger runs require that
seed and a measured sparse-factor/Krylov preflight below 2 GiB and 75% of
current available RAM, with an independently checked factor residual. Square
50 N cases are prepared at 173x173, 199x199 and 223x223, respectively 29,929,
39,601 and 49,729 physical nodes; their equations, transport, domain and root
acceptance tolerances are unchanged. The 2 GiB preflight ceiling was raised
separately in tracked commit `1f3f1a1`; the regular 20,000-node case budget
remains the default. This is a bounded investigation of remaining mesh
sensitivity, not a convergence claim.
The first run's 545 MB peak estimate passed the sparse-factor residual check
(3.10e-16), but available RAM was only 503 MB and the 75%-headroom ceiling was
377 MB. The runner correctly wrote `rejected_preflight` without starting
nonlinear stages. On retry with 2,171 MB available, preflight passed and the
50 N 173x173 case reached an independently audited exact MC root in 12 stage
attempts, including two rejected near-endpoint trials. Force is 50 N,
relative local/global mass balance is 1.978e-11/1.006e-14, complementarity is
7.526e-32 and direct/FFT film reconstruction differs by 1.186e-20 m. Minimum/
central film is 286.605/468.093 nm versus Hamrock–Dowson 284.150/497.969 nm.

Against 141x141, the minimum/central films change +1.177%/+0.721%, while
pressure L2/max differences are 2.307%/11.619%; exit-region pressure
L2/max differences are 5.180%/12.950%. Against 129x129 the corresponding
changes are +1.811%/+1.141%, 2.173%/13.395% and 5.046%/15.104%. All comparisons
use bilinear fine-at-coarse sampling on the fixed domain. The minimum location
still moves. Film changes decrease, but exit-pressure and global pressure
differences remain material; this is not mesh convergence or physical
validation. No additional node-cap increase is justified by one refinement.
See [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md) for reproduction, preflight,
audits and full comparisons.

Verification for the 173-grid capability/run: 53 focused tests passed and
`ruff check .` passed; subsequent full CPU suite: **696 passed, 62 skipped**
(425.67 s). The run's factor residual was 3.101e-16. No GPU validation is
claimed.

The 40k 199x199 case passed preflight (3.172e-16 factor residual, 804 MB
estimated peak, 2,193 MB available) and reached an independently accepted exact
MC root in 12 stage attempts. Film is 286.690/469.711 nm; versus 173x173, film
changes +0.029%/+0.346%, but pressure L2/max changes remain 2.017%/10.444% and
the exit-region changes 4.587%/11.567%. The sampled minimum location shifts.
During the solve, sampled RSS reached 935,512 KiB, above the preflight estimate;
this is not a measured maximum, so preflight is not a peak-RSS guarantee.

The historical 50k 223x223 preflight had factor residual 3.446e-16, but its
estimated peak 1,083,328,872 bytes exceeded the then-current 1 GiB cap by
9.6 MB, despite 1.83 GB available RAM. The tracked cap was subsequently raised
to 2 GiB in commit `1f3f1a1`. Under that policy the 223x223 run passed its
coarse preflight (adjusted estimate 1,259,911,478 bytes; 3,249,704,960 bytes
available), then reached and independently passed the exact MC root in eight
accepted attempts. Precise peak-memory modeling was not performed: the run
used `--no-measured-peak`, did not record peak RSS, and completed within the
available headroom. The 40k sampled-RSS discrepancy remains relevant; the
current estimate and headroom gate are not peak-RSS guarantees. Defer improved
factor-fill / peak-RSS estimation to a later optimization round. Both cases
retain their explicit budgets.

The 199->223 comparison changes minimum/central film by +0.411%/+0.217% and
minimum position by less than one fine cell per axis, but pressure L2 changes
are 1.772% overall and 4.530% in the exit region. The provisional mesh gate
therefore remains unmet; this benchmark neither establishes continuum
convergence nor validates physical EHL film predictions. Reproduction, audits
and limitations are in [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md) and
[VALIDATION_REPORT.md](VALIDATION_REPORT.md).

Verification for the 40k/50k budget increment: full CPU suite **696 passed,
62 skipped**; `ruff check .` and `git diff --check` passed. No GPU validation
was run or claimed.

Verification for the 2026-11-06 223-grid endpoint and comparison: full CPU
suite **701 passed, 62 skipped** (442.57 s); `ruff check .` and
`git diff --check` passed. The full suite includes the preserved local driver
edit. No GPU validation was run or claimed.

Priority update: defer further 50 N outlet-spike and same-domain directional
refinement. The next development increment is the benchmark-matched
fully-flooded point-contact validation described at the top of this roadmap:
verify source equations/units and constitutive laws first, then establish a
bounded case with matched geometry, operating conditions, supply and boundary
assumptions before comparing published film metrics. Retain all existing
50 N/200 N sensitivity evidence; do not treat it as physical validation or
mesh convergence. Real experimental comparison requires measured data and
test conditions not currently present in the repository.

Verification for the 2026-11-06 anisotropic cases/report: full CPU suite
**702 passed, 62 skipped** (373.03 s); `ruff check .` and `git diff --check`
passed. The new input regression confirms axis order, equal physical domains,
unchanged physical signatures and node budgets. No GPU validation was run or
claimed.

The next fixed-domain same-physics sequence is 27x27, 53x53, 105x105 and
209x209, with exactly doubled intervals and the existing +/-4a domain. Exact
fraction-one roots have been accepted on the first three grids. Interpolated
root transfers failed at the initial correction for 27->53 and 53->105, while
cold runs succeeded; this limits claims about refinement warm starts. The
first 209x209 run reached fraction 0.9999 in six accepted stages but was
interrupted before fraction one. A later heartbeat-enabled retry reached an
accepted 0.999945 stage (50 N, local mass balance 7.350e-13, direct-elasticity
check passed) after a rejected 0.99999 attempt. Its following 0.99999 Newton
stage remained active at iteration 30 after about 3,611 seconds, with no
completed-stage archive or terminal status. The exact stop cause is unknown;
the stale `running` summary is not an endpoint. The durable accepted checkpoint
was resumed after memory headroom was restored; the new path accepted
0.9999725 and then the exact fraction-one root. The full 27/53/105/209 nested
sequence now has independently accepted endpoints and shared-node adjacent
comparisons. Pressure L2 differences are 6.931%, 5.640%, and 4.839%; exit
pressure L2 differences are 8.167%, 13.968%, and 10.975%. The pressure L2
trend decreases, but exit-pressure sensitivity is not monotone, minimum-film
changes are +99.633%, +19.953%, and +2.866%, and the minimum location moves.
Thus this sequence still does not meet the provisional 1% sensitivity gate or
establish mesh convergence, continuum accuracy, or physical validation.

A nearby comparison of the nested 209x209 endpoint with the existing
same-physics/domain 223x223 endpoint required no new root solve. The grids are
non-nested and use bilinear fine-at-coarse sampling; pressure L2 changes by
1.808% overall and 4.008% in the exit region, while minimum/central film
changes are +0.281%/+0.118%. The small scalar changes therefore do not imply
pressure convergence; the field differences remain above the provisional
1% gate. This is not a formal error estimate. Inspect support/front and
boundary effects before proposing a substantially larger grid. Full audits
and limitations are in [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md).

The bounded limited-path runner now has optional progress callbacks and a
timestamped heartbeat (300 seconds by default; configurable with
`--progress-interval`). It reports the active attempt/fraction and Newton
iteration, plus available local-mass and force diagnostics. Completed stage
archives and the latest accepted state are written atomically. `Ctrl+C` and
`SIGTERM` record an explicit interrupted status, reason, and latest progress;
`--resume-from` verifies and independently re-audits the latest completed
accepted checkpoint in a fresh output directory. Forced termination cannot
record a reason, but the prior accepted checkpoint remains resumable and the
new run labels the source status as unknown-ended rather than guessing.
Regressions cover timed reporting, callback propagation, checkpoint checksum,
resume fraction, and interruption summary. The full CPU suite passed:
**711 passed, 62 skipped** (434.02 s); `ruff check .` and `git diff --check`
passed. No GPU validation was run or claimed. The first restart loaded the
209x209 checkpoint but its resource preflight rejected the run (1.153 GB
adjusted estimate versus 665 MB ceiling); no nonlinear stage was started. A
subsequent retry passed preflight and completed the exact endpoint. The nested
adjacent-grid comparisons are documented in [LIMITED_ENDPOINT.md](LIMITED_ENDPOINT.md);
they show continuing material sensitivity and do not support a resolution
conclusion.

### Exact limited-endpoint correction diagnosis (2026-11-09)

A bounded exact-`tau=1` correction diagnostic from the rejected 33x33
`attempt_047` state did not establish a limited-capacity root. Its natural
active-set preconditioner has structural rank 1907/1923 and fails sparse LU.
Additional diagnostic content pivots reach only rank 1914/1923; the existing
production eight-model budget was not increased. A donor-reconstruction
preconditioner is structurally full rank but the true matrix-free GMRES
residual stalls at `1.216e-2` after 600 iterations and remains there after
3000 iterations. An all-full alternate active-row solve is too constrained
by the original feasibility bound to provide a useful step. No acceptance
criterion, equation, or iteration budget changed. Further work should target
a rank-aware active-set linear correction that preserves the exact limited
operator, true Krylov residual gate, feasible Armijo globalization, and
independent endpoint audits. See [VALIDATION_REPORT.md](VALIDATION_REPORT.md)
for the measured diagnostics. Equation closure, numerical convergence, and
experimental validation remain separate; this investigation adds no evidence
for the latter two.

### Standard run figures and CPU throughput (2026-11-12)

The shared 2x2 run-summary writer presents full pressure and film fields, raw
centerline pressure and film profiles, extrema/outlet markers, clipping
metadata, separate profile CSVs, and an archive pointer. The centerline-film
panel uses a clearly labelled contact-range viewport so the outlet constriction
remains visible while numerical profile exports stay unmodified. The accepted
513x513 figure was regenerated from its saved state, not by rerunning the
solver. Current CPU/CUDA comparison helpers produce separate summaries from
their actual backend fields; donor/JFO has no CUDA nonlinear solver, and the
optional signed-full-film CUDA solver remains a mathematical verification
tool rather than physical EHL validation.

The controlled 257x257 donor-flux CPU run accepted with one, two, and four
OpenBLAS threads produced equivalent fields (relative pressure L2 differences
below `4.1e-15`) and seven Newton corrections. Solver times were 99.490,
97.505, and 96.707 s; monitored process-tree CPU use remained about 0.94
effective cores for every setting. Do not claim useful four-core scaling or
increase thread counts as a performance fix. The cProfile trace is preserved
locally, but its instrumented Matplotlib text-layout overhead makes its total
time unsuitable for runtime comparisons; use its filtered solver-side profile
only to target future profiling.

**Next decision:** keep 1025x1025 gated. Prioritize a controlled
pressure/flux-discretization or local-resolution study of the unresolved
full-film core ridge, and profile candidate hot paths without rendering
instrumentation. Preserve the accepted grids, output archives, and all
nonlinear/audit tolerances. The figures and CPU equivalence checks establish
neither mesh convergence nor physical validation.

Verification for the figure/CPU-throughput increment: focused plot tests
**6 passed**; the full CPU suite excluding the Windows-incompatible
`tests/test_joint_refinement.py` passed **824 tests, 1 skipped**. The complete
`pytest -q` is blocked at collection by that file's POSIX-only `resource`
import. Ruff passes on changed Python files; repository-wide Ruff is blocked
by an E501 in the pre-existing untracked `.kilo/` notebook helper.
`git diff --check` passes.

### Outlet geometry and GPU operator milestone (2026-11-12)

The saved 513x513 root shows a sampled continuous curved downstream
pressure-maximum locus linking the centerline outlet spike and both off-axis
global maxima. It is not justified to call these a distinct core ridge and
outlet spike. The peak width is only 1.34 cells at the centerline and 2.06
cells at the off-axis maximum, so the continuum feature and its amplitude
remain unresolved. The new film-map contact inset uses display-only
275--1000 nm scaling; exported fields and profiles are uncapped. No solve
was rerun for these plots.

The resident PyTorch CUDA elasticity and new donor face-flux/JVP kernels agree
with NumPy at near-roundoff on saved 257x257 and 513x513 fields. These are
**operator-only** results, not a GPU JFO result or whole-solver speedup.
At this milestone the existing device nonlinear solver was signed full-film
only. See the subsequent device donor/JFO residual milestone below for the
current operator status. Do not mix CPU/GPU fields inside iterations as a
substitute for a resident solver.

**Next gate:** implement and test device Krylov/preconditioning, nonlinear
feasibility/globalization and reproducible checkpoint/audits before comparing
an accepted 257x257 CUDA solution against CPU. Review the CPU donor-zero
limiter overhead as a separate equivalence-preserving optimization.
Investigate resolution and the physical
outlet-feature shape using independently verified operators and controlled
local-resolution studies. A 1025x1025 run is not justified by these operator
benchmarks alone. Full details, timings, and profiling limitations are in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md).

Verification: focused operator/plot/tracking tests **54 passed**, including
CUDA operator parity. The Windows-compatible suite passed **828, 1 skipped**;
the complete suite still fails collection on the existing POSIX-only
`resource` import. Changed-file Ruff and `git diff --check` pass; repository
Ruff remains blocked by the pre-existing untracked `.kilo/` E501.

### Complete device donor/JFO operators (2026-11-12)

The full-strength donor residual and bordered JVP, including copied
content-boundary derivatives, load, complementarity tie selection and active
overrides, have been checked on small CPU/CUDA cases and four saved 257x257
Newton states. Selected and true directional products agree with CPU to
relative L2 `5.68e-15` or better on the sampled directions; finite-difference
checks and the near-zero residual normalization caveat are documented in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md). This is an independently
verified **operator increment**, not an accepted CUDA donor/JFO solve.

**Remaining gate:** design and verify a GPU-resident active-set
pressure/content preconditioner, then integrate resident Krylov and Newton
with true linear/bordered residual checks, feasibility, directional Armijo
globalization, failure histories, checkpointing and independently recomputed
acceptance audits. CUDA sparse direct/CSR triangular solves are unavailable
in the tested PyTorch build; per-iteration host-field transfers are not an
acceptable workaround. Then compare actual CPU and CUDA solutions, audits,
figures, memory and end-to-end runtimes at 257x257, and 513x513 if practical.
Do not run 1025x1025 until those gates and the unresolved outlet-resolution
question justify it. No solver physics or acceptance tolerances changed.

### Device JFO preconditioner candidate rejected (2026-11-12)

The first GPU-resident active-set pressure/content multigrid candidate was
tested against the CPU correction at saved 257x257 checkpoints 0, 3 and 6.
All three used the same accepted root; no nonlinear run was started. Each
candidate exhausted 600 GMRES steps and failed its independently recomputed
true-residual gate, with relative residuals `0.7849--0.8694`. The CPU
reference converged in 56--60 steps and 4.50--5.53 s; the device candidate
took 11.22--14.68 s. Small-case parity tests do not override this production
failure.

Keep the candidate isolated and clearly experimental; do not connect it to
the nonlinear solver or relax the residual/iteration limits. It avoids full
field transfers inside Krylov but still performs setup transfers and scalar
synchronization, and it is both slower and numerically ineffective. Exact
measurements, checkpoint checksums and a reproducible benchmark are in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) and
[`cases/ciulli_20261112_device_preconditioner_diagnostics.json`](../cases/ciulli_20261112_device_preconditioner_diagnostics.json).
This rejects only that device-native preconditioner; it remains isolated and
is not connected to the nonlinear solver. Subsequent CPU-preconditioned/
CUDA-JVP correction and accepted-root evidence is recorded in the following
hybrid milestone. It does not rehabilitate this candidate or validate
physical EHL. Do not extend its iteration limit or relax its residual gate.

### Hybrid CUDA-JFO correction and root-equivalence follow-up (2026-11-12)

A separate hybrid path uses the CPU donor/JFO residual as the Krylov right
hand side, CPU SuperLU bordered-Schur preconditioning, and CUDA float64
matrix-free JVPs plus resident GMRES. Its correction is checked against the
CPU Jacobian and against CUDA residual parity. This CPU-residual choice matters
near the accepted root: at saved checkpoint 6, CUDA and CPU residuals differ
by only `1.21e-14` in absolute Linf, but that is large relative to the
`9.66e-10` residual norm and yields a misleading `1.26e-5` CUDA-residual
relative true defect. Solving with the CPU residual gives a relative true
defect of `1.18e-10` and correction relative-L2 difference `6.95e-11`.
Neither the nonlinear equations nor any convergence tolerance changed.

The hybrid correction passed the `5e-9` independently recomputed true
residual and `5e-7` correction-parity gates at saved 257x257 checkpoints
0/3/6. Relative correction differences were `3.68e-10`, `1.42e-10` and
`6.95e-11`; iterations were 26/28/28 versus CPU 56/59/60. Correction
wall times were 2.46/2.26/1.95 s versus 5.34/5.41/5.31 s. A separate
513x513 checkpoint-0 probe passed with `3.47e-10` relative correction
difference and `3.71e-10` true residual, using 29 versus 69 Krylov
iterations. Its observed peak was 427.5 MiB allocated / 468 MiB reserved.

Both full hybrid roots passed independent endpoint audits. The 257x257 run
started from the exact CPU checkpoint-0 state; the 513x513 run and CPU
reference both started from the same accepted CPU 257x257 root.
At 257x257, both used seven Newton corrections; runtime was 86.96 s hybrid
versus 99.49 s CPU. Pressure relative-L2 difference was `3.78e-15` and film
relative-L2 difference `2.08e-17`. At 513x513, both again used seven
corrections; runtime was 921.32 s hybrid versus 1,383.96 s CPU. The 513
pressure relative-L2 difference was `4.54e-15`, film `7.98e-17`, and theta
Linf difference `1.11e-15`. The 513 hybrid accepted result has
`h_min=278.512 nm`, `h_c=465.649 nm`, `p_max=812.881 MPa`, and force
relative error `2.22e-16`. The required per-run summary figure and centerline
profile files were generated from the hybrid backend result. Full state
archives and plots remain local under `results/`.

The speedup is end-to-end evidence for this case only: at 257x257 it is
modest (12.6% less elapsed time), while at 513x513 it is 33.4% less. The
513 checkpoint profile identifies repeated CPU SuperLU factorization as the
largest measured correction cost (about 126.7 s over 11 accepted model
corrections); GPU JVPs totaled 11.1 s. The peak figure is from one correction
probe, not a measured full-run peak. Detailed residual, transfer, factor,
memory, root and field-comparison data are in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md); reproduction commands are in
[USER_GUIDE.md](USER_GUIDE.md).

This establishes CPU/GPU numerical equivalence and equation closure for
these two finite grids, not mesh convergence, physical validity, or a
fully-device JFO implementation. The targeted core pressure/flux review found
no defect to block refinement. The original 1025x1025 preflight rejected the
default 1-GiB workspace/restart-60 settings, so saved 513x513 checkpoints
were subsequently tested with restarts 20, 30 and 40 at a 1536-MiB cap.
All nine corrections retained the existing Krylov tolerance and passed the
independently recomputed true-residual and CPU-parity gates. Only restart 20
has positive conservative 1025 GMRES admission margin (+246 MB); restart 30
and 40 are over their respective budgets by 113 MB and 532 MB. Restart 20 is
selected despite its slower 513 correction time. The measured benchmark,
workspace estimates and admission calculation are recorded in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md).

The first 1025x1025 hybrid setup used the accepted 513 seed, restart 20 and a
1536-MiB cap, but stopped before the first Newton correction: an internal
`LimitedLoadLinearization` probe had not received the configured FFT workspace
limit and rejected the DC-FFT allocation at its old 1-GiB default. This is a
resource-plumbing failure, not a nonlinear or physical rejection. The cap is
now propagated into that nested probe, and the focused regression set passes
(85 tests with `MPLBACKEND=Agg`; three existing PyTorch warnings). The failed
setup/checkpoint has been preserved and will not be overwritten. No 1025
solution is accepted yet. The retry in
`results/ciulli_20261112_hybrid_1025_r20_1536mib_workspacecap_retry1/` was
cleanly interrupted at the user's request. Its checkpoint 6 and all logs were
preserved; the in-progress correction was not accepted, and the summary marks
the run interrupted. No nonlinear acceptance or final audits are available.
Before a new retry, scalar-only live heartbeats were added for Newton/Krylov
stages, residuals, restart counts, cumulative JVP/preconditioner/SuperLU/GPU/
transfer timings, elapsed time, and stagnation/resource warnings. The final
focused heartbeat/device-JFO/limited-Newton set passes (49 tests, three
existing PyTorch warnings); the full Windows-compatible suite passed 859
tests and one skip before the final timing-only refinement. The full
`pytest -q` collection is blocked on Windows by the POSIX-only `resource`
import in `tests/test_joint_refinement.py`. Scoped Ruff passes; repository-
wide Ruff still flags one unrelated pre-existing line in untracked `.kilo/`.
The heartbeat does not change equations, tolerances or acceptance gates.
Restart only in a fresh output directory, seeded from checkpoint 6; this is
a new bounded Newton solve and may repeat work. Host free RAM and disk
preflights remain estimates, and projected runtime and GPU memory are not
measured 1025 usage. Even if accepted, one 513-to-1025 pair supports only a
comparison of changes, not Richardson extrapolation, GCI, or physical EHL
validation.

The first heartbeat-enabled restart exposed a second issue: its initial audit
passed, but the final direct-elasticity audit entered a long
`scipy.signal.convolve2d` call. CPU time advanced for more than five minutes
while the heartbeat stopped at sequence 9 (`final_audit`), because the native
direct convolution held execution long enough to starve the Python heartbeat
thread. That attempt was interrupted at the user's request; its checkpoint 0
is byte-identical to source checkpoint 6, its summary is marked interrupted,
and no accepted root was written.

The independent SI audit now retains direct convolution through 20,000 nodes
and uses zero-padded `scipy.signal.fftconvolve` above that threshold. Direct
versus FFT parity (including boundary behavior) and affected audit/load
paths pass 77 targeted tests. Applying the new FFT audit to the saved 1025
state took 2.16 s and passed the independent force, local-mass and film
reconstruction gates. At that stage, this post-interruption audit alone had
not promoted the checkpoint to an accepted solver result; the later normal
runner acceptance is documented below. The audit method changes only how the
same elastic convolution is evaluated; physics, equations, tolerances and
acceptance limits are unchanged.

### 1025x1025 checkpoint re-audit and adjacent-grid comparison (2026-11-12)

Retry 3 in
`results/ciulli_20261112_hybrid_1025_r20_1536mib_heartbeat_retry3/` is
recorded as `accepted_numerical_root`. The runner loaded the preserved
checkpoint 6, applied zero new Newton corrections, and passed the independent
final audit; the interrupted correction was neither resumed nor accepted.
The 1025 audit used the independent zero-padded `scipy.signal.fftconvolve`
elastic reconstruction (not direct spatial convolution). This establishes an
accepted discrete root, not a new 1025 nonlinear solve or physical EHL
validation.

The existing common-coordinate comparison of accepted 513x513 and 1025x1025
fields is in
[`VALIDATION_REPORT.md`](VALIDATION_REPORT.md), with machine-readable output
under `results/ciulli_20261112_hybrid_513_to_1025_analysis.json`. Both grids
close the 15 N load and independent local/global mass and film audits. Central
film decreases 0.97%, global minimum film decreases 0.80%, while `p_max`
increases 10.23%; the pressure and film field differences remain localized
and non-negligible. This is one adjacent-grid pair, not an observed order,
Richardson/GCI estimate, or mesh-convergence pass.

The saved-field outlet analysis identifies a sampled connected curved
pressure-maximum locus from the centerline to symmetric off-axis global
maxima on both grids. At 1025x1025, the tracked half-prominence width is only
1.75 cells at the centerline and 2.92 cells at the off-axis maxima; the film
constriction remains downstream of the pressure locus. The feature is still
under-resolved, so neither its amplitude nor continuum shape is established.
The overlay and raw locus CSV/JSON are local under the retry-3
`_outlet_locus/` directory; exported numerical fields and profiles are
uncapped.

**Next:** do not launch 1025x1025 MC or 2049x2049 and do not tune physical
parameters. Diagnose why the exact-MC field and bordered active-set matrices
both fail SuperLU at the accepted 513x513 donor seed, and why structural
active-set recovery is so expensive. Preserve the exact equations, Krylov
tolerance, true-residual checks and final audits. Once a preconditioner
configuration reaches GMRES without exhausting bounded resources, repeat the
restart-20/30/40 comparison and seek an accepted 513x513 MC root. Only then
reassess a safely preflighted 1025x1025 solve. Nonuniform local refinement
remains a later option because `PointContactCase` constructs uniform axes and
the elastic convolution and coupled solver need matching nonuniform-grid
verification. Equation closure is verified at the donor roots; MC-grid
convergence and experimental validation remain open.

## Hybrid CUDA blended limited-MC correction (2026-11-18)

The final bounded continuation accepted `tau=0.999359130859375`, SHA-256
`6c79f3921c3662478b823e07372d3da9d63784528c3d40d5b5b4b2bba67946f2`.
The only subsequently authorized smaller target,
`tau=0.9994659423828125`, was rejected by the unchanged five-correction
stagnation gate; no retry or next target ran. MC continuation is stopped.
The preserved accepted states are blended diagnostic roots, not exact-MC
roots, and exact `tau=1` remains unresolved.

The hybrid correction now evaluates blended MC residuals and analytic frozen
JVPs on CUDA and retains the existing CPU local SuperLU/Schur preconditioner.
The CPU Newton model's selected MC limiter branches are transferred once per
linearization; this avoids roundoff-driven branch changes near zero slopes
while keeping repeated JVP work device-resident. The CPU residual is also
transferred once for both the Krylov RHS and residual parity check. Neither
change alters the discrete equations, nonlinear tolerances, continuation
policy or acceptance gates.

Saved-state CPU/CUDA checks at both accepted fractions pass residual parity
(absolute Linf `1.22e-14`), JVP parity (relative L2 below `1.81e-16`),
complete correction parity (relative L2 below `3.58e-10`), and independent
CPU-recomputed true-residual gates. The 513x513 correction benchmarks improve
end-to-end time from 33.43 to 23.44 s at tau `0.9990234375` (1.43x) and from
38.42 to 25.76 s at tau `0.9991455078125` (1.49x). Peak CUDA allocation is
about 452 MiB. The CPU SuperLU/preconditioner remains the dominant measured
cost at 16.8-19.1 s per correction; this hybrid result does not validate a
GPU preconditioner, exact-MC endpoint, or physical EHL model.

The reproducible hybrid timing/parity evidence and its limits are in
[VALIDATION_REPORT.md](VALIDATION_REPORT.md), with the saved-correction
benchmark script `examples/benchmark_limited_hybrid_correction.py`. The
same-grid donor/near-MC differences are transport-discretization sensitivity
comparable to donor mesh changes, not an exact-MC comparison. Further
brute-force continuation is not justified. The saved-field five-grid and
Figure 13 post-processing is complete, and donor/JFO remains the current
production formulation. Exact MC remains experimental/unresolved. The
current validation phase is frozen; future design-grade evidence needs
independent high-pressure lubricant properties, a matched EHL benchmark,
pressure/cavitation and minimum-film/constriction validation, and local
resolution work only if sharp outputs are required. Proceed with the next
geometry and contact capabilities while preserving the validated circular
case and its limitations. Hashes, audit details, comparison definitions and
the rejected target remain documented in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

## Optional CPU point-contact desktop GUI (2026-12-18)

Added a minimal PySide6 desktop interface through the optional `gui` extra and
`ehl-gui` command. It uses the existing `PointContactCase`, application
preflight, spawned `ApplicationWorker`, and read-only version-1 results API.
The interface supports circular point-contact CPU inputs in SI units,
preflight, nonblocking progress/error/cancellation events, result-bundle
loading, pressure/film field tables, and separate numerical/provenance status.
Finite-roller and GPU options are not exposed; solver equations and acceptance
gates are unchanged.

The focused GUI/packaging suite passes 16 tests, including a complete 50 N,
33x33 run from the GUI through worker acceptance and subsequent version-1
bundle loading on Windows 11 x64 / CPython 3.12.9. The full suite passes
1,154 tests with one skip and three existing PyTorch warnings. Ruff passes
excluding `.kilo`; unrestricted `ruff check .` reports the existing E501 in
the unrelated, untracked `.kilo` tree. The Qt offscreen tests
found that a spawned worker could inherit Matplotlib's Qt backend and stall
while producing the run summary. The worker now selects Matplotlib's
noninteractive Agg backend before execution; the integration test passes
without setting `MPLBACKEND`. This is a headless-worker reliability fix, not a
numerical change.

The shared application service now selects Agg before summary generation, so
the synchronous CLI is headless too when PySide6/Qt is installed. The GUI
continues to use its explicit Qt canvas in the UI process; solver execution
remains isolated in the worker.

The GUI is not part of the five-platform CPU wheel/sdist matrix; a separate
Ubuntu/Python 3.12 job installs the built wheel with `[gui]` and runs it using
Qt's offscreen platform. That job is CI smoke coverage, not desktop Linux
support. Windows 11 x64 / CPython 3.12.9 is the only supported desktop GUI
target; other platforms, Python versions, installers, comparison and exports
remain unverified or unimplemented. R3 and V1 remain open.

## Interactive saved-result visualization (2026-12-18)

The GUI now embeds the existing read-only 2x2 result summary from
`plot_run_summary()` and loads fields only through `load_results()`. Pressure
is rendered in GPa, film in nm, and physical x/y axes in mm. Existing global
maximum-pressure and minimum-film markers are retained; the Matplotlib toolbar
provides pan/zoom, and pointer movement reports physical coordinates and the
nearest saved-grid value. The UI also reports field-integrated force and
pressure first moments in SI units, alongside qualification, provenance and
integrity status.

Legacy bundles require an explicit confirmation before
`compatibility="legacy"` loading and remain provenance-incomplete. Interrupted
and rejected runs are visibly unaccepted; metadata-only results show that
fields are unavailable. Missing or tampered bundles are rejected with an
explicit error, and failed opens clear stale plots. Rendering is read-only and
does not invoke the solver.

The focused application/worker/GUI tests pass (32), including units/markers,
toolbar actions, coordinate inspection, legacy confirmation, interrupted and
field-missing results, tampering, missing paths, and the 50 N GUI-to-worker
integration case. Full `pytest -q` passes 1,159 tests with one skip and 11
warnings: 3 existing PyTorch warnings and 8 Matplotlib/Qt deprecation warnings.
`ruff check . --exclude .kilo` passes; full Ruff reports the unrelated,
pre-existing E501 in the untracked `.kilo` tree. This remains local Windows
11 x64 / CPython 3.12.9 GUI qualification; the new Ubuntu offscreen CI job
does not qualify desktop Linux, and other desktop platforms remain unverified.
Hosted workflow run
[50279587761](https://github.com/jan87-code/ehl-python-solver/actions/runs/50279587761)
passed the wheel/sdist matrix and the separate installed-wheel GUI job.

## Limited v0.1.0 research-preview assessment (2026-12-18)

The proposed preview scope, evidence, outstanding release gates, reproducible
checklist and draft notes are in
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md). It is not yet ready
for merge or tagging: exact-release-commit CI, distribution rights, and
release/artifact review remain open. This narrow preview would not complete
the physical-validation or broader V1 product gates. No solver physics,
acceptance gate or baseline was changed for the assessment.

The follow-up release audit found that candidate run #12 failed after its
macOS job was cancelled without executing; the reason is not established.
The source distribution now excludes development test scripts while retaining
the three required audit fixtures. Rights and exact-final-commit CI remain
open; see the gate and third-party inventory in
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md).

## v0.1.0 license and package-candidate follow-up (2026-12-21)

The owner confirmed project ownership/authority, permitted public GitHub and
commercial use, and selected BSD-3-Clause; the project license and dependency
notice index are now included in package metadata and artifacts. The manifest
and release-artifact verifier exclude `cases/`, `examples/`, `docs/` and
`results/` from wheel/sdist while preserving private development files and the
three internally generated audit fixtures. This does not sanitize the private
repository or its history for future public distribution. Exact-candidate
build/install/GUI checks and all seven Actions jobs remain required; see
[RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md). No solver physics,
tolerances, acceptance gates, or baselines are changed.

## Configurable GUI point-grid budget (2026-12-18)

The GUI's Advanced settings expose and persist the existing explicit
point-contact node budgets (default 20,000). The current node count and limit
are displayed; preflight warns for an elevated limit without blocking a case
within that limit. The validated case, spawned worker and saved case retain the
selected budget. Existing allowed-budget, FFT workspace and numerical
acceptance checks are unchanged. GUI tests exercise a synthetic 151x151 case
without solving it; the spawned-worker regression uses the inexpensive 50 N,
33x33 case with a 30,000-node budget. A full CPU test run passed 1,169 tests
with one skip; the final focused application/worker/GUI run passed 42 tests.
Full Ruff reports a pre-existing error in the untracked `.kilo` tree; Ruff
passes with that tree excluded. Larger grids, convergence and physical
validation are not qualified by these tests. The standalone evaluation
installation remains a separate build and is not automatically updated.

## Partial Newton-state convergence view (2026-12-18)

The point-contact GUI now receives the existing Newton-state local/global
mass-balance and JFO complementarity audits and relative force error, displays
them with their unchanged gates, and replays available state audits from saved
result reports. Plot refreshes are throttled to four per second; exact zero,
missing and invalid diagnostics are distinguished. The 50 N, 33x33 CPU worker
and cancellation checkpoint tests exercise the supported path. On Windows,
the full suite passed 1,173 tests with one skip; the focused suite passed 59.
Full Ruff reports the pre-existing untracked `.kilo` violation; it passes with
that tree excluded.

**Still open:** live nonlinear L2 and independent GMRES true-residual
telemetry; GMRES restart/freshness and line-search decisions; worker RAM;
complete correction histories for cancellation, failure and forced
interruption; and end-to-end qualification of the requested diagnostics tab.
Existing checkpoints record Newton states, not every in-flight correction.
The partial tab is not evidence that these missing metrics or full physical
validation are qualified.
