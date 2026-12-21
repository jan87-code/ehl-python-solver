# Product, GUI and release plan

User-requested direction, 2026-10-30: finish a usable steady solver and GUI,
provide an everyday-use explanation, merge the completed release into `main`,
then develop transient behavior, TEHL and point/line contact selection.
This is a proposed delivery plan, not a list of implemented features.

The existing numerical evidence and detailed development history remain in
[ROADMAP.md](ROADMAP.md). Today's working CLI is described in
[USER_GUIDE.md](USER_GUIDE.md). Current package version 0.1.0 is a research
prototype; the milestones below define a future v1, not an existing release.
The current gate-by-gate assessment is in
[V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md).
The narrower proposed v0.1.0 CPU research preview and its separate release
gate are described in [RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md);
they do not replace the V1 milestones.

**Preview release-candidate update (2026-12-21):** the owner selected
BSD-3-Clause and confirmed authority for project-authored material. The
candidate packages exclude the research case/example/docs/results trees and
carry project license and dependency-notice files. The private repository's
tracked content/history still requires clearance before public GitHub
distribution. The exact candidate's packaging, GUI, smoke and CI evidence is
tracked in the preview gate report; this update does not close V1 physical
validation or product milestones.

## Agreed order and v1 scope

1. Finish and independently validate the steady isothermal point-contact core.
2. Stabilize the application API, case format and result/report workflow.
3. Build and verify the GUI using that same core.
4. Finish installation, examples and the version-specific user walkthrough.
5. Pass the release gate, then merge the release from `develop` into `main`.
6. Add post-release model extensions on separate tested feature branches.

The full-v1 baseline requires the smooth, fully flooded, steady isothermal circular
point-contact model over a **declared validated parameter range**, with
pressure-dependent fluid laws, mass-conserving cavitation, elasticity and load
control. Broader geometry or material coverage requires its own evidence.
The owner now requires both circular point contact and classical line contact
in the first public research preview. Their selected finite-grid numerical
evidence is not a validated operating range. Transient and thermal modes remain
outside the preview.

Milestones use completion gates rather than promised calendar dates. The
remaining numerical robustness/accuracy work determines when the core is
ready; a good-looking plot or a low residual cannot replace that gate.

## R1 — Complete the numerical core

A bounded nonlinear adapter, state/guide updates, active-front recovery and
rollback/load-step tests are now implemented experimentally; see
[LIMITED_NONLINEAR.md](LIMITED_NONLINEAR.md). Loaded MC robustness and physical
mesh convergence remain open. A [guarded secant endpoint](LIMITED_ENDPOINT.md)
now closes the 50 N MC equations on 33x33, 65x65 and 129x129; these are
finite-grid numerical results with unresolved spatial accuracy.
Preserve the arithmetic and donor references.
The final default scheme is chosen from validated evidence; the isolated candidate is not automatically the winner.

Deliverables and exit criteria:

- Complete matrix-free products, sparse preconditioning, reconstructed
  bordered corrections and independently measured Krylov residuals.
- Strict film feasibility, original pressure/content bounds, actual
  directional-derivative Armijo tests, recovery and retained failed diagnostics.
- Independently recomputed final Reynolds/mass, force, film coupling,
  complementarity and boundary checks for accepted roots.
- Physical benchmarks beginning with the registered 50 N and 200 N cases,
  then a documented operating/material envelope and its limits.
- Controlled mesh/domain/exit/side-lobe convergence, tracking both film values
  and pressure/minimum locations. Set numerical accuracy targets before the
  final validation campaign; do not adjust gates to match a correlation.
- HD comparisons with explicit modulus/fluid conventions, plus independent
  reference evidence appropriate to the claimed physical model. HD is a
  benchmark, not an exact solution or a universal error bound.

Exit R1 only when the selected baseline has reproducible evidence for its
claimed range. Archive experimental alternatives with their mathematical or
unvalidated status intact. Optional GPU components retain CPU parity gates;
a physical GPU solver is included in a supported release only after its own
coupled validation. CPU correctness remains the reference.

## R2 — Application and data contract

Create one application layer used by the CLI, GUI and automated batches.
The GUI must not contain its own Reynolds, elasticity, cavitation or load
implementation. Preserve SI at the solver boundary and version every new
case/result schema. Migrate existing flat JSON inputs explicitly and retain
regression fixtures; planned schema fields must not be added to today's files
until the parser supports them.

Planned contract:

- Validated physical case, geometry/model identity, fluid properties,
  boundary conditions and mesh/domain controls.
- Separate operating inputs from advanced numerical options, with validated
  defaults and explicit resource limits.
- Run service with progress events, bounded execution, safe cancellation and
  preserved diagnostics/checkpoints. Numerical iteration is distinct from
  physical time; a partial/cancelled run is never marked converged.
- Immutable run directory with resolved SI inputs, units/scales, solver/model
  version, backend, tolerances, source/runtime provenance, checksums, raw data,
  audits and plots.
- Reusable results reader and export service for raw arrays, labeled CSV,
  figures and a portable report. Saved cases/results reopen on another
  installation without relying on one workstation's absolute paths.

The packaged application should keep user projects/cases/runs separate from
its installation directory. Shipped templates open as copies in a user-owned
workspace; each run gets a new result directory.

```mermaid
flowchart LR
    CLI[Command line] --> Service[Shared application service]
    GUI[Desktop GUI] --> Service
    Service --> Worker[Solver worker and independent audits]
    Worker --> Bundle[Immutable run bundle]
    Bundle --> Views[Results reader, plots and exports]
    Views --> GUI
```

Proposed run states are queued, running, numerically accepted, rejected,
cancelled and interrupted. Independently show whether a case lies within a
validated model envelope and whether spatial/domain accuracy was assessed.
Those labels are separate from the solver's convergence status.

### Current implementation boundary

The CPU circular point-contact path now has a shared service in
`ehl_solver.application`; the existing `ehl-run` command delegates through a
thin CLI adapter. The service reuses the validated `PointContactCase`, current
workspace guard, saved-state audits, and standard run-summary output. Its
version-1 result/preflight models, typed request/progress events and
structured operational errors support case loading, advisory preflight,
numerical acceptance or rejection, and independent CPU audit. The accepted
50 N, 33x33 case has exercised the complete service path.
`accepted` means numerical root acceptance only; physical validation remains
explicitly incomplete in the report.

The application and GUI additionally support a bounded classical line
case through a separate typed SI configuration and version-2 1-D result
bundle; the point CLI retains its existing interface. The line path can
optionally offload elasticity to CUDA while retaining CPU Reynolds, load
control and audits. The point application can use the existing hybrid CUDA
donor correction with CPU SuperLU and independent CPU audits. The locally
qualified cases and remaining limits are recorded in [ROADMAP.md](ROADMAP.md).
This is not completion of R2. Existing flat point-case JSON and on-disk reports
remain in their legacy formats; `schema_version=1` is currently present on
the in-process preflight and result models. Finite-roller preflight,
execution, qualification and postprocessing remain separate.

`ehl_solver.application_worker.ApplicationWorker` wraps this service in a
spawned process and emits typed progress, completion, cancellation and error
events. Cancellation is cooperative before setup or between Newton states,
after a checkpoint is written and before the next convergence/correction
work. `request_cancel()` is nonblocking for event-loop callers; regular
`poll_event()` calls enforce the deadline, while `cancel()` provides a
blocking wait. The default wait is bounded to 30 seconds; an unresponsive
worker is terminated, then killed after bounded 3-second waits. A forcibly
stopped run is re-audited before any existing accepted root is preserved.
Finalized `cancelled`/`rejected` reports retain those statuses; other
incomplete runs are marked `interrupted`, and checkpoints are never accepted
roots. If the final solution archive reached disk before its accepted summary
was committed, recovery reconstructs and independently audits it before
writing a new checksum; it explicitly records when full history auditing or
postprocessing had not completed.
The existing `ehl-run` CLI remains synchronous for compatibility; new
frontends can use the worker API.

Worker isolation and cancellation have bounded local checks for the small CPU
point and line workflows. Point cancellation is not polled inside a Krylov
solve; line cancellation is polled between coupling iterations, not inside a
Reynolds/property solve. The forced-stop fallback remains available.
Finite-roller GUI execution remains unimplemented.

New circular point-contact runs now write a version-1 `manifest.json` with
relative artifact paths, SHA-256 digests, artifact roles, `(ny,nx)` grid and
coordinate conventions, SI field units, run classification and recorded
provenance. `ehl_solver.results.load_results()` verifies the inventory and
field archive, returns pressure/film/coordinates and read-only derived
engineering metrics, and does not import or invoke solver code. Accepted
numerical roots, rejected runs, cancelled runs, interrupted runs and
checkpoint-only results remain distinct; numerical acceptance is not physical
validation.

Legacy circular result folders require the explicit
`compatibility="legacy"` option. Their stored status is preserved but the
reader classifies them as `legacy_provenance_incomplete`; checkpoint archives
without historical digests are exposed as unhashed. The version-1 reader handles circular point-contact field archives;
version 2 handles 1-D line fields. Existing finite-roller
state-vector qualification bundles and their engineering summaries retain
their separate format and are not reinterpreted as portable field bundles.

## R3 — GUI

The user reported satisfactory personal testing of the updated local Windows
evaluation GUI, including visualization and live diagnostics. This is
acceptance of the tested workflow, not R3 completion or physical validation.

A minimal PySide6 desktop interface is implemented behind the optional
`gui` package extra and `ehl-gui` entry point. It exposes the circular point
and classical line paths, including CUDA-assisted line elasticity, and reuses
the shared application service, preflight, spawned worker, cancellation, and
versioned results reader. It
loads supported JSON cases, edits validated SI fields, chooses a new run
directory, shows structured progress/errors and numerical/provenance status,
and plots saved pressure/film arrays with physical axes, display units,
extremum markers, pan/zoom and nearest-grid coordinate inspection. It also
shows independently derived integrated force and pressure moments. No solver
physics or acceptance logic is duplicated in presentation code.

The end-to-end GUI path and non-editable optional-GUI wheel installation are
qualified on Windows 11 x64 / CPython 3.12.9 with the inexpensive 50 N, 33x33
CPU case. A separate bounded CI job installs the built wheel with `[gui]` and
tests the UI/worker under Ubuntu's offscreen Qt platform. This is not
qualification of an interactive Linux desktop. Windows 11 x64 / CPython 3.12.9
is the only supported desktop target; macOS and other Python versions remain
unverified. This does not qualify a packaged desktop installer or satisfy R3
for V1.

The **Convergence** tab streams existing Newton-state audits and gates,
correction-start nonlinear L2, GMRES estimates/restarts/RHS, line-search
decisions, elapsed correction time and sampled memory. True linear residuals
are computed after each RHS solve, not continuously; stale values are labeled.
Worker journals retain observed events for accepted, rejected and cancelled
runs and recover complete records after interruption. The results reader
verifies their hashes and displays a bounded window. A killed worker can lose
an in-flight final record; runs interrupted before journal creation have no
history. Legacy histories remain unavailable. Local small-case automated
testing is evidence for this limited path, not a large-grid performance or
cross-platform qualification. R3 remains open, and diagnostics do not change
solver equations or gates.

The ordinary workflow should require no terminal and no Python editing:

| View | User action and information |
| --- | --- |
| Project/cases | Open a template or saved case, duplicate and name a case |
| Physical inputs | Geometry, load, material/fluid and operating conditions with visible units |
| Domain/mesh | See dimensions, entrainment direction, grid size and resource limits before running |
| Run | Start/cancel, see progress and a clear reason for rejection or interruption |
| Results | Pressure, film, liquid content, cross sections, minimum location and convergence diagnostics |
| Compare/export | Compare compatible runs/meshes and export figures, raw tables and the reproducible report |

Unit widgets may display engineering units, but convert once to canonical SI
and retain the original display selection. Identify E_contact/E_prime and
mean entrainment explicitly. Show labeled plot display limits and export
uncapped raw fields. Present the actual film separately from the signed
load-control offset. HD overlays apply only where the chosen correlation is
appropriate. Do not show solver iteration as physical transient time.

A simple proposed layout:

```text
Cases / runs | Physical inputs and domain/mesh | Pressure / film / profiles
             | Run / cancel / progress        | Status / audits / comparison
```

Run the solver in an isolated worker so the interface remains responsive.
Route worker events through the application service; neither rendering nor
cancellation may silently change solver thresholds or discard failed states.
Keep advanced numerical controls out of the ordinary input path unless the
user chooses an expert view. Unimplemented model combinations are clearly
unavailable and never fall back to another physical model.

Remaining R3 work includes run comparison, exports, a fuller everyday case
workflow and explicit CLI/GUI parity checks. Finite-roller, GPU and unsupported
physical-model options must remain absent until separately qualified.

## R4 — Everyday-use documentation and packaging

The [user guide](USER_GUIDE.md) now documents the optional limited GUI as well
as the CLI. Refresh it against final v1 interfaces and add:

- Installation/launch instructions for each supported platform.
- A worked point-contact example with the actual shipped input, expected
  result ranges, interpretation and grid/domain assessment.
- A GUI walkthrough with screenshots: create/open case, edit units, run,
  compare, export, reopen and diagnose a rejected calculation.
- A concise parameter reference and a clear statement of validated model
  range, unsupported physics and practical resource limits.
- CLI/batch instructions and portable sample project/result bundles.

Exit R4 when the documented examples run on a clean supported installation
and an everyday user can reproduce the workflow without editing solver code.
Do not require MATLAB, a development IDE or a GPU for the CPU baseline.

## R5 — Conditional merge into main and v1 release

`develop` remains the integration branch while the work above is unfinished.
The user's requested `main` merge is scheduled after completing the code,
GUI and release checks, before post-release feature development. Today's
research state has not met that release gate.

Release gate:

- R1 numerical/physical evidence and a frozen, explicitly scoped supported
  model/range; no unfinished physical-validation claim marked complete.
- R2–R4 application, GUI, installation, documentation and example checks.
- Clean full CPU CI and Ruff; optional GPU support is either verified within
  its stated scope or explicitly outside the physical baseline.
- Regression checks for failures, cancellation, units, old-case migration,
  result reproducibility and CLI/GUI parity.
- Reviewed final diff, accurate release notes, known limitations, versioned
  case/result formats and reproducible validation artifacts.

When those gates pass, prepare a release branch/PR from the verified
`develop` revision into `main`, run release CI, review and merge without
rewriting published history, then tag the tested release and publish its
installation/user documentation. Keep `main` as the stable release history.
Future development continues through feature branches and `develop`; later
releases follow the same gated path into `main`.

## After v1/main — Model extensions

Introduce extension interfaces before adding new equations, but implement
and enable each model only after its independent benchmarks pass. Keep the
released steady point-contact cases as regression references throughout.

### F1 — Steady isothermal line contact and geometry selection

Line contact is proposed first to establish an additional steady reference
before adding time and thermal coupling.

The shared geometry interface, distinct dry plane-strain elastic operator,
explicit N/m line-load integration, Hertz dry benchmark, prescribed-film JFO
flow and stationary load-controlled line EHL/JFO are implemented. The
published `M=20,L=10` numerical benchmark has accepted, independently
audited roots through 4097 nodes, but minimum/outlet/spike accuracy and
experimental validation remain unresolved. Their bounded evidence is in
[`CONTACT_GEOMETRY.md`](CONTACT_GEOMETRY.md) and [`PHYSICS.md`](PHYSICS.md).
These research results do not make line EHL part of the v1 release scope.
Contact geometry selection and additive profile/tilt configuration are
centralized; remaining GUI/CLI work should consume that common configuration
rather than duplicate shape selection in solver scripts.
Line load remains force per length, N/m, whereas point-contact load is total
force, N. If the interface accepts total force for a line model, require an
explicit modeled width and record the conversion assumptions. Never
reinterpret 200 N as 200 N/m.

Complete the line-model validation first, then enable the GUI/CLI point/line
selector. Setting `ny=1` on the present point solver is not a line
implementation. Line results use the appropriate x profiles; do not fabricate
a 2-D point-contact plot. Changing model creates a distinct case and cannot
silently reuse an incompatible accepted seed.

### F2 — Transient isothermal behavior

Add physical time, the conservative mass-storage/squeeze contribution,
initial conditions, time-varying load/surface speeds and bounded time stepping.
Track accepted time states, mass inventory versus boundary flow, temporal
error independently from spatial error, and restart provenance. A known
steady state should persist under constant inputs, and appropriate limiting
cases/manufactured transients must pass before application benchmarks.

Expose actual time in seconds and accepted-time animations/history plots.
Keep nonlinear/Krylov iteration histories separate. Failed/rejected time
steps must not appear as accepted physical states. Validate point and line
variants separately; support in one does not automatically validate the other.

### F3 — Steady thermal EHL (TEHL)

Specify the thermal model and solid/fluid heat-transfer assumptions before
implementation. Add energy balance, thermal boundary conditions, temperature-
dependent fluid properties, appropriate solid thermal properties, sliding/
heat-generation inputs and consistent coupling to pressure/film/load.
Mean entrainment alone does not specify both surface speeds for thermal
sliding calculations. Record all thermal property units/ranges explicitly;
canonical temperatures are SI kelvin even if the GUI offers Celsius.

Benchmark energy conservation, conduction/advection/source terms, an
isothermal limiting case and independent thermal EHL references. Select the
thermal dimensionality and heat-partition/conduction model with documented
accuracy/cost evidence. A thermal checkbox is enabled only for validated
implementations; isothermal HD agreement is not TEHL validation. Shear
thinning or other rheology is a separate explicit model extension.

### F4 — Transient TEHL and combined model support

Combine independently verified transient and thermal components. Test
coupled mass/energy balances, time/space convergence, thermal initial and
boundary conditions, restart fidelity and point/line-specific benchmarks.
Document the supported combinations; do not infer combined validation from
separate component tests.

The intended long-term selection matrix is:

| Physical mode | Point contact | Line contact |
| --- | --- | --- |
| Steady isothermal | v1 baseline | F1 |
| Transient isothermal | F2 | F2 after line validation |
| Steady TEHL | F3 | F3 after line validation |
| Transient TEHL | F4 | F4 after combined line validation |

In the future interface, contact geometry, steady/transient operation and
isothermal/thermal physics are separate choices backed by explicit capability
checks. Unsupported combinations stay disabled. Each extension gets its own
feature branch, schema/docs/tests and benchmark evidence before integration
into `develop` and a subsequent gated `main` release.
