# Everyday use: current research prototype

This guide covers the CPU point-contact CLI and the optional point/line desktop interface.
Future model choices and the broader release plan are in
[PRODUCT_ROADMAP.md](PRODUCT_ROADMAP.md).

Today you put physical inputs in a JSON case file, run one terminal command,
and open the generated report and plots. Routine cases do not require editing
Python or supplying a MATLAB file. The current prototype is steady,
isothermal, circular point or classical line contact on CPU, with optional
hybrid CUDA point-donor and CUDA line-elasticity paths. Physical validation is still incomplete:
numerical convergence alone is not an accuracy guarantee.

## 1. Create your input file

Open a terminal at the repository root:

```bash
cp -n cases/circular_200n.json cases/my_case.json
```

Choose a new case name; the copy command preserves an existing destination.
Open `cases/my_case.json` in your editor. Start from one of the shipped
[200 N](../cases/circular_200n.json) or [50 N](../cases/circular_50n.json)
templates rather than changing numerical implementation files. Your case can
also live outside this repository; `--case` accepts its path.

The current JSON is a flat list of input values. JSON uses `null`, not `None`,
and does not allow comments. These are the current field names:

| Field | Meaning and units | Example |
| --- | --- | --- |
| `load_n` | Total normal force, N | `200.0` |
| `radius_m` | Equivalent circular radius, m | `0.015` = 15 mm |
| `contact_modulus_pa` | Hertz contact modulus, Pa | `113000000000.0` = 113 GPa |
| `viscosity_pa_s` | Ambient/reference operating viscosity, Pa s | `0.04` |
| `density_kg_m3` | Ambient density, kg/m³ | `850.0` |
| `entrainment_m_s` | Positive-x mean surface speed (u1+u2)/2, m/s | `2.0` |
| `alpha_per_pa` | Declared ambient d(log viscosity)/dp, Pa^-1 | `2.21e-8` |
| `roelands_pressure_pa` | Roelands pressure reference, Pa | `196000000.0` |
| `viscosity_reference_pa_s` | Roelands law's viscosity reference, Pa s | `6.31e-5` |
| `ny`, `nx` | Odd grid counts; arrays use `(ny,nx)` | `33`, `49` |
| `maximum_physical_nodes` | Explicit node budget; defaults to 20,000 | `20000` |
| `domain_half_width_x_m` | Half-domain length in x, m; or automatic `null` | `null` |
| `domain_half_width_y_m` | Half-domain length in y, m; or automatic `null` | `null` |
| `transport` | Explicit current numerical candidate/reference | `"donor"` |

Use SI values in the JSON. In particular, entering `113` for a modulus does
not mean 113 GPa. `contact_modulus_pa` follows
1/E_contact=sum((1-nu_i²)/E_i); it is not automatically one body's Young's
modulus. The HD comparison uses E_prime=2*E_contact. Roelands reference
viscosity is distinct from the operating viscosity. Keep the material-law
constants consistent with the fluid being modeled. The shipped 50 N and
200 N cases have slightly different declared reference constants.

For a new load/radius/modulus, setting both domain half-widths to `null` lets
the program start at +/-3 dry Hertz radii. Copied templates otherwise retain
their original fixed physical widths. Automatic bounds are a starting domain,
not proof that boundary effects are negligible. The generated output
`case.json` records the resolved widths in meters.

Keep `"donor"` for the documented prototype workflow. `"arithmetic"` is the
preserved reference. The isolated limited-flux experiments are not selectable
as a production case. The current parser does not accept GUI/thermal/time/
line-contact fields; line cases use the separate GUI format below.

## 2. Run the case

With the existing workspace environment:

```bash
PYTHONPATH=src .venv/bin/python -m ehl_solver.prototype_cli --case cases/my_case.json --output results/my_case_run_001
```

After a normal project installation, `ehl-run --case cases/my_case.json
--output results/my_case_run_001` provides the same interface. The module
command above works directly in the current workspace.
Clean installation instructions and CPU/GPU support evidence are in the
[installation guide](INSTALLATION.md).

Every run needs a **new output directory**. For another trial use
`results/my_case_run_002`, preserving the first run for comparison. The program
prints numerical status, minimum/central film in nm, force and mass diagnostics,
and the report path. It creates the output directory itself.

The default case is limited to 20,000 physical grid nodes. Explicit supported
budgets are 30,000, 40,000, 50,000, 70,000, 100,000, 300,000 and 1,100,000;
specifying one does not guarantee adequate memory or convergence. The default
is 30 Newton corrections; `--max-iterations` permits 0 to 100, with at most
10 Krylov cycles. Arbitrary parameter changes are
not guaranteed to converge or lie in an independently validated range. Do not
lower acceptance criteria to turn a rejected case into an accepted result.

## 3. See the results

In the IDE file explorer, open the new directory under `results/`:

```text
my_case_run_001/
  case.json
  report.md
  fields.png
  point_contact_..._summary.png
  point_contact_..._summary_profiles.csv
  point_contact_..._summary_pressure_profile.csv
  point_contact_..._summary_film_profile.csv
  point_contact_..._summary_metadata.json
  interactive_3d.html
  summary.json
  solution.npz
  state_000.npz ...
  source/ehl_solver/ ...
```

For a normal completed run:

| Open | What you get |
| --- | --- |
| `report.md` in Markdown preview | Run status, film values, HD differences, force/mass checks and limits |
| `*_summary.png` in an image viewer | Standard 2x2 pressure/film maps and raw centreline pressure/film profiles |
| `*_summary_pressure_profile.csv`, `*_summary_film_profile.csv` | Separate raw SI and display-unit data used for the centreline panels |
| `*_summary_profiles.csv` | Combined compatibility export of both centreline profiles |
| `*_summary_metadata.json` | Plot status, field extrema, display ranges, backend/runtime and full-field archive pointer |
| `fields.png` in an image viewer | Compatibility copy of the standard 2x2 summary |
| `interactive_3d.html` in a browser | Offline, rotatable pressure and film surfaces with hover values |
| `summary.json` | Full inputs, audits, trial/failure diagnostics, units, source hashes and runtime |
| `case.json` | The exact resolved SI inputs used for this run |
| `solution.npz` | Raw numerical arrays for further analysis |

The interactive HTML contains its plotting library and works without a network
connection. It shows the full grid in two independent 3D scenes: unfiltered
pressure in GPa and film thickness in nm, over x/y coordinates in mm (x follows
the positive entrainment direction). Drag to rotate, scroll to zoom, and hover
for values. The title reports the numerical run status and explicitly notes
that physical validation is incomplete.

The standard summary displays the full unfiltered pressure field in GPa,
coordinates in mm and film in nm; it annotates the +x entrainment direction,
global and centreline film minima, central film, tied pressure maxima, a
downstream centreline pressure peak when present (the rightmost local maximum
after the centreline maximum with at least 5% of global `p_max` prominence;
this locator is not a resolution test), load audit, backend, and runtime when
available. The lower panels show unsmoothed profiles at y=0, interpolated
linearly when needed. The pressure field is never clipped. The
film map uses a display-only, contact-sensitive colour range when far-field
values would obscure contact structure; the subplot title states the range.
The centreline film panel uses the same range as a viewport and labels it when
profile values fall outside it. Neither the saved field nor the raw profile
data are altered; the separate profile CSVs retain their full SI values and
display-unit values. The
metadata JSON points to the uncapped full-field archive where the run provides
one. Solver convergence histories remain separate diagnostic outputs and are
not substituted for a physical profile.
`--no-plots` skips the optional interactive 3D plot; it does not suppress the
standard summary.

Read the status before interpreting a picture:

- `accepted_numerical_root`: the implemented equation/load/feasibility gates
  passed. Check mesh/domain studies separately before using its accuracy.
- `rejected`: inspect the reason and diagnostics. A last saved state can still
  produce a plausible plot; it is not an accepted solution.
- If nonlinear failure occurs with a saved last valid state, the standard
  summary is generated from that state and marked `FAILED / NOT AN ACCEPTED
  SOLUTION`; it is a diagnostic, not an accepted result. If no valid state
  exists, only the failure report and metadata are produced.
- `running` left after an interrupted process: the run has not established
  acceptance. Preserve it as partial diagnostic output.

Exit codes are 0 for numerical acceptance, 1 for nonconvergence, and 2 for
invalid input. Early input errors or unexpected interruptions may leave only
terminal output or partial files. `physical_validation_complete=false` is
currently intentional; it is not changed by a small residual or HD agreement.

## 4. Check resolution before drawing conclusions

The coarse template is a starting point. First run the documented matched
200 N refinement sequence in [PROTOTYPE.md](PROTOTYPE.md) to learn the workflow.
For your own case, copy its input to a second file, keep physical parameters
and bounds identical, and refine `ny,nx` within the node budget. Then run:

```bash
PYTHONPATH=src .venv/bin/python -m ehl_solver.prototype_cli --case cases/my_case_finer.json --seed results/my_case_run_001 --output results/my_case_run_002
```

This command requires an accepted first run and a genuinely compatible finer
case. A transferred field is only a starting guess; the new solve must pass
its own checks. Compare minimum **and central** film, pressure profiles,
minimum location, mass/load diagnostics and domain sensitivity. A stable
minimum alone does not prove the exit pressure is resolved.

Today `--seed` supports spatial refinement or compatible domain embedding
with the same physics. It is not a general warm start for a different load,
speed, radius, fluid or transport scheme. Start such cases without `--seed`.
Keep the old inputs and results intact. Detailed examples and current evidence
are in [PROTOTYPE_VALIDATION.md](PROTOTYPE_VALIDATION.md).

## 5. Access raw data if needed

No Python is needed just to read `report.md` and `fields.png`. For analysis,
NPZ files can be read with NumPy:

```bash
.venv/bin/python - <<'PY'
import numpy as np
with np.load("results/my_case_run_001/solution.npz", allow_pickle=False) as data:
    pressure_pa = data["pressure_pa"]
    film_m = data["film_m"]
    print("Array shape (ny,nx):", pressure_pa.shape)
    print("Sampled minimum film [nm]:", film_m.min() * 1e9)
    print("Peak pressure [GPa]:", pressure_pa.max() * 1e-9)
PY
```

Other keys are `x_m`, `y_m`, `theta`, `displacement_m`, `offset_m` and
`state_dimensionless`. `offset_m` is the signed load-control offset; the actual
gap is `film_m`. Initial and intermediate `state_*.npz` are not automatically
accepted results. The optional limited point-and-click interface is described
below; run comparison and export controls remain part of the planned release
workflow.

## Optional desktop GUI

Install the optional desktop dependency and launch the interface:

```powershell
python -m pip install ".[gui]"
ehl-gui
```

Select **Circular point contact** or **Classical line contact**. The GUI
loads corresponding JSON cases, validates edited SI inputs
with the shared case model, runs the shared preflight, and starts an
isolated worker without blocking the interface. It displays progress,
worker errors and cancellation/interruption status, and can open version-1
point and version-2 line bundles with `load_results()`. Saved pressure is plotted in GPa,
film thickness in nm, and x/y coordinates in mm, all derived from the stored
SI fields. The existing summary plot marks peak pressure and minimum film
locations. Use the Matplotlib toolbar to zoom or pan; moving over either field
map reports the physical coordinates and nearest grid value. The status panel
shows field-integrated force and pressure first moments for point contact,
or line load in N/m for line contact, numerical
qualification, provenance, artifact integrity and the explicit
not-physically-validated status.

Select **CPU**, **Auto** or **CUDA**. CPU is the compatibility default.
Auto attempts CUDA for line and donor point contact and reports a CPU fallback
when CUDA is unavailable or the GPU workspace estimate exceeds half of
currently free GPU memory. Arithmetic point transport uses CPU with an Auto
warning and blocks explicit CUDA. Explicit CUDA blocks preflight rather than
falling back. The FFT/GMRES estimate is not a complete working-set estimate,
so allocation failures remain possible and are reported as worker errors.
The line CUDA path runs only the elasticity FFT on the GPU; the CPU performs
Reynolds/JFO, load control and independent audits, with pressure and
displacement transfers during each coupling iteration. The point path uses
CUDA residual/JVP and GMRES with CPU nonlinear control, SuperLU
preconditioning and independent audits; preconditioning transfers vectors
between devices. Runtime metadata records the selection and available GPU
details. Cancellation is cooperative between line coupling iterations or
point Newton states, not inside a point GMRES correction.

Under **Advanced settings**, **Maximum grid nodes** defaults to 20,000 and
persists between GUI sessions. Enter one of the explicit supported budgets:
20,000, 30,000, 40,000, 50,000, 70,000, 100,000, 300,000 or 1,100,000
(without commas). The displayed grid-node count is `ny * nx`. Set the budget
before loading a larger case: the GUI setting overrides the case JSON's
`maximum_physical_nodes` while loading and running that case. The effective
budget is recorded in the saved case. Invalid budgets and grids above the
configured budget are rejected; a budget above the default produces a
preflight warning but does not itself block execution. The existing FFT
workspace guard still applies. These budgets do not guarantee sufficient
memory, convergence, grid independence or physical validation.

For the bounded line example, select **Classical line contact**, then load
[`line_1000n_per_m.json`](../cases/line_1000n_per_m.json), choose a new output
directory and select **Preflight and run**. Reopen it with **Open saved
results**. The pressure and film plots show p(x) and h(x), their extrema, and
the numerical qualification. The load is **N/m**, not a total force in N.
The point CLI `ehl-run` remains point-only.

The line case requires the following SI JSON fields:

| Fields | Meaning |
| --- | --- |
| `type` | Must be `classical_line_contact` |
| `line_load_n_m`, `radius_m`, `contact_modulus_pa` | Line load [N/m], equivalent cylinder radius [m], contact modulus [Pa] |
| `viscosity_pa_s`, `density_kg_m3`, `viscosity_index` | Operating viscosity [Pa s], density [kg/m^3], dimensionless Roelands index |
| `entrainment_m_s` | Positive mean entrainment speed [m/s] |
| `nx`, `domain_min_x_m`, `domain_max_x_m` | Uniform 1-D grid: 5..4097 nodes, bounds in m spanning zero |
| `film_scale_m`, `elastic_reference_length_m` | Film scaling length and elastic logarithmic datum [m] |
| `h0_lower_m`, `h0_upper_m` | Positive increasing load-root film-offset bracket [m] |

Point-contact total force and transverse-grid inputs are rejected for a line
case; line-load inputs are not point-contact inputs. The Hertz line half-width
and peak pressure define the length and pressure scales. The standard fluid
reference constants and other conventions are documented in
[PHYSICS.md](PHYSICS.md#stationary-load-controlled-line-contact-ehljfo).
The bracket and finite domain are numerical inputs, not evidence that a
different case will converge or be spatially accurate.
Line runs save source hashes and a source snapshot. When the source tree is
dirty or its Git status is unavailable, the checkout revision is not claimed
as the exact execution commit and bundle provenance is labeled incomplete.

The GUI is limited to circular point and classical line workflows, with the
bounded CUDA options described above. It does not expose finite-roller
modes, run comparison, or
export controls. Versioned bundles are integrity-checked; legacy bundles
require an explicit confirmation and remain provenance-incomplete. Interrupted
and rejected bundles retain their status, while tampered bundles are rejected.
Its end-to-end execution has been tested on Windows 11
x64 / CPython 3.12.9 with the 50 N, 33x33 point case and 1,000 N/m,
65-node line case. Linux, macOS and
other Python versions are not supported desktop targets. The clean wheel
install was tested non-editably outside the checkout, and a separate Ubuntu
offscreen CI job checks the installed GUI/worker path without implying Linux
desktop support. The optional GUI dependency does not affect CPU-only
installation; see [INSTALLATION.md](INSTALLATION.md).

For point contact the **Convergence** tab displays the existing dimensionless local
and global mass-balance, JFO complementarity and relative-force diagnostics at
Newton state boundaries, with their current gates. It also shows the composite
nonlinear L2 at the start of each correction (there is no separate L2 gate),
GMRES iteration/restart and RHS, line-search decisions, correction elapsed
time, process RSS and host available RAM. Memory is sampled at most every two
seconds; the sample timestamp makes older values identifiable. The GMRES
estimate is left-preconditioned and normalized by the unpreconditioned RHS;
it is not directly comparable to the independent true relative residual.
The true residual is independently recomputed **after each RHS solve**, not
during GMRES. Its RHS and current/stale status are displayed; only current
values are plotted against the unchanged `5e-9` true-residual gate. Newton
convergence, linear-solve convergence and final independent root acceptance
are distinct.

For line contact it displays mass maximum, film defect and pressure update
against the existing coupling thresholds, in event order across load trials.
GMRES diagnostics do not apply to the line Picard solver. Cancellation is
checked between coupling iterations, not inside a Reynolds/property solve.

Live GMRES updates and plot redraws are throttled to at most four per second.
Exact zero values cannot appear on logarithmic axes; missing or invalid
values are identified explicitly. Worker runs retain observed events in a
checksummed `diagnostics.jsonl` journal alongside the saved result, including
nonlinear failures and cancellation. The reader shows the most recent 20,000
records without modifying the complete journal. A forcibly terminated worker
may leave a partial last record, which is discarded and explicitly labeled
truncated; events that were never written cannot be recovered. A run
interrupted before journal creation has no history. Older bundles explicitly
show unavailable telemetry, while verified saved Newton-state audits remain
available. These diagnostics do not imply physical validation.

## Reproduce the Ciulli saved-field diagnostics

With the accepted local 513x513 archive available, create a **new** output
directory without running the solver (PowerShell example):

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
@'
from examples.diagnose_ciulli_core_ridge import _read_root, _write_outlet_locus_outputs
run = _read_root(r"results\ciulli_20261111_donor_513_from129")
_write_outlet_locus_outputs(run, r"results\my_new_outlet_diagnostic", film_range_nm=(275, 1000))
'@ | .\.venv\Scripts\python.exe -
```

The local CSV contains cut-wise coordinates, widths and integrals. The film
color cap affects only rendering. To benchmark the existing CUDA elasticity
and the new donor flux/JVP kernels against NumPy, use new output names:

```powershell
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_elasticity_device --root results\ciulli_20261111_donor_513_from129 --output results\my_elasticity_operator.json
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_donor_device --root results\ciulli_20261111_donor_513_from129 --output results\my_donor_operator.json
```

Both require the saved accepted archive and a working PyTorch CUDA/ROCm device.
These are resident component comparisons, not a GPU JFO solver or proof of
mesh convergence. See [VALIDATION_REPORT.md](VALIDATION_REPORT.md) for the
measured scope, limitations, and checksums.

To compare the complete donor/JFO residual and bordered products on saved
257x257 CPU Newton checkpoints, use a fresh output filename:

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_jfo_device --root results\ciulli_20261112_cpu_thread_benchmark_v3\threads_1 --output results\my_jfo_device_operator.json
```

The archive must include the recorded case and checkpoints 0, 3, 6 and 7;
the output contains compact error, finite-difference and component timing
data, and refuses to overwrite an existing file. These measurements do not
run a nonlinear CUDA solver or establish CPU/GPU accepted-root equivalence.
In particular, relative residual error is misleading near a roundoff-level
root; inspect the absolute errors as well. Component timings exclude setup
and field transfers, and are not an end-to-end speedup.

To reproduce the bounded CPU/GPU preconditioner screen on the same saved
257x257 root (checkpoints 0, 3 and 6), use a fresh output filename:

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_jfo_preconditioner --root results\ciulli_20261112_cpu_thread_benchmark_v3\threads_1 --checkpoints 0 3 6 --max-iterations 600 --output results\my_jfo_preconditioner_diagnostics.json
```

The script verifies the accepted-root checksum, compares CPU SuperLU
corrections against the experimental device candidate, records independently
recomputed true residuals, iteration/operator counts, setup/apply timings,
peak CUDA allocations and explicit field-transfer estimates, and refuses to
overwrite an output file. It runs no nonlinear solve. The candidate failed
all three production-state residual gates and is not connected to the EHL
solver; passing small-case parity tests is not evidence that it is a useful
production preconditioner. The checked-in compact measurements are in
[`cases/ciulli_20261112_device_preconditioner_diagnostics.json`](../cases/ciulli_20261112_device_preconditioner_diagnostics.json);
see [VALIDATION_REPORT.md](VALIDATION_REPORT.md) and [ROADMAP.md](ROADMAP.md)
for the measured limitations and current gates.

The experimental hybrid correction path keeps the nonlinear solve, residual,
and bordered SuperLU preconditioner on the CPU while evaluating JFO Jacobian
products and GMRES on CUDA. It uses the CPU residual as the Krylov right-hand
side and checks CUDA residual parity; it is not a GPU-resident preconditioner
or a fully device-resident nonlinear solver. First compare saved corrections
without launching a nonlinear solve:

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_hybrid_jfo --root results\ciulli_20261112_cpu_thread_benchmark_v3\threads_1 --checkpoints 0 3 6 --output results\my_hybrid_257_corrections.json
```

For a bounded 513x513 resource probe, use one saved CPU checkpoint before
considering a full hybrid solve:

```powershell
.\.venv\Scripts\python.exe -m examples.benchmark_ciulli_hybrid_jfo --root results\ciulli_20261111_donor_513_fixed --checkpoints 0 --output results\my_hybrid_513_checkpoint.json
```

Only after all saved-state correction gates pass, a donor/JFO run may
explicitly select the optional backend. The default remains CPU. Use a fresh
output directory and a previously accepted compatible CPU seed:

```powershell
.\.venv\Scripts\python.exe -m examples.run_ciulli_donor_grid --case cases\ciulli_15n_donor.json --grid 257 --half-width-mm 0.4 --output results\my_hybrid_257 --seed results\ciulli_20261112_cpu_thread_benchmark_v3\threads_1\checkpoints\checkpoint_0000.npz --maximum-physical-nodes 70000 --linear-backend hybrid-cuda
```

For the 513x513 follow-up, first complete the 257x257 gates and use the same
accepted CPU 257x257 seed as the CPU reference:

```powershell
.\.venv\Scripts\python.exe -m examples.run_ciulli_donor_grid --case cases\ciulli_15n_donor.json --grid 513 --half-width-mm 0.4 --output results\my_hybrid_513 --seed results\ciulli_20261111_donor_257_fixed --maximum-physical-nodes 300000 --linear-backend hybrid-cuda
```

GPU use is optional and requires a working PyTorch CUDA device. The hybrid
runner preserves CPU nonlinear feasibility, Armijo and independent endpoint
audits and records linear-solver timings, device identity and memory peaks.
Passing this backend's equation-closure and CPU-equivalence checks does not
establish mesh convergence or physical validation; consult the current
resource and refinement gates in [ROADMAP.md](ROADMAP.md) before increasing
the grid.
