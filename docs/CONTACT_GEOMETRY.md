# Shared contact geometry and dry-contact foundation

## Scope and frozen circular baseline

The circular EHL regression baseline is commit
`c8b1577320c5473b61e4d1b500dcb1c0c959e2b2`, tagged
`circular-point-contact-frozen-2026-11-19`. The production circular case now
obtains its undeformed gap from `CircularPointContactGeometry`; its formula,
elasticity operator, solver equations and acceptance gates are unchanged.
`tests/test_geometry.py` compares the geometry and pressure-to-film field
bit-for-bit with the former circular paraboloid expression.

The geometry contract is `h_geom(x_m, y_m) -> array(ny,nx)`, with SI inputs
and output. The currently available implementations are:

- `CircularPointContactGeometry`: `x**2/(2R) + y**2/(2R)`.
- `EllipticalPointContactGeometry`: `x**2/(2Rx) + y**2/(2Ry)`.
- `LineContactGeometry`: `x**2/(2Rx)`, invariant in `y`.
- `ProfiledRollerGeometry`: `x**2/(2Rx) + g(y)` for a caller-supplied axial
  profile function. Dry-contact and the bounded stationary EHL starter use
  this component with explicit physical roller length.

`contact_geometry_from_config` is the shared geometry-input factory for
`circular_point`, `elliptical_point`, `classical_line`, and `profiled_roller`
geometry types. It builds geometry objects; it does not dispatch a solver or
turn the finite 2-D point-contact elasticity into an infinite-line model.
The finite-roller EHL starter has its own case adapter over the established
donor/JFO load solver.

The profiled-roller `g(y)` contract is the `AxialProfile` callable protocol.
No profile or a `cylindrical` profile means `g(y)=0`; `TabulatedAxialProfile`
linearly interpolates user-supplied or measured `(y_m, g_m)` values and rejects
queries outside their tabulated range. Arbitrary callable profiles can also
be supplied. Built-in `ParabolicAxialProfile`, `CircularAxialProfile`, and
`LogarithmicAxialProfile` use the same interface.

`AxialTiltGeometry` is a distinct additive component, `h_tilt(y)=y*tan(alpha)`,
and is never folded into `g(y)`. The case-input factory currently permits
this tilt with profiled-roller geometry, not with the infinite-line selector.
`CompositeContactGeometry` sums base,
profile, tilt and other compatible height components. Its optional `time_s`
evaluation argument allows later time-dependent surface-defect or roughness
components to participate in the same sum; no transient surface model or
time-stepping behavior is implemented here. The geometry sum excludes the
central film offset `h0` and elastic deformation, which remain separate solver
terms.

`CavitatingElasticityProblem` accepts this geometry interface and retains its
legacy radii inputs for compatibility. `LineContactGeometry` is used by the
separate dry plane-strain line-contact mode below. The bounded stationary
finite-roller EHL path includes the contact-moment closure documented later;
neither result generalizes to larger tilt, finite-body compliance or
experimental validation. Tilt is composed independently from the profile.

`integrate_contact_pressure` provides the shared force and contact-moment
hooks for cell-centered pressure fields. For positive compressive pressure
acting in `-z`, it returns `F=integral(p dA)`,
`Mx=-integral(y p dA)`, and `My=integral(x p dA)` about the coordinate
origin. The current dry solver uses rectangular cell-area quadrature, not
nodal trapezoidal integration.

### Axial profile conventions and case inputs

All coordinates, radii, lengths and reliefs are in metres. The independent
profile and tilt are added to the rolling-direction parabola:

```text
h_geom(x,y) = x**2/(2 Rx) + g(y) + y*tan(alpha)
```

The built-in profiles are `g(y)=0` for cylindrical,
`g(y)=y**2/(2 R_y)` for parabolic, and
`g(y)=R_y-sqrt(R_y**2-y**2)` for circular, evaluated in a
cancellation-resistant equivalent form. The circular profile requires
`abs(y)<=R_y`. Both approach zero axial relief as `R_y` grows. Tabulated
profiles use linear interpolation strictly inside the supplied coordinate
range; no extrapolation or imposed symmetry is performed.

The generic logarithmic profile has physical half-length `a`, relief scale
`c`, and maximum end relief `g_max`:

```text
g(y) = min(-c*log(1-(y/a)**2), g_max),  abs(y)<a
g(+/-a) = g_max
```

It rejects `abs(y)>a`, is even, has zero centre relief, and reaches a finite
plateau at each end. Its centre has `g(y) ~ c*(y/a)**2`; the cap creates a
slope discontinuity at its onset. This is a generic, explicitly capped
convention, not a manufacturer-specific crown.

`SmoothLogarithmicAxialProfile` uses the same logarithm up to
`s=abs(y)/a=s0`. For `s0<s<=1`, let `t=(s-s0)/(1-s0)`,
`g0=-c*log(1-s0**2)` and `d0=2*c*s0/(1-s0**2)`. Its generic cubic
Hermite blend is

```text
g = (2t**3-3t**2+1)*g0 + (t**3-2t**2+t)*(1-s0)*d0
    + (-2t**3+3t**2)*g_max
```

It matches value and slope at `s0`, has zero end slope, and rejects
parameters that cannot satisfy the implemented monotonicity bound. This is
a C1 blend, not a manufacturer profile. Tabulated profiles remain
piecewise-linear and may have derivative discontinuities.

The shared `BlendedParabolicAxialProfile` implements a smooth parabolic
blend. For `s=abs(y)/a`, its inner profile is `g=G*s**2` up to `s0`; the same
Hermite formula above connects `g0=G*s0**2` and `d0=2*G*s0` to
`g(1)=G`, `dg/ds(1)=0`. For each logarithmic or parabolic profile the
blend extends across `q` of the *full* roller length at each end, so
`s0=1-2q`. It is C1, not necessarily C2, and changes neither the independent
prescribed tilt nor the half-space elasticity. The inner portion still has
relief; `q` describes the blend zone, not a flat central region. The
logarithmic scale in this comparison is `c/G=1/(-log(1-0.9**2))`, keeping
the earlier generic logarithmic shape while varying relief. No manufacturer
formula is implied.

Examples passed directly to `contact_geometry_from_config`:

```python
circular = {"type": "circular_point", "radius_m": 0.01}
elliptical = {"type": "elliptical_point", "radius_x_m": 0.01, "radius_y_m": 0.06}
line = {"type": "classical_line", "radius_x_m": 0.01}
cylinder = {
    "type": "profiled_roller", "radius_x_m": 0.01,
    "axial_profile": {"type": "cylindrical"},
}
crowned = {
    "type": "profiled_roller", "radius_x_m": 0.01,
    "axial_profile": {"type": "parabolic", "radius_m": 1.0},
}
tilted = {**crowned, "axial_tilt_rad": 1e-4}
arc = {"type": "circular", "radius_m": 1.0}
logarithmic = {
    "type": "logarithmic", "half_length_m": 0.0005,
    "scale_m": 1e-7, "maximum_relief_m": 5e-7,
}
measured = {
    "type": "tabulated", "y_m": [-0.0005, 0.0, 0.0005],
    "height_m": [1e-7, 0.0, 1e-7],
}
```

The last three mappings are alternatives for `axial_profile` in the
`profiled_roller` configuration. Infinite-line contact uses its separate
plane-strain solver and N/m load. Finite rollers use total load in N.

### Finite-roller dry-contact boundary convention

`solve_finite_roller_dry_contact` reuses `solve_dry_contact`, with the same
nonnegative-pressure simplex, fixed total load and KKT convergence gate.
The caller supplies `roller_length_m`; the full axial grid consists of
uniform cell centres whose outer **cell edges** coincide with
`y=+/-roller_length_m/2`. Pressure is supported only on this finite span.
Contact reaching either computational `x` edge raises an error. Contact at an
axial end is allowed and reported as edge loading, not treated as an
artificial zero-pressure boundary.

The elasticity is the existing 2-D semi-infinite half-space operator; a real
finite roller's end-face elastic compliance is **not** represented. Axial
grid refinement keeps the same physical span. Rolling-direction domain
changes must keep the active footprint away from its computational edges.
This dry-contact mode alone does not provide moment balance, finite-body
elasticity or an EHL solution.

### Stationary finite-roller EHL starter convention

`FiniteRollerEHLCase` in `src/ehl_solver/finite_roller_ehl.py` composes
`ProfiledRollerGeometry` and `AxialTiltGeometry` as
`h_geom=x**2/(2*Rx)+g(y)+y*tan(alpha)`. Its accepted starter uses
`Rx=10 mm`, `L=1 mm`, `G=2000 nm`, and the C1 parabolic profile with an
outer-10%-of-full-length blend at each end. The inner profile is parabolic
with `Ry=L**2/(8G)=62.5 mm`; the independent tilt is zero or +/-0.00025 rad.
The total load is 100 N.

Unlike the dry-contact cell-centred grid, the EHL `y` axis has nodes exactly
at `+/-L/2`. Gauge pressure is prescribed as zero on each x and y boundary;
the axial endpoint film and copied JFO content are still reported. Arrays
are `(ny,nx)`, x is the positive entrainment direction, and all public
length, pressure and force inputs are SI. Scales are explicitly
`X=x/ax`, `Y=y/ax`, `H=h/href`, `P=p/pref` and
`Lambda=12*eta0*Ue*ax/(href**2*pref)`; the load controller solves for the
dimensional `h0` in metres.

The runner reuses the established donor/JFO limited load Newton, CUDA
float64 residual/JVP and half-space FFT, and CPU SuperLU preconditioner.
Accepted states are independently audited on CPU for load, local/global
mass balance, complementarity, film feasibility and elasticity. This
specific starter gate passes at the stated load, fluid defaults and tilts.
Rolling-direction refinement at fixed `Ny=513` reaches `Nx=769` for zero
and `+0.00025 rad`; bulk and integrated metrics contract while the outlet
pressure spike remains unresolved at only a few x-cells. A bounded
`0.00005 rad` continuation also obtains accepted `+/-0.0005 rad` roots at
769x513, with independent CPU audits, CUDA/CPU parity for the positive root,
and a mirrored negative-tilt CPU check. The positive-tilt root has zero
outermost-row pressure, small outer-band load and its main pressure support
and minimum film inside the axial boundary. The prescribed `+0.0005 rad`
case is now refinement-qualified for the current half-space model: its
769x513 to 769x577 changes are 0.000056% in `h_c`, 0.00648% in `h_min`,
0.000673% in bulk-film relative L2, and below 0.001% in pressure centroid
and contact moment. At 769x577 the 1%-peak support clears the loaded and
unloaded ends by 6 and 17 axial cells; outermost-row load is zero and the
combined outer-2% load is 0.0317% of 100 N. The pressure spike remains
unresolved at about 2.04 x-cells; its nodal peak does not govern axial
qualification. A CPU-audited mirrored `-0.0005 rad` field passes pressure,
film, theta, scalar-film and moment-sign checks.

This qualifies only the specified prescribed-tilt, isothermal half-space
case; by itself it does not establish finite-body compliance, experimental
validation or general larger-tilt behavior. Contact-moment closure is evaluated
below. A finite-body/FE compliance comparison remains necessary before making
stronger physical claims. Detailed convergence data and acceptance limits are in
[`PHYSICS.md`](PHYSICS.md) and [`ROADMAP.md`](ROADMAP.md).

### Provenance of the accepted +0.5 mrad prescribed-tilt root

The accepted 769x577 state in
`results/finite_roller_ehl_axial_20261120_184013/D_plus_000500urad_769x577/`
has a traceable continuation from an accepted `+0.25 mrad` root. At
193x513, the `+0.25 mrad` root was initialized from the accepted symmetric
193x513 state; comparing the saved checkpoint 000 with
`transfer_finite_roller_seed` reproduces it exactly. That `+0.25 mrad` root
was then refined at fixed tilt through 385x513 and 769x513, each checkpoint
000 exactly matching a transfer of the preceding accepted grid root.

On the 769x513 grid, a direct jump from `+0.25` to `+0.50 mrad` was attempted
first. Its checkpoint 000 is exactly the transfer of the accepted
`+0.25 mrad` state to `+0.50 mrad`. The four accepted step fractions were
`0.25`, `0.0612`, `0.00333`, and `0.00302`. Total residual L2 fell only
`2.364` to `1.923`; CPU-reconstructed mass/JFO L2 changed from
`2.364 / 6.48e-22` to `1.736 / 0.813`, respectively. The mass L-infinity
residual rose from `0.0795` to a peak `0.1736`; the attempt was not accepted.
Its heartbeat contains no full case report.

The replacement path kept the 769x513 grid and advanced only prescribed tilt,
in accepted increments of `+0.05 mrad`: `+0.30`, `+0.35`, `+0.40`, `+0.45`,
then `+0.50 mrad`. Each stage used the immediately preceding accepted root;
the five checkpoint-000 arrays are reproduced exactly by applying the
repository's seed-transfer function to those prior accepted states. The
transfer preserves the same-grid pressure/content fields (with pressure
renormalized to the 100 N target) and offsets `h0` for the tilt change.
Each stage passed its root, independent CPU audit and CUDA/CPU parity gates.
The stages used 8, 10, 9, 8 and 8 Newton corrections. Initial accepted
fractions were `0.25` at all five stages, with recoveries; steps generally
grew to 1 after the early corrections.

The accepted path was not residual-monotone in every block. For the final
`+0.50 mrad` 769x513 stage, aggregate residual L2 fell from `0.3699` to
`8.85e-6` at the base of its last recorded correction. Mass-residual
L-infinity first rose from `0.0104` to `0.0321`, then fell to `2.99e-6`;
JFO complementarity rose from near zero to `8.67e-5`, then fell below
`2e-17`. The final independent audit passed. The subsequent 769x513 to
769x577 refinement kept tilt fixed, changed only `Ny`, and its checkpoint
000 is exactly reproduced by transferring the accepted 769x513 root. It
then converged in four full (`alpha=1`) Newton steps and passed the axial
qualification audits.

The accepted tilt and axial-refinement reports/checkpoints are in
[`../results/finite_roller_ehl_tilt_cont_20261120_160500/`](../results/finite_roller_ehl_tilt_cont_20261120_160500/)
and
[`../results/finite_roller_ehl_axial_20261120_184013/`](../results/finite_roller_ehl_axial_20261120_184013/).
The direct-jump heartbeat is in
[`../results/finite_roller_ehl_tilt_20261120_153800/`](../results/finite_roller_ehl_tilt_20261120_153800/);
the interrupted nested attempt is in
[`../results/finite_roller_nested_moment_20261216_1515/`](../results/finite_roller_nested_moment_20261216_1515/).

Checkpoint comparisons provide active-set evidence not recorded in the
reports. Counting switches of the discrete JFO branch `P>=D` and changes in
the diagnostic support mask `P>0.01*max(P)`, the first accepted correction
at `+0.30 mrad` changed 118 JFO branches and 1,302 support-mask cells. The
failed direct jump changed 339 JFO branches and 18,002 support-mask cells
on its first correction. The interrupted `+0.25 mrad` prescribed-tilt
attempt on 769x577, initialized by transferring the `+0.50 mrad` endpoint
downward, changed 358 JFO branches and 34,436 support-mask cells on its
first correction. These are post-processed checkpoint differences, not
solver-recorded counters; the 1%-peak support mask is a diagnostic, not a
Newton active set.

The failed moment-controlled paths are not reproductions of that
prescribed-tilt continuation. The 1.5625% and 12.5% target attempts both
start exactly from the accepted zero-moment state while changing the target
moment and solving for tilt as an unknown. The half-moment blend instead
starts exactly from the componentwise average of the accepted zero- and
positive-moment endpoint states. Their equations/unknowns and seed paths
differ from a sequence of fixed prescribed-tilt inner roots. The interrupted
`+0.25 mrad` nested attempt also used a different seed: checkpoint 000 is
exactly the transferred `+0.50 mrad` 769x577 state, not the available
accepted `+0.25 mrad` 769x513 root. It accepted 14 corrections but remained
far from mass/JFO gates: mass L2 fell from `2.719` to `1.883`, while JFO L2
grew from near zero to `0.700` and only reached `0.680` by checkpoint 014.
Accepted fractions shrank from `0.5/0.125` to `0.0012`–`0.0036`. It was
stopped for resource headroom; checkpoint 014 is not an accepted root.

The 1.5625%-target moment-controlled path changes 25 JFO branches and five
support-mask cells on its first correction, then changes zero or one JFO
branch on most later corrections while local mass residual grows. The
half-moment blend changes 5, 23, 21 and 20 JFO branches over its four
corrections. Thus branch-switch count is useful context but does not by itself
separate accepted from failed paths.

Some provenance is still missing. Per-stage reports use the generic seed
label “interpolated accepted lower-grid or zero-tilt state” and do not store
the parent path, state digest or source-code commit. The earliest saved
193x513 symmetric report uses the same generic label, so its earlier seed
cannot be identified from these artifacts. The failed direct-jump run has a
heartbeat and checkpoints but no case report. Accepted-step fractions and
residual history are recorded; trial-by-trial rejection reasons and active
set counters are not. Exact checkpoint reproduction with the current
transfer helper establishes the saved array lineage, but cannot prove which
repository revision produced the original process.

#### Same-tilt +0.25 mrad axial-transfer preflight (2026-12-17)

The accepted parent is
[`../results/finite_roller_ehl_xref_20261120_152600_retry1/B_plus_0p00025_769x513/B_plus_0p00025_769x513_accepted_state.npz`](../results/finite_roller_ehl_xref_20261120_152600_retry1/B_plus_0p00025_769x513/B_plus_0p00025_769x513_accepted_state.npz).
Its report says `accepted_audited_root`, with passing independent CPU audit
and CUDA/CPU parity. The parent array is exactly equal to the final saved
[`checkpoint_005.npz`](../results/finite_roller_ehl_xref_20261120_152600_retry1/B_plus_0p00025_769x513/B_plus_0p00025_769x513_checkpoint_005.npz).
The parent state has 783,875 float64 entries; its little-endian C-order array
SHA-256 is
`739b5d1951a586070f48a96345977c172a87ccd0fcd171476d6795cc94c81250`.
The accepted-state and checkpoint NPZ file hashes are respectively
`f46717953bdcc5d21e197c16e576a34ce9be809e9e28048de78ec8baf6db91cb` and
`0b811f58426856feefeea87ee18133b1a4248965203a9d136ce39af79b4bc838`.

The exact transfer was executed at commit
`32514ab90336d1cebd13c25d4d9965d382b4454c`, using
`transfer_finite_roller_seed` from
[`../src/ehl_solver/finite_roller_ehl.py`](../src/ehl_solver/finite_roller_ehl.py)
(source SHA-256
`0f267c4d7383be2b01bbd8dd5169e71aac4376df787d91aaf4b78c3719749636`).
Only `Ny` changed: `(ny,nx)=(513,769)` to `(577,769)`, with `Nx`, physical
parameters, `+0.00025 rad` prescribed tilt, and domain endpoints fixed.
The helper interpolated pressure and theta onto the finer y-axis, zeroed
pressure on boundary nodes, renormalized pressure to the unchanged 100 N
load, and packed the target state using the existing target-grid film and
elasticity representation. Transfer took 2.15 s.

The transferred seed is strictly field-feasible: pressure ranges from
`-1.09e-13` to `845.44 MPa` (the negative value is roundoff), theta from
`0.05604` to `1`, and film from `336.942 nm` to `8.6461 um`, above the
`1e-12 m` floor. The independent CPU force integral is
`99.99999999999999 N` (relative error `-1.11e-16`), and independent
zero-padded FFT elasticity reconstructs film within `2.12e-21 m`.
However, it is only an initial guess: scaled mass residual L2/L-infinity is
`0.14751 / 0.01529`, scaled JFO residual L2/L-infinity is
`1.9540e-4 / 6.8263e-5`, and independently recomputed relative local/global
mass errors are `1.0355e-2 / 4.3711e-4`; maximum independent complementarity
is `8.0091e-8`. The existing independent root audit therefore rejects it.

Against the prior reverse-seeded `+0.50` to `+0.25 mrad` checkpoint 000 on
the same 769x577 grid, this same-tilt parent transfer reduces initial mass
residual L2 from `2.7186` to `0.14751` and improves local/global mass balance
from `3.778e-2 / 9.622e-2` to `1.035e-2 / 4.371e-4`. But JFO L2 changes
from `4.33e-21` to `1.954e-4`, and maximum complementarity from
`3.32e-22` to `8.01e-8`. Thus the seed materially improves the mass blocks
but introduces a nonzero complementarity defect; it is not uniformly better
and does not demonstrate that the nonlinear solve will converge. This
saved-state comparison was CPU-only and did not evaluate a moment target.

The reproducible audit report and transferred seed are preserved under
[`../results/finite_roller_axial_plus_000250_20261217_1137/`](../results/finite_roller_axial_plus_000250_20261217_1137/).
The target state array SHA-256 (little-endian float64, C order) is
`a2c97402af3d535ab5df72be1c75319ccc85520efc75362b12146c6418ca18dc`;
the compressed target NPZ hash is
`cc4ae10a848bb2dfcd6f637fc2b70d97f4dbc5201fcce8891b01707222c52711`.

The solver was **not launched**. At preflight, 29.71 GiB physical RAM was
available; subtracting the prior 26.6 GiB solver RSS peak leaves only
3.11 GiB, less than the 4.6 GiB free when the earlier 769x577 run was
stopped for memory pressure. The transfer/audit process itself peaked at
0.45 GiB working set and 1.37 GiB private memory, but this does not bound
nonlinear-solve memory. SuperLU factor memory remains unmeasured because no
factorization was run. The available margin is not adequate to safely
proceed under the previous resource evidence. Consequently the
`+0.25 mrad`, 769x577 EHL root remains unqualified; whether the improved
same-tilt seed resolves the prior initialization/convergence difficulty is
unknown. Do not start moment control. Reconsider one unchanged bounded solve
only after a safer memory margin and SuperLU-aware preflight are available.

#### Bounded SuperLU and host-memory characterization (2026-12-17)

The saved finite-roller outputs contain checkpoints, reports and heartbeats,
but no serialized sparse preconditioner matrix or SuperLU factors for the
769x577 target. The transferred `+0.25 mrad` seed above was reused to build
one representative production-shaped local preconditioner at
`(ny,nx)=(193,257)`, exactly one-third the target grid dimensions. This
required no nonlinear correction. The target-grid outer probe and first
linearization were also constructed without assembling a target-grid matrix
or factor.

The full-grid outer probe plus first `LimitedLoadLinearization` exposes
`182,932,083` bytes (`0.1704 GiB`) of unique NumPy base-buffer payload:
113,327,920 float64 bytes, 64,736,000 complex128 bytes, 1,323,075 boolean
bytes and 3,545,088 int64 bytes. This counts reachable array buffers, not
Python/native allocator overhead or GPU memory. The process after this setup
used `0.267 GiB` working set and `1.187 GiB` private memory. It had not built
the sparse Jacobian or performed a factorization.

The bounded factor used the existing float64 local frozen-film matrix,
donor transport (`transport_fraction=0`), saved same-tilt seed and its
discrete JFO active mask. Its field block was `97,410 x 97,410`, with
388,557 input nonzeros and 5,052,328 bytes of CSC storage. SuperLU completed
in `0.552 s`; `L` had 2,943,179 nonzeros and 35,707,792 bytes, while `U`
had 4,467,796 nonzeros and 54,003,196 bytes. Total `L+U` storage was
89,710,988 bytes (`85.55 MiB`), with 779,280 permutation-array bytes. A
known-vector solve gave true relative residual `4.71e-12`.

During factorization and L/U extraction, sampled working set rose from
`0.141` to `0.312 GiB` (a `0.171 GiB` phase increase); current private memory
rose from `1.059` to `1.450 GiB`. The OS working-set high-water mark remained
`0.377 GiB`, already reached during earlier model setup; peak private usage
increased by `0.153 GiB`. Available physical memory changed from `28.42` to
`28.27 GiB`. This was a resource-safe coarse factorization, not a 769x577
factorization. The saved probe report is
[`../results/finite_roller_superlu_probe_257x193_20261217_1200/factor_memory_report.json`](../results/finite_roller_superlu_probe_257x193_20261217_1200/factor_memory_report.json).

For comparison only, the repository's existing `VALIDATION_REPORT.md`
records 643.2 MB of L/U storage for a 522,242-row matrix in a different
property-load system. That helped screen the coarse factor run but is not
same-operator data. Scaling the measured finite-roller factor by the
two-dimensional sparse-fill model `N^1.5` from 97,410 to 882,050 field rows
estimates `2.28 GiB` for target `L+U`; scaling the measured factor-phase RSS
increment the same way estimates `4.67 GiB`. The target input matrix would
be about 46 MB under linear grid-area scaling. These are one-point
extrapolations; active-set pattern, pivoting, sparse fill, allocator behavior
and transient SuperLU allocations can change them materially. In particular,
the extrapolated factor-phase increase does not explain the much larger
historical full-process peak of `26.6 GiB RSS / 49.7 GiB private`; that
observed end-to-end high-water remains the stronger planning evidence.

At the target grid, restart-60 GMRES has a `(882051,61)` float64 basis
payload of `430,440,888` bytes (`410.5 MiB`); the existing workspace
admission estimate is `917,452,112` bytes (`874.95 MiB`). These limits and
the restart were not changed. The 71 saved linear models retained an
estimated `1.03 GB` (`0.962 GiB`) in full guide, active-mask and direction
arrays. At the existing limit of 30 corrections and up to 8 recovery models
per correction, the corresponding payload could reach `3.25 GiB` if every
model retained a solved direction. `LimitedNewtonError` deep-copies the
history, so a maximum-history failure could transiently duplicate another
`3.25 GiB`. These are explicit array payloads; Krylov history metadata,
temporary residual/JVP arrays and native allocator overhead are additional.

Safe memory-reduction candidates, not applied in this milestone:

* Preserve scalar convergence and rejection diagnostics but store summaries
  (shape, norm, active-cell counts) rather than full `guide`, `active_full`
  and solved `direction` arrays in every history entry. The run serializer
  already summarizes these arrays; confirm exception/API and saved-state
  diagnostic requirements before changing in-memory history behavior.
* Avoid the duplicate sparse-matrix copies from caching `_matrix` and
  returning `_matrix.copy()` in `LimitedLoadLinearization.frozen_matrix`,
  then slicing/converting another CSC field block in the hybrid preconditioner.
  Any ownership/read-only change needs tests proving callers cannot mutate a
  cached Jacobian or alter the preconditioner.
* Keep GMRES restart 60 unchanged: no saved-state convergence comparison
  supports reducing it.

Current Windows preflight after the bounded measurement showed `28.54 GiB`
available physical RAM and `27.97 GiB` available commit headroom. The prior
full process peaked at `26.6 GiB RSS` and `49.7 GiB private`, already with
only `4.6 GiB` physical RAM free at its stop. A conservative planning floor
for a future full solve is `42 GiB` free physical RAM and `60 GiB` free
commit headroom: this starts from the measured full-process peaks, allows
for the maximum-history growth/deep copy, includes the coarse-grid
factor-phase extrapolation as an additional uncertainty allowance, and
retains at least the previous 4.6 GiB physical reserve. The factor and
history allowances may overlap, so this is deliberately conservative, not a
measured requirement or a guarantee. The planning arithmetic is
`26.6 + (2*3.25 - 0.962) + 4.67 + 4.6 = 41.4 GiB` physical, rounded to 42,
and `49.7 + (2*3.25 - 0.962) + 4.67 = 59.9 GiB` commit, rounded to 60.
Current headroom is well below both limits. Do not start the +0.25 mrad
nonlinear solve on this system state; do not alter equations, GMRES restart,
tolerances or acceptance gates.

### Stationary finite-roller pre-solve preflight (2026-12-17)

The prescribed-tilt runner now writes `<case>_preflight.json`, includes the
same diagnostics in its case report, and prints warnings before constructing
the probe or starting a solve. A preflight can also be run alone:

```powershell
python -m ehl_solver.finite_roller_preflight
python -m ehl_solver.finite_roller_preflight --case-json path\to\case.json
```

The optional JSON is an object of `FiniteRollerEHLCase` constructor inputs;
omitted inputs use the normal case defaults. Output includes the resolved
configuration, SI geometry, `(ny,nx)` grid, resource estimates and named
`pass`, `warning` or `blocker` findings with reasons. The case constructor's
existing physical-node budget, valid-geometry and minimum x-domain checks
still apply before preflight. Preflight blocks only when the existing FFT or
device-GMRES configured workspace admission formula exceeds the selected
budget. The separate dynamic CUDA free-memory guards remain active during
solver setup and are **not** pre-checked here.

The nominal dimensions are the case's existing elliptical-Hertz axes using
the equivalent parabolic axial radius. Inlet/outlet margins are x-domain
half-width minus the Hertz x semi-axis; each axial margin is roller
half-length minus the Hertz y semi-axis, reported in metres and cells.
These symmetric geometric distances are not pressure, cavitation or
converged EHL boundary locations, especially under tilt. The grid report
includes `dx`, `dy`, cells across nominal Hertz diameters and each end blend,
and sampled crown and crown-plus-tilt height changes. The latter are compared
with the existing central-film correlation, **not** a solved film.
Eight cells per nominal diameter, four per blend and a maximum combined
height step of 25% of that film reference are screening heuristics, not
validated convergence thresholds or acceptance gates.

Physical RAM is a live OS snapshot; unavailable telemetry is an explicit
warning. The FFT and GMRES workspace numbers reuse the actual admission
formulas; GMRES basis payload is separate. SuperLU `L+U` is an `N^1.5`
extrapolation from the measured 257x193, 97,410-field-row, 89,710,988-byte
factor: changing aspect ratio, active set, fill, pivoting, allocator, other
arrays and transient work can invalidate it. It is not peak RAM. For the
specific default-physics +0.25 mrad 769x577, restart-60 configuration, the
existing `42 GiB` free-RAM and `60 GiB` free-commit planning floors are
shown. Commit headroom, current GPU free memory and total solve peak are not
measured by this preflight; even a larger RAM snapshot does not make that run
safe. Warnings are advisory and do not alter solver equations, restart,
iterations or final gates.

The numerical-envelope check is deliberately a **selected exact-case list**,
not an interpolated range: default physical inputs and default x-domain at
65x129 for zero and +0.25 mrad; 769x513 for zero, +0.25 and +0.5 mrad;
and 769x577 for zero and +0.5 mrad. Matching a documented root is not a
promise of convergence from a new seed, spike resolution, or physical
validation. Other cases receive a warning even if additional accepted
historical cases exist.

The two saved, accepted 65x129 parent/child configurations were read without
rerunning or modifying either root. Both produce the expected geometric,
sampling and selected-envelope passes, with a host-memory warning. Nominal
Hertz x/y semi-axes are `133.767/446.348 um`; `dx/dy` are
`12.5407/7.8125 um`; symmetric nominal x/axial margins are
`267.534/53.652 um`. The positive-tilt maximum crown-plus-tilt step is
`76.889 nm`, or `0.1456` of the `528.046 nm` film correlation.
These values do not predict the actual tilted support. The deferred
+0.25 mrad 769x577 case produces workspace estimates of `517,440,000`
FFT and `917,452,112` GMRES bytes, and warnings for its unqualified root
and insufficient RAM planning margin. A live snapshot was about `29.07 GiB`
available; no full solve or factorization was launched. Synthetic tests
exercise coarse sampling, negative nominal axial margin, unavailable RAM,
the existing hard workspace guard and the runner's advisory behavior. This
qualifies preflight calculations and classifications for these tested
configurations only.

### Reproducible finite-roller execution and qualification reporting (2026-12-17)

The existing prescribed-tilt runner already serialized the finite-roller
case signature, Newton/GMRES history, solver checkpoints, final accepted-state
archive, independent CPU load/mass/JFO/film/elasticity audit, CUDA/CPU parity,
and standardized figures and profiles. The gap was provenance and artifact
semantics: older reports did not record the execution commit, exact parent
state/report hashes, complete case configuration, transfer settings or
continuation lineage. Checkpoints were distinguishable by filename but not
by metadata, and the standardized visualization metadata was not a stable
engineering qualification record.

New `run_finite_roller_ehl.py` outputs now include versioned provenance with
the Git execution commit, working-tree state and tracked-diff hash, command,
full dataclass case configuration, solver settings, seed operation, transfer
function/settings, parent state archive and canonical-array hashes, parent
report hash, and inherited continuation lineage. Seed transfers are accepted
only from a saved root whose report, role and hashes agree. New checkpoints
embed the `intermediate_newton_checkpoint` role and provenance; a checkpoint
is never promoted to an accepted root by its residual or audit fields. A final
state is named and tagged `accepted_root` only after the solver's existing
acceptance gate, independent CPU audit and CUDA/CPU parity pass; otherwise it
is retained as an unaccepted final state. The EHL equations, tolerances and
acceptance criteria are unchanged.
Canonical state hashes use little-endian float64 values in C order; archive
hashes separately identify the exact compressed NPZ files. The lineage root
is repository-relative when possible; parent artifact paths are relative to
that root.

Each completed prescribed-tilt case writes a stable
`*_engineering_summary.json` with case/axis/unit metadata, state hashes,
qualification outcome, independent audit, engineering metrics, provenance
and solver settings. To regenerate a CPU-only qualification record without
solving, run:

```powershell
python examples/qualify_finite_roller_saved_state.py --report <case_report.json>
```

The command verifies embedded and report provenance and, for new continuation
states, checks the parent report/state hashes and complete lineage before
auditing. It returns success only for a provenance-complete accepted root;
legacy reports still produce an audit file but exit nonzero. Existing
accepted roots remain auditable even though their original provenance cannot
be recovered. The accepted `+0.5 mrad`, 769x577 legacy state was independently
re-audited: the unchanged CPU gates pass, with
100 N force, `3.9045e-11` relative local mass balance, `9.7182e-16` global
balance, `3.3166e-22` maximum complementarity, and `2.118e-21 m` film/
elasticity reconstruction error. Its report predates provenance and omits
the complete case config, so the generated status is
`independent_audit_passed_provenance_incomplete`, not a fully reproducible
qualification. The machine-readable local report is
[`../results/finite_roller_qualification_reaudit_20261217_1250/D_plus_000500urad_769x577_qualification.json`](../results/finite_roller_qualification_reaudit_20261217_1250/D_plus_000500urad_769x577_qualification.json).

Focused reporting tests cover missing/mismatched hashes, parent lineage,
legacy incompleteness and checkpoint/root separation. No nonlinear EHL solve
was run for this reporting milestone. Its reporting and legacy re-audit paths
are verified; provenance-complete reproduction still requires a new
accepted case executed from a clean, committed revision. The intermediate
moment root and the +0.25 mrad 769x577 solve remain deferred by the memory
gate above.

#### Clean-commit 65x129 execution and independent requalification

The previously accepted 65x129 symmetric starter was run once at execution
commit `d1735e5073975fa614177219e9181eaf86e5f0ab` from a separate clean
detached worktree, using the existing prescribed-tilt `solve_case` function
and Python 3.12.9. The source import resolved inside that worktree; the
recorded Git status was clean, the tracked-diff hash was the SHA-256 of empty
bytes, and no untracked paths were recorded. The exact invocation and full
configuration are embedded in
[`../results/finite_roller_provenance_e2e_20261217_1421/A_symmetric_65x129/A_symmetric_65x129_report.json`](../results/finite_roller_provenance_e2e_20261217_1421/A_symmetric_65x129/A_symmetric_65x129_report.json).
It used the existing Hertz initial guess, with no parent state, no seed
transfer and empty continuation lineage. Seed canonical-array SHA-256 is
`14bae091335d44ee9aa07528fca639cd29f02c12199bf9b74bea9b2d059ae4af`.
Checkpoint 000 is tagged `intermediate_newton_checkpoint`; the final
`accepted_root` state has archive SHA-256
`c248537658fe00d2d56230359e66a35eb3b46da3400045bc7f51820d25d3fcb8`
and canonical-array SHA-256
`ad67362dd15e5d1fe7e3af42e2e950cd1a76bb98c000641e20b0f41b31e27a7e`.
The case report SHA-256 is
`d971c34246230897679fdead45f7637d415147a71b240e11e785ca98ff7bd888`.

The run used the existing 30-iteration, GMRES restart-60 and 1e-10 requested
local-mass settings; 10 corrections took 18.54 s solver time and 20.88 s
complete wall time. It passed solver, independent CPU and CUDA/CPU parity
gates. The independent re-audit used direct `scipy.signal.convolve2d`,
returning force `100.00000000000001 N`, relative local/global mass balances
`1.5645e-14 / 9.6094e-16`, complementarity `2.9963e-28`, minimum film
`372.59193 nm`, and film reconstruction error `9.7409e-21 m`. The central
film `506.66958 nm`, minimum film and `p_max=788.87695 MPa` agree with the
previous saved starter report at displayed precision.

The independently regenerated
[`qualification report`](../results/finite_roller_provenance_e2e_20261217_1421/A_symmetric_65x129/independent_qualification_hash_checked.json)
records `independently_requalified_accepted_root`, numerical acceptance,
valid provenance and a clean execution tree. The installed report-only command is:

```powershell
ehl-qualify-finite-roller --report <case_report.json> --output <qualification.json>
```

The equivalent source-checkout wrapper is
`python examples/qualify_finite_roller_saved_state.py`. The qualification
implementation is included in the wheel; the input reports and state/parent
artifacts are not bundled with it.

Qualification now rejects a modified accepted archive even when supplied via
an alternate path, and rejects a provenance-bearing accepted archive if its
report omits the state artifact. A saved final Newton checkpoint whose CPU
audit passes still returns `intermediate_checkpoint_not_an_accepted_root`
and a nonzero CLI status. Missing parent hashes and modified parent reports
are rejected by focused synthetic-lineage tests. The observed root is
Hertz-seeded; no clean-commit parent-transfer EHL solve was performed, so
the latter remains an integration-qualification limitation.

#### Clean-commit 65x129 parent-transfer qualification (2026-12-17)

The qualified Hertz-seeded 65x129 symmetric root above was reused without
rerunning or modifying it. One previously accepted child used the same grid
and 100 N physical inputs, transferring the parent from `alpha=0` to
`+0.00025 rad`. The child executed from a separate clean worktree at
`1cf2135ff406dd40c12ed27944c19a1f25b52de6` with the existing hybrid CUDA
float64/CPU SuperLU prescribed-tilt runner and unchanged solver gates.
The parent report, compressed archive and canonical-array hashes are
`d971c34246230897679fdead45f7637d415147a71b240e11e785ca98ff7bd888`,
`c248537658fe00d2d56230359e66a35eb3b46da3400045bc7f51820d25d3fcb8`,
and `ad67362dd15e5d1fe7e3af42e2e950cd1a76bb98c000641e20b0f41b31e27a7e`.
The child's report records those hashes, the parent path and accepted role,
the complete physical/solver configuration, clean execution and the
single-link continuation lineage.

The existing `transfer_finite_roller_seed` implementation (source SHA-256
`0f267c4d7383be2b01bbd8dd5169e71aac4376df787d91aaf4b78c3719749636`)
used identical `(ny,nx)=(129,65)` axes, no extrapolation, zero boundary
pressure, target-load pressure normalization and the documented tilt-offset
adjustment. A separate CPU replay reproduced checkpoint 000 exactly, with
canonical seed SHA-256
`7efae3cba3d76cde0b636214fecac4fc442a393909c517092915a695b1568898`.
The accepted child archive and array hashes are
`03cf8694a8215b8d05f315bbba7b2230211b6823ae85d312b6622bb7f808e9f3`
and `62c4bea05f85e7ca187084f9d8632d3b410d68a6e4bfc3ab0ec13e4473ce3339`;
the child report hash is
`18c8b85f87d17e6f356682e4293f27383c233a7a5ab5f0edc85afd089d915774`.
The child took seven Newton corrections, 10.29 s solver time and 11.99 s
complete time. Independent direct-convolution CPU audit passed: force
`100.00000000000001 N`, relative local/global mass balance
`2.4949e-13 / 8.6105e-16`, complementarity `4.9678e-25`, minimum film
`357.05871 nm`, and film reconstruction error `9.3174e-21 m`. CUDA/CPU
parity passed. Central film, minimum film and peak pressure match the
previous saved 65x129 positive-tilt case at displayed precision.

The regenerated
[`qualification report`](../results/finite_roller_provenance_e2e_20261217_1421/B_plus_parent_transfer_65x129/independent_qualification_transfer_replayed.json)
contains the full parent-child lineage, passing numerical audit, valid
provenance and the replayed transfer hash. Qualification now validates
transfer settings against both recorded case configurations, checks the
current transfer implementation against its recorded source hash and
replays each transfer before accepting its seed hash. If the current source
hash differs, qualification explicitly fails: use a matching source revision
to reproduce the transfer rather than assuming it is equivalent. Exact
floating-point replay may also depend on platform and dependency versions.
Replay uses CPU resources proportional to the saved grids; preflight large cases.
Focused tests reject changed parent files, incorrect settings and a changed
seed even when its checkpoint and metadata have been changed consistently;
tilt, mirror and grid-transfer replay paths are covered.

This qualifies the single 65x129 parent-to-child prescribed-tilt execution
and reporting path, not physical EHL validation, general continuation or
larger-grid robustness. The +0.25 mrad 769x577 and intermediate moment
problems remain deferred under the existing memory gate.

### Saved-root engineering comparison (2026-12-17)

The existing metrics and independent CPU audit already provide central and
minimum film, extrema locations, pressure centroid, integrated force and
contact moments, end-band loads, support thresholds and qualification/
provenance status. Existing standardized 2x2 plots and centerline CSVs
remain in use. The missing comparable output was the axial load distribution
`q(y)=integral(p(x,y) dx)` in `N/m`; its integral over `y` is force in `N`.
Reports now also explicitly record the central-film coordinate, mark physical
validation as not established and report separate inlet, outlet, negative-y
and positive-y clearances of thresholded pressure support.

To re-audit and compare one to eight distinct saved roots without solving:

```powershell
python -m examples.postprocess_finite_roller_saved_states `
  --report <first_case_report.json> `
  --report <second_case_report.json> `
  --output-dir <new_output_directory>
```

The output directory must not already exist. Each source passes the existing
report-only CPU requalification before any output is written; checkpoints
and roots failing the independent audit are rejected. A numerically accepted
legacy root with incomplete provenance can be plotted but retains that status,
and the command exits nonzero. Parent transfers are replayed under the
existing exact implementation-hash requirement. A comparison contains
`comparison.json`, one full engineering summary, SI `y_m`/line-load CSV and
standardized pressure/film plot per case, and a common axial-load plot.
The prescribed-tilt runner also writes its own axial-load CSV and plot.
Source input archives and existing outputs are not overwritten. Large-grid
CPU audits can require substantial resources; the eight-case count limit is
not a peak-memory guarantee.

The `1%, 5%, 10%` support indicators use **strictly greater than** the
specified fraction of each field's nodal `p_max`; clearances are measured to
the four computational boundaries in metres and grid cells. They are
threshold- and grid-dependent numerical indicators, not independently
validated contact edges. End-band force uses physical bands occupying the
outer 2%, 5% or 10% of the full roller length, with linear interpolation at
band boundaries. Ties in nodal extrema use the first array index.

Two saved 100 N 65x129 roots were independently re-audited and compared:

| Quantity | Zero tilt | +0.25 mrad |
|---|---:|---:|
| Central film at `(0,0)` [nm] | 506.670 | 506.710 |
| Minimum film [nm] | 372.592 | 357.059 |
| Minimum position `(x,y)` [um] | `(25.081,+398.438)` | `(25.081,-406.250)` |
| Peak pressure [MPa] | 788.877 | 789.003 |
| Peak position `(x,y)` [um] | `(0,0)` | `(0,-15.625)` |
| Force [N] | 100.000 | 100.000 |
| Physical `Mx` [N m] | `-4.80e-18` | `+0.00137044` |
| 2% end-band loads, negative/positive [N] | `0.014728/0.014728` | `0.018316/0.012037` |
| 1%-peak clearance, inlet/outlet/negative-y/positive-y [cells] | `11/21/3/3` | `11/21/2/3` |

Both have `independently_requalified_accepted_root` and valid, clean
provenance. Separately integrating the original archived CPU fields
reproduced the axial CSV, force, both pressure-centroid coordinates, moment,
extrema, all end bands and 1%-peak clearances. The input archive hashes still
match their original reports. A separate inexpensive legacy 65x129 root also
passed CPU audit but retained `independent_audit_passed_provenance_incomplete`;
its comparison command returned the expected exit code 2. The local
[`comparison.json`](../results/finite_roller_engineering_comparison_20261217_1700/comparison.json)
and [`axial-load plot`](../results/finite_roller_engineering_comparison_20261217_1700/comparison_axial_load.png)
are generated results, not committed baselines. This qualifies the
postprocessing for these two cases, not grid-converged spike/end behavior or
experimental EHL validation. No nonlinear solves were run.

### Finite-roller contact-moment control

The bounded moment-controlled extension keeps the existing gap
`h=h0+x**2/(2Rx)+g(y)+y*tan(alpha)+w` and adds `alpha` as a second scalar
unknown beside `h0`. Positive `y` is the physical axial coordinate. Positive
`alpha` adds gap toward `+y`, so the pressure centroid moves toward `-y`.
For positive compressive pressure acting in `-z`, the physical contact
moment is `Mx=-integral(y*p dA)`; therefore this positive tilt has positive
`Mx`, and reversing tilt reflects pressure/film/content and reverses the
moment.
`finite_roller_metrics` reports this physical sign under
`moment_about_x_n_m` and `physical_contact_moment_x_n_m`; the raw pressure
first moment remains available as `pressure_y_first_moment_n_m`. Earlier
ignored reports may retain the prior sign in their archived metric field;
their pressure and film roots are unchanged.

The bordered nonlinear residual uses `(integral(p dA)-F_target)/F_target`
for force and `(Mx-M_target)/(F_target*L/2)` for moment. The unknowns are
`h0/h_ref` and `alpha/(5e-4 rad)`. At 100 N and `L=1 mm`, the moment scale is
`0.05 N m`; both `abs(Mx-M_target)<=2e-8 N m` and normalized error
`<=2e-7` are required (effective tolerance `1e-8 N m`). The Newton tilt is
bounded by `+/-0.5 mrad` with no accepted update larger than `0.05 mrad`.
These are engineering gates for the stated case, not universal tolerances.

This solves contact-level force/moment equilibrium for a prescribed
`M_target`; no shaft, housing, bearing stiffness, or external structural
moment law is included. A later structural model may replace the fixed target
with an alpha-dependent external-moment residual. The model remains
stationary, isothermal, donor/JFO and half-space compliant; it does not
establish finite-body accuracy, experimental validation or moment-controlled
behavior outside the qualified tilt range.

### Contact-moment qualification results

The production run used the hybrid CUDA float64 donor/JFO residual/JVP and CPU
SuperLU bordered preconditioner on the existing 769x577 domain. Its physical
inputs and prescribed-tilt baseline were unchanged. The established moment
scale is `F_target*L/2=0.05 N m`; both `abs(Mx-M_target)<=2e-8 N m` and
normalized error `<=2e-7` are enforced, so the effective absolute limit is
`1e-8 N m`. Force relative error must be `<=1e-8`. The allowed tilt is
`+/-0.5 mrad`, and each accepted Newton tilt update is bounded by `0.05 mrad`.
These are engineering gates for this grid and case.

| Target `Mx` (N m) | Recovered `alpha` (rad) | `h0` (um) | `h_c` (nm) | Global `h_min` (nm) at `(x,y)` (um) | Pressure centroid `(x,y)` (um) | Physical `Mx` (N m) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | `1.512e-18` | -1.987085 | 476.313069 | 351.877965 at `(22.991,-399.306)` | `(-9.895,0)` | 0 |
| +0.0027441305566574 | `+5.000e-4` | -1.981158 | 476.464973 | 328.487023 at `(30.307,-411.458)` | `(-9.872,-27.441)` | +0.002744130556657423 |
| -0.0027441305566574 | `-5.000e-4` | -1.981158 | 476.464973 | 328.487023 at `(30.307,+411.458)` | `(-9.872,+27.441)` | -0.002744130556657422 |

Positive `alpha` increases gap toward `+y`, moves the pressure centroid toward
`-y`, and produces positive `Mx=-integral(y*p dA)`. The zero-moment solution
recovers `alpha=1.512e-18 rad`; its pressure centroid and contact moment are
zero. Independently recomputed pressure/film/theta symmetry errors are
`1.02e-13 / 1.28e-14 / 3.55e-15`. For the mirrored tilted roots, relative
pressure L-infinity, film L-infinity and theta errors are
`1.87e-10 / 4.02e-12 / 3.26e-13`; the centroid and moment signs reverse,
`h_c` agrees exactly, and `h_min` differs by `4.15e-20 m`.

The positive-moment root reproduces the accepted prescribed `+0.5 mrad`
reference: pressure relative L2 `2.26e-12`, film relative L2 `2.86e-15`,
theta L-infinity `1.17e-13`, relative `h_c` change `8.9e-16`, relative
`h_min` change `5.5e-14`, and pressure-centroid difference
`2.71e-20 m`. For both tilted roots, `h_min` is 88.542 um inside the loaded
physical end. The loaded-end 10%-band minimum is 328.487 nm; the opposite
end minimum is 416.148 nm. The rolling-centreline minimum is 415.731 nm.
At zero moment, `h_min` is 100.694 um from either axial end.

At 1% of `p_max`, the zero-target support clears each axial end by 11 cells
(19.097 um). At positive tilt it clears the loaded/unloaded ends by 6/17
cells (10.417/29.514 um); negative tilt mirrors those distances. A 1 kPa
threshold includes the low-pressure boundary-adjacent tail and reports one
cell of clearance; it is not the main-support criterion. The physical
boundary pressure is zero. Outermost-row load is zero for all three roots.
The combined outer-2% load is 0.028021 N at zero moment and 0.031675 N at
either tilted root (0.0280% / 0.0317% of the 100 N load). The corresponding
outer-5% loads are 0.178088 / 0.202516 N, and outer-10% loads are
1.001084 / 1.258791 N.

The nodal pressure maxima are 845.479 MPa at zero moment and 845.441 MPa for
the tilted pair (near `x=108.686 um`, `y=+/-3.472 um` for the pair). The
downstream spike half-prominence width is 2.465 x-cells at zero and 2.037
x-cells at either tilt, so its amplitude remains unresolved and does not
govern acceptance. The fixed 30 um outlet-window load is 4.153784 N at zero
and 4.182007 N for the tilted roots. The outlet film constriction is at
`x=122.272 um`, about 415.7 nm, and spans about 23.6 x-cells.

All three roots close the 100 N force to reported precision. Absolute moment
residuals are zero at zero target and `2.34e-17 / 2.26e-17 N m` at positive/
negative target; normalized errors are below `4.7e-16`. Relative local/global
mass errors are `1.02e-13 / 1.41e-15` at zero and
`2.51e-11 / 1.51e-15` and `5.66e-11 / 1.58e-15` for positive/negative
tilt. Maximum complementarity is at most `7.76e-24`; theta remains in
`[0,1]`. Independent CPU `scipy.signal.fftconvolve` elasticity/film
reconstruction error is `2.12e-21 m`. CUDA/CPU parity passes: residual
L-infinity error is at most `8.55e-15`, pressure and theta agree at reported
precision, and film/deformation differences are at most `2.12e-21 /
2.55e-21 m`.
The normalized difference between outward flows at the two axial ends,
`abs(Qy,left-Qy,right)/(abs(Qy,left)+abs(Qy,right))`, is zero by symmetry and
0.0465 for either tilted root. This side-to-side diagnostic is distinct from
the independently small global mass-balance residual.

The last accepted correction in each case reports `h0`/`alpha` corrections
below `3.4e-19 m / 7.6e-16 rad`, field-correction norm at most
`1.14e-7`, and independently recomputed linear true relative residual below
`3.5e-10`. The maximum true relative residual over all corrections was
`3.394e-10 / 3.483e-10 / 3.483e-10` for zero/positive/negative moment.
Schur indicators remain above `0.57`; the bordered fallback was not used.
This confirms a nonsingular local correction at the accepted roots, not
global branch robustness. A follow-up diagnostic now reports a force-constrained
`dMx/dalpha` estimate from the 2x2 Schur complement, eliminating the offset
response so the force equation remains satisfied. Its normalized magnitude
`<=1e-10` is flagged as poor sensitivity; this is a diagnostic, not an
additional acceptance gate. The original A-C reports predate this diagnostic.
Their accepted zero-to-positive endpoint secant is `5.48826 N m/rad`
(normalized sensitivity `0.0548826`).

| Case | Complete wall (s) | Solver wall (s) | Newton / GMRES | CPU SuperLU setup / application (s) | CUDA JVP/FFT / residual (s) | measured transfer (s) | force/moment border setup / application (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M=0` | 328.67 | 322.31 | 5 / 253 | 159.52 / 52.06 | 12.31 / 1.47 | 0.71 | 162.86 / 1.45 |
| `+M` | 522.69 | 516.90 | 8 / 607 | 236.59 / 113.15 | 28.26 / 2.08 | 1.56 | 241.33 / 3.38 |
| `-M` | 468.60 | 462.79 | 7 / 569 | 202.90 / 103.88 | 26.31 / 1.93 | 1.45 | 207.02 / 3.18 |

Checkpoint, independent CPU audit and CUDA/CPU parity took
1.76/0.96/1.83 s, 2.63/0.96/1.77 s and 2.40/0.97/1.70 s for zero,
positive and negative cases, respectively. Timing components overlap and
must not be summed as exclusive wall time. No matched CPU-only full solve was
run, so no end-to-end GPU speedup is claimed. The run emitted an existing
PyTorch warning about a read-only NumPy array passed through `backend.py`;
the independent CPU audit and parity gates nevertheless passed.

The optional 50%-moment target was attempted but has no accepted root.
Directly changing only the angle of the `+0.5 mrad` field and a 75%-target
continuation made negligible progress. A componentwise blend of the accepted
zero- and positive-moment states was feasible and initially closed force and
moment, but its relative local mass balance was `9.951e-2`; after four
accepted corrections it was `9.487e-2`, while complementarity rose from
`5.96e-5` to `9.38e-3`. The angle remained near `0.24999 mrad`. The bounded
attempt was stopped with its checkpoints preserved; it does not invalidate
the three independently accepted roots, but does prevent claiming a
continuous intermediate-moment branch.

#### Bounded positive-moment continuation follow-up (2026-12-16)

The accepted zero and `+0.0027441305566574 N m` endpoint archives were reused;
neither endpoint was recomputed. The first adaptive target was 1.5625% of the
endpoint moment, `M_target=4.2877039948e-5 N m`, on the production 769x577
hybrid CUDA/CPU path. It produced six accepted line-search updates, but no
accepted EHL root. The following are the initial state and successive
Newton-iterate checkpoints, not equilibria. Coordinates use `(ny,nx)`, and
the pressure centroid is the axial `y` coordinate.

| State | `alpha` (urad) | `h0` (um) | `h_c` (nm) | `h_min` (nm) | centroid `y` (um) | `Mx` (uN m) | `Mx-M_target` (uN m) | relative local mass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 0 | -1.987085298 | 476.313069 | 351.877965 | 0 | 0 | -42.877040 | `1.03e-13` |
| 1 | 0.487809 | -1.987085292 | 476.313070 | 351.842326 | -0.026798 | 2.679815 | -40.197225 | `1.24e-5` |
| 2 | 0.898953 | -1.987085278 | 476.313070 | 351.812349 | -0.049385 | 4.938467 | -37.938573 | `2.03e-5` |
| 3 | 1.151319 | -1.987085267 | 476.313070 | 351.793972 | -0.063248 | 6.324797 | -36.552243 | `2.28e-5` |
| 4 | 1.521480 | -1.987085243 | 476.313071 | 351.767058 | -0.083583 | 8.358310 | -34.518730 | `2.84e-5` |
| 5 | 1.868683 | -1.987085216 | 476.313072 | 351.741853 | -0.102657 | 10.265707 | -32.611333 | `3.28e-5` |
| 6 | 2.194355 | -1.987085184 | 476.313072 | 351.718245 | -0.120548 | 12.054825 | -30.822215 | `3.61e-5` |

Force remained closed to `2.22e-16` relative error and film stayed positive,
but the final moment residual exceeded both moment gates by orders of
magnitude. Relative global mass balance was `2.36e-8`, local mass balance
`3.61e-5` against the unchanged `1e-10` requirement, and JFO complementarity
was `1.22e-9`. The minimum film remained at `(x,y)=(22.991,-399.306) um`.
No independent full-field elasticity reconstruction was run for these
unaccepted iterates.

Accepted line-search fractions were only `0.0365` to `0.0625`; each of the
first six Newton corrections required three linear-solve/line-search attempts.
The completed corrections' independently recomputed Krylov true relative
residuals were approximately `1e-11` (79 GMRES iterations per attempt).
The next correction also reached a `1.24e-11` true relative residual, but
the diagnostic run was stopped before its line search completed. The partial
run used 1,497 GMRES iterations across completed and partial attempts; this is
not a completed-solve performance result. Its checkpoints and heartbeat are
preserved under the ignored
`results/finite_roller_moment_path_20261216_112941/` directory.

The target moment and angle moved monotonically in these damped iterates, but
the growing local mass error means this is not evidence of a continuous
equilibrium branch. The accurate linear solves and the previously measured
zero-root Schur indicator (`0.6166`) do not point to a nearly singular
bordered system as the primary blocker. The dominant observed issue remains
nonlinear globalization around the pressure-feasibility/active-set boundary:
very small accepted corrections make moment progress while degrading local
mass balance. No smaller target was attempted because no intermediate state
passed the existing acceptance gates and only accepted roots may seed the next
target. The accepted zero and endpoint roots remain the highest accepted
states; the intermediate branch is still unqualified.

#### Saved-state first-correction globalization replay (2026-12-16)

To diagnose the stalled target without another continuation step, the
1.5625%-target solve was replayed from its saved zero-moment endpoint seed with
a one-correction budget on the same 769x577 hybrid CUDA/CPU path. This replay
did not accept or seed another target. The seed had normalized force residual
zero, normalized moment residual `-8.5754080e-4`, mass-residual L2
`1.27043e-11`, and merit `4.16855e-13`.

All three recovery models produced accurate corrections: 75/79/79 GMRES
iterations, independently reconstructed true relative residuals
`1.52e-11`/`1.73e-12`/`1.57e-12`, and Schur indicators near `0.6166`.
Recovery 0's full trial was pressure/content/film infeasible; its feasible
fraction-to-boundary trial was `0.04111` (merit `3.85363e-13`). Recovery 1's
full trial was also infeasible; backtracks `0.90442`, `0.45221`, `0.22610`,
and `0.11305` failed Armijo/no-resolved-progress, while `0.05653` was a
feasible Armijo candidate (merit `3.78664e-13`). Active-set recovery continued
because both candidates had step length below `0.1`. Recovery 2 had bound 1;
its feasible full step and steps `0.5`, `0.25`, and `0.125` failed
Armijo/no-resolved-progress, and `0.0625` was selected as the best feasible
candidate (merit `3.77661e-13`).

The recovery-2 direction was evaluated with the nonlinear CPU residual at
bounded fractions. All listed trials remained feasible, but mass residual
grew while the scalar moment residual improved:

| Step | Mass-residual L2 | Mass-residual L-infinity | Changed complementarity branches | Normalized moment residual | Merit |
|---:|---:|---:|---:|---:|---:|
| 1 | `4.25871e-2` | `7.35550e-3` | 57 | `-3.56e-17` | `1.02809e-9` |
| 0.5 | `9.35440e-3` | `1.45554e-3` | 27 | `-4.28770e-4` | `4.97073e-11` |
| 0.25 | `2.26305e-3` | `3.25940e-4` | 27 | `-6.43156e-4` | `3.13774e-12` |
| 0.125 | `5.61132e-4` | `7.72234e-5` | 27 | `-7.50348e-4` | `4.97830e-13` |
| 0.0625 | `1.39997e-4` | `1.88004e-5` | 25 | `-8.03944e-4` | `3.77661e-13` |
| 0.03125 | `3.49816e-5` | `4.63852e-6` | 24 | `-8.30743e-4` | `3.92062e-13` |
| 0.015625 | `8.74433e-6` | `1.15203e-6` | 23 | `-8.44142e-4` | `4.04126e-13` |
| 0.0078125 | `2.18602e-6` | `2.87064e-7` | 22 | `-8.50841e-4` | `4.10505e-13` |

At the accepted fraction, the normalized force residual remained zero and
minimum film was positive (`351.842 nm` in the saved checkpoint). The
1%-of-peak support lost five cells and 25 complementarity branches changed;
the cavitated-cell count rose by 27. The frozen JVP predicted a mass response
near `1e-11` in L2, while the actual mass-residual L2 was `1.40e-4`; the
independently recorded actual-versus-predicted residual-change relative L2
discrepancy was `2.67`. CPU/GPU base residuals and JVPs agreed to about
`8.6e-15` and `8.6e-17`, respectively, so this is not a backend-parity error.
Across the listed fractions, normalized force residual was zero or
`1.42e-16`; the large nonlinear change is in mass balance, not load closure.

The independent CPU mass audit measured relative local/global balance of
`1.03e-13`/`1.48e-15` at the seed, `1.89e-7`/`1.58e-10` at step `0.0078125`,
and `1.24e-5`/`1.01e-8` at the selected step `0.0625`. Thus even the smallest
tested fraction misses the unchanged `1e-10` local-mass gate by about 1,900x;
no smaller fraction was evaluated. Force-relative error stayed zero and the
normalized moment residual changed only from `-8.57541e-4` to
`-8.50841e-4` at the smallest fraction.

The mass deterioration is not exclusively a pressure-support-edge effect.
For this small-target step, a two-cell cavitation-front band occupied 0.8% of
cells and contained 4.38% of the top 1% local-error cells; the corresponding
pressure-front band contained none of the top 1%. Larger saved failed-state
diagnostics show stronger cavitation-front concentration, so the pattern is
state-dependent rather than a universal edge-localized defect.

This identifies a nonlinear model/globalization mismatch at complementarity
and pressure-support active-set changes: the aggregate Euclidean merit allows moment
progress to compensate for a large increase in local mass residual. A filter
that enforces the final local-mass gate would reject every tested fraction;
the smallest trial still exceeded the gate, and smaller-step behavior is
unknown. At that stage no globalization change had been implemented; the
bounded experiment below supersedes that status without changing equations or
final acceptance gates.

#### Opt-in bounded mass-filter globalization (2026-12-16)

`solve_limited_load(..., globalization="mass_filter")` is experimental and
moment-control-only; `"armijo"` remains the unchanged default. It requires the
same genuine directional Armijo decrease and existing pressure/content/film
feasibility. It additionally records local and global relative mass balance,
relative force residual, normalized moment residual, JFO complementarity,
pressure/theta/film bounds, pressure-support changes and complementarity
branch changes for every feasible trial. At most 12 distinct step lengths are
examined.

The intermediate filter ceilings are non-escalating: each metric is bounded
by the larger of its current value and 100 times its existing final tolerance.
The ceilings are therefore `max(current,1e-8)` for local/global mass balance
and JFO complementarity, and `max(current,1e-6)` for relative force error.
Moment residual remains an Armijo objective, not a feasibility gate. These
ceilings permit intermediate errors above final gates, but the original
`1e-10` mass/complementarity and `1e-8` relative-force root requirements,
moment tolerances and independent final audits remain unchanged.

On the saved first correction (`M_target=4.2877039948e-5 N m`), the original
Armijo recovery selected `alpha=0.0625`: relative local/global balance
`1.238e-5`/`1.009e-8`, normalized moment residual `-8.03944e-4`, JFO
complementarity `4.89e-10`, 25 changed complementarity branches and five
lost 1%-peak-support cells. The mass filter selected recovery 1 at
`alpha=0.00176644`: relative local/global balance `9.636e-9`/`8.065e-12`,
normalized moment residual `-8.56026e-4`, complementarity `1.47e-11`,
eight changed complementarity branches and no support-cell changes. Force
relative error was zero and minimum film was `351.877 nm`. Merit decreased
from `4.16855e-13` to `4.15415e-13`; the local balance was about 1,284 times
smaller than the original accepted step, but the moment progress was much
smaller. The replay's three hybrid corrections retained independently
recomputed true relative residuals between `1.57e-12` and `1.52e-11`.

One bounded solve was then run from the accepted zero-moment root, capped at
four Newton corrections, using hybrid CUDA JVP/CPU SuperLU and independent
CPU audits. It did not reach an accepted root:

| Correction | Accepted step | Relative local mass | Relative global mass | Normalized moment residual |
|---:|---:|---:|---:|---:|
| Seed | — | `1.033e-13` | `1.478e-15` | `-8.57541e-4` |
| 1 | `1.766e-3` | `9.636e-9` | `8.065e-12` | `-8.56026e-4` |
| 2 | `3.206e-4` | `9.949e-9` | `8.327e-12` | `-8.55752e-4` |
| 3 | `7.956e-5` | `9.968e-9` | `8.343e-12` | `-8.55683e-4` |
| 4 | `7.941e-5` | `9.986e-9` | `8.359e-12` | `-8.55615e-4` |

Across the four corrections, force-relative error stayed below `2.3e-16`,
JFO complementarity below `6.3e-11`, minimum film stayed positive at about
`351.877 nm`, and pressure support remained unchanged after the first step.
The final CPU audit had relative local/global mass `9.986e-9`/`8.359e-12`,
normalized moment residual `-8.50665e-4` (physical residual
`-4.27808e-5 N m`), and tilt `1.752e-8 rad`; it failed the unchanged final
mass and moment gates. The run took `804.9 s`. No direct-elasticity final
audit was claimed for this rejected state.

The filter prevents the original severe first-step mass deterioration, but
its accepted step shrank by over an order of magnitude and the moment residual
improved by only about 0.23% over four corrections while local mass balance
sat at the `1e-8` intermediate ceiling. This is not a useful path to the
root. Further damping alone is not justified; the next attempt needs
evidence for a mass-preserving useful descent or globalization change rather
than a lower step limit. Keep the filter opt-in and retain Armijo as
production default. Do not retry continuation or implement structural
coupling until the unchanged final audits pass.

Detailed reports, heartbeats, and accepted field archives remain in the
ignored `results/finite_roller_moment_20261120_205804/` output; failed/
stopped midpoint checkpoints remain in separate ignored result directories.
The finite-roller moment-control gate is therefore passed for `M=0` and the
two qualified endpoint moments only. Resolve intermediate-target active-set
and line-search stagnation, including the local-mass deterioration seen in
this follow-up, before implementing external angular stiffness. Among the
next physical milestones, prefer a finite-body/FE compliance comparison at
the frozen prescribed tilts; structural coupling remains deferred until the
intermediate contact-equilibrium branch is accepted and its stiffness/rest
angle are independently specified.

#### Saved-state matrix-free JVP and switching-boundary sweep (2026-12-16)

The failed 1.5625%-target solve was analyzed without another nonlinear solve.
At `(ny,nx)=(577,769)`, the 882,052-unknown state from checkpoint 005 was
perturbed in an `h0`-only direction; a second direction was reconstructed
exactly from checkpoint 000 to 001 using its accepted step `alpha=0.0625`.
That saved correction changes 25 JFO branches and five cells in the
1%-of-peak pressure-support diagnostic. The accepted checkpoint-005-to-006
correction (`alpha=0.0548618721`) was also checked as the latest saved Newton
direction.

The h0-only direction preserved pressure, content, JFO branches and support.
Every tested perturbation was feasible. Its mass-block finite-difference
derivative error decreased from relative L2 `1.12e-2` at step `1e-2` to
`1.13e-6` at `1e-6`, consistent with convergence to the local derivative.
The CPU directional derivative and guide-frozen CPU matrix-free product
agreed; CUDA and CPU mass JVPs differed by `1.6e-13` in absolute L2.

For the saved branch-crossing direction, every tested trial remained
pressure/content/film feasible. As the step was reduced from `0.0625` through
`0.015625`, `0.00390625`, `0.0009765625`, and `0.000244140625`, changed JFO
branches fell from 25 to 23, 13, 5, and zero; support changes fell from five
to one and then zero. The finite-difference JFO block differed from the
one-sided JVP while branches changed (relative L2 errors `0.974`, `0.899`,
`0.699`, and `0.310`), then matched to roundoff once no branch changed. The
saved base states have no exact `P=D` ties, so guide-selected and
base-active-set derivatives select the same rows. CUDA/CPU JVPs also agreed:
mass absolute L2 difference `7.1e-16`, exact JFO block parity, and force and
moment differences below `1.1e-19`.

The mass block behaves differently from the nonsmooth JFO block. Its
directional derivative norm at checkpoint 000 was `1.25e-10`; the finite
mass secant norm decreased from `2.24e-3` at step `0.0625` to `2.20e-6` at
`0.0000610`, approximately in proportion to step size. At `0.0625`, the
nonlinear mass residual was `1.40e-4` L2 and `1.88e-5` L-infinity, while the
mass derivative error was not concentrated near changed JFO rows. This is
finite-step, predominantly second-order mass deterioration, not evidence of
an incorrect local mass JVP. The finite-step JFO discrepancy is the expected
effect of crossing the piecewise-linear `min(P,D)` branches; it vanishes
when the perturbation remains on the base branches.

At checkpoint 005, the saved direction to checkpoint 006 had zero JFO
branch changes but changed eight support cells at its accepted step. The
mass-residual block L2 increased from `3.7917e-4` to `4.2057e-4` while the
normalized moment residual improved from `-6.5223e-4` to `-6.1644e-4`.
At one-quarter of that step (`0.0137155`), mass-residual L2 instead decreased
to `3.7786e-4` and the moment residual improved to `-6.4328e-4`; force stayed
closed. Thus this saved Newton direction can reduce both mass and moment
residuals locally, but its accepted step is too large to preserve the mass
block. CUDA/CPU mass JVPs at this state agreed within `5.3e-16` absolute L2.

No JVP or active-set correction is justified by these data: the selected
one-sided derivatives are locally valid, while the observed problem is
finite-step nonlinear globalization and expected branch switching. The
quarter-step result is not an accepted equilibrium and does not establish
that repeated damping will converge; the prior bounded mass-filter run
remains unaccepted. No intermediate-moment solve was attempted, no model,
equation, tolerance or acceptance gate changed, and the moment-control
qualification remains limited to the accepted zero and endpoint roots.
Preserve the next investigation for a mass-preserving useful direction or
globalization rule before resuming continuation or adding structural
coupling.

#### Scale-aware mass-filter progress replay (2026-12-16)

The legacy `mass_filter` trial sequence has two restrictive behaviors. On a
zero-moment seed already below the local-mass tolerance (`1.03e-13` versus
`1e-10`), its `100x` startup cap is `1e-8`; this rejects larger trials such
as the saved first-correction step `0.0078125` (`1.89e-7` relative local
balance), even though intermediate states need not satisfy the final gate.
At checkpoint 005, where local and global mass were already above tolerance,
the legacy filter strictly capped them at their current values and searched
only geometrically. It rejected `alpha=0.0274309` for 1.17%/1.37% local/
global mass increases, then accepted the next half-step `0.0137155`. It did
not refine the boundary between those trials.

An opt-in `globalization="mass_filter_progress"` keeps Armijo as the default
and retains the legacy `mass_filter` unchanged. The new bounded search
records scale-relative progress `(current-trial)/max(current, tolerance)` for
local/global mass, force, normalized moment and complementarity. Outside
their final tolerance, local/global mass and force must not regress beyond
floating-point slack, moment must improve, and complementarity may regress
by at most 5% of its current/tolerance scale. When a mass, force or
complementarity metric starts within its final tolerance, only that metric
uses the existing bounded `100x` startup allowance; it is not a final root
gate. Pressure, theta and strict film feasibility remain hard conditions,
and every accepted trial still satisfies the original directional Armijo
condition. The method tests at most 12 geometric candidates and up to four
bounded bisection refinements between the nearest rejected/accepted steps.

The same saved checkpoint-005 direction was replayed on all three methods;
no Newton or Krylov solve was repeated. The saved direction was reconstructed
from checkpoint 005 to 006 (`alpha=0.0548618721`). Base relative local/global
mass were `3.27725e-5`/`2.73692e-8`, normalized moment residual
`-6.52227e-4`, and force-relative error `2.22e-16`.

| Method | Selected alpha | Relative local mass | Relative global mass | Normalized moment residual | Max complementarity |
|---|---:|---:|---:|---:|---:|
| Original Armijo | `0.0548619` | `3.61421e-5` | `3.03670e-8` | `-6.16444e-4` | `1.56919e-9` |
| Legacy `mass_filter` | `0.0137155` | `3.26429e-5` | `2.72751e-8` | `-6.43281e-4` | `1.45569e-9` |
| `mass_filter_progress` | `0.0180016` | `3.27339e-5` | `2.73610e-8` | `-6.40486e-4` | `1.46822e-9` |

All three selected trials were pressure/content/film feasible; the revised
trial had `h_min=351.734 nm`, force-relative error `2.22e-16`, and no JFO
branch changes. Relative to the base, it improved local mass by `0.118%`,
global mass by `0.030%`, and moment residual magnitude by `1.80%`; maximum
complementarity worsened by `3.80%`, within its explicit intermediate
allowance. This is a 31% larger step and 31% more moment progress than the
legacy filter while preserving simultaneous local/global mass progress. The
full Armijo step improved moment by 5.5% but worsened both mass measures by
about 10%.

The revised replay therefore demonstrates a useful bounded refinement on
this saved off-tolerance direction, not a general convergence result. Its
first step from the accepted zero-moment seed uses the bounded startup
allowance. One solve was then attempted from the accepted zero-moment root,
with at most four Newton corrections and the existing hybrid CUDA/CPU
correction path. The filter accepted its first correction at
`alpha=0.00184675`; the next correction exhausted all bounded recovery models.
The best state had relative local/global mass balance `9.64063e-9 /
8.06533e-12`, force-relative error `2.22e-16`, normalized moment residual
`-8.56026e-4` (`-4.28013e-5 N m`), minimum film `351.877 nm`, and maximum
complementarity `4.79e-27`. Thus force, global balance, complementarity and
film feasibility remained acceptable, but local mass missed its unchanged
`1e-10` gate by about 96x and moment missed its normalized `2e-7` gate by
about 4,280x. The moment residual magnitude improved only 0.18% from the
seed (`-8.57541e-4`); this was not a useful equilibrium step. No final
independent elasticity audit was run because no candidate passed the
nonlinear acceptance gates.

The revised filter demonstrably improves simultaneous progress on the saved
checkpoint-005 direction, but that local result did not transfer to a useful
solve from the zero-moment root. Stop this intermediate-target attempt.
Further damping or another continuation run is not justified by these data;
a materially different Newton direction or a bounded trust-region method is
the next justified investigation. No physical equations, JVP, Krylov
settings, final gates or Armijo default changed, and no intermediate root is
accepted.

#### Projected scaled trust-region replay (2026-12-16)

The opt-in `globalization="trust_region"` experiment starts from the same
saved checkpoint-005 Newton correction, split into pressure, content,
`h0/Href`, and `alpha/(5e-4 rad)` blocks. Pressure/content steps use their
current RMS state scales with a `1e-2` floor; offset and angle use their
existing dimensionless coordinates. The projected Gauss-Newton subproblem uses
the exact existing matrix-free JVP for each nonzero block direction, subject to
a scaled four-block Euclidean radius. Its residual blocks are scaled by the
larger of their current L2 norm and the applicable final-tolerance floor;
force and moment retain their existing relative-load and
`F*half_length` nondimensionalizations. The initial radius is half the scaled
Newton norm; the bounded correction tries at most five radii, halving after
rejection. A trial requires a predicted reduction, actual/predicted reduction
ratio of at least 0.1, strict field feasibility, simultaneous local/global
mass progress, moment progress, no force regression, and the existing
bounded JFO allowance. This changes the block composition of the Newton step,
not just its scalar length. The default Armijo and both mass filters are
unchanged.

The 882,052-state saved direction was reconstructed from checkpoints 005 and
006 using `alpha=0.0548618721`; no Newton/Krylov correction was rerun. The
same accepted trials from Armijo and `mass_filter_progress` were replayed for
comparison:

| Method | Search time [s] | Trials | Relative local/global mass | Normalized moment residual | JFO branch/support changes |
|---|---:|---:|---:|---:|---:|
| Armijo | 3.88 | 6 | `3.61421e-5 / 3.03670e-8` | `-6.16444e-4` | `0 / 8` |
| `mass_filter_progress` | 11.88 | 12 | `3.27339e-5 / 2.73610e-8` | `-6.40486e-4` | `0 / 1` |
| `trust_region` | 12.05 | 5 radius trials; none accepted | no accepted value | no accepted value | final trial `0 / 2` |

These are elapsed times for each method's own saved-state routine, not
equal-work benchmark timings: Armijo evaluates residuals only, while the
progress filter and trust region also audit their feasible trial states.

The trust model's last candidate was field-feasible with `h_min=351.847 nm`
and improved normalized moment error by 3.18%, but worsened relative local
mass by 1.41% and global mass from `2.73692e-8` to about `2.05e-6`.
Complementarity worsened 6.58%, beyond the 5% allowance. No JFO branches
changed, but two pressure-support cells changed. At that radius the model
predicted mass-residual L2 `3.65181e-4` versus the actual `3.85933e-4`;
the weighted trust objective still had positive actual reduction `0.03374`
against predicted reduction `0.08795` (ratio `0.384`). The four preceding
larger-radius trials had actual/predicted ratios `-124.3`, `-14.51`,
`-2.61`, and `-0.355`. All five candidates were field-feasible. Total
measured trust replay time was `12.05 s`, including four block
JVPs (`3.64 s`) and the feasible trial audits. These timings are local
diagnostic costs, not solve-performance estimates.

The projected trust-region correction therefore did not pass the saved-state
gate for attempting another nonlinear solve. No hybrid CUDA/SuperLU solve
was launched, no iteration limits or acceptance tolerances changed, and no
intermediate root was accepted. This experiment does not show that the
analytic JVP is wrong; it shows that this four-block trust model and its
balanced residual objective do not predict the local-mass/support response
well enough to produce accepted simultaneous progress. Stop here. Further
globalization changes or damping are not justified without a materially
different treatment of the nonlinear mass/pressure-support coupling. A
specific reformulation is not yet demonstrated; the qualified moment roots
remain only the zero and endpoint targets.

#### Nested prescribed-tilt moment-control attempt (2026-12-16)

The accepted 769x577 zero-tilt root and prescribed `+0.5 mrad` root were
reused. Their moments were independently recomputed on CPU with the existing
`Mx=-integral(y*p dA)` convention as `1.73028e-18 N m` and
`+0.0027441305566574 N m`. For the previously stalled 50%-moment target,
`M_target=+0.0013720652783287 N m`, one inner force-controlled solve was
started at prescribed `alpha=+0.25 mrad`. The alpha-distance tie was seeded
from the accepted `+0.5 mrad` state using the existing same-physics transfer;
the transferred seed passed strict field feasibility. The existing 769x577
hybrid CUDA float64 / CPU SuperLU runner, its 30-correction bound, and all
original root gates were retained.

The user stopped the run because of system-memory pressure. Fourteen
line-search corrections had been accepted as Newton iterates and saved as
`checkpoint_001` through `checkpoint_014`; these are not an accepted EHL
root. The next correction reached a Krylov true relative residual of
`9.89e-14` and was in nonlinear line search when stopped. Elapsed wall time
was about 91 minutes. At the last resource snapshot the Python process used
about 26.6 GB resident and 49.7 GB private memory, with 4.6 GB system RAM
free; the final solver report and full independent root audit had not been
written. The preserved run is under
[`../results/finite_roller_nested_moment_20261216_1515/C_plus_000250urad_769x577/`](../results/finite_roller_nested_moment_20261216_1515/C_plus_000250urad_769x577/).

Do not evaluate `Mx` from any of these intermediate checkpoints. Because the
midpoint force-controlled solve did not reach the existing final acceptance
gates, it supplies no valid interior moment-function value and no nested
moment root. No Brent evaluation was launched. The accepted endpoints
algebraically bracket the half-moment target, but the nested experiment has
not established the inner response between them. The interruption is a
resource stop, not a demonstrated nonlinear failure: it does not show that
the prescribed-tilt inner solver fails, nor does it validate or invalidate the
simultaneous bordered formulation. No comparison of an accepted nested
interior field with the simultaneous solver is possible. The observed runtime
is incomplete and is not a matched performance comparison with the accepted
simultaneous endpoints.

#### Checkpoint 014 restart and resource assessment

Checkpoint 014 is a finite, strictly field-feasible initial guess: a fresh
`LimitedLoadProbe` returned `feasible=True` for the saved 882,051-value
float64 state. Its minimum film is `3.85666e-7 m`, theta spans `0.05694` to
`1`, and the minimum pressure (`-7.17e-13 Pa`) is within the existing
roundoff feasibility allowance. A fresh residual evaluation, which did not
calculate contact moment, returned evaluator-scaled mass L2/L-infinity
residuals `1.9825 / 0.2589`, complementarity L-infinity `0.1257`, and zero
force residual. This establishes that the checkpoint can be used as a seed;
it is not a converged or accepted state.

The saved audits show why continuing is not justified yet. Across the 14
accepted corrections, the aggregate nonlinear residual L2 fell from `2.7186`
after correction 1 to `2.0063` after correction 14 (26.2%). Accepted step
fractions were `0.5` and `0.125` for the first two corrections, then only
`0.00121`–`0.00358` (median over all 14: `0.00269`). Relative global mass
balance improved from `9.62e-2` to `4.21e-2`, but local mass balance worsened
from `3.78e-2` to `1.60e-1` (after peaking at `1.84e-1`); the final local
error is about `1.6e9` times the unchanged `1e-10` gate. Maximum
complementarity is `5.99e-2`, versus approximately zero initially. Force
closure and field feasibility do not compensate for these mass/JFO failures.
The next correction had no accepted line-search step when the process stopped.

The checkpoint is not a full solver-session restart. Passing it through
`solve_limited_load(initial_state=...)` copies and validates the state, resets
the correction counter to zero, and rebuilds the residual/preconditioner; it
does not restore the interrupted line search, GMRES vectors, or history. It
would not repeat the 14 completed updates if used as the new initial state,
but it would recompute the unfinished correction from scratch. A future retry
that honors the original 30-correction cap should explicitly allow at most 16
additional corrections; leaving the default at 30 would expand the total
work budget. No such retry was launched, and none of these checkpoints was
used as an outer moment evaluation.

The saved heartbeat records accepted step fractions and aggregate correction
metrics, but not rejected-trial fractions/reasons or the full in-memory
Newton history. It records 71 matrix assemblies, CPU SuperLU factorizations,
and linear validations across the completed and interrupted corrections.
Matrix assembly took `2.88`–`18.46 s` (median `4.54 s`, total `404 s`);
SuperLU factorization took `18.70`–`78.73 s` (median `24.84 s`, total
`2,315 s`), and total preconditioner setup was `2,342 s`. Factor `nnz(L)`
and `nnz(U)` and per-factor peak RSS were not recorded, so the factorization
memory cannot be separated from other temporary/native allocations.

For the 882,051-entry system, one float64 state vector is `7,056,408` bytes.
Restart-60 GMRES allocates a single `(n, 61)` basis of `430,440,888` bytes
(`410.5 MiB`); its conservative workspace admission estimate is
`917,452,112` bytes (`874.9 MiB`). This 1 GiB workspace setting does not cap
the host-side SuperLU factor memory. The in-memory history also retains a
guide, active mask, and solved direction per linear model; for 71 models these
payloads are approximately `1.03 GB` (`0.96 GiB`), excluding other arrays and
allocator overhead. The solver's failure exception deep-copies this history,
which can transiently duplicate those vectors. Checkpoint files themselves
contain only the state and audit and are not the source of the high RSS.

The stopped process reached about `26.6 GB` resident / `49.7 GB` private
memory, with `4.6 GB` physical RAM free. A later idle-system snapshot showed
`30.5 GB` free of `63.2 GB`; repeating the observed resident peak would leave
only `3.9 GB` before accounting for peak variation. The remaining 16
corrections would require roughly 82–128 more factorization attempts if the
observed 5.1 models/correction or the bounded maximum of 8 models/correction
persists. At the measured mean factorization time, that is about 45–70
minutes for SuperLU alone; GMRES, residuals, nonlinear trials, setup and
audits add to this. These are workload estimates, not a runtime or memory
guarantee.

Before any retry, retain scalar per-model diagnostics while avoiding
unnecessary in-memory copies of old guide/mask/direction arrays, and record
the sparse input and L/U nonzero counts plus process peak RSS around
factorization. A restart-30 GMRES basis would be about `208.6 MiB` with a
`471.1 MiB` admission estimate, but its convergence and total memory/runtime
effects have not been tested; validate that on a bounded saved-state
correction before relying on it. The memory gate must account for host
SuperLU, not only device workspace. The current evidence therefore supports
preserving checkpoint 014 as a feasible seed, but not resuming now: local
mass and JFO behavior remain far from acceptance, and the factorization peak
is unmeasured. Keep only the zero and endpoint roots qualified. Any future
outer `Mx(alpha)` evaluation must wait until the inner root and independent
CPU acceptance audit pass.

#### Endpoint-interpolated prescribed-tilt seed (2026-12-17)

The accepted zero-tilt and `+0.5 mrad` 769x577 states were loaded from their
preserved audited archives. Their state blocks are `P=p/pH`, `D=1-theta`,
`h0/Href`, and `alpha/(0.5 mrad)`. The midpoint was formed by affine
interpolation of these endpoint blocks; this is equivalent to interpolating
physical pressure, fractional film content, rigid offset and tilt on the
shared grid. The resulting angle is `+0.25 mrad`. A prescribed-tilt case was
then built at that angle, and its film was reconstructed from the target
rigid geometry, interpolated pressure through the unchanged half-space
elasticity operator, and interpolated `h0`. No solver equations or acceptance
gates were changed.

The midpoint is field-feasible: pressure is nonnegative to roundoff
(`p_min=-1.96e-15 Pa`, `p_max=833.44 MPa`), theta is in
`[0.05691,1]`, and minimum film is `347.20 nm`. Its integrated force is
exactly `100 N`. Independent zero-padded FFT elasticity reconstruction
matches the solver film within `2.12e-21 m`. Its contact moment is
`0.00137206527832871 N m`, but this is an initial-field diagnostic only and
not an outer moment-function evaluation.

The interpolated seed does not improve the decisive mass residuals. Its
scaled mass residual L2/L-infinity is `1.8864 / 0.15169`; independent
relative local/global mass balance is `9.951e-2 / 2.661e-3`; and maximum
JFO complementarity is `5.963e-5` (the residual-block L-infinity is
`4.129e-3`). It is strictly feasible but is not an accepted root. For
comparison, the zero-root seed evaluated at `+0.25 mrad` has mass residual
L2 `0.9394`, local/global balance `1.324e-2 / 2.879e-3`, and
complementarity `4.64e-27`. Checkpoint 014 has mass residual L2 `1.8828`,
local/global balance `1.596e-1 / 4.212e-2`, and complementarity `5.987e-2`.
Thus interpolation improves local/global mass and JFO relative to checkpoint
014, but worsens mass residual L2 by about 2x and local mass error by 7.5x
relative to the zero-root seed; its complementarity is also much worse than
the zero-root seed. All three are initial-guess diagnostics, not acceptance
results.

The reproducible CPU audit is
[`../examples/analyze_finite_roller_endpoint_interpolation.py`](../examples/analyze_finite_roller_endpoint_interpolation.py).
Because the interpolated seed was not materially better than the existing
zero-root seed in mass conservation, the conditional hybrid nonlinear solve
was not launched. Consequently no new process peak RSS or SuperLU factor
memory was measured. Do not start nested moment control: an accepted
intermediate prescribed-tilt root still does not exist.

#### Saved-state residual-map diagnosis (2026-12-17)

[`../examples/analyze_finite_roller_residual_maps.py`](../examples/analyze_finite_roller_residual_maps.py)
reconstructs the discrete mass and JFO residuals on the CPU for 62 saved
states on the 769x577 grid. It includes the three accepted zero/endpoint
trajectories, failed moment-controlled seeds and checkpoints, the interrupted
`+0.25 mrad` prescribed-tilt trajectory, and the endpoint-interpolation seed.
No nonlinear solver was launched, no checkpoint moment was evaluated, and no
checkpoint audit JSON was used. Saved Newton-history iteration `i` is aligned
with checkpoint `i`; heartbeat recovery counts include every recorded
`linear_solve` attempt. The archived total-residual remainder after
reconstructing mass, JFO and force is an inferred scalar moment-row energy,
not a newly calculated moment residual.

The pressure-support diagnostic is `p > 1% p_max`; the cavitation branch
interface is `P >= D` versus `P < D`, with `D=1-theta`. Four-cell bands
around those interfaces occupy 3.27% and 2.95% of the interior cells,
respectively. Thus boundary-energy fractions can be compared with the
fraction of grid area represented by each band.

The accepted endpoint histories show a distinct convergence pattern. The
zero-moment mass-residual L2 fell from `1.4626e-1` to `1.2704e-11` over five
corrections, with JFO L2 falling from `2.064e-4` to `2.203e-24`. The positive
endpoint fell from `1.8687e-1` to `1.3222e-10` over eight corrections, and
the negative endpoint from `1.8687e-1` to `2.9734e-10` over seven; their JFO
residuals remained negligible. The failed intermediate paths behave
differently:

* For the 1.5625%-target solve, checkpoint 000 has mass/JFO L2
  `1.2704e-11 / 2.203e-24`, while the archived total residual is
  `8.5754e-4`. At checkpoint 006, total residual has fallen only to
  `7.4641e-4`, with mass/JFO L2 `4.2057e-4 / 1.5695e-5`. The reconstructed
  block energies account for 31.75% mass, 0.044% JFO and 68.21% unresolved
  scalar remainder at checkpoint 006. At checkpoint 000 the unresolved
  remainder is effectively the entire total merit. Therefore aggregate
  decrease is not evidence that the spatial mass/JFO equations are converging
  adequately in this moment-controlled path.
* Mass residual energy is not concentrated at either moving interface in
  that failed checkpoint: only `4.89e-7` of mass energy lies within four
  support-interface cells and `9.86e-6` within four cavitation-interface
  cells. Its largest cell is about 22 support cells and 34 cavitation cells
  from the interfaces. In contrast, all of its JFO residual energy is within
  the four-cell cavitation band. The mass and complementarity defects are
  spatially distinct.
* The interrupted prescribed `+0.25 mrad` trajectory develops a different
  pattern. From checkpoint 000 to 002, mass L2 improves `2.719` to `1.937`
  while JFO L2 grows from near zero to `0.700`; by checkpoint 014 they are
  `1.883 / 0.680`, with archived total L2 `2.002`. The first accepted steps
  are `0.5` and `0.125`; subsequent steps are only `0.0012`–`0.0036`, and
  each attempted correction uses four or five recorded linear models. At
  checkpoint 014, only 2.44% of mass energy lies within four support cells
  and 5.03% within four
  cavitation cells. Its largest mass cell is 15.7 support cells and 32.5
  cavitation cells from the interfaces. Only 0.0030% of JFO energy is within
  the four-cell cavitation band. The largest JFO residual is in the loaded
  interior near `(x,y)=(35.5,-387.2) um`, where `p=285.1 MPa` and
  `theta=0.8743`; it is not a moving-front defect.

These are not universal boundary-localization results: for example, the
initial half-moment blend has 95.6% of JFO energy within the four-cell
cavitation band, while the retry and interrupted prescribed-tilt cases have
dominant interior JFO defects. The specific supported blocker is therefore
twofold: scalar moment merit can obscure poor local mass/JFO progress on
moment-controlled paths, while the prescribed-tilt attempt stagnates with
substantial mass and complementarity residuals in the loaded interior and
shrinking accepted steps. In the 1.5625%-target attempt, six accepted steps
between `0.0365` and `0.0625` reduce the archived total L2 by only about
13%, while mass L2 grows from `1.27e-11` to `4.21e-4`; three linear models
were recorded for each of those corrections. The mass residual itself is
generally not concentrated at pressure-support or cavitation fronts. This analysis does
not establish a causal mechanism or justify a particular solver
modification; it rules out treating moving-boundary concentration as a
general explanation. Do not launch another nonlinear solve or change the
model based on these maps alone. Intermediate moment equilibrium remains
unqualified.

Dry-contact solvers optionally accept `ContactCompliance` with grid shape,
spacing, backend, a pressure-to-displacement callable and a safe L2 operator
norm bound in m/Pa. The compliance must be linear, self-adjoint and
positive-semidefinite; externally supplied operators are responsible for
that contract. `MatrixCompliance` validates a dense matrix shape, finite
values, symmetry and positive semidefiniteness, and applies it to C-order
`(ny,nx)` pressure fields. Dense validation is deliberately capped at 1024
pressure cells because both storage and spectral validation scale poorly.
It is the interface for an externally supplied small-grid FE-derived or
measured compliance matrix, not an FE solver or a production-grid operator.
The default `HalfSpaceFFTCompliance` retains the existing FFT kernel and
bound. `DirectHalfSpaceCompliance` explicitly builds the same cell-integrated
influence coefficients for small reference grids, with a conservative norm
bound and bounded allocation.

`RankOneCompliance` applies `C(p)=C_reference(p)+gamma*w*(w.T*p)` without
materializing a dense matrix. The weight is normalized to unit discrete L2
norm, so `gamma` [m/Pa] is the update's operator norm and a safe bound for the
combined operator is `B_reference+gamma`. `SyntheticAxialEndCompliance`
uses fractional-cell-overlap weights in the outer axial bands and is a
comparison-only dry-contact sensitivity model, not an FE result. It checks
shape, spacing and backend compatibility with its reference operator. Tests
verify the zero-correction limit, matrix-free action above 1024 pressure
cells, NumPy/Torch CPU/CUDA parity where available, symmetry, load closure
and KKT convergence.

A bounded, matrix-free 3-D FE reference for an idealized solid roller is now
implemented in [`finite_body_compliance.py`](../src/ehl_solver/finite_body_compliance.py).
It uses sparse linear-tetrahedron stiffness and returns pressure-to-opening
displacement without forming a dense pressure-to-displacement matrix. This is
a conditional surrogate, not a validated model of the actual shaft/bearing
assembly: only the combined modulus is specified, so `nu=0.30` and the
corresponding roller Young modulus are assumed; the entire centerline is
bonded to an ideal rigid shaft.

The bounded comparison runner is
`examples/run_synthetic_end_compliance.py`; reproduce it with
`python -m examples.run_synthetic_end_compliance --output-dir <new-directory>`.
It uses the frozen 100 N, 10 mm rolling radius, 1 mm length, 2 um C1 crown
with outer-10% blend, and tilts `0, +/-0.5 mrad`. The CPU float64 dry-contact
screens use `(nx,ny)=(33,65)` and `(65,129)`; the finer grid has 8,385
pressure cells and exceeds the dense compliance limit without forming a
dense matrix. The coefficient is `gamma=beta*B_C`, where `B_C` is the
zero-padded FFT pressure-to-displacement norm upper bound and
`beta=0, 0.1, 0.5`. Beta is an arbitrary dimensionless sensitivity setting,
not a material or FE parameter.

On the finer 65x129 grid at `+0.5 mrad`, beta 0.1 and 0.5 changed dry-contact
pressure by relative L2 `2.166% / 5.937%`, approach by `+1.158 / +3.211 nm`,
peak pressure by `+0.0353% / +0.0968%`, and physical contact moment by
`-1.03% / -3.46%`. At zero tilt, pressure and approach also change under the
correction, while moment remains zero by symmetry. Across all 18 cases, force
closes to within `2.9e-15` relative and the largest KKT residual is
`1.999e-6` (solver tolerance `2e-6`). The positive/negative pressure fields
mirror to relative L2 below `1.6e-14` and reverse moment. From 33x65 to
65x129, approach changes by `0.49-1.29 nm`; this two-grid dry-contact
sensitivity is not a grid-converged finite-body result. Small negative
sampled gaps remain within dry-contact KKT tolerance and are not an EHL
film-positivity test.

This earlier synthetic comparison only checks operator integration, bounded
dry-contact response, load/KKT closure and reflection symmetry. It contains no
Reynolds equation, JFO/mass audit, EHL film solution or physical compliance
estimate. The conditional FE reference described below does not remove the
need for actual support/material data or independent displacement validation.

## Conditional finite-roller FE reference (2026-12-16)

[`run_finite_body_compliance.py`](../examples/run_finite_body_compliance.py)
compares the solid-roller FE response with the existing combined half-space
DC-FFT operator. The model uses `Rx=10 mm`, `L=1 mm`, the existing 2 um
parabolic crown with smooth outer-10% blend, and `E*=113 GPa`. Because separate
body properties and the shaft/bearing arrangement are unavailable, it assumes
two equal isotropic bodies, chooses `nu=0.30`, derives roller
`E=2*(1-nu^2)*E*=205.66 GPa`, and fully fixes the roller centerline to an ideal
rigid shaft. The opposing body remains a half-space. Coordinates are
`x=Rx*theta` along rolling and axial `y=0` at midspan; pressure is positive
compressive, applied as inward surface traction, and returned opening
displacement is positive opposite the FE outward normal motion.

Conservative rectangular cell-overlap mapping of the accepted `+0.5 mrad`,
100 N, 769x577 EHL pressure field preserved the integrated 100 N to roundoff
on both 9x9 screening and 17x17 case grids. The source contained 70,056
negative values, all below the explicit `1.21e-5 Pa` roundoff tolerance; they
were set to zero before remapping. The FE model separately audits projected
and curved-surface force, support reaction balance, free-DOF residual and
six-mode rigid-body restraint.

The 9x9 manufactured-patch mesh study used 4,587 / 14,649 / 28,623 DOFs.
From medium to fine, combined FE-plus-counterface displacement changed by
0.080% for the central patch, 0.066% uniform, 0.144% near-end, 0.056%
asymmetric, and 0.099% for the coarse-remapped accepted EHL field. The
17x17 accepted-field study refined radial layers at fixed surface grid:
15,105 / 18,867 / 22,629 DOFs for 8 / 10 / 12 layers. The 10-to-12-layer
combined-displacement change was 0.0275%; force-balance error stayed below
`5.0e-12` and free-DOF residual below `8.8e-12`.

The modeled finite-body response differs substantially from the half-space
reference under these assumptions: combined displacement relative-L2
differences on the fine 9x9 study were 48.9% central, 54.2% uniform, 53.2%
near-end and 52.0% asymmetric. The 17x17 accepted-field comparison was 47.5%.
This is evidence that the chosen finite-body/support surrogate is not
interchangeable with the half-space operator; it is not evidence that the
actual hardware has this response. The frozen-pressure correction has about
464 nm center displacement and a center-aligned spatial range of approximately
-4 to +294 nm. A center-aligned film minimum of 470 nm versus the original
328 nm is only a single-shot shape diagnostic: no h0 adjustment, pressure
update, load-balanced EHL solve or JFO audit was performed.

A randomized, matrix-free range probe on the 81-cell delta operator found
that a rank-16 output subspace still had 42% mean and 85% maximum relative
held-out projection error. This bounded probe supplies no evidence for a
useful low-rank correction; do not assume one. Keep the FE operator as a
standalone reference and do not couple it into production EHL.

The complete 71.2 s CPU run, meshes, audits and displacement fields are in the
ignored
[`../results/finite_body_fe_reference_20261216_150000/`](../results/finite_body_fe_reference_20261216_150000/)
directory. Reproduce into a new output directory with:

```powershell
python examples/run_finite_body_compliance.py `
  --ehl-fields results\finite_roller_moment_20261120_205804\B_positive_0p5_mrad_769x577\B_positive_0p5_mrad_769x577_fields.npz `
  --output-dir results\finite_body_fe_reference_<new-run>
```

Tests cover rigid-body modes, affine-tetrahedron strain energy, force
equilibrium, positivity/linearity, conservative mapping and its invalid-input
gates, axial reflection symmetry, and mesh refinement. The result remains a
conditional numerical reference only: independently validate displacement
against a sourced analytical, measured or separately implemented FE solution
and replace the assumed material/support data before using it to revise an
EHL baseline or to construct `C_total=C_halfspace+Delta_C_finite`.

### Balanced opposing-load support sensitivity (2026-12-16)

The rigid-centerline case above remains unchanged as the numerical reference.
A second mode uses exactly six scalar displacement constraints (three at the
midspan centerline node, two at the front-surface node and one at a side
surface node) solely to remove the six rigid-body modes. The 100 N contact
pressure is balanced by nonnegative normal pressure on the unloaded wrap
`cos(theta)<0.2`. Its distribution minimizes area-weighted pressure-squared
norm subject to closure of all three force and three moment components. This
is a mechanically balanced opposing-load surrogate, not a bearing contact
law or claimed hardware support.

The raw displacement comparison includes the finite body's arbitrary
translation/tilt datum. To compare elastic shapes, the least-squares normal
displacement plane `a+b*x+c*y` is removed from each FE-minus-half-space
difference. For the fine 9x9 grid (28,623 DOFs), relative-L2 results are:

| Pressure field | Rigid-centerline vs half-space, raw | Balanced vs half-space, raw | Balanced vs half-space, plane removed | Balanced vs rigid, plane removed |
|---|---:|---:|---:|---:|
| Central | 48.87% | 33.49% | 4.87% | 0.0077% |
| Near loaded end | 53.17% | 28.91% | 8.89% | 0.0460% |
| Asymmetric/tilted | 51.97% | 33.11% | 5.60% | 0.0152% |

Thus most of the previously reported ~50% raw discrepancy is an affine
translation/tilt datum effect: after balancing and plane removal, 4.9-8.9%
relative-L2 shape difference remains, an 83-90% reduction in relative-L2
magnitude (not an additive physical decomposition). The rigid-to-balanced
shape difference is below 0.05% for these cases, although their raw fields
differ substantially. The remaining shape difference is conditional on the
idealized cylinder and the chosen opposing-pressure support distribution; it
is not independently validated finite-body truth and may still matter for
film predictions.

Force/moment closure for the balanced load pair is below `4.0e-15` relative
force and `6.0e-17` relative moment (moment scaled by `F*Rx`). Minimal-pin
reaction balance is below `8.0e-12` for force and `3.5e-11` for moment; the
free-DOF residual is below `2.2e-11`. Maximum absolute applied-wrench
residuals are `7.9e-13 N` and `5.9e-17 N m`; pin reactions are below
`7.9e-10 N` and `3.5e-11 N m`. From medium to fine, balanced total
displacement changes by 0.094% central, 1.547% near-end and 0.324% asymmetric.
The near-end case is the least converged of this bounded sequence.

The optimized opposing scalar pressure loads were 127.5 N, 306.9 N and
169.4 N, with peaks 6.91, 129.33 and 24.74 MPa, respectively. These scalar
integrals exceed the 100 N vector resultant because the wrap normals vary;
the large near-end value underscores that the optimized distribution is not
a substitute for actual bearing/contact geometry. The 91.0 s CPU run and
per-mesh audits/fields are in the ignored
[`../results/finite_body_support_sensitivity_20261216_111500/`](../results/finite_body_support_sensitivity_20261216_111500/)
directory. This result narrows the source of the previous discrepancy but
does not qualify production finite-body compliance.

The matched end-loading study and its failed finite-roller EHL gate are
documented in [PHYSICS.md](PHYSICS.md) and [ROADMAP.md](ROADMAP.md).

## Dry elastic contact

`solve_dry_contact` is separate from Reynolds/JFO and uses the existing
cell-integrated, zero-padded FFT elasticity operator in float64. Its
load-controlled, frictionless, non-adhesive conditions are:

```text
p >= 0
F = sum(p) * dx * dy
gap = h_geom + w(p) - approach >= 0
p * gap = 0
```

The solver minimizes the associated convex quadratic over nonnegative
cell-loads with a fixed total load, using accelerated projected-gradient
iterations. It raises `DryContactConvergenceError` if the scaled KKT residual
does not meet the requested tolerance and retains the latest diagnostics on
the exception. The `numpy` backend is the reference; PyTorch CPU/CUDA runs the
same operator without silently transferring iterative fields to the CPU.

### Hertz verification evidence

The references use `E*` with
`1/E* = sum((1-nu_i**2)/E_i)`. The elliptical axes use the elliptic-integral
relations in Hokada et al., [Proposal for fast computational method for
Hertzian contact theory](https://arxiv.org/abs/2508.06967), Eqs. 5, 8 and 11.
The near-circular limit uses the leading curvature-ratio series below `1e-5`
to avoid cancellation in the elliptic-integral ratio.
The tested 5 N circular case uses `R=15 mm`, `E*=113 GPa`, and a `+/-3a`
square domain. The elliptical case uses principal radii `Rx=15 mm`,
`Ry=60 mm` and a domain of three analytical semi-axes in each direction.

| Case / grid | Load relative error | Approach relative error | Peak-pressure relative error | Scaled KKT residual |
|---|---:|---:|---:|---:|
| Circular, 33x33 | `4.4e-16` | `-0.1874%` | `+0.1136%` | `1.08e-6` |
| Circular, 65x65 | `-5.6e-16` | `-0.0277%` | `+0.0413%` | `1.76e-6` |
| Elliptical, 65x65 | `-3.3e-16` | `-0.0315%` | `+0.0197%` | `1.95e-6` |

For the elliptical case, the analytical values are
`a_x=61.560306 um`, `a_y=153.944249 um`, `p0=251.911010 MPa`, and
`approach=323.812642 nm`. The circular and elliptical comparisons are
finite-grid verifications, not a mesh-independent validation of all contact
geometries. At 33x33, CUDA versus NumPy maximum pressure-field difference is
`7.60e-15` relative to the NumPy peak. The CUDA test skips when no compatible
GPU is available.

## Dry plane-strain line contact

`solve_dry_line_contact` is a separate one-dimensional, load-controlled dry
contact mode. Its API accepts `line_load_n_m` in N/m; it must not be confused
with the finite two-dimensional point-contact `load_n` in N. The line load is
`sum(p_i) * dx`, where `p_i` is cell-centered pressure in Pa. The line moment
hook reports `sum(x_i p_i) * dx` in N, i.e. moment per unit axial length.

The plane-strain displacement uses the explicit datum
`w(x)=2/(pi E*) integral(p(s) log(L_ref/abs(x-s)) ds)`. The operator integrates
this logarithmic kernel over source cells and applies a zero-padded linear
convolution in one dimension. `L_ref` must be positive and is recorded with
the approach because it sets the additive displacement datum. This operator
is mathematically distinct from the existing 2-D half-space point-contact
operator; making the 2-D domain wider is not equivalent.

The Hertz reference uses
`b=sqrt(4 W R/(pi E*))`, `p0=2W/(pi b)`, and
`p(x)=p0 sqrt(max(0,1-(x/b)**2))`. Its approach for the stated logarithmic
datum is
`2W/(pi E*) * (log(2 L_ref/b)+1/2)`. For `W=1000 N/m`, `R=10 mm`,
`E*=113 GPa`, and `L_ref=45.1133 um`, the reference is
`b=10.61490 um`, `p0=59.97418 MPa`, and `approach=14.87361 nm`.

### Refinement and independent checks

The uniform-grid study used the fixed domain `+/-4.25b`. Profile errors are
relative discrete L2 differences against the nodal analytical Hertz profile;
contact width is the farthest active pressure node and is therefore
grid-quantized.

| Nodes | Line-load relative error | Pressure-profile relative L2 | Half-width relative error | Peak-pressure relative error | Approach relative error | Scaled KKT residual |
|---:|---:|---:|---:|---:|---:|---:|
| 33 | `2.22e-16` | `1.619%` | `-20.31%` | `+0.5832%` | `+0.2172%` | `1.81e-6` |
| 65 | `0` | `1.278%` | `-7.031%` | `-0.00776%` | `-0.0530%` | `1.68e-6` |
| 129 | `2.22e-16` | `0.3259%` | `-0.3906%` | `+0.00380%` | `-0.00868%` | `1.66e-6` |

A direct quadrature of the logarithmic influence integral, performed
cell-by-cell on a 9-node pressure field, agrees with the FFT displacement to
`2.44e-15` relative maximum error. The available Torch CPU and CUDA paths agree
with NumPy to `3.39e-16` and `2.82e-16` relative to peak displacement. The
NumPy implementation remains the independent reference, and all operators
retain float64. The grid trend verifies this particular dry Hertz case; it is
not a general error bound or proof for coupled lubrication.

## Stationary isothermal line-contact EHL/JFO

`LineContactEHLCase` and `solve_line_ehl_at_load` implement a distinct
stationary, infinitely long line-contact formulation. The public load field
is `line_load_n_m` [N/m]; the `classical_line_ehl` config factory rejects
finite-contact `load_n` and `force_n` fields and requires
`LineContactGeometry`. It is not routed through the point-contact total-force
API. The dimensional gap is

```text
h(x) = h0 + h_geom(x) + w(x)
h_geom(x) = x**2/(2 Rx)
w(x) = 2/(pi E*) integral(p(s)*log(L_ref/abs(x-s)) ds)
```

`h0` [m] is the rigid film offset solved by a bracketed scalar root. Positive
pressure produces positive, gap-opening deformation. The target constraint is
`integral(p dx) = line_load_n_m` [N/m], evaluated on the zero-pressure-edge
uniform grid as `sum(p_i)*dx`. The positive logarithmic displacement datum
`L_ref` remains an explicit input; report it with every `h0` result.

The line JFO flow reuses `IsothermalFluid` and its pressure-dependent
Roelands viscosity and Dowson-Higginson density. With
`X=x/L`, `H=h/h_ref`, `P=p/p_ref`, `R=rho/rho0`, `V=eta/eta0`, its mass
flux is

```text
q_hat = -avg(R H**3/V)*dP/dX + Lambda*avg(R H)*theta_west
Lambda = 12*eta0*Ue*L/(h_ref**2*p_ref)
```

This is mass flux per unit axial width; the dimensional SI face flux is
`-avg(rho*h**3/(12 eta))*dp/dx + Ue*avg(rho*h)*theta` [kg/(m s)].
Pressure/content are solved by a sparse 1-D active set with bounded
pressure-property Picard updates. The elastic coupling uses compliance
continuation and relaxed film fixed-point iterations, followed by a monotone,
bracketed `h0` load root. Failed property, coupling, or load-root iterations
retain diagnostics and are not returned as accepted roots. There is no
pressure clipping, film clamping, or change of the constitutive law.

The CPU sparse pressure/content solve remains the reference path. Selecting a
Torch CUDA backend accelerates the plane-strain zero-padded FFT elasticity
operator; the 1-D pressure and film fields cross the device boundary for that
operator, while the independent CPU path and direct-convolution final audit
remain available. This is not GPU acceleration of the sparse active-set
solver.

The final root gates include the N/m load residual, strict positive film,
zero pressure at both x boundaries, pressure/content admissibility,
complementarity, unrelaxed SI mass-flux residual, local/global flux balance,
film reconstruction and a direct (non-FFT) elasticity sum. A symmetric
pressure input must produce symmetric elastic deformation; the rolling EHL
pressure itself is not expected to be symmetric.

The minimum-film comparison uses the approximate fully flooded, isothermal
line-contact proximity correlation
`H_min=1.6*G**0.6*U**0.7*W**(-0.13)` summarized by Marian et al. (2020),
[DOI 10.3390/lubricants8100095](https://doi.org/10.3390/lubricants8100095).
Here `E'=2 E*`, `U=eta0*Ue/(E'*Rx)`, `G=alpha*E'`, and
`W=line_load_n_m/(E'*Rx)`. The correlation is a scale comparison, not an
acceptance gate or an exact matched reference for the solver's Roelands and
Dowson-Higginson property laws. A dimensionless M=20, L=10 published case is
configured in `examples/run_line_ehl_physical_diagnostics.py` and has now
been reached with the fixed-input, CUDA/CPU-SuperLU Newton continuation in
`examples/run_line_ehl_m20_newton_continuation.py`. Accepted 257-, 513-,
1025-, 2049- and 4097-node roots, CPU audits and digitized Figure 5/6
comparisons are recorded in `PHYSICS.md`. This closes the high-pressure
continuation and bulk-grid questions, not all validation questions: bulk
film and pressure show agreement with a published numerical benchmark, while
outlet/minimum-film agreement and sharp spike resolution remain open. The
publication's cavitation treatment is not the solver's JFO closure.

### Limits

This is a numerical stationary line-EHL/JFO mode, not design-grade physical
validation. Its uniform inlet supply, zero pressure at both x ends, isothermal
Roelands/Dowson-Higginson fluid, plane-strain elastic datum and fully
developed infinite line assumptions limit physical claims. The fixed-input
Venner-ten Napel `M=20,L=10` case is now accepted and compared with the
digitized pressure/film profiles; see `PHYSICS.md` and `ROADMAP.md` for the
five-grid evidence, regional comparison and remaining limitations. Freeze
the case as a bulk/profile regression baseline, not design-grade or
experimental physical validation.
Pressure-spike width and other
sharp local features remain unresolved despite bulk load closure. The former
outlet-spike detector searched only at `x>b`; this excluded the published
Venner-ten Napel spike near `x/b=0.9035`. The corrected diagnostic searches
for the most prominent local maximum at `x>=0.5b` with prominence at least
0.1% of the global pressure maximum. Width is measured at half prominence and
the pressure integral is over that interpolated interval. It is a grid
diagnostic, not a physical acceptance gate. The earlier low-pressure
4097-node field was re-analyzed with the corrected search and still has no
qualifying outlet maximum; that result is distinct from M20, where a feature
is detected but remains grid-sensitive. Prior coarser-grid “not detected”
records used the incomplete search region and must not be interpreted as
evidence of spike convergence. The M20 4097-node width spans 3.46 cells and
changes by about 30% from 2049 nodes. Outlet film is grid-stable but differs
substantially from Figure 5; minimum film is not validated.

The reported `outlet_constriction_film_m` is the minimum film value over
`x>=0.5b`, not a local-minimum detector. It can therefore exceed the global
minimum when the film is increasing throughout that outlet window. Finite-roller EHL, tilt-coupled EHL, transient EHL and thermal
behavior remain out of scope; bounded tabulated geometry and finite-roller
dry contact do not implement those extensions.
