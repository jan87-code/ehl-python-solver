# Draft: v0.1.0 CPU research preview

**Assessment, 2026-12-18: not yet ready to merge or tag.** This is a
proposed limited research preview, not the physically validated V1 product.
The scope and notes below are drafts for review; no release has been made.
The assessed `develop` revision before this documentation update is
`e5187edeb86818bb49783bb2c1bf5226213f1d7f`.

## Supported scope and evidence

| Area | Preview scope | Evidence and limits |
| --- | --- | --- |
| Model | CPU, smooth circular point contact, steady and isothermal, with load control and the documented donor JFO prototype. SI case inputs and `(ny,nx)` fields. | The 50 N, 33x33 case passed independent finite-grid numerical audits. Other published numerical evidence is case-specific, not a validated operating envelope. |
| CLI | `ehl-check`, synchronous `ehl-run`, and the separately scoped `ehl-qualify-finite-roller` report-only auditor. | The auditor needs existing reports, states and lineage; it is not a supported roller GUI or an endorsement of arbitrary roller cases. |
| GUI | Optional `ehl-gui`: edit a supported case, preflight, start an isolated CPU worker, observe progress/errors, cancel, and open/visualize saved point-contact results. | End-to-end and clean wheel installation were tested on Windows 11 x64 / CPython 3.12.9 with the 50 N, 33x33 case. Ubuntu/Python 3.12 offscreen CI is not interactive desktop qualification. |
| Results | Version-1 circular bundles, hash/inventory checks, read-only pressure/film plots and status, force and pressure moments. Legacy access requires explicit confirmation and retains incomplete provenance. | Checkpoints, rejected, cancelled and interrupted runs are not accepted roots. An accepted root is not physical validation or a guarantee of grid/domain accuracy. |
| Cancellation | GUI worker cancellation at safe boundaries, with bounded termination fallback. | Not polled inside a Krylov solve; fallback may interrupt work. The existing CLI remains synchronous. Qualification is limited to the tested small CPU workflow. |
| Installation | CPU wheel/sdist smoke: Windows Python 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12. GUI desktop support is limited to the Windows environment above. | Package metadata declares Python `>=3.11`, not a guarantee for every newer version or platform. Dependencies are not locked; record resolved versions when reproducing a run. |

This preview excludes design-grade or experimentally validated EHL predictions,
a general convergence or parameter envelope, GUI finite-roller or line
contact, GPU operation, transient/thermal physics, GUI comparison/export,
cross-platform desktop installers, and schema migration. Other research code
may be present in the distribution; its presence does not make it preview
support. See [V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md) and
[VALIDATION_REPORT.md](VALIDATION_REPORT.md) for numerical and physical limits.

The wheel does not supply the tracked `cases/` templates as installed package
resources. Obtain `cases/circular_50n.json` or `cases/circular_200n.json`
from a checkout of the exact source revision and copy it to a user-owned
directory. The installed audit fixture is exercised from the source
distribution in CI; it is not a general bundle of historical accepted roots.

## Packaging and candidate evidence

`pyproject.toml` declares package `ehl-solver` version `0.1.0`, Python
`>=3.11`, and CPU requirements NumPy, SciPy, Matplotlib and Plotly. `dev`
adds pytest/Ruff; `gui` adds `PySide6-Essentials`; `gpu` adds PyTorch. Neither
Qt nor PyTorch is required for CPU-only installation. The four console
entry points above are declared in the metadata. `0.1.0` is a final PEP 440
version number, not a prerelease identifier: distribution must explicitly
label it a research preview and must not imply a validated V1 product.

[Run #10](https://github.com/jan87-code/ehl-python-solver/actions/runs/50279587761)
passed the build/source checks, all five CPU wheel/sdist installation jobs
and Ubuntu offscreen GUI job for commit
`3d8e7f0afee676a744d30cfc1202bb2b02a0ae42`. For the assessed
`e5187edeb86818bb49783bb2c1bf5226213f1d7f`,
[run #11](https://github.com/jan87-code/ehl-python-solver/actions/runs/50280345866)
passed the build, GUI, Windows 3.11/3.12/3.13 and Ubuntu 3.12 jobs; the
macOS 3.12 job was cancelled and the workflow concluded failure. The reason
for cancellation was not established.
Do not treat run #10 as a passing run for either a different commit or a
future merge commit. The documentation commit containing this assessment
itself needs its own completed checks.

The local installed-wheel Windows GUI/worker/packaging subset passed 29 tests;
it exercised an accepted, provenance-recorded version-1 bundle. A previously
recorded full local suite passed 1,159 tests with one skip. During this
documentation assessment the local Python 3.12.9 suite again passed 1,159
tests with one skip and 11 warnings. Full Ruff reported an E501 in the
unrelated untracked `.kilo` tree; Ruff excluding that tree passed. CI
retains distribution and qualification logs for 14 days; retain final
release evidence and hashes separately before expiry.

## Preview-specific blockers

1. **Final-commit CI:** all seven required workflow jobs must complete
   successfully for the exact proposed release revision, and again for the
   actual merge commit if its tree differs. The assessed revision's macOS
   job was cancelled; this assessment's commit is newer still.
2. **Distribution rights:** no project license or license metadata was found
   in the tracked tree. The rights holder must determine and document the
   intended license or other explicit distribution permissions, including
   third-party material, before distributing artifacts. Do not select a
   license by inference.
3. **Release review and artifact custody:** approve the restricted scope and
   draft notes, review the candidate diff and artifact contents, and retain
   the exact tested artifacts, hashes and logs. No `v0.1.0` tag was found
   during this assessment; verify availability again before release.

Physical validation and the fuller R1-R5 product gates remain blockers for
**V1**, not a claim that the limited preview is physically validated. They
remain prominent exclusions in every preview announcement. The deferred
memory-gated roller work is not a preview prerequisite.

## Reproducible release checklist

- [ ] Resolve distribution rights and review any third-party content.
- [ ] Approve the limited scope and draft release notes below; confirm the
      release venue and who is authorized to publish.
- [ ] Freeze the intended commit and record its full SHA, branch and clean
      tracked-tree status. Review the diff against the target `main` base;
      preserve unrelated local files.
- [ ] Confirm `0.1.0`, dependency requirements, console entry points and
      absence of a conflicting tag or published artifact. Record exact
      Python/platform and resolved dependency versions; minimum bounds do not
      lock a reproducible environment.
- [ ] On the exact candidate SHA, verify successful build/source checks,
      Windows 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12 wheel/sdist jobs,
      and the Ubuntu 3.12 offscreen GUI job. Check job conclusions, not only
      a previous workflow's status. Run the full CPU suite and Ruff from a
      clean checkout; record skips and warnings.
- [ ] On Windows 11 x64 / Python 3.12.9, install the candidate wheel with
      `[gui]` non-editably outside the checkout; exercise launch, 50 N case,
      cancellation, error/cleanup and opening its accepted bundle. Record
      numerical and provenance status separately from physical validation.
- [ ] Obtain the distributions and logs from that run, verify package
      contents/entry points, calculate SHA-256 for each distribution and
      retain them, logs, commit SHA and dependency versions beyond CI's
      14-day retention. Check the user guide and source-revision templates.
- [ ] Only after approval, open and review the `develop` to `main` change.
      Verify CI on the actual merge result; if its tree differs from the
      candidate, rebuild and repeat the applicable checks against that tree.
      Tag only the tested, approved release commit, without rewriting history.
      Publishing, merging and tagging are not authorized by this checklist.

## Draft release notes

### ehl-solver 0.1.0 — CPU research preview

This is an early research prototype for steady, isothermal circular
point-contact EHL on CPU. It provides SI JSON case execution, numerical
diagnostics, saved results and an optional Windows desktop GUI. The GUI
supports isolated runs, bounded cancellation and read-only pressure/film
visualization. Example case files are available in the matching source
checkout, not as installed wheel resources.

Numerical acceptance means the implemented finite-grid checks passed; it is
not experimental validation, mesh convergence or an accuracy guarantee.
Results are not suitable as design-grade predictions. GUI qualification is
limited to Windows 11 x64 / CPython 3.12.9. The CPU installation smoke matrix
covers Windows Python 3.11–3.13, Ubuntu 3.12 and macOS 3.12; the Linux GUI
test is headless only. GPU, finite-roller/line GUI, thermal and transient
models, desktop installers, GUI comparison/export and automatic schema
migration are outside this preview's support.

See [INSTALLATION.md](INSTALLATION.md), [USER_GUIDE.md](USER_GUIDE.md) and
[V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md) for instructions, evidence
and limitations. These notes are a draft until the release checklist is
completed and approved.
