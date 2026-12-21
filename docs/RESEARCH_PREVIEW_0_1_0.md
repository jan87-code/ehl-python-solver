# v0.1.0 CPU research-preview release candidate

**Current assessment, 2026-12-21: not ready for final approval.** The project
owner confirmed project ownership/authority, public GitHub intent and
commercial use, and selected BSD-3-Clause. The
[project license](../LICENSE) and candidate dependency notices are in place.
Research-derived files are excluded from wheel/sdist while private development
evidence is preserved. The GitHub repository and reachable history are not
sanitized for public distribution. No release has been merged, tagged,
published, or made public.

The Ciulli Figure 13 profile digitization is now documented as covered by the
article-wide CC BY 3.0 license with attribution. This does not clear the
separate Venner digitizations, paper-specific prose, or all reachable Git
history; see the current source-rights audit below.

The proposed supported product remains a limited CPU research preview, not
physically validated V1. Current asset and dependency handling is detailed in
[DEPENDENCY_LICENSE_INVENTORY.md](DEPENDENCY_LICENSE_INVENTORY.md) and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Candidate release gate (2026-12-21)

| Requirement | Status | Evidence and remaining action |
| --- | --- | --- |
| Owner authority and project terms | **Pass, owner-confirmed** | Owner confirmed private development outside employment duties, no employer-owned code/confidential information, no unresolved contributor claims, and authorization for public GitHub/commercial use. BSD-3-Clause selected; copyright holder/year are recorded in [LICENSE](../LICENSE). |
| Research data in Python distributions | **Pass** | Built and inspected wheel/sdist; artifact verifier confirmed research directories excluded and required license/notices present. Three project-generated numerical qualification fixtures remain in the sdist. |
| Public GitHub source distribution | **Blocker** | The attributed Ciulli Figure 13 digitization is cleared for retention, but Venner/ten Napel digitizations and paper-specific prose/comparison material remain under review in tracked files and history. Do not make the repository public or distribute Git snapshots until remaining items and reachable-history handling are cleared or resolved under an owner-approved plan. Private evidence has not been deleted or rewritten. |
| Dependency notices and metadata | **Pass for current non-vendored artifacts** | Wheel and sdist declare BSD-3-Clause and include the project license plus dependency-notice index. External dependencies are not vendored; Qt and PyTorch/CUDA binaries are not included. Dependencies are version ranges, not a locked cross-platform SBOM; bundled dependency redistribution would require a separate exact-component audit. |
| Clean wheel/sdist build and install | **Pass** | Candidate SHA `1b94af442083b4540c50b0a59e31b9afc2fcd529`; wheel and sdist installed non-editably into separate clean environments outside the checkout. `pip check`, entry-point/foundation smoke, artifact verification and installed-fixture provenance audit passed. SHA-256: wheel `0026e6c35f4a0013816d70f8c77c055e3679f8f714331615e9b2d444acfcd332`; sdist `3ca915e8142d91a154b7c4cb80501aacf4c7eb534058d34beda58d5c4b947502`. |
| Windows GUI and numerical smoke | **Pass for tested CPU workflow** | Fresh non-editable wheel `[gui]` install launched and cleanly closed `ehl-gui`; focused GUI/worker/packaging tests: 43 passed, 8 Matplotlib deprecation warnings. Exact-candidate wheel ran the 50 N, 33x33 CPU case to `accepted_numerical_root`; independent force was 50 N and scaled maximum mass residual `6.278e-12`. This is not experimental or mesh/domain validation. |
| Full tests and lint | **Pass with disclosed pre-existing exclusion** | Full suite: 1,187 passed, 1 skipped, 11 warnings. `ruff check . --exclude .kilo` passed; unrestricted Ruff still reports the unrelated untracked `.kilo` E501. |
| Exact-candidate GitHub Actions | **Pass for candidate SHA** | Run [#19](https://github.com/jan87-code/ehl-python-solver/actions/runs/50748780161) concluded success for `1b94af442083b4540c50b0a59e31b9afc2fcd529`; all seven mandatory and optional GUI jobs succeeded, including macOS. Any subsequent release-source change must have its own successful exact-SHA run. |
| Physical/product qualification | **Excluded from preview** | No claim of experimental physical validation, general operating envelope, mesh/domain accuracy, design-grade predictions, or V1 completion. |

### Candidate artifact and qualification record

The clean artifact verifier passed. Wheel metadata reports `ehl-solver 0.1.0`,
Python `>=3.11`, `BSD-3-Clause`, required license/notice files and four
console entry points. Neither CPU-only clean install contained PySide6 or
PyTorch; the separate GUI-extra installation resolved PySide6-Essentials and
shiboken6 6.12.1. The clean GUI smoke verified the installed entry point and
Qt platform resources; focused installed-wheel tests passed with Git
provenance configured as in CI.

The exact-wheel 50 N run reported minimum/central film of 241.738/484.818 nm,
independently integrated force of 50 N, scaled maximum mass residual
`6.278e-12`, and relative local/global mass balance `3.904e-11` / `3.813e-15`.
It is a finite-grid numerical acceptance result only, not evidence of physical
accuracy or grid/domain independence.

The repository root still contains unrelated untracked user material
(`.kilo/`, three case files, `ehl-run.spec`, and a test file); it was preserved.
Tracked directory counts are 40 files under `cases/`, 104 under `examples/`,
26 under `docs/`, and 2 under `results/`. These are directory counts, not a
claim that every file is third-party; the rights blocker is the identified
uncleared research-derived content and its reachable history.

### Owner authorization record

The owner stated that the EHL solver was developed privately outside
employment duties, no employer-owned code/confidential information was
incorporated, no other contributor has unresolved ownership rights, public
GitHub distribution is intended, commercial use is permitted, and BSD-3-Clause
is selected. The owner supplied `Copyright (c) 2026 Jan Hendrik Kehl` for the
project license. This statement does not clear third-party research material
or the repository's existing public-source history.

## Historical assessment (2026-12-18)

The assessed runtime and user-evaluation wheel were built from
`399f433d0431aa141419f6a6798149b9b513d769` on `develop`. This report is
committed separately: **the final candidate must be frozen explicitly and
its own exact commit must pass CI**. A documentation-only descendant is not
the same commit as the assessed runtime, even when its package contents are
unchanged. Do not treat the parent run as a CI result for the descendant.

| Requirement | Status | Evidence and remaining action |
| --- | --- | --- |
| Windows GUI user acceptance | **Pass, local scope** | The user reported satisfactory personal testing of the updated Windows evaluation GUI, including result visualization and live diagnostics. The installed GUI/worker also completed the inexpensive 50 N, 33x33 case and reopened its diagnostic history. This does not qualify other desktop platforms or physical predictions. |
| CI at assessed runtime commit | **Pass, exact `399f433`** | [Run #16](https://github.com/jan87-code/ehl-python-solver/actions/runs/50314721526) completed successfully: build/source checks, Windows 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12 wheel/sdist installs, and Ubuntu 3.12 offscreen GUI. All seven individual jobs succeeded. CI for any later candidate commit is a separate gate. |
| Project ownership and license | **Blocker** | No tracked project license or ownership grant and no `License`, `License-Expression` or `License-File` metadata were found. Commit authorship and GUI acceptance do not establish ownership or permission to distribute. The rights holder must determine the applicable terms and authorize distribution. |
| Dependencies and bundled assets | **Blocker** | Review the actual resolved dependency distributions and their native-library notices, especially PySide6/Qt and shiboken6. The sdist includes three numerical audit fixtures whose distribution rights are not established. The tracked checkout also contains a digitized reference CSV, an image, examples and documentation; they are outside the inspected wheel/sdist but require rights review if distributing the checkout or GitHub source archive. |
| Candidate archives | **Pass for local build; final custody open** | A clean Git export of `399f433` built a wheel and sdist; the repository archive verifier passed. The wheel contains 90 files and the sdist 99 files, including only the three intended test fixtures. CPU dependencies, optional GUI/GPU extras, four entry points and Python `>=3.11` match the metadata. These local artifacts are not the hosted CI artifacts and are not licensed for distribution by this audit. |
| Regression checks | **Pass, bounded** | Local Windows/Python 3.12 packaging, report-only audit, results and heartbeat tests passed (38). The earlier full suite passed 1,184 with one skip before the final targeted journal refinements; those refinements passed 77 focused tests. Full Ruff reports the pre-existing untracked `.kilo` E501; Ruff excluding that unrelated directory passes, while clean-checkout CI Ruff passed. No large solve was launched for this assessment. |
| Scope, notes and approval | **Review required** | Scope and draft notes below remain limited to the CPU research preview. Retain the actual approved candidate's artifacts, hashes and logs beyond the 14-day CI retention, and obtain explicit rights-holder and release approval before any merge, tag or publication. |

Clean-export local artifact SHA-256 values for `399f433`:

* wheel: `f429a5f10ac86210c3fc735d194e97aad9de5ea3f1c5c926168370ba4fd35985`
* sdist: `be7a082bce7c2ae001b9e2967184f1a27d89972eb5a089221f7c2cb73835c4e9`

These are local build hashes, not the hashes of the hosted CI downloads or a
future build. The Windows evaluation wheel is a separate local build, SHA-256
`b0efb775ad5f50da97f86896064ffadd3aec5cd50cebc9d5d778edb4aa87af5d`.

The evaluated Windows environment resolved `PySide6-Essentials` and
`shiboken6` 6.12.1, both declaring
`LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` in their package metadata.
Its NumPy 2.5.5 metadata declares multiple component licenses; Plotly 7.2.0
declares MIT. SciPy 1.18.1 and Matplotlib 3.11.2 do not supply a
`License-Expression` field there; absence of that field is not a license
determination. This is not a complete transitive/native dependency inventory
and does not establish compliance for the intended distribution.

## Earlier release-gate audit, 2026-12-18

**Decision: blocked; not ready for release approval.** The assessed starting
revision is `6bd3df5220318d685e2a1f09bb9f8e4263216e29`. The packaging
and report changes following that revision form a new candidate and must
be rechecked at its own commit. This is an engineering audit, not a legal
opinion or proof of ownership.

| Requirement | Status | Evidence or action |
| --- | --- | --- |
| Exact-commit CI | **Failed** for starting revision | [Run #12](https://github.com/jan87-code/ehl-python-solver/actions/runs/50283611342) passed build, Ubuntu GUI, Ubuntu CPU and all three Windows CPU jobs; macOS 3.12 was cancelled without a runner or steps and its log endpoint returned 404. The workflow concluded failure. The reason for cancellation is unknown; rerun and pass all seven jobs for the final candidate. Earlier [run #10](https://github.com/jan87-code/ehl-python-solver/actions/runs/50279587761) passed on a different commit. |
| Project rights | **Unresolved** | No tracked project license, copyright notice, ownership statement or wheel license metadata was found. Git authorship alone does not establish ownership or a grant. The rights holder must approve distribution terms and record them; do not infer a license. |
| Third-party rights | **Unresolved** | The dependency and asset inventory below identifies sources, but the distributor must review the exact resolved distributions, licenses, notices, attribution and distribution mode. |
| Artifact build and contents | **Partial** | Clean-export Windows/Python 3.12 builds succeeded and the repository artifact verifier passed. The initial sdist contained development test scripts; the revised manifest excludes them while retaining the three intentional audit fixtures required by CI. Isolated Windows wheel and sdist installs and report-only fixture audits passed for the revised build. The final committed tree and its actual CI artifacts still need separate inspection and retention. |
| Private/development data | **Partial** | The revised archives contain no named local results, environments, caches, `cases`, `docs` or `examples` directories. Common text-marker scans found no private-key headers, credential assignments or Windows user paths in the inspected pre-change archives; fixture provenance was also checked for common markers. Such scans do not prove absence of private information or establish permission to distribute the fixtures. CI now rejects the named local directories and non-fixture test files. |
| Metadata and entry points | **Pass, inspected build** | Version `0.1.0`, Python `>=3.11`, CPU requirements, GUI/GPU extras and all four entry points matched the declarations. Project license metadata is absent, as reported above. |
| Local GUI and numerical evidence | **Pass within stated scope** | Prior non-editable Windows GUI testing and its accepted 50 N bundle, cancellation/failure/cleanup checks, and independently audited numerical status remain as documented below. They do not establish physical validation. |
| Docs, examples and release notes | **Partial** | The scope and draft below were reviewed against the implementation evidence. Wheel/sdist do not include the tracked cases, examples or full documentation; obtain the matching checkout separately. Approval of the draft, rights review of that checkout and final artifact custody remain open. |
| Final approval, merge and tag | **Not authorized** | Reviewers must approve the limited scope, artifacts and rights after all gates pass. No merge, tag or publication has been performed. |

### Distribution and rights inventory

* **Project and contributors:** the tracked repository has multiple commit
  authors, but no project-wide license or documented ownership grant was
  found. The rights holder must verify employee/contributor and any
  third-party contributions before selecting terms and including the
  appropriate license and notices in both artifacts.
* **CPU dependencies:** NumPy, SciPy, Matplotlib and Plotly are independently
  installed dependencies, not embedded copies in the project wheel. A clean
  Windows CPU smoke resolved additional transitive packages, including
  contourpy, cycler, fonttools, kiwisolver, narwhals, packaging, Pillow,
  pyparsing, python-dateutil and tzdata. Their versions and licenses can
  change because requirements are not locked. Review the actual deployed
  wheels, bundled native libraries and notices; a list of top-level licenses
  is not a complete third-party bill of materials.
* **PySide6/Qt:** GUI installation separately resolves
  `PySide6-Essentials` and `shiboken6`. The locally installed 6.8.3
  distributions declare LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only;
  other versions or commercial distributions may differ. Official
  [Qt for Python licensing](https://doc.qt.io/qtforpython-6/commercial/index.html)
  distinguishes community and commercial distributions; the
  [Qt licensing guide](https://doc.qt.io/qt-6/licensing.html) notes
  component-specific and third-party terms. Determine the applicable
  licensing route and fulfill its obligations for the intended distribution;
  optional installation alone is not evidence of compliance.
* **Reference data:** the tracked Ciulli Figure 13 CSV is a locally
  digitized adaptation, not author-supplied data. [Crossref's publisher
  metadata](https://api.crossref.org/works/10.1155/2008/325187) lists
  CC BY 3.0 for the article's version of record; the CSV itself has no
  embedded attribution or license notice. The repository documentation cites
  the paper and explains the digitization, but a distributor should verify
  attribution, changes and applicable terms. The Cameron/Gohar records and
  other published-reference descriptions require separate review; one
  article's license does not cover them. These records and the CSV are not in
  the inspected wheel or sdist, but are in the tracked checkout.
* **Fixtures, docs, images and examples:** the sdist intentionally contains
  three finite-roller numerical audit fixtures; their report records a
  source commit, but that is not proof of distribution rights. Neither
  inspected distribution contains the tracked result PNG, CSV, full docs or
  examples. The checkout has one tracked result PNG and metadata, 25 docs
  files and 104 example files; origins and permissions have not been
  established file by file. GitHub-generated source archives may include
  tracked checkout content beyond the Python sdist. Review those assets and
  any quoted or adapted third-party material before distributing them.

### Inspected pre-commit build

The revised build was made from a clean Git export of `6bd3df5` with the
modified `MANIFEST.in` overlaid, not from a final release commit. Its wheel
SHA-256 was
`2ccb7db318169ab5d3bc46fe09100bac96c4d63191e68c7a406b1375d217e540`;
its sdist SHA-256 was
`f314265f92cd850e58620b1de8b19f18c6a89c46cbfb50358d5d1cb123421cf9`.
These hashes identify this local build only, not the hosted CI artifacts or a
future release build. The old sdist is rejected by the new test-file guard;
the revised wheel and sdist passed verification and non-editable Windows
CPU installation, case-loading and report-only fixture audit. Rebuild and
reinspect after committing, retain exact final artifacts and logs, and obtain
all required CI results for that commit.

The local Python 3.12.9 full suite passed 1,160 tests with one skip and 11
warnings after the test-file exclusion change; a later focused run passed 12
packaging/qualification tests including the added excluded-directory guard.
Full Ruff still reports the unrelated untracked `.kilo` E501; Ruff excluding
that tree and the changed-file Ruff checks pass.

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

The wheel does not supply case templates as installed package resources. This
candidate also excludes the cases directory from its source distribution.
Users must provide their own SI JSON case file; the private development
checkout's research-derived examples are not part of this release candidate.
The installed audit fixture is exercised from the source distribution in CI;
it is not a general bundle of historical accepted roots.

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

## Historical preview-specific blockers (2026-12-18)

1. **Final-commit CI:** run #16 passed all seven jobs for `399f433`. Freeze
   the intended release revision and verify all seven jobs for that exact SHA;
   this report's later commit requires its own CI result. Repeat applicable
   checks for the actual merge commit if its tree differs.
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

- [x] Record owner authority and selected BSD-3-Clause terms; see the current
      candidate gate above. This does not clear third-party materials.
- [ ] Resolve tracked-file and Git-history research-material clearance before
      making the GitHub repository public or distributing Git snapshots.
- [ ] Approve the limited scope and release notes below; confirm the release
      venue and who is authorized to publish.
- [ ] Freeze the intended commit and record its full SHA, branch and clean
      tracked-tree status. Review the diff against the target `main` base;
      preserve unrelated local files.
- [x] Confirm `0.1.0`, dependency requirements, console entry points and
      absence of a conflicting tag or published artifact. Record exact
      Python/platform and resolved dependency versions; minimum bounds do not
      lock a reproducible environment.
- [x] On candidate SHA `1b94af442083b4540c50b0a59e31b9afc2fcd529`, verify
      successful build/source checks,
      Windows 3.11/3.12/3.13, Ubuntu 3.12 and macOS 3.12 wheel/sdist jobs,
      and the Ubuntu 3.12 offscreen GUI job. Check job conclusions, not only
      a previous workflow's status. Run the full CPU suite and Ruff; record
      skips and warnings. Full Ruff's unrelated untracked `.kilo` violation
      remains documented above.
- [x] On Windows 11 x64 / Python 3.12.9, install the candidate wheel with
      `[gui]` non-editably outside the checkout; exercise launch, 50 N case,
      cancellation, error/cleanup and opening its accepted bundle. Record
      numerical and provenance status separately from physical validation;
      the prior local Windows GUI evaluation and current focused tests passed.
- [x] Obtain the distributions, verify package
      contents/entry points, calculate SHA-256 for each distribution and
      record hashes, commit SHA and dependency versions above. Retain the
      local artifacts/logs beyond CI's 14-day retention before any release.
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
supports isolated runs, bounded cancellation, live convergence diagnostics
and read-only pressure/film visualization. The wheel and source distribution
include no cases, published-reference digitizations, research examples, result
plots or full documentation. Users must supply their own SI JSON case file.
Project-authored code is licensed under BSD-3-Clause; see the included
`LICENSE` and `THIRD_PARTY_NOTICES.md`. Dependencies, including optional Qt,
are resolved and installed separately.

Numerical acceptance means the implemented finite-grid checks passed; it is
not experimental validation, mesh convergence or an accuracy guarantee.
Results are not suitable as design-grade predictions. GUI qualification is
limited to Windows 11 x64 / CPython 3.12.9. The CPU installation smoke matrix
covers Windows Python 3.11–3.13, Ubuntu 3.12 and macOS 3.12; the Linux GUI
test is headless only. GPU, finite-roller/line GUI, thermal and transient
models, desktop installers, GUI comparison/export and automatic schema
migration are outside this preview's support.

The GitHub repository and its history are not cleared for public distribution
by the package exclusions; see the release gate above. See
[INSTALLATION.md](INSTALLATION.md), [USER_GUIDE.md](USER_GUIDE.md) and
[V1_RELEASE_READINESS.md](V1_RELEASE_READINESS.md) for instructions, evidence
and limitations. These notes remain a draft until the exact candidate CI,
artifact review, and remaining distribution gates are completed and approved.

## Scientific-source provenance review

The tracked-source audit at
[SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md)
confirms that the wheel/sdist exclusions do not clear public Git distribution.
The owner confirms the original MATLAB EHL prototype was privately developed
by Jan Hendrik Kehl with Microsoft Copilot, not obtained from an external
researcher, institution, publication, or repository. The prototype and its
Python reproduction are treated as original project-developed material, not
as an unknown third-party solver.

The Ciulli Figure 13 profile digitization is now assessed as covered by the
article-wide CC BY 3.0 license, with its source citation, license link, and
digitization changes recorded beside the CSV and in the validation
documentation. The generated comparison outputs have accompanying attribution metadata, and
the analysis generator now writes it for future outputs. Keep that metadata
with its figures and tables when redistributing them. Manual clearance remains required for
(a) Venner and ten Napel Figures 5–6 digitized arrays with no recorded
redistribution license and (b) paper-specific prose and comparison tables
that need side-by-side source review. The project-implemented literature
equations are separately attributed; no third-party solver source tree or
publisher figures were found in tracked files. Until those publication
review items and the reachable-history review are resolved or removed from
the public candidate under an approved plan, public GitHub source
distribution remains **blocked**.
