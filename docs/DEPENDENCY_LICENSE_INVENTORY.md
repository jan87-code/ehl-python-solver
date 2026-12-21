# Release-candidate dependency and redistribution inventory

**Status: package inventory updated 2026-12-21; not legal advice.** The
development and GUI environment snapshots below were collected on Windows
11 x64 / CPython 3.12.9 on 2026-12-18. They are exact versions for those
environments, not locked requirements or promises about future installs.
Release artifacts declare version ranges and do not vendor these dependencies.
This is not a complete component-level SBOM for arbitrary platforms or future
resolver outcomes.

The project owner has confirmed on 2026-12-21 that the solver was developed
privately outside employment duties, contains no employer-owned code or
confidential information, and has no unresolved contributor ownership claims.
The owner selected BSD-3-Clause and authorized public GitHub distribution and
commercial use. The project license is [LICENSE](../LICENSE). These owner
confirmations do not grant rights to third-party publications, data, or
digitizations. The owner additionally confirms that the original MATLAB EHL
prototype was developed privately by Jan Hendrik Kehl with Microsoft Copilot,
and was not obtained from another researcher, university, publication, or
third-party software repository. The MATLAB prototype and its Python
reproduction are treated as original project-developed material under the
project license, subject to the ordinary review for any copied third-party
expressions.

For this candidate, `MANIFEST.in` and the release-artifact verifier exclude
`cases/`, `examples/`, `docs/`, and `results/` from both wheel and sdist.
The only retained test data are three project-generated numerical
qualification fixtures. The private development checkout still has
research-derived files and Git history; its suitability for public GitHub
distribution remains a separate unresolved clearance item.

`M` means the SPDX expression is declared in installed distribution metadata.
`L` is a proposed SPDX identification from a legacy license field or inspected
license file, not a formal automated SPDX match. `U` means the precise SPDX
expression or component scope remains unresolved. Every identification is
subject to inspecting the exact distribution and its bundled notices.
An em dash means not present in that environment, **not** that the package
is unavailable or optional for another environment. License references below
do not replace the required license and copyright notices.

## Runtime and GUI dependency closure

The CPU roots are `numpy`, `scipy`, `matplotlib`, and `plotly`. The GUI root is
`PySide6-Essentials`, which brings in `shiboken6`. The transitive rows below
are the dependencies selected for these Windows snapshots using their
installed `Requires-Dist` markers.

| Distribution | E version | D version | License evidence |
| --- | --- | --- | --- |
| numpy | 2.5.5 | 2.5.4 | M: `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` |
| scipy | 1.18.1 | 1.18.1 | L: `BSD-3-Clause` core; bundled native and other licenses in its distribution `LICENSE.txt` require separate review |
| matplotlib | 3.11.2 | 3.11.2 | U: Matplotlib License Agreement (based on the PSF license); its legacy classifier is not a verified exact SPDX identifier; bundled DejaVu/STIX fonts have separate notices |
| plotly | 7.2.0 | 7.1.0 | M: `MIT`; inspect bundled components as distributed |
| contourpy | 1.4.0 | 1.4.0 | M: `BSD-3-Clause` |
| cycler | 0.12.1 | 0.12.1 | L: `BSD-3-Clause` |
| fonttools | 4.69.1 | 4.67.0 | L: `MIT`; inspect `LICENSE.external` |
| kiwisolver | 1.5.1 | 1.5.1 | L: `BSD-3-Clause` |
| narwhals | 2.31.0 | 2.28.0 | M: `MIT` |
| packaging | 26.4 | 26.3 | M: `Apache-2.0 OR BSD-2-Clause` |
| pillow | 13.0.0 | 13.0.0 | M: `MIT-CMU`; inspect bundled native libraries |
| pyparsing | 3.3.4 | 3.3.3 | M: `MIT` |
| python-dateutil | 4.0.0 | 3.0.0 | E M: `BSD-3-Clause`; D U: BSD license for all code and Apache-2.0 also covering some code; inspect its dual-license file |
| six | — | 1.17.0 | L: `MIT`; D's python-dateutil dependency |
| tzdata | 2026.6 | 2026.5 | L: `Apache-2.0`; also inspect its included IANA database notices |
| PySide6-Essentials | 6.12.1 | 6.8.3 | E M / D legacy: `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`; Qt and bundled components require separate review |
| shiboken6 | 6.12.1 | 6.8.3 | E M / D legacy: `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`; review exact distribution |

`ehl-solver` 0.1.0 declares `BSD-3-Clause`; the wheel and sdist are required
to include the project `LICENSE` and `THIRD_PARTY_NOTICES.md`. The project
license covers project-authored material only, not the independently licensed
dependencies listed above.

### Clean candidate GUI installation (Windows 11 x64 / CPython 3.12.9)

The candidate wheel was installed non-editably with `[gui]` into a fresh
environment outside the checkout on 2026-12-21. The exact resolved runtime
and GUI versions were:

| Distribution | Version | License evidence |
| --- | --- | --- |
| ehl-solver | 0.1.0 | `BSD-3-Clause` |
| numpy | 2.5.5 | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` |
| scipy | 1.18.1 | Legacy metadata/classifier; BSD license with bundled component notices |
| matplotlib | 3.11.2 | Matplotlib License Agreement; bundled font notices |
| plotly | 7.2.0 | `MIT` |
| contourpy | 1.4.0 | `BSD-3-Clause` |
| cycler | 0.12.1 | Legacy metadata; BSD license |
| fonttools | 4.69.1 | Legacy metadata: MIT; includes `LICENSE.external` |
| kiwisolver | 1.5.1 | Legacy metadata; Modified BSD |
| narwhals | 2.31.0 | `MIT` |
| packaging | 26.4 | `Apache-2.0 OR BSD-2-Clause` |
| pillow | 13.0.0 | `MIT-CMU` |
| pyparsing | 3.3.4 | `MIT` |
| python-dateutil | 4.0.0 | `BSD-3-Clause` |
| tzdata | 2026.6 | Legacy metadata: `Apache-2.0` |
| PySide6-Essentials | 6.12.1 | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` |
| shiboken6 | 6.12.1 | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` |

The clean environment also installed pytest 9.2.0 and Windows test
dependencies colorama 0.4.6, iniconfig 2.3.1, pluggy 1.7.0 and Pygments
2.21.0. The isolated package build used setuptools 84.2.1 and wheel 0.48.0.
Those are observed candidate-build/test versions, not runtime requirements.
`pip check` passed. The optional PyTorch GPU extra was not installed or
qualified in this CPU candidate.

## Optional GPU closure: development snapshot only

The evaluation environment does not contain PyTorch. The development
environment has `torch 2.11.0+cu128`; its Windows metadata selects these
dependencies. This does not inventory Linux CUDA wheels, NVIDIA packages,
ROCm, drivers, dynamically supplied libraries or a future resolver's choices.

| Distribution | D version | License evidence |
| --- | --- | --- |
| torch | 2.11.0+cu128 | L: `BSD-3-Clause` top level; installed `torch-*.dist-info/LICENSE` and `NOTICE` contain additional terms |
| filelock | 3.32.3 | M: `MIT` |
| fsspec | 2026.7.0 | M: `BSD-3-Clause` |
| jinja2 | 3.1.6 | L: `BSD-3-Clause` |
| markupsafe | 3.0.3 | M: `BSD-3-Clause` |
| mpmath | 1.3.0 | L: `BSD-3-Clause` |
| networkx | 3.6.1 | M: `BSD-3-Clause` |
| setuptools | 78.1.0 | L: `MIT`; inspect vendored component notices |
| sympy | 1.14.0 | L: `BSD-3-Clause` core; inspect its full license file |
| typing-extensions | 4.16.0 | M: `PSF-2.0` |

The locally installed torch `LICENSE` is a combined third-party license file,
and its separate `NOTICE` must also be inspected. Exact NVIDIA/CUDA binary
contents, versions, redistribution permissions, notices, and any separate
downloads have **not** been established. A project `gpu` extra or a user's
independent PyTorch installation is not itself proof that redistributing a
particular binary bundle is permitted.

## Development and build tools

The declared `dev` roots are `pytest` and `ruff`. Their Windows transitive
closure also includes `packaging` above. Tools used for building or local
experiments are listed separately, even though several are not declared
project dependencies and are not included in the inspected project wheel.

| Distribution | D version | Role and license evidence |
| --- | --- | --- |
| pytest | 9.1.1 | declared dev; M: `MIT` |
| ruff | 0.17.2 | declared dev; M: `MIT` |
| colorama | 0.4.6 | pytest Windows dependency; L: `BSD-3-Clause` |
| iniconfig | 2.3.1 | pytest dependency; M: `MIT` |
| pluggy | 1.7.0 | pytest dependency; L: `MIT` |
| pygments | 2.21.0 | pytest dependency; M: `BSD-2-Clause` |
| build | 1.6.1 | local build frontend; M: `MIT` |
| pyproject-hooks | 1.3.3 | build frontend dependency; M: `MIT` |
| pip | 26.3 (D); 24.3.1 (E) | installer; D M / E legacy: `MIT`; inspect vendored notices |
| setuptools | 84.2.1 | isolated build backend recorded in candidate build log; PyPI metadata: `MIT`; not D's installed version |
| wheel | 0.48.0 | isolated build dependency recorded in candidate build log; PyPI metadata: `MIT`; not installed in D or E |
| altgraph | 0.17.5 | incidental PyInstaller dependency; legacy metadata says `MIT`; U: compare exact license text before SPDX classification |
| pefile | 2024.8.26 | incidental PyInstaller dependency; L: `MIT` |
| pywin32-ctypes | 0.2.3 | incidental PyInstaller dependency; L: `BSD-3-Clause` |
| pyinstaller | 6.22.3 | locally installed, not a declared dependency or supported installer; `GPL-2.0-or-later` with a special exception; exact exception identifier and bundle contents unverified |
| pyinstaller-hooks-contrib | 2026.9 | locally installed; U: mixed Apache/GPL terms by file, inspect exact hooks and exceptions |
| PyYAML | 6.0.5 | locally installed, not selected by the base torch requirements; L: `MIT` |

The build declarations are `setuptools>=77` and `wheel`; the build frontend,
installer, their transitive/vendored dependencies, GitHub Actions and
runner-provided OS packages are not pinned. The workflow uses
`actions/checkout@v4`, `actions/setup-python@v5`,
`actions/upload-artifact@v4` and `actions/download-artifact@v4`; the mutable
major tags and runner packages need their own exact-version and terms review
if redistributed. Build dependencies were separately observed at
`setuptools 84.2.1` and `wheel 0.48.0` in the clean candidate build log, not
invented from D's environment. [wheel metadata](https://pypi.org/pypi/wheel/0.48.0/json);
[setuptools metadata](https://pypi.org/pypi/setuptools/84.2.1/json).

## Candidate artifact contents and notices

The project wheel and sdist contain project Python source, the project
BSD-3-Clause license, and the dependency-notice index. They do not vendor
NumPy, SciPy, Matplotlib, Plotly, PySide6, PyTorch, native runtimes, or their
transitive dependencies. The release manifest excludes the research-data,
examples, results and full documentation directories. The sdist additionally
retains the three project-generated CPU qualification fixtures; it excludes
all other test files. The release artifact verifier checks these contents.

If a distributor later bundles any dependency, they must inventory that exact
artifact and carry its actual required copyright, license, condition,
disclaimer and notice texts. Apache-2.0 may require change notices and
applicable `NOTICE` material; BSD-3-Clause includes non-endorsement. Matplotlib
and bundled fonts, NumPy/SciPy native components, and `fontTools` external
licenses must not be reduced to the root package identifier. Example local
distribution files from the inspected environments include NumPy's
`licenses/`, SciPy's `LICENSE.txt`, Matplotlib's `LICENSE`/font licenses,
fontTools' `LICENSE.external`, and torch's `LICENSE` and `NOTICE`. They are
not copied into these project artifacts because those distributions are not
bundled.

For Qt, the audited 6.12.1 installed metadata declared the LGPL/GPL
alternatives, while the `.dist-info` license-file inventory exposed a
`LicenseRef-Qt-Commercial.txt` entry. Do not infer that this alone supplies
all open-source texts or that a commercial license has been granted. Verify
the exact wheels, their Qt modules, all third-party notices and applicable
license texts. If conveying LGPL components, plan for prominent notices,
complete corresponding source and any modifications, replacement/relinking,
and installation information where applicable; restrictions on reverse
engineering or locked-down distribution need review. The obligations depend
on the precise distribution and chosen license. See [Qt's guidance](https://www.qt.io/development/open-source-lgpl-obligations)
and [Qt for Python notices](https://doc.qt.io/qtforpython-6/licenses.html).
An instruction to install a dependency separately is not the same act as
bundling its wheel; do not assume either arrangement is automatically compliant.

## Source and research assets

The owner confirms project ownership and authority for project-authored
solver, GUI, tests, documentation and generated plots. The BSD-3-Clause
license does not grant rights to separately owned published material.

The checkout contains the Ciulli Figure 13 digitization, experimental-validation
records, NASA/MacLaren reference cases, and a derived result image. Examples include
[`cases/ciulli_2008_figure13_s0_profiles.csv`](../cases/ciulli_2008_figure13_s0_profiles.csv),
[`cases/experimental_validation_candidates.json`](../cases/experimental_validation_candidates.json),
and `cases/maclaren_*` / `cases/nasa_d8317_*`. Mixed Venner examples were
removed from the current tree and preserved privately; they remain reachable
in Git history. The Ciulli Figure 13 rights
assessment is recorded below. It does not clear unrelated Ciulli operating
inputs or paper-derived prose. Redistribution rights for the Venner
digitizations are not established. The NASA/MacLaren case files record
attributed factual inputs and project-derived parameterizations, not
reproduced publication figures; paper-specific prose and comparison tables
remain subject to the review in the audit. These files are excluded from the
wheel and sdist. The repository-wide file-by-file provenance assessment,
including the owner-confirmed MATLAB prototype provenance, source attribution,
generated plots, and remaining manual decisions, is in
[SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md).

### Ciulli Figure 13 rights review (2026-12-21)

**Conclusion:** Figure 13 appears covered by the article-wide CC BY 3.0
license. On the evidence below, the S = 0 digitized profiles and adaptations
may be redistributed without seeking separate permission, provided the CC BY
attribution and change notices accompany them. CC BY 3.0 permits reproduction,
distribution, and adaptations in any medium and does not impose a
noncommercial restriction, subject to its attribution and other terms. This
is an evidence-based clearance assessment, not legal advice or a guarantee
against contrary publisher or third-party evidence.

- **Publication:** E. Ciulli, T. Draexl, and K. Stadler, "Film Thickness
  Analysis for EHL Contacts under Steady-State and Transient Conditions by
  Automatic Digital Image Processing," *Advances in Tribology*, vol. 2008,
  Article 325187, 16 pages (2008), DOI
  [10.1155/2008/325187](https://doi.org/10.1155/2008/325187). The accessible
  article copy identifies Hindawi Publishing Corporation; Crossref currently
  lists Wiley as publisher.
- **License evidence:** the article's first-page notice says (c) 2008 E. Ciulli
  et al. and that the article is distributed under the Creative Commons
  Attribution License. Crossref's record identifies the version-of-record
  license as
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The Figure 13
  caption has no separate credit or exclusion, and the surrounding text
  presents the figure as sample results from the authors' measurements.
- **Access limitation:** Wiley's DOI landing page returned HTTP 403 during
  this review. The license notice and figure caption were checked in an
  accessible full-text copy, and the Crossref metadata was fetched directly;
  no direct publisher-site PDF verification was possible. No separate
  third-party figure exclusion was found in the accessible article copy.
- **Required attribution:** identify the authors, article title, journal,
  DOI/source, and CC BY 3.0 URI; mark the profiles as digitized/adapted and
  describe the sampling/rounding; distinguish project-estimated uncertainties
  from author-supplied measurements; do not imply endorsement. CC BY 3.0
  sections 4(a) and 4(b) require the license URI (or license copy), preservation
  of applicable notices, and reasonable author/title/source and adaptation
  credit. The exact notice is in
  [`cases/ciulli_2008_figure13_s0_profiles.csv.attribution.md`](../cases/ciulli_2008_figure13_s0_profiles.csv.attribution.md).

| Asset and location | Figure 13 relationship | Disposition |
|---|---|---|
| `cases/ciulli_2008_figure13_s0_profiles.csv` and adjacent `.attribution.md` | 21 transverse and 21 longitudinal S = 0 points, with project-estimated uncertainty values. | **Cleared with attribution** in the current tree. The article-derived profile values remain under CC BY 3.0; project-authored uncertainty annotations/additions are under BSD-3-Clause. The notice identifies both scopes and the project changes. |
| `cases/experimental_validation_candidates.json`; `tests/test_experimental_validation_candidates.py`; `docs/EXPERIMENTAL_VALIDATION.md` | Records source metadata, profile summary values, or tests that load/assert the digitized values. | **Cleared with attribution** when distributed with the linked data notice and the attribution in the validation documentation. These project-authored records are not a substitute for the source notice. |
| `examples/analyze_ciulli_donor_grid.py`; `examples/analyze_ciulli_validation_uncertainty.py`; `examples/run_ciulli_constitutive_sensitivity.py`; `examples/ciulli_figure13_attribution.py` | Project-authored analysis consumers and shared attribution metadata writer. The two JSON-report generators embed the attribution; the uncertainty analysis also writes `figure13_attribution.json` beside generated tables and figures. | **Retain as project code.** Generated profile-derived outputs carry the full citation, license URI, adaptation description, and uncertainty provenance in their JSON report or sidecar. |
| `results/ciulli_20261118_donor_65_1025_regional_validation/` and `_v2/`: `figure13_donor_profile_regions.png`, `figure13_profile_residuals.png`, `figure13_profile_predictions.csv`, `figure13_profile_metrics_1025.json`, `profile_region_agreement_1025.csv`, `central_and_minimum_film_comparison.json`, and `uncertainty_summary.json`; `results/ciulli_20261118_donor_65_1025_uncertainty/`: `figure13_donor_profile_comparison.png`, `figure13_profile_predictions.csv`, `figure13_profile_metrics_1025.json`, and `uncertainty_summary.json` | Project-generated comparisons/metrics containing or derived from the digitized profiles. Each of the three local output directories now has `figure13_attribution.json`; the current analysis generator writes this sidecar and embeds the same metadata in its summary. | **Cleared with accompanying metadata when kept together.** The sidecar includes the citation, CC BY 3.0 URI, digitization changes, and an explicit distinction between digitized profile values and project-estimated uncertainty. The results remain ignored/untracked and absent from release artifacts. |
| Tracked `results/ciulli_20261112_hybrid_1025_r20_1536mib_heartbeat_retry3/` summary PNG and metadata | Project solver visualization; it does not overlay or reproduce Figure 13 data. | **Not a Figure 13 derivative.** Its separate case-input provenance is outside this focused clearance. |
| Wheel/sdist and historical Git snapshots | No current files exist in `dist/`; `MANIFEST.in` prunes `cases/`, `examples/`, `docs/`, and `results/`. The tracked profile blob is `b647b892f33a507f0457785b5cd94669b1fed79e`; relevant additions are commits `17cac04fcce4230f85f07437fa6bd54612d63cc5` and `43e7143c375d44950f17473547e18789f29e469a`. | No current package artifact contains the digitization. Historical versions remain in reachable Git history without the current sidecar; no history was rewritten. Keep the current notice available when distributing the repository and do not distribute detached historical CSV snapshots without attribution. |

This finding clears only Figure 13 and its attributed S = 0 digitization.
It does not clear the separate Ciulli case inputs, Venner/ten Napel
digitizations, or paper-specific prose/tables. The complete assessment and
remaining repository-publication blockers are in
[SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md).

### Venner/ten Napel Figures 5–6 (2026-12-21)

**Not cleared for public source distribution.** C. H. Venner and W. E. ten
Napel, “Numerical calculations of the pressure spike in elastohydrodynamic
lubrication,” *Lubrication Science* 2(4), 321–335 (1990),
[doi:10.1002/ls.3010020404](https://doi.org/10.1002/ls.3010020404).
[Crossref](https://api.crossref.org/works/10.1002%2Fls.3010020404)
identifies Wiley as current publisher and links version-of-record publisher
terms; no open reuse license is established. The publisher page and terms
returned HTTP 403. An accessible
[University of Twente copy](https://ris.utwente.nl/ws/files/6559708/Venner90numerical.pdf)
confirms the figure/table context but does not establish a copyright holder
or an article-specific redistribution grant. Access and citation alone
are not permission. This cautious disposition is not an infringement finding.

The Figure 5 digitized arrays, Figure 6/Table 1 reference points and mixed
consumer examples were removed from the current tree and copied into a
private evidence location. Ignored originals and historical commits remain
private and require exclusion or clearance before publication. Mixed
reference-derived documentation tables were removed or summarized without
the data. The project's independently calculated fields are not the
publication's digitization, although files combining both must be reviewed
as a whole.
The [source audit](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md#vennerten-napel-figures-56-rights-and-exclusion-review-2026-12-21)
lists paths, evidence, historical objects, search limitations, and a
non-destructive public-safe snapshot plan. The formerly example-dependent
test modules now exercise existing APIs using synthetic inputs. The linked
publisher terms are not being represented as a license to redistribute.

The three sdist fixtures in
[`tests/fixtures/cpu_release_validation/`](../tests/fixtures/cpu_release_validation/)
are project-generated finite-roller solver outputs seeded from Hertz contact,
not digitized experimental curves. They support a report-only qualification
smoke and are outside the preview's supported solver scope.

Excluding those assets from wheel/sdist does not sanitize the GitHub
repository: its current tracked files and prior commits remain. Before making
the repository public or distributing Git snapshots, either clear the
remaining materials or use an owner-approved repository/history plan that
removes uncleared research content. Ciulli Figure 13 has an attributed,
evidence-based clearance with the documented publisher-PDF limitation;
historical Venner digitizations and paper-specific prose remain open. The
MATLAB prototype and its Python reproduction are not treated as third-party
authorship risks. The removed current-tree examples and their validation
evidence were preserved privately; no Git history was rewritten.

## Selected project license

The owner selected [BSD-3-Clause](https://spdx.org/licenses/BSD-3-Clause.html)
for project-authored material and permitted commercial use. Its standard
source/binary notice, disclaimer, and non-endorsement conditions are in the
included project `LICENSE`. This selection does not relicense dependencies
or research material and does not by itself resolve LGPL/GPL conditions for
Qt if a distributor bundles or conveys Qt components. The project does not
redistribute Qt or PyTorch binaries in the candidate artifacts.

## Current decisions and remaining gates

1. **Project ownership/license:** owner confirmation received; BSD-3-Clause
   selected and added with the supplied copyright holder/year.
2. **Wheel/sdist research assets:** excluded by manifest and verified by the
   candidate artifact checker; retain only the generated qualification
   fixtures.
3. **Public GitHub repository:** blocked until tracked research material and
   reachable history are cleared or removed under an owner-approved plan.
4. **Dependencies:** the candidate package declares external dependencies but
   bundles no third-party dependency binaries. The unpinned resolution differs
   across platforms; any bundled installer, Qt/PyTorch wheel mirror, or binary
   package requires fresh component and license-notice review.
5. **Exact candidate validation:** clean local wheel/sdist installation,
   Windows GUI smoke, numerical smoke, full tests and exact-commit CI remain
   candidate gates; outcomes are recorded in
   [RESEARCH_PREVIEW_0_1_0.md](RESEARCH_PREVIEW_0_1_0.md).
