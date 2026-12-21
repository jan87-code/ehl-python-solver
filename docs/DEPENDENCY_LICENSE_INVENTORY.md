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

The private checkout contains the Ciulli Figure 13 digitization, digitized
Venner line-contact arrays, experimental-validation records, NASA/MacLaren
reference cases, and a derived result image. Examples include
[`cases/ciulli_2008_figure13_s0_profiles.csv`](../cases/ciulli_2008_figure13_s0_profiles.csv),
[`examples/run_line_ehl_physical_diagnostics.py`](../examples/run_line_ehl_physical_diagnostics.py),
[`cases/experimental_validation_candidates.json`](../cases/experimental_validation_candidates.json),
and `cases/maclaren_*` / `cases/nasa_d8317_*`. The Ciulli article's publisher
record lists CC BY 3.0, but that does not resolve figure-specific exclusions
or all attribution requirements. Redistribution rights for the Venner
digitizations are not established. The NASA/MacLaren case files record
attributed factual inputs and project-derived parameterizations, not
reproduced publication figures; paper-specific prose and comparison tables
remain subject to the review in the audit. These files are excluded from the
wheel and sdist; third-party publication material is not licensed by this
project license. The repository-wide file-by-file provenance assessment,
including the owner-confirmed MATLAB prototype provenance, source attribution,
generated plots, and required manual decisions, is in
[SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md](SCIENTIFIC_SOURCE_PROVENANCE_AUDIT.md).

The three sdist fixtures in
[`tests/fixtures/cpu_release_validation/`](../tests/fixtures/cpu_release_validation/)
are project-generated finite-roller solver outputs seeded from Hertz contact,
not digitized experimental curves. They support a report-only qualification
smoke and are outside the preview's supported solver scope.

Excluding those assets from wheel/sdist does not sanitize the GitHub
repository: its current tracked files and prior commits remain. Before making
the repository public or distributing Git snapshots, either clear the
remaining materials or use an owner-approved repository/history plan that
removes uncleared research content. The current audit identifies the Ciulli
and Venner digitizations and paper-specific prose reviews as open; the MATLAB
prototype and its Python reproduction are not treated as third-party
authorship risks. No files are deleted and no Git history is rewritten by
this candidate task.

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
