# Proposed licensing and redistribution inventory

**Status: incomplete rights clearance; not legal advice.** Snapshot taken
2026-12-18 from the private `develop` checkout at `8c66d68` and two Windows
11 x64 / CPython 3.12.9 environments: the existing local GUI evaluation
environment (E) and the project development environment (D). Versions are
installed distributions, not locked requirements or a promise about later
installs. This is a package-level inventory for those snapshots, not a complete
component-level SBOM for arbitrary platforms or future resolutions.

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
| matplotlib | 3.11.2 | 3.11.2 | U: Matplotlib's PSF-based license agreement; its legacy classifier is not a verified exact SPDX identifier; bundled DejaVu/STIX fonts have separate notices |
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

`ehl-solver` 0.1.0 itself has **no declared project license** in the inspected
metadata. Ownership of the code, documentation and outputs is not established
by their presence in the checkout.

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

The build declarations are `setuptools>=69` and `wheel`; the build frontend,
installer, their transitive/vendored dependencies, GitHub Actions and
runner-provided OS packages are not pinned. The workflow uses
`actions/checkout@v4`, `actions/setup-python@v5`,
`actions/upload-artifact@v4` and `actions/download-artifact@v4`; the mutable
major tags and runner packages need their own exact-version and terms review
if redistributed. Build dependencies were separately observed at
`setuptools 84.2.1` and `wheel 0.48.0` in the clean candidate build log, not
invented from D's environment. [wheel metadata](https://pypi.org/pypi/wheel/0.48.0/json);
[setuptools metadata](https://pypi.org/pypi/setuptools/84.2.1/json).

## Notices and distribution mode

For each exact distributed artifact, retain applicable copyright, license,
conditions, disclaimers and component notices. Apache-2.0 may require change
notices and propagation of applicable `NOTICE` material; BSD-3-Clause
includes a non-endorsement condition. Matplotlib's agreement and its
font licenses must not be reduced to the package classifier. Consult the
actual installed distributions' `.dist-info` license/notice files, including
NumPy's `licenses/`, SciPy's `LICENSE.txt`, Matplotlib's `LICENSE` and font
licenses, fontTools' `LICENSE.external`, and torch's `LICENSE` and `NOTICE`.
Those files are not reproduced here and this inventory is **not** a substitute
for their required distribution.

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

* Project solver, GUI, tests, documentation and generated figures are
  **apparently project-authored**, not verified solely owned. Review
  employment, contributor, AI-assisted and prior MATLAB-source rights and
  grants before any public release. The prior MATLAB project is described in
  [MATLAB_LESSONS.md](MATLAB_LESSONS.md); no grant is inferred.
* [Ciulli Figure 13 digitization](../cases/ciulli_2008_figure13_s0_profiles.csv)
  is locally derived from [Ciulli et al. (2008)](https://doi.org/10.1155/2008/325187).
  [Crossref's publisher metadata](https://api.crossref.org/works/10.1155/2008/325187)
  records CC BY 3.0 for the version of record. Verify whether the specific
  figure has separate rights, document modifications and attribution, and
  preserve applicable terms. The CSV and derived figures are in the checkout,
  not the inspected Python distributions.
* [The line-contact diagnostic example](../examples/run_line_ehl_physical_diagnostics.py)
  embeds digitized Venner, ten Napel and Bosma Figure 5/6 data and Table 1
  values. [ASME's article record](https://doi.org/10.1115/1.2920277) identifies
  the source; the applicable reproduction/adaptation rights are unresolved.
  Derived analyses also cite or use these values.
* [Experimental records](../cases/experimental_validation_candidates.json)
  contain paper-derived [Cameron and Gohar (1966)](https://doi.org/10.1098/rspa.1966.0112),
  Gohar (1971), and Ciulli observations and conditions. The tracked
  `cases/maclaren_*` and `cases/nasa_d8317_*` files and associated docs/tests
  contain input selections or table references from
  [MacLaren and Kadiric (2024)](https://doi.org/10.1007/s11249-024-01894-w)
  and [Hamrock and Dowson, NASA TN D-8317](https://ntrs.nasa.gov/citations/19770004457).
  Citation or NASA provenance is not automatically permission; review
  protected expression, selection and any applicable data rights or terms
  individually.
* The tracked result PNG/metadata and
  [`tests/fixtures/cpu_release_validation/`](../tests/fixtures/cpu_release_validation/)
  appear to be generated numerical outputs. The fixture report identifies
  execution commit `d1735e5` and a seed lineage; this establishes recorded
  provenance, not ownership or permission for all inputs and materials.
  The PNG and examples/cases are outside the inspected wheel/sdist, but the
  three fixtures are in the sdist and all tracked files may appear in a
  GitHub-generated source archive.
* Bibliographic references and formulas in
  [film_correlations.py](../src/ehl_solver/film_correlations.py) and
  [constitutive.py](../src/ehl_solver/constitutive.py), plus documentation
  prose, examples, charts and any copied snippets, require source-level
  attribution and originality/rights review. An implementation of an
  equation is not by itself proof that every associated text or table is
  original or that no other rights apply.

This is a risk inventory, not an assertion that the identified uses infringe.
File-by-file authorship and third-party material review remains open.

## MIT versus BSD-3-Clause for project-authored material

Subject to the rights holder's authority and legal review, either
[MIT](https://spdx.org/licenses/MIT.html) or
[BSD-3-Clause](https://spdx.org/licenses/BSD-3-Clause.html) is generally
compatible with using separately licensed permissive dependencies and can be
used for project-authored code alongside LGPL libraries when the applicable
LGPL conditions are met. BSD-3-Clause adds a non-endorsement condition; both
require preservation of their respective notices and disclaimers. Neither
license overrides third-party component terms, supplies missing ownership
grants, clears research assets, or eliminates LGPL/Qt and bundled binary
obligations. GPL-only Qt modules or a combined distribution may impose
additional conditions; commercial Qt is a separate licensing route.
Neither option is selected by this document.

## Decisions and release blockers

1. Establish who owns or can license every project contribution, generated
   fixture, documentation asset and relevant prior work; obtain contributor,
   employer or other rights-holder grants as applicable.
2. Select project license terms and scope, and identify any separately
   licensed assets. Do **not** publish or add a project license until
   authorized by the rights holder.
3. Determine whether the public GitHub checkout, GitHub-generated archives,
   PyPI wheel/sdist, optional GUI dependencies, GPU binaries or a packaged
   desktop installer will be conveyed. Their component and notice duties
   differ.
4. Resolve Ciulli attribution/figure applicability; obtain permission or
   remove/replace Venner digitizations and review other reference data,
   tables, prose and images where rights cannot be established.
5. Inventory exact release-resolved transitive and native components on each
   distributed platform; review the actual PySide6/Qt and PyTorch/CUDA
   artifacts, license texts, notices, source delivery and replaceability.
6. Prepare a complete artifact-specific notice/source bundle, obtain legal
   and rights-holder approval as appropriate, and rerun release gates for the
   final commit. This draft and the current unpinned snapshots do not clear
   those gates.
