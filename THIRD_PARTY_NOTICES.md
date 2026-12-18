# Third-party notices and redistribution review

**Draft inventory; not a complete redistribution notice package.** This
file does not grant rights, select a project license, or establish that any
asset may be published. Before distribution, the responsible distributor must
identify the exact artifacts and include the actual license texts, copyright
notices, disclaimers, source offers and other materials required by their
licenses. Links or summaries alone do not necessarily satisfy those duties.
See [the versioned inventory](docs/DEPENDENCY_LICENSE_INVENTORY.md).

## Installed dependencies

The CPU runtime depends on NumPy, SciPy, Matplotlib and Plotly. Their installed
distributions include independently licensed components, native libraries,
fonts and/or notices. The optional GUI uses Qt for Python
(`PySide6-Essentials` and `shiboken6`); optional GPU execution uses PyTorch.
The project wheel inspected for the earlier preview assessment does not
embed those dependency distributions: package installers obtain them
separately. A bundled installer or mirrored dependency wheel would be a
different distribution and requires a separate component-level review.

The audited versions, license metadata, local notice locations and unresolved
questions are listed in [the inventory](docs/DEPENDENCY_LICENSE_INVENTORY.md).
In particular:

* Preserve applicable MIT and BSD copyright, permission/conditions and
  disclaimer notices; BSD-3-Clause also restricts endorsement.
* For Apache-2.0 components, review license, change-notice and any applicable
  `NOTICE` requirements. Check each component, not just its parent package.
* NumPy, SciPy, Matplotlib, fontTools, Qt and PyTorch include or may package
  components with their own terms. Retain the actual distributed packages'
  license and notice files rather than treating a top-level SPDX identifier
  as exhaustive.
* Qt for Python's installed package metadata declares
  `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`. The relevant components,
  licensing route, complete corresponding source, notices, modifications,
  replaceability/relinking and any installation-information obligations must
  be checked for the actual distribution. Some Qt components are GPL-only or
  separately licensed. See [Qt's LGPL obligations](https://www.qt.io/development/open-source-lgpl-obligations)
  and [Qt for Python's third-party licenses](https://doc.qt.io/qtforpython-6/licenses.html).
* The locally installed CUDA PyTorch build reports `BSD-3-Clause` for its
  top-level project, but its `LICENSE` and `NOTICE` contain additional
  material. Identify the exact PyTorch, CUDA, NVIDIA and native components
  being redistributed and their separate permissions and notices.

## Published research and derived data

The tracked checkout contains published-reference descriptions, parameters
and derived data; a citation does not itself grant redistribution rights.
Notable items requiring review include:

* [`cases/ciulli_2008_figure13_s0_profiles.csv`](cases/ciulli_2008_figure13_s0_profiles.csv):
  locally digitized and rounded profiles derived from Figure 13 of E. Ciulli,
  T. Draexl and K. Stadler, *Advances in Tribology* (2008), article 325187,
  [doi:10.1155/2008/325187](https://doi.org/10.1155/2008/325187).
  Crossref records [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
  for the version of record; verify its applicability to the specific figure,
  any third-party material, attribution and change description before release.
  The local file contains digitized values, not the authors' original dataset.
* [`examples/run_line_ehl_physical_diagnostics.py`](examples/run_line_ehl_physical_diagnostics.py):
  digitized Figure 5 profiles and Figure 6/Table 1 reference values from
  Venner, ten Napel and Bosma (1990), *Advanced Multilevel Solution of the
  EHL Line Contact Problem*, [doi:10.1115/1.2920277](https://doi.org/10.1115/1.2920277).
  Applicable redistribution terms and any necessary permission remain
  unverified. Derived comparisons and documentation also reference them.
* [`cases/experimental_validation_candidates.json`](cases/experimental_validation_candidates.json)
  records experimental conditions and observations from Cameron and Gohar
  (1966), Gohar (1971), and Ciulli et al. (2008). Other cases and documents
  contain literature-derived inputs, correlations and reference values,
  including MacLaren and NASA reports. Their factual content, any expressive
  selections, source terms and required attributions need individual review.
* The tracked result image and metadata, and the three packaged numerical
  fixtures, appear to be project-generated outputs; generation provenance is
  not proof of ownership or permission for inputs, fonts or other elements.
  Review their lineage and rights before publication.

The examples, cases, full documentation and tracked result image are not
included in the inspected wheel or sdist, but are included in the tracked
checkout and may appear in GitHub-generated source archives. The sdist does
include the three numerical fixtures. Do not equate absence from the wheel
with absence from a public repository.
