# Third-party dependency notices

## Project license

The EHL Solver project code in this distribution is licensed under the
[BSD 3-Clause License](LICENSE), copyright (c) 2026 Jan Hendrik Kehl. That
license applies to project-authored material only. It does not relicense
dependencies, research publications, or files excluded from this distribution.

## Dependencies resolved separately

This wheel and source distribution do **not** vendor dependency wheels,
third-party source trees, Qt binaries, PyTorch/CUDA binaries, or the
development/test tools. Package installers resolve dependencies described in
`pyproject.toml` from their package sources. Their notices and license terms
remain with their respective distributions; this file is not a substitute
for those files.

| Dependency | Use in this project | License identification and upstream license information |
| --- | --- | --- |
| NumPy | Required CPU runtime | The audited Windows distributions declare `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`; the selected distribution's own license files cover components. [NumPy licensing](https://numpy.org/doc/stable/license.html) |
| SciPy | Required CPU runtime | BSD-3-Clause core metadata/classification; the distribution's `LICENSE.txt` covers bundled components. [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| Matplotlib | Required plotting runtime | Matplotlib License Agreement, based on the PSF license; fonts and bundled components carry separate terms. Retain the actual distribution notices. [Matplotlib license](https://matplotlib.org/stable/project/license.html) |
| Plotly | Required interactive plotting runtime | MIT. [Plotly license](https://github.com/plotly/plotly.py/blob/master/LICENSE.txt) |
| PySide6-Essentials / shiboken6 | Optional Windows GUI runtime, installed separately via the `gui` extra | The audited distribution metadata states `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`; Qt and Qt for Python contain separately licensed components. Review the exact installed packages and applicable obligations. [Qt LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations); [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html) |
| PyTorch | Optional, unsupported GPU experiment via the `gpu` extra; not part of the CPU preview | Top-level distribution metadata in the audited CUDA build reports BSD-3-Clause, with additional `LICENSE` and `NOTICE` content and possible CUDA/NVIDIA terms. This project distribution does not bundle it. [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |

The `dev` extra names pytest and Ruff (both MIT-licensed in the audited
versions) for project development and tests. They and their own dependencies
are also installed separately and are not part of the supported runtime.

These are identification and source pointers, not a complete SPDX bill of
materials for all platforms or future resolver outcomes. The dependency
requirements are minimum-version ranges, not a lockfile; package versions and
transitive/native component sets can differ by platform. Where a user or
downstream distributor separately redistributes one of these dependencies,
they must retain that exact distribution's license texts, copyright notices,
conditions, disclaimers, `NOTICE` material, and any other required
corresponding-source or replacement information. BSD-3-Clause's
non-endorsement condition applies to its own covered material.

## Excluded research and development material

The release wheel and source distribution exclude the repository's `cases/`,
`examples/`, `docs/`, and `results/` trees. This excludes the Ciulli Figure 13
digitization, Venner line-contact digitized arrays, paper-derived candidate
tables/cases, plots, and associated development documentation from these
artifacts. They remain in the private development checkout as evidence and
are not licensed for redistribution by this notice.

The source distribution retains only the three small CPU release qualification
fixtures under `tests/fixtures/cpu_release_validation/`. They are generated
numerical qualification artifacts, not copies of published experimental
figures or datasets; their provenance and scope are described in the included
fixture report. Development tests and other test files are excluded.

The public-repository source tree and its Git history are not the Python
wheel/sdist. Before making the GitHub repository or source archives public,
review the remaining tracked research material and historical commits for
rights, privacy, and redistribution. No history cleanup is performed as part
of this package-candidate task.
