# Scientific-source provenance and copyright audit

**Review basis:** tracked `develop` revision `f34c124`; 396 tracked files,
supplemented by the project owner's provenance confirmation on 2026-12-21.
This is a repository evidence review, not legal advice or a guarantee that
every expression is independently authored. The original research papers and
the MATLAB source/checkpoint discussed below are not tracked in this
repository, so paper-text similarity could not be checked against the
originals.

## Summary and disposition

The project owner confirms that the original MATLAB EHL prototype was
developed privately by Jan Hendrik Kehl with Microsoft Copilot. It was not
obtained from another researcher, university, publication, or third-party
software repository. The owner also confirmed project ownership and selected
BSD-3-Clause. Accordingly, the MATLAB prototype and the Python reproduction
are classified as original project-developed material, not material of
unknown third-party authorship. This owner confirmation does not grant rights
to separately published figures, data, or prose.

The review found no vendored third-party EHL solver tree, paper PDF, scan of a
publication figure, or original MATLAB source in tracked files. No obvious
verbatim publication passages or copied source headers were found in the
tracked-code search. This is not a similarity scan and does not establish that
all paper-specific prose is independently phrased.

The remaining publication-related clearance work concerns:

1. Digitized data from Venner and ten Napel (1990) Figures 5–6. No
   redistribution permission was found. The Ciulli et al. (2008) Figure 13
   digitization is separately assessed below as covered by CC BY 3.0, with
   attribution recorded in the current tree.
2. Paper-specific prose and comparison tables that need side-by-side review
   against the publications. This is a review gap, not a finding of copying.

These sources are already excluded from the wheel and sdist by `MANIFEST.in`.
That exclusion does **not** clear tracked files, GitHub source archives, or
reachable Git history. Public repository/source distribution remains blocked
by the uncleared Venner digitizations, paper-specific prose review, and
historical-source review.

## Audit scope and evidence limits

The review covered tracked Python source, examples, tests, documentation,
cases, results, license/packaging files, and tracked binary extensions. The
owner's confirmation resolves the MATLAB prototype's project provenance;
the original MATLAB source/checkpoint are not tracked. The tracked
research/binary files found were:

- `cases/ciulli_2008_figure13_s0_profiles.csv`: paper-figure digitization.
- `results/ciulli_20261112_hybrid_1025_r20_1536mib_heartbeat_retry3/ciulli_15n_donor_15N_1025x1025_donor-flux_ACCEPTED_summary.png`:
  project-generated solver visualization.
- `tests/fixtures/cpu_release_validation/accepted_checkpoint_000.npz` and
  `accepted_state.npz`: project-generated numerical qualification states.

No PDF, MAT file, article scan, or original publisher figure is tracked.
The source-specific MATLAB originals are described by name and hash in
`docs/MATLAB_REFERENCE.md`, but the originals themselves are absent. The
generated PNG was inspected: it plots the solver's pressure and film fields,
an analytical dry-Hertz reference, and model diagnostics; it is not a
reproduction of the paper figure or an overlay of the digitized Ciulli data.
The NPZ fixtures are solver outputs, not publication datasets.

This review uses source declarations, owner confirmation, citations,
repository search, file inventory and documentation context. It did not use
an external code/text similarity database or compare every paragraph against
full publication text. The MATLAB source's authorship and project provenance
are owner-confirmed; the remaining uncertainty is whether any expression
from separately published sources appears in project material, not whether
the MATLAB prototype came from an unknown third party. Absence of a repository
license notice is not evidence that a work is infringing; equally, a citation
alone is not permission to redistribute protected expression or a digitized
dataset.

The worktree also contains untracked development material: `.kilo/`, three
case JSON files, `ehl-run.spec`, and `tests/test_reference_15n_donor_case.py`.
These were not modified or staged. The Jupyter-notebook skill under `.kilo/`
contains a Kilo-Org MIT license, but the untracked tree is not part of this
audit's tracked-source clearance and must not be added to a public
distribution without separate review.

## Findings

### 1. Code and implementations related to external EHL solvers

| File/location | Known or suspected source and material | License/permission evidence | Recommendation |
|---|---|---|---|
| `examples/audit_matlab_checkpoint.py:1`; `examples/reproduce_matlab_newton.py:1`; `examples/verify_matlab_reproduction.py:1`; `examples/investigate_matlab_globalization.py:1`; `examples/matlab_merit_direction.py:1`; `examples/compare_conservative_50n.py:1` | Project-developed Python implementations and diagnostics for the project's original MATLAB EHL prototype. They preserve selected source algorithm behavior, including viscosity caps, pressure projection, finite-difference Jacobian, and active-set/Schur/LM choices, while documenting differences from production JFO. | Owner confirms the MATLAB prototype was privately developed by Jan Hendrik Kehl with Microsoft Copilot, not obtained from an external researcher, institution, publication, or repository. Project ownership is covered by the BSD-3-Clause project license. | **Retain as original project-developed material.** Continue normal attribution for the underlying scientific equations; no evidence of copied third-party solver code was identified in this review. |
| `tests/test_matlab_checkpoint_audit.py`; `tests/test_matlab_newton_reproduction.py` | Project tests for the owner-developed evaluator and Python reproduction; the original MATLAB source is not embedded in these tests. | Same owner-confirmed project provenance and project license. | **Retain** as project-developed tests. |
| `docs/MATLAB_REFERENCE.md`, `docs/MATLAB_LESSONS.md`, `docs/MATLAB_GLOBALIZATION.md`, and MATLAB-related sections in `docs/ROADMAP.md`, `docs/PHYSICS.md`, `docs/DONOR_TRANSPORT.md`, `docs/HAMROCK_DOWSON_VALIDATION.md`, and `docs/PROTOTYPE.md` | Project-authored descriptions of the prototype, its equations, measured checkpoint values, and comparisons. | Owner confirms project origin for the MATLAB prototype. Separately published equations and research materials remain subject to the literature/data findings below. | **Retain the project provenance and technical history.** The open side-by-side prose review applies to publication-derived passages and tables, not to unknown MATLAB authorship. |
| `src/ehl_solver/` | No specific external EHL solver source or copied code header was identified in the inspected project source. Solver modules implement the project's own NumPy/SciPy/PyTorch operators and equations. | Owner confirms project authorship; no third-party solver license was identified in the repository. The search is not a code-similarity proof. | **Retain**, with literature attribution for mathematical methods as listed below. |

The MATLAB-related files are in `examples/` and `tests/`, excluded from the
candidate wheel/sdist. They are classified as project-developed; the open
public-source clearance items concern the publication-derived data and prose
listed below, not MATLAB ownership.

### 2. Literature-derived equations and algorithms

Mathematical methods and equations are distinct from source-code expression.
The citations below support attribution; they do not indicate that a solver
implementation was copied.

| File/location | Known or suspected source and material | License/permission evidence | Recommendation |
|---|---|---|---|
| `src/ehl_solver/constitutive.py:1-4`; `docs/CONSTITUTIVE.md:9-28` | Roelands viscosity and Dowson–Higginson density formulations, cited to NASA RP-1255 (1991), equations 4-10 and 4-19; NASA TN D-8049 is also used to document reference-viscosity units. | Equations and reported constants are cited; no third-party source code or scanned table is included. | **Retain and attribute.** Keep assumptions and source-specific unit corrections explicit. |
| `src/ehl_solver/film_correlations.py:1-4`; `docs/HAMROCK_DOWSON_VALIDATION.md:24-27` | Hamrock–Dowson point-contact film correlations; J. Lubr. Technol. (1977), DOI `10.1115/1.3453074`, and NASA TP-1342 (1978). The line-film proximity correlation is attributed in docs to Marian et al. (2020), DOI `10.3390/lubricants8100095`. | Published equations/correlations are referenced; no article figure or code is included here. | **Retain and attribute.** Clearly label correlations as comparisons/estimates, not exact solver roots. |
| `src/ehl_solver/hertz.py:50-56`; `docs/CONTACT_GEOMETRY.md:1783` | Elliptical Hertz axes/approach use relations attributed to Hokada et al., arXiv `2508.06967`, equations 5, 8, and 11. Circular and line Hertz solutions are analytical contact mechanics. | A bibliographic citation exists; no source code is referenced or bundled. The preprint's reuse terms were not independently checked. | **Retain and attribute.** Keep the implementation and near-circular series documented as project code. |
| `src/ehl_solver/reynolds.py`, `src/ehl_solver/cavitation.py`, `src/ehl_solver/line_cavitation.py`, `src/ehl_solver/line_contact.py`, and `src/ehl_solver/convolution.py` | Discrete Reynolds flow, JFO/Elrod–Adams mass-conserving cavitation, finite-volume fluxes, and cell-integrated half-space elasticity. The code names the JFO/Elrod–Adams formulation, but the inspected module docstrings do not provide a complete primary-source bibliography for every discretization and kernel choice. | No external implementation or copied code was identified; exact literature provenance of every discretization choice remains incomplete. | **Retain; add/verify scholarly citations.** Record original model sources and distinguish the project's specific discrete operators from standard equations. |
| `docs/PHYSICS.md:1369-1370, 1502`; `examples/run_line_ehl_m20_newton_continuation.py` | Published Venner and ten Napel (1990), Figures 5–6 and Table 1, DOI `10.1002/ls.3010020404`; includes a fixed-input numerical benchmark and comparison with digitized profiles. | Citation is present; the digitized values have no recorded redistribution license. See the data finding below. | **Retain method attribution; exclude/review the embedded data and dependent comparisons.** |
| `docs/PHYSICS.md:2404-2406`; `docs/LIMITED_ENDPOINT.md:825-827` | Literature discussions cite Zhang et al. equation 6, Dickson et al. (2007), Greenwood (2020), Hall (1989), and Jubault et al. (2002). These are scientific discussion/correlation sources, not identified code sources. | Citations are recorded; no source-code license or paper-asset inclusion was found. | **Retain and attribute.** Verify citations against the full bibliography during a scientific-reference pass. |

### 3. Digitized and paper-derived data

| File/location | Known or suspected source and material | License/permission evidence | Recommendation |
|---|---|---|---|
| `cases/ciulli_2008_figure13_s0_profiles.csv` and adjacent `.attribution.md`; `cases/experimental_validation_candidates.json:128`; `tests/test_experimental_validation_candidates.py`; `tests/test_packaging_metadata.py`; `docs/EXPERIMENTAL_VALIDATION.md`; Figure 13 comparison sections in `docs/VALIDATION_REPORT.md` and `docs/ROADMAP.md`; Ciulli analysis scripts and shared metadata writer in `examples/` | 21-point transverse and 21-point longitudinal S=0 film profiles digitized from Ciulli, Draexl, and Stadler (2008), Figure 13, DOI `10.1155/2008/325187`. The CSV contains project-estimated pointwise digitization uncertainty; repository documentation records calibration, rounding, and that the paper did not apply the pressure-dependent refractive-index correction. | The article's first-page notice applies a Creative Commons Attribution License; Crossref records CC BY 3.0 for the version of record. Figure 13's caption has no separate credit/exclusion, and surrounding text presents it as the authors' sample results. The DOI landing page returned 403, so direct publisher-site PDF verification was unavailable. | **Cleared with attribution in the current tree.** The CSV sidecar, candidate JSON, tests, and comparison docs carry or point to the source/license/change notice. No separate permission is indicated by the evidence reviewed. The comparison generators now embed or write full attribution metadata; see generated outputs below. |
| `examples/run_line_ehl_physical_diagnostics.py:44-66, 276-299, 502-517`; `examples/analyze_line_ehl_m20_grid_sensitivity.py:505-549, 612` | Arrays `VENNER_FIG5_X`, `VENNER_FIG5_PRESSURE`, `VENNER_FIG5_FILM_X`, and `VENNER_FIG5_FILM`, plus Figure 6 spike measurements, digitized from Venner and ten Napel (1990), Figures 5–6 and Table 1. The arrays drive comparison plots and error tables. | Citation and estimated digitization uncertainty are documented; no open license or permission is recorded. | **Exclude pending permission/rights confirmation.** Do not redistribute the arrays, derivative tables, or plots until cleared. |
| `cases/experimental_validation_candidates.json`; `cases/ciulli_15n_donor.json`; `cases/nasa_d8317_table1_k1_probe*.json`; `cases/maclaren_pao4_20c_1p2_probe*.json` | Curated bibliographic records, reported experimental/model inputs, and project-derived SI parameterizations from Cameron–Gohar (1966), Gohar (1971), Ciulli et al. (2008), NASA TN D-8317/D-8166, and MacLaren and Kadiric (2024). These files do not contain article scans; the NASA case is explicitly a parameterized numerical-table probe, and the MacLaren case records conditional assumptions rather than digitized Figure 7 data. | Sources are cited in the associated docs. No blanket redistribution permission is recorded. Most values are factual operating/table data, but the selection/compilation and any figure-derived points require source-specific review. | **Retain with precise attribution after review.** Preserve the distinction between reported facts, inferred/rounded values, and project assumptions; exclude any plot-derived series without a rights basis. |
| `cases/ciulli_15n_donor.json`; `cases/ciulli_20261112_device_preconditioner_diagnostics.json`; `cases/ciulli_20261112_device_preconditioner_root_cause_v2.json`; `cases/ciulli_513_donor_run_metadata.json`; `cases/ciulli_513_seed_sensitivity_summary.json`; `cases/ciulli_core_ridge_diagnostic_summary.json`; `cases/ciulli_jfo_device_operator_summary.json`; `cases/ciulli_outlet_device_diagnostic_summary.json`; local untracked `cases/ciulli_20261112_device_preconditioner_root_cause.json` | Ciulli operating-point inputs and project-generated run metadata, seed sensitivity, numerical audits, and solver diagnostics. These names do not indicate that the content was extracted from Figure 13; the Figure 13-dependent data path is listed separately above. | The cases/diagnostics are separate from the digitized Figure 13 series. Inputs and paper-specific context still need their own source review; numerical state and diagnostic outputs are project generated. The untracked file is pre-existing and was not changed. | **Not Figure 13 derivatives.** Retain as private/project evidence; assess other reported inputs and provenance independently before public distribution. |
| Other tracked `examples/*ciulli*.py` and `tests/test_ciulli_*.py` files not named above | Project-authored solver runners, device/elasticity/JFO benchmarks, outlet/grid diagnostics, and tests. The exact CSV readers are the three analysis scripts listed in the Figure 13 row; other Ciulli-named files concern operating-point or numerical studies. | No external source code was identified; papers and case operating inputs are separately cited in the associated docs. | **Retain as project code**, subject to separate provenance review of any paper-derived constants/data; not Figure 13 data unless a direct profile consumer is identified. |

### 4. Figures, generated results, and documentation prose

- The one tracked PNG listed in the scope section is a project-generated
  pressure/film visualization. It contains no publisher artwork and does not
  overlay digitized Ciulli measurements. **Retain as generated project output**;
  it remains excluded from the wheel/sdist with `results/`.
- The working tree contains Figure 13 comparison outputs under
  `results/ciulli_20261118_donor_65_1025_regional_validation/`,
  `results/ciulli_20261118_donor_65_1025_regional_validation_v2/`, and
  `results/ciulli_20261118_donor_65_1025_uncertainty/`. The profile PNGs,
  prediction/metrics CSV and JSON files, region-agreement table, central/minimum
  comparison, and uncertainty summary are project-generated adaptations or
  analyses of the digitized profiles. They are ignored/untracked and absent
  from current distribution artifacts. Each directory now contains a
  `figure13_attribution.json` sidecar, and the analysis generator writes this
  metadata for future outputs. **Redistribute the plots/tables with their
  sidecar**, which identifies the CC BY 3.0 source, digitization changes, and
  project-generated uncertainty estimates.
- Other `results/ciulli_*` folders in the checkout are solver runs,
  checkpoints, or project numerical diagnostics. The one Git-tracked Ciulli
  summary PNG and its metadata are listed above and are not Figure 13
  comparisons. No other tracked Ciulli result image or Figure 13 output was
  found; the exact comparison assets above are ignored/untracked.
- The two tracked NPZ qualification fixtures are generated solver states,
  seeded from a Hertz initializer and used for report-only audit tests.
  **Retain as project-generated fixtures**; the existing sdist manifest includes
  only these qualification fixtures.
- No original publication figure or PDF is bundled. The measured values and
  input conditions in `docs/EXPERIMENTAL_VALIDATION.md`,
  `docs/PHYSICS.md`, `docs/VALIDATION_REPORT.md`, `docs/CONTACT_GEOMETRY.md`,
  `docs/CONSTITUTIVE.md`, and `docs/ROADMAP.md` are presented as attributed
  summaries, assumptions, or project-computed comparisons. The review found no
  obvious verbatim blocks, but full-text source copies were unavailable.
  **Manual side-by-side review is required** for paper-specific narrative,
  tables transcribed from publications, and result tables derived from the
  uncleared Venner digitizations before public source distribution. The
  attributed Ciulli profile data may remain in the current source tree under
  CC BY 3.0; retain the adjacent attribution notice.

## Unresolved manual decisions and release actions

1. **Ciulli Figure 13 rights:** the article-wide CC BY 3.0 license appears to
   cover Figure 13; the adjacent CSV notice and the attribution in
   `docs/EXPERIMENTAL_VALIDATION.md` record the source and changes. Preserve
   them with the data. Generated comparison outputs now have adjacent
   attribution JSON; keep it with each delivered set. Historical commits were
   not rewritten; do not distribute detached historical CSV snapshots without
   attribution.
2. **Venner Figure 5/6 rights:** identify a redistribution license or obtain
   permission for the digitized arrays and their derived comparison outputs;
   otherwise exclude them from public source/history.
3. **Paper-derived prose and tables:** compare the identified documentation
   sections against the original papers for close paraphrase or reproduction.
   Rewrite/quote/attribute as appropriate; this audit did not establish
   sentence-level originality.
4. **Public Git source/history:** re-audit the exact public candidate tree and
   reachable history after the above decisions. Current `MANIFEST.in` excludes
   `cases/`, `examples/`, `docs/`, and `results/` from wheel/sdist, but source
   control distribution is not cleared by that packaging rule.
5. **Untracked development files:** keep the listed `.kilo/` and user-worktree
   files unstaged. Review authorship and source provenance separately before
   any future addition to tracked or public files.

No solver equations, numerical acceptance gates, baselines, or scientific
results were changed as part of this audit.
