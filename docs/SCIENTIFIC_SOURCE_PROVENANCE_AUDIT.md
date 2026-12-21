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
   redistribution permission was found. The mixed example files have been
   removed from the current tree but remain in private evidence and reachable
   history. The Ciulli et al. (2008) Figure 13 digitization is separately
   assessed below as covered by CC BY 3.0, with attribution recorded.
2. Paper-specific prose and comparison tables that need side-by-side review
   against the publications. This is a review gap, not a finding of copying.

These sources are already excluded from the wheel and sdist by `MANIFEST.in`.
That exclusion does **not** clear tracked files, GitHub source archives, or
reachable Git history. Public repository/source distribution remains blocked
by the uncleared historical Venner digitizations, paper-specific prose review,
and historical-source review.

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
| `docs/PHYSICS.md`, literature-motivated line-contact section; historical `examples/run_line_ehl_m20_newton_continuation.py` | Venner and ten Napel (1990), Figures 5–6 and Table 1, DOI `10.1002/ls.3010020404`; the prior mixed example compared calculated roots with digitized profiles. | Citation is present; the digitized values have no recorded redistribution license. | **Retain citation and independent numerical summary; mixed historical example removed from current tree and preserved privately.** |
| `docs/PHYSICS.md:2404-2406`; `docs/LIMITED_ENDPOINT.md:825-827` | Literature discussions cite Zhang et al. equation 6, Dickson et al. (2007), Greenwood (2020), Hall (1989), and Jubault et al. (2002). These are scientific discussion/correlation sources, not identified code sources. | Citations are recorded; no source-code license or paper-asset inclusion was found. | **Retain and attribute.** Verify citations against the full bibliography during a scientific-reference pass. |

### 3. Digitized and paper-derived data

| File/location | Known or suspected source and material | License/permission evidence | Recommendation |
|---|---|---|---|
| `cases/ciulli_2008_figure13_s0_profiles.csv` and adjacent `.attribution.md`; `cases/experimental_validation_candidates.json:128`; `tests/test_experimental_validation_candidates.py`; `tests/test_packaging_metadata.py`; `docs/EXPERIMENTAL_VALIDATION.md`; Figure 13 comparison sections in `docs/VALIDATION_REPORT.md` and `docs/ROADMAP.md`; Ciulli analysis scripts and shared metadata writer in `examples/` | 21-point transverse and 21-point longitudinal S=0 film profiles digitized from Ciulli, Draexl, and Stadler (2008), Figure 13, DOI `10.1155/2008/325187`. The CSV contains project-estimated pointwise digitization uncertainty; repository documentation records calibration, rounding, and that the paper did not apply the pressure-dependent refractive-index correction. | The article's first-page notice applies a Creative Commons Attribution License; Crossref records CC BY 3.0 for the version of record. Figure 13's caption has no separate credit/exclusion, and surrounding text presents it as the authors' sample results. The DOI landing page returned 403, so direct publisher-site PDF verification was unavailable. | **Cleared with attribution in the current tree.** The CSV sidecar, candidate JSON, tests, and comparison docs carry or point to the source/license/change notice. No separate permission is indicated by the evidence reviewed. The comparison generators now embed or write full attribution metadata; see generated outputs below. |
| Historical `examples/run_line_ehl_physical_diagnostics.py`; `examples/run_line_ehl_m20_newton_continuation.py`; `examples/analyze_line_ehl_m20_grid_sensitivity.py` | Figure 5 digitized pressure/film arrays; Figure 6 digitized extrema locations and Table 1-reported extrema pressures. These are comparison references, not this project's numerical solution. The consumer scripts embedded or plotted comparisons. | The article's current publisher is Wiley; Crossref links publisher version-of-record terms, not an open license. The exact rights holder and permission to redistribute the digitizations remain unverified. | **Removed from current tree; retained privately and in reachable history.** Public history remains blocked pending clearance or an approved clean-snapshot plan. |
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
  obvious verbatim blocks, but not all full texts were compared.
  **Manual side-by-side review is required** for paper-specific narrative,
  tables transcribed from publications before public source distribution.
  Mixed Venner comparison tables were removed from the current tree. The
  attributed Ciulli profile data may remain in the current source tree under
  CC BY 3.0; retain the adjacent attribution notice.

## Venner/ten Napel Figures 5–6 rights and exclusion review (2026-12-21)

**Disposition: not cleared for public source distribution.** This is a
conservative release decision, not a finding of infringement or a legal
opinion. Digitization can involve factual data and jurisdiction-specific
exceptions; neither an open license nor permission for this particular use
has been established. Citation by itself is not a reuse grant.

### Publication and evidence

- C. H. Venner and W. E. ten Napel, “Numerical calculations of the pressure
  spike in elastohydrodynamic lubrication,” *Lubrication Science* **2**(4),
  321–335 (July 1990), [doi:10.1002/ls.3010020404](https://doi.org/10.1002/ls.3010020404).
  [Crossref's article record](https://api.crossref.org/works/10.1002%2Fls.3010020404)
  identifies Wiley as the current publisher and supplies a version-of-record
  license link to `http://onlinelibrary.wiley.com/termsAndConditions#vor`,
  effective 2006-04-17. This is a publisher-terms reference, not a
  Creative Commons or other verified open redistribution license. The 2006
  date is not the 1990 publication date or evidence of earlier ownership.
- The [University of Twente article PDF](https://ris.utwente.nl/ws/files/6559708/Venner90numerical.pdf)
  was inspected locally. Its Figure 5 caption identifies pressure and film;
  Figure 6 is an outlet pressure detail, and Table 1 reports convergence of
  spike and preceding-minimum pressure. The copy's text extraction did not
  identify a copyright holder or reuse license. Free repository access does
  not authorize redistribution. Wiley's DOI page and linked terms returned
  HTTP 403, so neither the publisher PDF nor the exact publisher terms could
  be checked directly. The copyright holder and any figure-specific exclusions
  or third-party rights are **unknown**, not assumed to be Wiley or the authors.
- [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1002/ls.3010020404)
  lists the publisher location with no license and a separately accessible
  green repository copy. This does not resolve reuse rights. Wiley's
  [permissions guidance](https://authors.aws.wiley.com/author-resources/Journal-Authors/Prepare/permissions-material.html)
  explains how to seek permissions; it is not an article-specific grant.
  Do not substitute the similarly named 1990 ASME paper by Venner, ten Napel,
  **and Bosma**: it has a different DOI and was not the cited source.
- Seek written authorization from the actual rights holder or authorized
  licensing agent covering digitization, adaptation, public source/archives,
  worldwide redistribution, and commercial use. Confirm whether Table 1
  values and adapted comparison plots are covered, any sublicensing or
  attribution conditions, and figure-level third-party rights. Preserve the
  grant. If permission is obtained, use its exact terms; no license or
  copyright notice is invented here.

### Asset inventory and dependency boundaries

The following inventory describes the pre-cleanup state at commit `c67b7a1`;
the current-tree disposition and preserved evidence are recorded immediately
after the table.

| Location | Content and disposition |
| --- | --- |
| `examples/run_line_ehl_physical_diagnostics.py:44-65` | Figure 5 pressure and film arrays and their project-estimated read-off uncertainties; Figure 6 read-off extrema locations; the extrema pressures are recorded as reported Table 1 values. Other functions map operating conditions and run independent calculations. **Exclude the publication-derived constants and their comparisons pending clearance.** |
| `examples/run_line_ehl_m20_newton_continuation.py` | Imports these arrays, uses a digitized central-film estimate in preflight, and emits comparisons and a plot. Computed solver states are project-generated; the mixed reports/plots are not publication-free merely because the numerical curves are original. **Exclude or separate comparison-dependent code in any public snapshot.** |
| `examples/analyze_line_ehl_m20_grid_sensitivity.py` | Imports the arrays and extrema, makes reference error tables and overlays, and mixes reference residuals into some grid metrics. Grid-to-grid numerical differences are distinct from the published points. **Exclude the mixed script or split it and revalidate before publication.** |
| `tests/test_line_ehl_physical_diagnostics.py`; `tests/test_line_ehl_m20_grid_sensitivity.py` | Import the first and third examples respectively; the latter's five tests exercise synthetic grid-analysis inputs rather than the published arrays. `tests/test_packaging_metadata.py` references an example path only to test exclusion. **Adjust dependencies, not numerical gates**, if making a sanitized source tree. |
| `docs/PHYSICS.md`, “Published high-M line-contact benchmark” and “Comparison with digitized Venner-ten Napel profiles”; `docs/ROADMAP.md`, line-contact milestone; `docs/CONTACT_GEOMETRY.md`, line-EHL section | Contain published-derived points, reference-relative errors and/or comparative conclusions alongside independent computed values. **Review and remove or replace publication-derived comparisons in a public snapshot**; preserve project-only results and qualify claims. `docs/RESEARCH_PREVIEW_0_1_0.md`, `docs/V1_RELEASE_READINESS.md`, this audit and the rights inventory identify the citation or risk, not the arrays. Paper-specific prose still requires separate review. |
| Ignored local `results/line_ehl_m20_grid_analysis_corrected*`, `_final`, `_normcheck`, `_pre2049`, `_python313` | `profiles_and_reference.png`, `reference_comparison.csv` and `summary.json` contain publication comparisons; `outlet_detail.png` in `_corrected_v2` overlays them. `grid_metrics.csv` includes reference-relative columns. `grid_differences.png`, grid-to-grid and scalar sensitivity values use project results, but keep mixed directories private until individual files are reviewed. |
| Ignored local accepted `results/line_ehl_m20_newton_{257_finalized,513_refine_v3,1025_refine_v1,2049_refine_v1,4097_refine_v1}` | `diagnostics.png` overlays the digitization, and `summary.json` contains `published_profile_comparison`. `solution.npz` and `profiles.csv` contain computed fields; they are not digitized publication arrays. Preflight, checkpoints, and other metadata can still contain references or assumptions and require individual inspection. Do not copy entire directories into a public release. |
| Other local `results/line_ehl_m20_newton_*`, nested attempts and `results/line_ehl_physics_investigation` | Private run/checkpoint evidence and generated diagnostics. Some reports include benchmark context or comparisons; classify each actual file before reuse. No publication figure image was identified in the checked paths. A broader `results/` text search encountered access-denied directories, so it was not exhaustive. |
| `src/ehl_solver/`, current tracked results and distributions | No `VENNER_FIG*`/`VENNER_SPIKE*` data or comparison-script imports were found in `src/`. Current Git tracks only the separately assessed Ciulli results image/metadata, not line-EHL result images. `MANIFEST.in` prunes `examples/`, `docs/`, `cases/`, and `results/`; this does not sanitize Git. |

**Current-tree cleanup (2026-12-21):** the three mixed example files above
were removed, not modified to load hidden private data. The two
example-dependent test modules now use independently constructed SI
conditions and synthetic pressure profiles against existing solver and
diagnostic APIs; their original paper-dependent tests are preserved privately.
The benchmark-derived tables and narrative in `PHYSICS.md`, `ROADMAP.md` and
`CONTACT_GEOMETRY.md` were removed or replaced with a brief project-result
summary and citation. The original source, tests and affected documentation,
and all 24 local line-EHL result directories, were copied outside this checkout
into a clearly marked private evidence folder. Every copied file was
SHA-256-compared with its source. The ignored originals remain unchanged.
The folder inherits user, administrators and SYSTEM access; it is not a
public deliverable. No publication assets were added to distributions.

The Venner article's accessible PDF was compared with the removed source
descriptions, and the public-facing replacement intentionally avoids the
paper's detailed comparative narrative and tables. The Ciulli Figure 13
caption was checked against the experiment summary; attribution and
digitization changes remain explicit. The Cameron–Gohar and Gohar candidate
summaries were compared with accessible abstracts, not complete articles;
the MacLaren and NASA comparison sections were inspected but not subjected to
a complete sentence-by-sentence comparison with their sources. Those
paper-specific prose and table rights therefore remain an explicit blocker,
not a blanket originality or redistribution clearance.

### Reachable history and safe publication plan

The 399 commit trees reachable from local and remote refs at `c67b7a1` were searched for
Venner/ten Napel identifiers, representative array text, and comparison keys
under `src/`, `examples/`, `tests/`, `docs/`, `cases/`, and `results/`.
The Figure 5 arrays appear by commit
`599f58af2c16897ff37681993b57d9aa05ba8b9d`
(blob `aadf66e2dc62686ee19f868824b955d283489fe4`), reachable from
`develop` and `origin/develop`. Comparison consumers appear in subsequent
commits, including `f618bbe05e20526215a9390174dda1b6b3ff5b09` and
`9c30039b4d46acfa00136d7064dc3cffad8fbad5`. The history's 172 tracked
`results/` paths include other historical result assets; none was named as a
line-EHL/Venner result. Text/name searching cannot establish the provenance
of every binary or uncover every paraphrase. No history has been modified.

| Historical object or metadata | Follow-up |
|---|---|
| The above three mixed examples and their earlier versions, including the cited array blob and consumers. | Exclude the historical objects and their descendant history from any public snapshot unless permission is obtained. Current-tree removal does not remove them from Git. |
| The initial commit `833b7c575f79f3cd2ac5b9b69955b911a72d915f` tracked 8,304 `.venv/` paths; commit `298d3bd8ace3c4d766821bbb43cd6688ce01e520` removed them from the tip. | Exclude the historical environment. Its packages, binaries and licenses need rights review; `.venv/pyvenv.cfg` and `.venv/bin/activate*` may disclose machine-specific paths. |
| 172 distinct historical `results/` file paths, and other past research assets including older Ciulli versions. Result subdirectories include `ciulli_20261112_hybrid_1025_r20_1536mib_heartbeat_retry3`, `content_bound_pivots_20261027`, `lookahead_selection_20261027`, and `recovered_200n_20261027`. | Exclude old results by default and review any exception individually. Current attribution does not automatically document every older object. |
| Commit identities, paths, binaries and other unscanned content. | Independently review for personal, machine-specific, confidential or sensitive content before disclosure. |

Across those commits, a selected text scan of `src/`, `examples/`, `tests/`,
`docs/`, `cases/`, `.github/`, `README.md` and `pyproject.toml` found no paths
matching the chosen AWS-access-key, GitHub-token and private-key-header
patterns. It excluded `.venv/`, binary files, other paths and other credential
formats. A filename scan identified no sensitive-name candidates outside
`.venv/`; inside it, `pip`'s `certifi/cacert.pem` is a CA bundle, not evidence
of a private key. These limited scans do not establish that Git history is
secret-free or safe to publish.

1. Keep this repository and its complete validation evidence private. Obtain
   an article-specific rights decision or written permission first.
2. If clearance cannot be obtained, prepare an **isolated sanitized snapshot**
   from reviewed files without the arrays, comparisons, mixed figures,
   reference-derived tables or unreviewed paper prose. Preserve independent
   solver fields and tests only after checking their individual contents.
   Do not claim that deleting files from the current tip sanitizes history.
3. If the owner later approves a separate public repository, start it from
   the sanitized snapshot **without importing the private Git object graph,
   refs, tags, or old archives**. Review all candidate files, dependencies,
   images, metadata and source archives, and verify reachable public history
   before any publication. Preserve the original private repository unchanged.
   This is a proposed alternative, not authorization to create or publish it.
4. On 2026-12-21 an isolated tracked-source snapshot with `src/ehl_solver`
   and **no `examples/`** passed three focused CPU tests: configuration,
   coupled line-load closure with independent audits, and feature-field
   validation (Python 3.12.9). Removing the example modules without changing
   their dependent tests caused both test modules above to fail collection.
   The current-tree cleanup has since replaced those tests with synthetic
   cases; focused tests now pass without the examples. These checks are not a
   full release qualification and made no changes to solver equations or
   tolerances. The old private repository, refs and results must remain
   intact. Any history rewrite would require separate explicit authorization;
   none is proposed as an action in this task.

Additional checks on 2026-12-21: the two replacement test modules, a
synthetic spike test and packaging metadata tests passed together (14 tests).
A temporary wheel and sdist passed `tests/verify_release_artifacts.py`,
including excluded-directory checks. The full local `pytest -q` run reported
1,188 passed, 1 skipped and 11 warnings without the removed examples.
Unfiltered `ruff check .` reported the pre-existing untracked `.kilo` E501;
Ruff passed with `.kilo` excluded.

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
