"""Attribution metadata for digitized Ciulli Figure 13 comparisons."""

import json
from pathlib import Path


def figure13_attribution_metadata():
    return {
        "source": {
            "authors": ["E. Ciulli", "T. Draexl", "K. Stadler"],
            "title": (
                "Film Thickness Analysis for EHL Contacts under Steady-State "
                "and Transient Conditions by Automatic Digital Image Processing"
            ),
            "journal": "Advances in Tribology",
            "volume": "2008",
            "article_number": "325187",
            "year": 2008,
            "figure": 13,
            "doi": "https://doi.org/10.1155/2008/325187",
            "copyright": "Copyright (c) 2008 E. Ciulli et al.",
        },
        "source_license": {
            "name": "Creative Commons Attribution 3.0 Unported (CC BY 3.0)",
            "uri": "https://creativecommons.org/licenses/by/3.0/",
        },
        "license_verification_limit": (
            "Wiley's DOI landing page returned HTTP 403. The article notice and "
            "Figure 13 caption were checked in an accessible full-text copy; "
            "direct publisher-PDF verification was unavailable."
        ),
        "attribution_text": (
            'Digitized from Figure 13 in E. Ciulli, T. Draexl, and K. Stadler, '
            '"Film Thickness Analysis for EHL Contacts under Steady-State and '
            'Transient Conditions by Automatic Digital Image Processing," '
            "Advances in Tribology, volume 2008, Article 325187 (2008), "
            "https://doi.org/10.1155/2008/325187. Copyright (c) 2008 "
            "E. Ciulli et al.; licensed under CC BY 3.0, "
            "https://creativecommons.org/licenses/by/3.0/. The S=0 profiles "
            "were digitized, sampled, rounded, and compared with project "
            "results; the original figure image is not reproduced."
        ),
        "modifications": [
            "The S=0 longitudinal and transverse traces were read from Figure 13.",
            "Axes were calibrated from labeled ticks; profiles were sampled every "
            "10 micrometers and rounded to 0.01 micrometer.",
            "Comparison curves, residuals, and metrics are project-generated.",
        ],
        "measurement_distinction": {
            "profile_values": (
                "Digitized plot read-offs, not raw author-supplied measurement "
                "points."
            ),
            "digitization_uncertainty": (
                "Project-estimated per-point read-off uncertainty; not supplied "
                "by the article's authors and not a statistical confidence "
                "interval."
            ),
            "paper_applied_pressure_dependent_refractive_index_correction": False,
            "project_applied_pressure_dependent_refractive_index_correction": False,
            "original_figure_image_reproduced": False,
        },
        "project_authored_additions_license": "BSD-3-Clause",
        "endorsement": "No author or publisher endorsement is implied.",
    }


def write_figure13_attribution(output_directory):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    path = output_directory / "figure13_attribution.json"
    content = json.dumps(
        figure13_attribution_metadata(),
        indent=2,
        allow_nan=False,
    )
    if path.exists():
        if path.read_text(encoding="utf-8") != content + "\n":
            raise FileExistsError(
                f"Refusing to overwrite conflicting attribution metadata: {path}"
            )
        return path
    path.write_text(content + "\n", encoding="utf-8")
    return path
