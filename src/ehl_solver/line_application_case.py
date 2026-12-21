"""SI configuration for the classical line-contact application workflow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ehl_solver.constitutive import IsothermalFluid
from ehl_solver.geometry import LineContactGeometry
from ehl_solver.hertz import line_contact_hertz
from ehl_solver.line_ehl import LineContactEHLCase


@dataclass(frozen=True)
class LineApplicationCase:
    """Physical and numerical inputs for a stationary 1-D line contact."""

    line_load_n_m: float
    radius_m: float
    contact_modulus_pa: float
    viscosity_pa_s: float
    density_kg_m3: float
    viscosity_index: float
    entrainment_m_s: float
    nx: int
    domain_min_x_m: float
    domain_max_x_m: float
    film_scale_m: float
    elastic_reference_length_m: float
    h0_lower_m: float
    h0_upper_m: float

    def __post_init__(self):
        if type(self.nx) is not int or not 5 <= self.nx <= 4097:
            raise ValueError("nx must be an integer within 5..4097")
        for name in (
            "line_load_n_m",
            "radius_m",
            "contact_modulus_pa",
            "viscosity_pa_s",
            "density_kg_m3",
            "entrainment_m_s",
            "film_scale_m",
            "elastic_reference_length_m",
            "h0_lower_m",
            "h0_upper_m",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite in SI units")
        for name in ("domain_min_x_m", "domain_max_x_m", "viscosity_index"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
        if not self.domain_min_x_m < 0 < self.domain_max_x_m:
            raise ValueError("the x domain [m] must span zero")
        if self.h0_lower_m >= self.h0_upper_m:
            raise ValueError("h0_lower_m must be less than h0_upper_m")
        IsothermalFluid(self.viscosity_pa_s, self.density_kg_m3, self.viscosity_index)

    def solver_case(self) -> LineContactEHLCase:
        """Construct the existing solver model using Hertz scaling."""
        hertz = line_contact_hertz(
            self.line_load_n_m,
            self.radius_m,
            self.contact_modulus_pa,
            self.elastic_reference_length_m,
        )
        return LineContactEHLCase(
            x_m=np.linspace(self.domain_min_x_m, self.domain_max_x_m, self.nx),
            geometry=LineContactGeometry(self.radius_m),
            line_load_n_m=self.line_load_n_m,
            e_star_pa=self.contact_modulus_pa,
            fluid=IsothermalFluid(
                self.viscosity_pa_s, self.density_kg_m3, self.viscosity_index
            ),
            entrainment_speed_m_s=self.entrainment_m_s,
            length_scale_m=hertz.half_width_m,
            film_scale_m=self.film_scale_m,
            pressure_scale_pa=hertz.peak_pressure_pa,
            elastic_reference_length_m=self.elastic_reference_length_m,
        )


def line_application_case_from_config(config: Mapping[str, object]) -> LineApplicationCase:
    """Parse a type-tagged line case without accepting point-contact fields."""
    if not isinstance(config, Mapping):
        raise ValueError("line-contact configuration must be an object")
    values = dict(config)
    if values.pop("type", None) != "classical_line_contact":
        raise ValueError("line-contact type must be 'classical_line_contact'")
    try:
        return LineApplicationCase(**values)
    except TypeError as exc:
        raise ValueError(f"invalid line-contact fields: {exc}") from exc
