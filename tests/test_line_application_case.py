from dataclasses import asdict, replace

import numpy as np
import pytest

from ehl_solver.hertz import line_contact_hertz
from ehl_solver.line_application_case import (
    LineApplicationCase,
    line_application_case_from_config,
)


@pytest.fixture
def line_case():
    return LineApplicationCase(
        line_load_n_m=1000.0,
        radius_m=0.01,
        contact_modulus_pa=113e9,
        viscosity_pa_s=0.04,
        density_kg_m3=850.0,
        viscosity_index=0.68,
        entrainment_m_s=0.1,
        nx=65,
        domain_min_x_m=-0.0002,
        domain_max_x_m=0.0002,
        film_scale_m=0.25e-6,
        elastic_reference_length_m=0.0002,
        h0_lower_m=0.1e-6,
        h0_upper_m=1e-6,
    )


def test_line_application_case_constructs_existing_solver_model(line_case):
    case = line_case.solver_case()
    hertz = line_contact_hertz(1000.0, 0.01, 113e9, 0.0002)

    assert case.line_load_n_m == 1000.0
    assert case.geometry.radius_x_m == 0.01
    assert case.length_scale_m == hertz.half_width_m
    assert case.pressure_scale_pa == hertz.peak_pressure_pa
    np.testing.assert_array_equal(case.x_m, np.linspace(-0.0002, 0.0002, 65))
    assert case.fluid.viscosity_index == 0.68


def test_line_application_config_rejects_point_fields_and_wrong_type(line_case):
    config = {"type": "classical_line_contact", **asdict(line_case)}
    assert line_application_case_from_config(config) == line_case
    with pytest.raises(ValueError, match="load_n"):
        line_application_case_from_config({**config, "load_n": 1000.0})
    with pytest.raises(ValueError, match="type"):
        line_application_case_from_config({**config, "type": "circular_point_contact"})


@pytest.mark.parametrize(
    "changes",
    [
        {"nx": True},
        {"nx": 4098},
        {"line_load_n_m": True},
        {"radius_m": -1.0},
        {"domain_min_x_m": 0.0},
        {"domain_max_x_m": float("inf")},
        {"h0_lower_m": 2e-6},
        {"viscosity_index": 1.1},
    ],
)
def test_line_application_case_rejects_invalid_inputs(line_case, changes):
    with pytest.raises(ValueError):
        replace(line_case, **changes)
