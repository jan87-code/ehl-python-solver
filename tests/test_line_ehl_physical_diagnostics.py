import numpy as np
import pytest

from ehl_solver.hertz import line_contact_hertz
from ehl_solver.line_ehl import line_contact_ehl_case_from_config


@pytest.fixture
def synthetic_line_case():
    return line_contact_ehl_case_from_config(
        {
            "type": "classical_line_ehl",
            "x_m": np.linspace(-2e-4, 2e-4, 33),
            "geometry": {"type": "classical_line", "radius_x_m": 0.02},
            "line_load_n_m": 1800.0,
            "e_star_pa": 120e9,
            "fluid": {
                "viscosity_pa_s": 0.05,
                "density_kg_m3": 900.0,
                "viscosity_index": 0.5,
                "viscosity_reference_pa_s": 1e-4,
                "roelands_pressure_pa": 2e8,
            },
            "entrainment_speed_m_s": 0.2,
            "length_scale_m": 1e-4,
            "film_scale_m": 1e-6,
            "pressure_scale_pa": 1e8,
            "elastic_reference_length_m": 1e-3,
        }
    )


def test_synthetic_line_case_hertz_scales_and_geometry(synthetic_line_case):
    case = synthetic_line_case
    result = line_contact_hertz(
        case.line_load_n_m,
        case.geometry.radius_x_m,
        case.e_star_pa,
        case.elastic_reference_length_m,
    )
    expected_b = np.sqrt(
        4 * case.line_load_n_m * case.geometry.radius_x_m / (np.pi * case.e_star_pa)
    )

    assert result.half_width_m == pytest.approx(expected_b)
    assert result.peak_pressure_pa == pytest.approx(2 * case.line_load_n_m / (np.pi * expected_b))
    np.testing.assert_allclose(case.geometry_m, case.x_m**2 / (2 * case.geometry.radius_x_m))


def test_synthetic_line_case_pressure_dependent_properties(synthetic_line_case):
    fluid = synthetic_line_case.fluid
    pressure_pa = np.array([0.0, 3e7, 9e7])
    density, viscosity, _, _ = fluid.properties(pressure_pa)
    expected_viscosity = fluid.viscosity_pa_s * np.exp(
        np.log(fluid.viscosity_pa_s / fluid.viscosity_reference_pa_s)
        * ((1 + pressure_pa / fluid.roelands_pressure_pa) ** fluid.viscosity_index - 1)
    )
    expected_density = fluid.density_kg_m3 * (
        1 + fluid.density_a_per_pa * pressure_pa / (1 + fluid.density_b_per_pa * pressure_pa)
    )

    np.testing.assert_allclose(viscosity, expected_viscosity, rtol=2e-14)
    np.testing.assert_allclose(density, expected_density, rtol=2e-14)
