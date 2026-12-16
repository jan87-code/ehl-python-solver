import numpy as np
import pytest

from ehl_solver.finite_body_compliance import (
    FiniteRollerFECompliance,
    _tetrahedron_stiffness,
)
from ehl_solver.finite_roller_ehl import FiniteRollerEHLCase
from examples.run_finite_body_compliance import (
    _datum_aligned_metrics,
    conservative_resample,
)


def _small_fe(radial_layers=4, surface_subdivisions=1, support_mode="rigid_centerline"):
    case = FiniteRollerEHLCase(nx=9, ny=9)
    nx = ny = 5
    x = np.linspace(-case.domain_half_width_x_m, case.domain_half_width_x_m, nx)
    dy = case.roller_length_m / ny
    y = -case.roller_length_m / 2 + (np.arange(ny) + 0.5) * dy
    compliance = FiniteRollerFECompliance(
        x,
        y,
        radius_m=case.radius_x_m,
        length_m=case.roller_length_m,
        combined_modulus_pa=case.contact_modulus_pa,
        poisson_ratio=0.3,
        axial_profile=case.geometry().components[0].axial_profile_m,
        radial_layers=radial_layers,
        surface_subdivisions=surface_subdivisions,
        outer_sectors=8,
        support_mode=support_mode,
    )
    return case, compliance, x, y


def test_linear_tetrahedron_stiffness_has_six_rigid_body_modes():
    vertices = 1e-3 * np.array(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    stiffness, volume = _tetrahedron_stiffness(vertices, 200e9, 0.3)
    assert volume == pytest.approx(1e-9 / 6.0)
    np.testing.assert_allclose(stiffness, stiffness.T, rtol=0, atol=1e-7)

    modes = np.zeros((12, 6), dtype=np.float64)
    for node, point in enumerate(vertices):
        modes[3 * node : 3 * node + 3, :3] = np.eye(3)
        modes[3 * node : 3 * node + 3, 3:] = np.column_stack(
            (
                np.cross((1.0, 0.0, 0.0), point / 1e-3),
                np.cross((0.0, 1.0, 0.0), point / 1e-3),
                np.cross((0.0, 0.0, 1.0), point / 1e-3),
            )
        )
    assert np.linalg.norm(stiffness @ modes) <= 1e-12 * np.linalg.norm(stiffness)


def test_linear_tetrahedron_reproduces_affine_elastic_energy():
    vertices = 1e-3 * np.array(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    young_modulus = 200e9
    poisson_ratio = 0.3
    stiffness, volume = _tetrahedron_stiffness(
        vertices,
        young_modulus,
        poisson_ratio,
    )
    strain = np.array(
        (
            (1.0e-4, 0.4e-4, -0.2e-4),
            (0.4e-4, -0.5e-4, 0.3e-4),
            (-0.2e-4, 0.3e-4, 0.8e-4),
        )
    )
    displacement = (vertices @ strain.T).reshape(-1)
    lame_lambda = (
        young_modulus
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    expected_energy = volume * (
        shear_modulus * np.sum(strain**2)
        + 0.5 * lame_lambda * np.trace(strain) ** 2
    )

    assert 0.5 * displacement @ stiffness @ displacement == pytest.approx(
        expected_energy,
        rel=2e-14,
    )


def test_finite_roller_apply_balances_force_and_returns_opening():
    case, compliance, _, _ = _small_fe(radial_layers=4, surface_subdivisions=2)
    pressure = np.ones(compliance.shape, dtype=np.float64)
    pressure *= case.load_n / (
        np.sum(pressure) * compliance.dx_m * compliance.dy_m
    )
    opening = compliance.apply(pressure)
    audit = compliance.last_audit

    assert opening.shape == compliance.shape
    assert np.all(np.isfinite(opening))
    assert np.all(opening > 0)
    assert audit.rigid_body_mode_rank == 6
    assert audit.projected_pressure_force_n == pytest.approx(case.load_n, rel=1e-14)
    assert audit.curved_surface_normal_force_n == pytest.approx(
        case.load_n, rel=1e-3
    )
    assert audit.force_balance_relative_error < 1e-9
    assert audit.free_dof_residual_relative < 1e-9
    np.testing.assert_allclose(
        np.asarray(audit.applied_force_vector_n)
        + np.asarray(audit.support_reaction_vector_n),
        0.0,
        atol=1e-8,
    )


def test_finite_roller_apply_is_linear_and_rejects_invalid_pressure():
    _, compliance, _, _ = _small_fe()
    rng = np.random.default_rng(20261216)
    first = rng.random(compliance.shape) * 1e7
    second = rng.random(compliance.shape) * 1e7
    combined = compliance.apply(first + second)
    separate = compliance.apply(first) + compliance.apply(second)
    np.testing.assert_allclose(combined, separate, rtol=2e-11, atol=1e-18)

    with pytest.raises(ValueError, match="shape"):
        compliance.apply(np.ones((4, 5)))
    with pytest.raises(ValueError, match="nonnegative"):
        compliance.apply(-np.ones(compliance.shape))


def test_conservative_ehl_to_fe_grid_mapping_preserves_integrated_force():
    source_x = np.linspace(-0.4e-3, 0.4e-3, 41)
    source_y = -0.5e-3 + (np.arange(31) + 0.5) * (1e-3 / 31)
    pressure = np.random.default_rng(31).random((source_y.size, source_x.size)) * 1e8
    x_fe, y_fe, pressure_fe, source_force, fe_force, negative_count = conservative_resample(
        pressure,
        source_x,
        source_y,
        target_shape=(9, 7),
    )

    assert pressure_fe.shape == (9, 7)
    assert x_fe.size == 7
    assert y_fe.size == 9
    assert fe_force == pytest.approx(source_force, rel=2e-14)
    assert negative_count == 0


def test_conservative_mapping_rejects_bad_axes_and_material_negative_pressure():
    source_x = np.linspace(-1.0, 1.0, 5)
    source_y = np.linspace(-1.0, 1.0, 5)
    pressure = np.ones((5, 5))

    with pytest.raises(ValueError, match="strictly increasing"):
        conservative_resample(pressure, source_x[::-1], source_y)
    with pytest.raises(ValueError, match="two positive integers"):
        conservative_resample(pressure, source_x, source_y, target_shape=(0, 3))
    pressure[2, 2] = -1e-15
    _, _, clipped, _, _, negative_count = conservative_resample(
        pressure,
        source_x,
        source_y,
    )
    assert negative_count == 1
    assert np.all(clipped >= 0)
    pressure[2, 2] = -1e-3
    with pytest.raises(ValueError, match="negative value"):
        conservative_resample(pressure, source_x, source_y)


def test_symmetric_pressure_produces_symmetric_finite_body_displacement():
    case, compliance, x, y = _small_fe(radial_layers=4, surface_subdivisions=1)
    xx, yy = np.meshgrid(x, y)
    pressure = np.exp(-0.5 * ((xx / 80e-6) ** 2 + (yy / 180e-6) ** 2))
    pressure *= case.load_n / (
        np.sum(pressure) * compliance.dx_m * compliance.dy_m
    )

    opening = compliance.apply(pressure)

    assert np.linalg.norm(opening - opening[::-1]) / np.linalg.norm(opening) < 1e-12


def test_balanced_opposing_pressures_close_wrench_with_minimal_constraints():
    case, compliance, x, y = _small_fe(support_mode="minimal")
    xx, yy = np.meshgrid(x, y)
    central = np.exp(-0.5 * ((xx / 80e-6) ** 2 + (yy / 150e-6) ** 2))
    near_end = np.exp(
        -0.5 * ((xx / 90e-6) ** 2 + ((yy - 0.4 * case.half_length_m) / 80e-6) ** 2)
    )
    asymmetric = np.exp(
        -0.5 * ((xx / 90e-6) ** 2 + ((yy + 0.1 * case.roller_length_m) / 150e-6) ** 2)
    ) * (1.0 - 0.4 * yy / case.half_length_m)
    pressures = []
    for field in (central, near_end, asymmetric):
        pressures.append(
            field
            * (
                case.load_n
                / (np.sum(field) * compliance.dx_m * compliance.dy_m)
            )
        )

    assert compliance._fixed_dofs.size == 6
    assert compliance.mesh_summary["degrees_of_freedom"] > compliance._fixed_dofs.size
    assert compliance._rigid_body_mode_rank == 6
    with pytest.raises(ValueError, match="requires apply_balanced"):
        compliance.apply(np.ones(compliance.shape))
    for pressure in pressures:
        opening = compliance.apply_balanced(pressure)
        audit = compliance.last_balanced_support_audit
        assert np.all(np.isfinite(opening))
        assert audit.force_balance_relative_error < 1e-8
        assert audit.moment_balance_relative_error < 1e-8
        assert audit.optimizer_equality_relative_residual < 1e-8
        assert audit.opposing_scalar_load_n > 0
        assert audit.opposing_peak_pressure_pa > 0
        assert np.all(compliance.last_opposing_pressure_pa >= 0)
        assert compliance.last_audit.force_balance_relative_error < 1e-8
        assert compliance.last_audit.moment_balance_relative_error < 1e-8
        assert compliance.last_audit.free_dof_residual_relative < 1e-8


def test_balanced_apply_requires_minimal_support_mode():
    _, compliance, _, _ = _small_fe()
    with pytest.raises(ValueError, match="support_mode='minimal'"):
        compliance.apply_balanced(np.ones(compliance.shape))


def test_datum_alignment_removes_normal_translation_and_two_tilts():
    x = np.linspace(-2e-4, 2e-4, 5)
    y = np.linspace(-4e-4, 4e-4, 5)
    xx, yy = np.meshgrid(x, y)
    reference = np.exp(-((xx / 1e-4) ** 2 + (yy / 2e-4) ** 2))
    candidate = reference + 300e-9 - 2e-4 * xx + 4e-4 * yy

    metrics = _datum_aligned_metrics(reference, candidate, x, y)

    assert metrics["raw"]["relative_l2"] > 1e-8
    assert metrics["datum_aligned"]["relative_l2"] < 1e-12
    plane = metrics["removed_normal_displacement_plane"]
    assert plane["offset_m"] == pytest.approx(300e-9, abs=2e-18)
    assert plane["slope_x_m_per_m"] == pytest.approx(-2e-4, abs=1e-12)
    assert plane["slope_y_m_per_m"] == pytest.approx(4e-4, abs=1e-12)


def test_finite_roller_fe_displacement_mesh_refinement_contracts():
    case, coarse, x, y = _small_fe(radial_layers=4, surface_subdivisions=1)
    xx, yy = np.meshgrid(x, y)
    pressure = np.exp(-0.5 * ((xx / 80e-6) ** 2 + (yy / 150e-6) ** 2))
    pressure *= case.load_n / (
        np.sum(pressure) * coarse.dx_m * coarse.dy_m
    )
    coarse_displacement = coarse.apply(pressure)

    _, medium, _, _ = _small_fe(radial_layers=6, surface_subdivisions=2)
    medium_displacement = medium.apply(pressure)
    _, fine, _, _ = _small_fe(radial_layers=8, surface_subdivisions=3)
    fine_displacement = fine.apply(pressure)
    coarse_change = np.linalg.norm(medium_displacement - coarse_displacement) / np.linalg.norm(
        medium_displacement
    )
    fine_change = np.linalg.norm(fine_displacement - medium_displacement) / np.linalg.norm(
        fine_displacement
    )

    assert fine_change < coarse_change
    assert fine_change < 0.06
