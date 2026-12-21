import numpy as np
import pytest

from ehl_solver.pressure_analysis import compare_pressure_profiles, outlet_spike_diagnostics


def test_synthetic_profile_comparison_on_different_grids():
    coarse_x = np.linspace(-1e-3, 1e-3, 5)
    fine_x = np.linspace(-1e-3, 1e-3, 9)

    result = compare_pressure_profiles(
        coarse_x,
        np.full(coarse_x.size, 2e6),
        fine_x,
        np.full(fine_x.size, 3e6),
        window_m=(-5e-4, 5e-4),
        sample_count=5,
    )

    assert result["relative_l2"] == pytest.approx(0.5)
    assert result["maximum_absolute_difference_pa"] == pytest.approx(1e6)


def test_synthetic_linear_profile_is_unchanged_under_refinement():
    coarse_x = np.linspace(-1e-3, 1e-3, 5)
    fine_x = np.linspace(-1e-3, 1e-3, 21)
    result = compare_pressure_profiles(
        coarse_x, 2e6 + 3e8 * coarse_x, fine_x, 2e6 + 3e8 * fine_x,
        window_m=(-8e-4, 8e-4),
    )

    assert result["relative_l2"] == pytest.approx(0.0, abs=1e-14)


def test_synthetic_profile_comparison_rejects_nonoverlapping_window():
    x = np.linspace(0.0, 1e-3, 5)
    with pytest.raises(ValueError, match="shared physical window"):
        compare_pressure_profiles(x, np.ones(5), x, np.ones(5), window_m=(-1e-3, 0.0))


def test_synthetic_outlet_peak_reports_width_and_location():
    x = np.linspace(0.0, 4e-4, 5)
    pressure = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) * 1e6

    result = outlet_spike_diagnostics(x, pressure, window_m=(0.0, 4e-4))

    assert result["identified"] is True
    assert result["peak_x_m"] == pytest.approx(2e-4)
    assert result["half_prominence_width_m"] == pytest.approx(2e-4)


def test_synthetic_monotonic_outlet_reports_no_peak():
    x = np.linspace(0.0, 4e-4, 5)

    result = outlet_spike_diagnostics(x, np.linspace(0.0, 1e6, 5), window_m=(0.0, 4e-4))

    assert result["identified"] is False
    assert "No interior peak" in result["reason"]
