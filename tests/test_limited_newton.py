import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from ehl_solver.cavitating_newton import (
    CavitatingLinearError,
    solve_cavitating_correction,
)
from ehl_solver.finite_roller_ehl import (
    FiniteRollerEHLCase,
    finite_roller_hertz_seed,
)
from ehl_solver.limited_audit import audit_limited_state, limited_mass_audit
from ehl_solver.limited_continuation import (
    LimitedPathError,
    continue_limited_load,
    continue_limited_transport,
)
from ehl_solver.limited_newton import (
    LimitedNewtonError,
    LimitedObserverError,
    _mass_filter_line_search,
    _mass_filter_progress_line_search,
    _moment_path_stagnation,
    _structural_content_pivots,
    fraction_to_boundary,
    solve_limited_load,
)
from ehl_solver.limited_system import LimitedLoadLinearization, LimitedLoadProbe
from ehl_solver.limited_transport import limited_fluxes
from ehl_solver.prototype import PointContactCase, hertz_guess
from ehl_solver.transport_candidate import donor_fluxes, face_divergence


def test_large_independent_elastic_audit_uses_zero_padded_fft(monkeypatch):
    import ehl_solver.limited_audit as audit_module

    case = PointContactCase(ny=9, nx=13)
    probe = LimitedLoadProbe(case)
    state = hertz_guess(case, probe.system)[0]
    monkeypatch.setattr(audit_module, "_DIRECT_ELASTICITY_AUDIT_MAX_NODES", 0)

    audit = audit_module.audit_limited_state(probe, state, direct=True)

    assert audit["independent_elasticity_checked"]
    assert not audit["direct_elasticity_checked"]
    assert audit["elasticity_reconstruction_method"] == "scipy.signal.fftconvolve"


def test_independent_fft_elastic_convolution_matches_direct_at_edges():
    from ehl_solver.limited_audit import _independent_elastic_convolution

    rng = np.random.default_rng(864)
    pressure = rng.normal(size=(7, 11))
    kernel = rng.normal(size=(7, 11))
    direct = _independent_elastic_convolution(
        pressure, kernel, method="direct"
    )
    transformed = _independent_elastic_convolution(
        pressure, kernel, method="fft"
    )

    np.testing.assert_allclose(transformed, direct, rtol=2e-13, atol=2e-13)


@pytest.fixture(scope="module")
def donor_root():
    case = PointContactCase(
        **json.loads((Path(__file__).parents[1] / "cases/circular_50n.json").read_text())
    )
    root = solve_limited_load(case, transport_fraction=0.0)
    assert root.audit["numerically_accepted"] and root.transport_fraction == 0
    return root


def test_optional_correction_solver_hook_records_timing(donor_root):
    calls = []
    progress_events = []

    def correction_solver(model, state, **options):
        calls.append(options.copy())
        progress = options.pop("progress_callback")
        progress(
            stage="gmres",
            emit=True,
            gmres_iterations=5,
            gmres_restart_count=1,
            gmres_true_relative_residual=1e-4,
        )
        correction = solve_cavitating_correction(model, state, **options)
        return SimpleNamespace(**vars(correction), timings={"bridge_seconds": 0.125})

    initial = donor_root.state.copy()
    initial[0] += 1e-4
    result = solve_limited_load(
        donor_root.case,
        initial_state=initial,
        transport_fraction=0.0,
        correction_solver=correction_solver,
        gmres_restart=30,
        heartbeat_observer=lambda **event: progress_events.append(event),
    )
    assert result.audit["numerically_accepted"]
    assert calls
    assert calls[0]["krylov_rtol"] == 1e-9
    assert calls[0]["gmres_restart"] == 30
    assert any(
        model["linear_solver_timings"] == {"bridge_seconds": 0.125}
        for record in result.history
        for model in record["models"]
        if model["status"] == "linear_solved"
    )
    assert progress_events[0]["stage"] == "correction_start"
    assert any(event["stage"] == "audit_complete" for event in progress_events)
    assert any(
        event["stage"] == "gmres" and event["gmres_iterations"] == 5
        for event in progress_events
    )
    assert any(event["stage"] == "correction_complete" for event in progress_events)


def mathematical_state():
    case = PointContactCase(ny=9, nx=13)
    probe = LimitedLoadProbe(case)
    rng = np.random.default_rng(45)
    p = np.zeros((9, 13))
    theta = np.ones_like(p)
    p[1:-1, 1:-1] = 1e7 * (1 + 0.1 * rng.random((7, 11)))
    theta[1:-1, 1:-1] = 0.6 + 0.1 * rng.random((7, 11))
    z = probe.system.pack(SimpleNamespace(pressure_pa=p, fractional_film_content=theta), 1e-6)
    g = rng.normal(size=probe.size) * 1e-3
    return case, z, g


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_complete_blended_direction_and_sparse_preconditioner(fraction):
    case, z, g = mathematical_state()
    model = LimitedLoadLinearization(case, z, g, transport_fraction=fraction)
    analytic = model.jacobian_vector(z, g)
    step = 1e-4
    fd = (model.probe.residual(z + step * g) - model.probe.residual(z - step * g)) / (2 * step)
    assert np.linalg.norm(fd - analytic) / np.linalg.norm(analytic) < 1e-6
    p, theta, h = model.probe.fields(z)
    q_limited = limited_fluxes(
        model.problem.x_m, model.problem.y_m, h, p, theta, case.fluid(), case.entrainment_m_s
    )
    q_donor = donor_fluxes(
        model.problem.x_m, model.problem.y_m, h, p, theta, case.fluid(), case.entrainment_m_s
    )
    expected = face_divergence(
        model.problem.x_m,
        model.problem.y_m,
        q_donor[0] + fraction * (q_limited[0] - q_donor[0]),
        q_donor[1],
    )
    audit = limited_mass_audit(
        model.problem, case.fluid(), case.entrainment_m_s, h, p, theta, transport_fraction=fraction
    )
    factor = model.problem.length_scale_m / model.probe.system.base.flux_scale
    assert audit["mass_maximum"] == pytest.approx(abs(expected).max() * factor, rel=1e-13)
    # Matrix-free field approximation checked independently from nonlocal elasticity.
    from ehl_solver.limited_transport import freeze_limited_flux_jvp

    dh, dp, dt = model.probe.directions(z, g)
    limited = freeze_limited_flux_jvp(
        model.problem.x_m,
        model.problem.y_m,
        h,
        p,
        theta,
        dh,
        dp,
        dt,
        case.fluid(),
        case.entrainment_m_s,
    )
    offset = np.full_like(h, g[-1] * model.problem.film_scale_m)
    ql = limited(offset, dp, dt)
    from ehl_solver.transport_candidate import donor_flux_direction

    qd = donor_flux_direction(
        model.problem.x_m,
        model.problem.y_m,
        h,
        p,
        theta,
        offset,
        dp,
        dt,
        case.fluid(),
        case.entrainment_m_s,
    )
    expected = model.probe.mass((qd[0] + fraction * (ql[0] - qd[0]), qd[1]))
    assert (
        np.linalg.norm((model.frozen_matrix(z) @ g)[: model.n] - expected)
        / np.linalg.norm(expected)
        < 1e-12
    )


def test_zero_fraction_reproduces_reference_complete_operator(donor_root):
    root = donor_root
    case, z = root.case, root.state
    reference = case.system()
    full = z[: reference.n] >= z[reference.n : 2 * reference.n]
    model = LimitedLoadLinearization(
        case, z, np.zeros_like(z), active_full=full, transport_fraction=0.0
    )
    v = np.random.default_rng(23).normal(size=z.size) * 1e-4
    np.testing.assert_allclose(model.residual(z), reference.residual(z), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        model.jacobian_vector(z, v), reference.jacobian_vector(z, v), rtol=1e-12, atol=1e-12
    )


def test_recovery_rows_and_reference_point_keep_original_merit():
    case, z, g = mathematical_state()
    ref = z + 1e-3 * g
    n = (case.ny - 2) * (case.nx - 2)
    full = np.ones(n, dtype=bool)
    actual = LimitedLoadLinearization(case, z, g, active_full=full, reference_state=ref)
    at_reference = LimitedLoadLinearization(case, ref, g, active_full=full)
    np.testing.assert_array_equal(
        actual.jacobian_vector(z, g), at_reference.jacobian_vector(ref, g)
    )
    assert (actual.frozen_matrix(z) - at_reference.frozen_matrix(ref)).nnz == 0
    np.testing.assert_array_equal(actual.residual(z)[n : 2 * n], z[n : 2 * n])
    assert not np.array_equal(actual.residual(z), at_reference.residual(ref))
    r = actual.probe.residual(z)
    assert actual.merit_slope(z, r, g) == float(r @ actual.probe.derivative(z, g) / actual.size)
    with pytest.raises(ValueError):
        actual.reference_state[0] = 0
    with pytest.raises(ValueError):
        LimitedLoadLinearization(case, z, g, active_full=np.ones(n))


def test_nonlinear_root_and_independently_reconstructed_history(donor_root):
    root = donor_root
    case = root.case
    probe = LimitedLoadProbe(case, transport_fraction=0.0)
    z = hertz_guess(case, probe.system)[0]
    assert len(root.history) > 0
    stages = {t["stage"] for r in root.history for m in r["models"] for t in m["trials"]}
    assert stages == {"full", "affine_bound_backtrack"}
    for record in root.history:
        choices = [(m, t) for m in record["models"] for t in m["trials"] if t["accepted"]]
        assert len(choices) == 1
        model, trial = choices[0]
        linear = LimitedLoadLinearization(
            case,
            z,
            model["guide"],
            active_full=model["active_full"],
            preconditioner=model["preconditioner"],
            transport_fraction=0.0,
            reference_state=None
            if not model["reference_alpha"]
            else z + model["reference_alpha"] * model["guide"],
        )
        d = model["direction"]
        r = probe.residual(z)
        slope = float(r @ probe.derivative(z, d) / probe.size)
        assert slope == pytest.approx(model["slope"], rel=1e-13)
        assert (
            np.linalg.norm(linear.jacobian_vector(z, d) + linear.residual(z))
            / np.linalg.norm(linear.residual(z))
            <= 5e-9
        )
        assert slope < 0 and trial["merit"] <= record["merit"] + 1e-4 * trial["alpha"] * slope
        z = z + trial["alpha"] * d
        assert probe.feasible(z)
    np.testing.assert_array_equal(z, root.state)
    independent = audit_limited_state(probe, z, direct=True)
    assert independent["numerically_accepted"] and independent["direct_elasticity_checked"]
    assert not independent["full_limited_equations"]
    with pytest.raises(ValueError):
        root.state[0] = 0


def test_partial_transport_root_is_not_promoted_to_full_limited(donor_root):
    with pytest.raises(LimitedNewtonError) as exc:
        solve_limited_load(donor_root.case, donor_root.state, maximum_iterations=0)
    assert not exc.value.audit["numerically_accepted"]
    np.testing.assert_array_equal(exc.value.state, donor_root.state)
    result = solve_limited_load(
        donor_root.case, donor_root.state, transport_fraction=0.5, local_balance_tolerance=1e-12
    )
    assert result.audit["numerically_accepted"] and result.transport_fraction == 0.5
    assert not result.audit["full_limited_equations"]


@pytest.mark.parametrize(
    ("enabled", "balances", "reason"),
    [
        (True, [1e-8] * 6, "local mass balance stagnated"),
        (False, [1e-8] * 6, "correction budget exhausted"),
        (True, [1e-8] * 5 + [8.9e-9], "correction budget exhausted"),
        (True, [1e-13] * 6, "correction budget exhausted"),
    ],
)
def test_intermediate_stagnation_rejects_only_above_gate_slow_progress(
    donor_root, monkeypatch, enabled, balances, reason
):
    import ehl_solver.limited_newton as module

    original_audit = module.audit_limited_state
    original_search = module._line_search
    observed = []
    events = []

    def audit(probe, state, **kwargs):
        result = original_audit(probe, state, **kwargs)
        result["numerically_accepted"] = False
        result["mass"]["relative_local_balance"] = balances[len(observed)]
        observed.append(result["mass"]["relative_local_balance"])
        return result

    def short_step(probe, state, direction, merit, slope):
        trial, trials, bound = original_search(probe, state, direction, merit, slope)
        assert trial is not None
        trial = state + 0.01 * (trial - state)
        residual = probe.residual(trial)
        trials[-1]["alpha"] *= 0.01
        trials[-1]["merit"] = float(residual @ residual / (2 * probe.size))
        return trial, trials, bound

    monkeypatch.setattr(module, "audit_limited_state", audit)
    monkeypatch.setattr(module, "_line_search", short_step)
    initial = donor_root.state.copy()
    initial[0] += 1e-4
    with pytest.raises(LimitedNewtonError, match=reason) as exc:
        solve_limited_load(
            donor_root.case, initial, transport_fraction=0.5,
            local_balance_tolerance=1e-12, maximum_iterations=5,
            intermediate_stagnation_check=enabled,
            heartbeat_observer=lambda **event: events.append(event),
        )
    assert len(observed) == 6
    if "stagnated" in reason:
        assert exc.value.audit["intermediate_stagnation"]["detected"]
        assert any(event["stage"] == "intermediate_stagnation" for event in events)
    else:
        assert not any(event["stage"] == "intermediate_stagnation" for event in events)


@pytest.mark.parametrize(
    "options",
    [
        {"maximum_iterations": 31},
        {"maximum_iterations": True},
        {"maximum_krylov_cycles": 11},
        {"gmres_restart": 0},
        {"gmres_restart": 61},
        {"gmres_restart": True},
        {"workspace_limit_bytes": 0},
        {"workspace_limit_bytes": True},
        {"transport_fraction": 1.1},
        {"transport_fraction": True},
        {"local_balance_tolerance": 1e-9},
        {"local_balance_tolerance": 0.0},
        {"local_balance_tolerance": True},
        {"intermediate_stagnation_check": 1},
        {"intermediate_stagnation_check": True, "transport_fraction": 1.0},
    ],
)
def test_solver_budgets_and_fraction_are_enforced(options):
    with pytest.raises(ValueError):
        solve_limited_load(PointContactCase(), **options)


def test_mass_filter_accepts_bounded_intermediate_errors_without_relaxing_root_gates(
    monkeypatch,
):
    import ehl_solver.limited_newton as module

    current_audit = {
        "mass": {
            "relative_local_balance": 1e-13,
            "relative_global_balance": 1e-15,
            "maximum_complementarity": 0.0,
        },
        "force_relative_error": 0.0,
    }
    probe = SimpleNamespace(
        n=1,
        size=4,
        system=SimpleNamespace(
            problem=SimpleNamespace(pressure_scale_pa=1.0, film_floor_m=0.0)
        ),
        feasible=lambda state: True,
        residual=lambda state: np.array([0.0, 0.0, 0.0, 1.0 - state[0]]),
    )
    monkeypatch.setattr(module, "fraction_to_boundary", lambda *args: 1.0)
    monkeypatch.setattr(
        module,
        "audit_limited_state",
        lambda _probe, _state: {
            "mass": {
                "relative_local_balance": 5e-9,
                "relative_global_balance": 5e-9,
                "maximum_complementarity": 5e-9,
            },
            "force_relative_error": 5e-7,
            "normalized_moment_residual": -0.25,
            "minimum_pressure_pa": 0.0,
            "minimum_theta": 0.5,
            "maximum_theta": 1.0,
            "minimum_film_m": 1.0,
        },
    )

    trial, history, _ = _mass_filter_line_search(
        probe,
        np.array([0.0]),
        np.array([1.0]),
        merit=0.125,
        slope=-1.0,
        current_audit=current_audit,
        local_balance_tolerance=1e-10,
    )

    assert trial is not None
    assert history[0]["accepted"] is False
    assert history[-1]["accepted"] is False
    assert history[-1]["alpha"] == pytest.approx(1.0)
    assert history[-1]["armijo_satisfied"]
    assert history[-1]["filter_metrics"]["pressure_theta_film_feasible"]
    assert history[-1]["filter_metrics"]["relative_local_balance"] > 1e-10
    assert history[-1]["filter_metrics"]["normalized_moment_residual"] == -0.25
    assert history[-1]["reason"] == "mass-filtered directional Armijo candidate"
    np.testing.assert_array_equal(trial, [1.0])


def test_mass_filter_rejects_moment_only_progress_and_has_bounded_trials(monkeypatch):
    import ehl_solver.limited_newton as module

    current_audit = {
        "mass": {
            "relative_local_balance": 1e-13,
            "relative_global_balance": 1e-15,
            "maximum_complementarity": 0.0,
        },
        "force_relative_error": 0.0,
    }
    probe = SimpleNamespace(
        n=1,
        size=4,
        system=SimpleNamespace(
            problem=SimpleNamespace(pressure_scale_pa=1.0, film_floor_m=0.0)
        ),
        feasible=lambda state: True,
        residual=lambda state: np.array([0.0, 0.0, 0.0, 1.0 - state[0]]),
    )
    monkeypatch.setattr(module, "fraction_to_boundary", lambda *args: 1.0)
    monkeypatch.setattr(
        module,
        "audit_limited_state",
        lambda _probe, _state: {
            "mass": {
                "relative_local_balance": 1e-5,
                "relative_global_balance": 1e-5,
                "maximum_complementarity": 2e-8,
            },
            "force_relative_error": 2e-6,
            "normalized_moment_residual": 0.0,
            "minimum_pressure_pa": 0.0,
            "minimum_theta": 0.5,
            "maximum_theta": 1.0,
            "minimum_film_m": 1.0,
        },
    )

    trial, history, _ = _mass_filter_line_search(
        probe,
        np.array([0.0]),
        np.array([1.0]),
        merit=0.125,
        slope=-1.0,
        current_audit=current_audit,
        local_balance_tolerance=1e-10,
    )

    assert trial is None
    assert len(history) == module._MASS_FILTER_MAX_TRIALS
    assert all(item["armijo_satisfied"] for item in history)
    reason = history[0]["reason"]
    for key in (
        "relative_local_balance",
        "relative_global_balance",
        "force_relative_error",
        "maximum_complementarity",
    ):
        assert key in reason
    assert all(not item["accepted"] for item in history)


def test_progress_filter_refines_largest_simultaneous_mass_moment_descent(monkeypatch):
    import ehl_solver.limited_newton as module

    current_audit = {
        "mass": {
            "relative_local_balance": 2e-5,
            "relative_global_balance": 1e-5,
            "maximum_complementarity": 2e-8,
        },
        "force_relative_error": 0.0,
        "normalized_moment_residual": -1.0,
    }

    def trial_audit(_probe, state):
        alpha = state[0]
        if alpha <= 0.4:
            local = 2e-5 * (1 - 0.1 * alpha)
            global_balance = 1e-5 * (1 - 0.1 * alpha)
        else:
            local = 2e-5 * (1 + 0.1 * (alpha - 0.4))
            global_balance = 1e-5 * (1 + 0.1 * (alpha - 0.4))
        return {
            "mass": {
                "relative_local_balance": local,
                "relative_global_balance": global_balance,
                "maximum_complementarity": 2e-8 * (1 + 0.02 * alpha),
            },
            "force_relative_error": 0.0,
            "normalized_moment_residual": -1 + 0.1 * alpha,
            "minimum_pressure_pa": 0.0,
            "minimum_theta": 0.5,
            "maximum_theta": 1.0,
            "minimum_film_m": 1.0,
        }

    probe = SimpleNamespace(
        n=1,
        size=4,
        moment_scale_n_m=0.05,
        system=SimpleNamespace(
            problem=SimpleNamespace(pressure_scale_pa=1.0, film_floor_m=0.0)
        ),
        feasible=lambda state: True,
        residual=lambda state: np.array([0.0, 0.0, 0.0, 1.0 - state[0]]),
    )
    monkeypatch.setattr(module, "fraction_to_boundary", lambda *args: 1.0)
    monkeypatch.setattr(module, "audit_limited_state", trial_audit)

    trial, history, _ = _mass_filter_progress_line_search(
        probe,
        np.zeros(4),
        np.array([1.0, 0.0, 0.0, 0.0]),
        merit=0.5,
        slope=-1.0,
        current_audit=current_audit,
        local_balance_tolerance=1e-10,
    )

    assert trial is not None
    assert 0.375 < trial[0] <= 0.4
    assert len(history) <= module._MASS_FILTER_MAX_TRIALS + (
        module._MASS_FILTER_PROGRESS_REFINEMENTS
    )
    assert all(item["filter_metrics"]["pressure_theta_film_feasible"] for item in history)
    accepted = history[-1]
    progress = accepted["filter_metrics"]["relative_progress"]
    assert progress["relative_local_balance"] > 0
    assert progress["relative_global_balance"] > 0
    assert progress["normalized_moment_residual"] > 0
    assert accepted["filter_metrics"]["relative_local_balance"] > 1e-10
    assert accepted["armijo_satisfied"]
    assert accepted["accepted"]


def test_progress_filter_uses_bounded_startup_allowances_not_final_root_gates(
    monkeypatch,
):
    import ehl_solver.limited_newton as module

    current_audit = {
        "mass": {
            "relative_local_balance": 1e-13,
            "relative_global_balance": 1e-15,
            "maximum_complementarity": 0.0,
        },
        "force_relative_error": 0.0,
        "normalized_moment_residual": -0.3,
    }
    probe = SimpleNamespace(
        n=1,
        size=4,
        moment_scale_n_m=0.05,
        system=SimpleNamespace(
            problem=SimpleNamespace(pressure_scale_pa=1.0, film_floor_m=0.0)
        ),
        feasible=lambda state: True,
        residual=lambda state: np.array([0.0, 0.0, 0.0, 1.0 - state[0]]),
    )
    monkeypatch.setattr(module, "fraction_to_boundary", lambda *args: 1.0)
    monkeypatch.setattr(
        module,
        "audit_limited_state",
        lambda _probe, _state: {
            "mass": {
                "relative_local_balance": 5e-9,
                "relative_global_balance": 5e-9,
                "maximum_complementarity": 5e-9,
            },
            "force_relative_error": 5e-7,
            "normalized_moment_residual": -0.25,
            "minimum_pressure_pa": 0.0,
            "minimum_theta": 0.5,
            "maximum_theta": 1.0,
            "minimum_film_m": 1.0,
        },
    )

    trial, history, _ = _mass_filter_progress_line_search(
        probe,
        np.zeros(4),
        np.array([1.0, 0.0, 0.0, 0.0]),
        merit=0.5,
        slope=-1.0,
        current_audit=current_audit,
        local_balance_tolerance=1e-10,
    )

    assert trial is not None
    assert history[0]["accepted"]
    assert history[0]["filter_metrics"]["relative_local_balance"] > 1e-10
    assert history[0]["filter_metrics"]["force_relative_error"] > 1e-8
    assert history[0]["filter_metrics"]["maximum_complementarity"] > 1e-10
    assert np.array_equal(trial, np.array([1.0, 0.0, 0.0, 0.0]))


def test_scaled_trust_region_modifies_newton_direction_and_tracks_block_progress(
    monkeypatch,
):
    import ehl_solver.limited_newton as module

    state = np.array([0.3, 0.4, 0.3, 0.0])
    newton_direction = np.array([1.0, 1.0, 1.0, 0.01])
    jacobian = np.diag([10.0, 1.0, 2.0, 20.0])
    residual0 = -jacobian @ newton_direction
    current_audit = {
        "mass": {
            "relative_local_balance": abs(residual0[0]),
            "relative_global_balance": 0.1 * abs(residual0[0]),
            "maximum_complementarity": 1e-12,
        },
        "force_relative_error": residual0[-2],
        "normalized_moment_residual": residual0[-1],
    }

    probe = SimpleNamespace(
        n=1,
        size=4,
        moment_control=True,
        moment_scale_n_m=0.05,
        angle_scale_rad=5e-4,
        system=SimpleNamespace(
            problem=SimpleNamespace(
                film_scale_m=1.0,
                pressure_scale_pa=1.0,
                film_floor_m=0.0,
            )
        ),
        feasible=lambda z: (
            z[0] >= 0
            and 0 <= z[1] <= 1
            and z[2] > 0
            and abs(z[-1] * 5e-4) <= 5e-4
        ),
        derivative=lambda _state, direction: jacobian @ direction,
        residual=lambda z: residual0 + jacobian @ (z - state),
    )
    monkeypatch.setattr(module, "fraction_to_boundary", lambda *_args: 1.0)

    def audit(_probe, z):
        residual = probe.residual(z)
        return {
            "mass": {
                "relative_local_balance": abs(residual[0]),
                "relative_global_balance": 0.1 * abs(residual[0]),
                "maximum_complementarity": 1e-12,
            },
            "force_relative_error": residual[-2],
            "normalized_moment_residual": residual[-1],
            "minimum_pressure_pa": z[0],
            "minimum_theta": 1 - z[1],
            "maximum_theta": 1.0,
            "minimum_film_m": z[2],
        }

    monkeypatch.setattr(module, "audit_limited_state", audit)
    trial, history, bound, applied = module._scaled_trust_region_correction(
        probe,
        state,
        newton_direction,
        residual0,
        current_audit,
        1e-10,
    )

    assert trial is not None and bound == 1.0
    assert history[-1]["accepted"]
    assert not np.allclose(applied, 0.5 * newton_direction)
    metrics = history[-1]["trust_region_metrics"]
    assert metrics["direction_change_fraction"] > 1e-3
    assert metrics["actual_to_predicted_ratio"] == pytest.approx(1.0, rel=1e-12)
    assert metrics["relative_local_progress"] > 0
    assert metrics["relative_global_progress"] > 0
    assert metrics["relative_moment_progress"] > 0
    assert metrics["pressure_theta_film_feasible"]
    np.testing.assert_allclose(trial, state + applied)

    monkeypatch.setattr(probe, "feasible", lambda _state: False)
    rejected, infeasible_history, _, _ = module._scaled_trust_region_correction(
        probe,
        state,
        newton_direction,
        residual0,
        current_audit,
        1e-10,
    )
    assert rejected is None
    assert all(
        "pressure/content/film infeasible" in entry["reason"]
        for entry in infeasible_history
    )


def test_mass_filter_is_opt_in_and_requires_moment_control():
    with pytest.raises(ValueError, match="requires moment control"):
        solve_limited_load(
            PointContactCase(ny=5, nx=7),
            maximum_iterations=0,
            globalization="mass_filter",
        )
    with pytest.raises(ValueError, match="requires moment control"):
        solve_limited_load(
            PointContactCase(ny=5, nx=7),
            maximum_iterations=0,
            globalization="mass_filter_progress",
        )
    with pytest.raises(ValueError, match="requires moment control"):
        solve_limited_load(
            PointContactCase(ny=5, nx=7),
            maximum_iterations=0,
            globalization="trust_region",
        )


def test_trust_region_globalization_dispatches_and_records_applied_step(monkeypatch):
    import ehl_solver.limited_newton as module

    probe = SimpleNamespace(
        n=1,
        size=4,
        moment_control=True,
        moment_target_n_m=1e-5,
        moment_scale_n_m=0.05,
        angle_scale_rad=5e-4,
        transport_fraction=0.0,
        system=SimpleNamespace(
            size=3,
            problem=SimpleNamespace(
                film_scale_m=1e-3,
                pressure_scale_pa=1.0,
            ),
        ),
        feasible=lambda _state: True,
        residual=lambda _state: np.ones(4),
        derivative=lambda _state, _direction: -np.ones(4),
    )
    monkeypatch.setattr(module, "LimitedLoadProbe", lambda *_args, **_kwargs: probe)

    class Model:
        n = 1
        size = 4

        def __init__(self, *_args, **_kwargs):
            pass

        def signature(self):
            return ("model",)

        def residual(self, _state):
            return np.ones(4)

        def jacobian_vector(self, _state, _direction):
            return -np.ones(4)

    monkeypatch.setattr(module, "LimitedLoadLinearization", Model)
    monkeypatch.setattr(
        module,
        "_content_bound_blockers",
        lambda *_args: np.array([], dtype=int),
    )
    applied_step = np.array([0.01, 0.02, 0.03, 0.04])
    trust_metrics = {"actual_to_predicted_ratio": 0.5}

    def fake_trust_region(_probe, state, *_args):
        trial = state + applied_step
        return (
            trial,
            [
                {
                    "accepted": True,
                    "alpha": 1.0,
                    "merit": 0.5,
                    "trust_region_metrics": trust_metrics,
                }
            ],
            1.0,
            applied_step,
        )

    monkeypatch.setattr(
        module, "_scaled_trust_region_correction", fake_trust_region
    )
    monkeypatch.setattr(
        module,
        "audit_limited_state",
        lambda *_args, **_kwargs: {
            "numerically_accepted": False,
            "mass": {
                "mass_maximum": 1.0,
                "relative_local_balance": 0.1,
                "relative_global_balance": 0.1,
                "maximum_complementarity": 1e-12,
            },
            "force_relative_error": 0.0,
        },
    )
    linear = SimpleNamespace(
        direction=np.array([0.1, 0.1, 0.1, 0.1]),
        linear_true_residuals=(0.0,),
        linear_iterations=1,
        krylov_histories=(),
        used_bordered_fallback=False,
        schur_indicator=1.0,
        field_setup_failures=(),
    )
    case = SimpleNamespace(axial_tilt_rad=0.0)

    with pytest.raises(LimitedNewtonError, match="correction budget exhausted") as exc:
        solve_limited_load(
            case,
            np.zeros(4),
            maximum_iterations=1,
            active_recovery=False,
            correction_solver=lambda *_args, **_kwargs: linear,
            globalization="trust_region",
        )

    record = exc.value.history[0]
    assert record["globalization"] == "trust_region"
    assert record["accepted_trust_region_metrics"] == trust_metrics
    model_record = record["models"][0]
    assert model_record["trust_region_step_l2"] == pytest.approx(
        np.linalg.norm(applied_step)
    )
    assert model_record["trust_region_applied_h0_correction_m"] == pytest.approx(
        applied_step[-2] * 1e-3
    )
    assert model_record["trials"][0]["accepted"]


def test_observer_mutation_and_failure_are_separate_from_numerical_failure(donor_root):
    called = []

    def observer(i, state, audit):
        called.append(i)
        assert not state.flags.writeable
        audit["numerically_accepted"] = False

    r = solve_limited_load(
        donor_root.case, donor_root.state, transport_fraction=0.0, state_observer=observer
    )
    assert r.audit["numerically_accepted"] and called == [0]

    def bad(*args):
        raise RuntimeError("renderer failure")

    with pytest.raises(LimitedObserverError):
        solve_limited_load(
            donor_root.case, donor_root.state, transport_fraction=0.0, state_observer=bad
        )


def test_failed_krylov_models_are_retained(monkeypatch):
    import ehl_solver.limited_newton as module
    diagnostic_records = []

    def fail(*args, **kwargs):
        raise CavitatingLinearError(
            "injected failure",
            {
                "linear_true_residuals": [0.1],
                "krylov_histories": [[0.2, 0.1]],
                "field_setup_failures": [],
            },
        )

    monkeypatch.setattr(module, "solve_cavitating_correction", fail)
    with pytest.raises(LimitedNewtonError) as exc:
        solve_limited_load(
            PointContactCase(ny=5, nx=7),
            transport_fraction=0.0,
            diagnostic_observer=lambda iteration, record: diagnostic_records.append(
                (iteration, record.copy())
            ),
        )
    models = exc.value.history[0]["models"]
    assert 1 <= len(models) <= 8
    assert all(m["status"] == "linear_rejected" for m in models)
    assert all(m["diagnostics"]["krylov_histories"] == [[0.2, 0.1]] for m in models)
    assert diagnostic_records[0][0] == 0
    assert diagnostic_records[0][1]["nonlinear_residual_l2"] > 0
    assert diagnostic_records[0][1]["mass_residual_linf"] > 0


def test_structural_recovery_pivots_only_unmatched_free_content():
    full = np.array([True, False, False])
    matrix = np.zeros((7, 7))
    matrix[:3, :3] = np.eye(3)
    matrix[:3, 3:6] = np.diag([1.0, 0.0, 1.0])
    model = SimpleNamespace(n=3, state=np.zeros(7), frozen_matrix=lambda state: csr_matrix(matrix))
    np.testing.assert_array_equal(_structural_content_pivots(model, full), [1])


def test_load_retry_rolls_back_failed_state_and_reaudits_actual_targets(donor_root, monkeypatch):
    import ehl_solver.limited_continuation as module

    original = module.solve_limited_load
    seen = []

    def once(case, state, **kwargs):
        probe = LimitedLoadProbe(case, transport_fraction=kwargs["transport_fraction"])
        p, _, _ = probe.fields(state)
        seen.append((case.load_n, probe.system.problem.load_n(p)))
        if len(seen) == 1:
            raise LimitedNewtonError("injected load failure", state + 123, [], {})
        return original(case, state, **kwargs)

    monkeypatch.setattr(module, "solve_limited_load", once)
    path = continue_limited_load(donor_root, donor_root.case.load_n + 0.05)
    assert path.result.case.load_n == donor_root.case.load_n + 0.05
    assert path.result.audit["numerically_accepted"] and path.result.transport_fraction == 0
    assert path.attempts[0]["status"] == "rejected_stage"
    assert seen[1][1] == pytest.approx(donor_root.case.load_n, rel=1e-14)
    assert len(path.attempts) >= 3


def test_transport_retry_retains_last_stage_and_never_uses_rejected_partial(
    donor_root, monkeypatch
):
    import ehl_solver.limited_continuation as module

    original = module.solve_limited_load
    seen = []

    def reject_next(case, state, **kwargs):
        seen.append((kwargs["transport_fraction"], np.array(state, copy=True)))
        if kwargs["transport_fraction"] > 0:
            raise LimitedNewtonError("injected stage failure", state + 123, [], {})
        return original(case, state, **kwargs)

    monkeypatch.setattr(module, "solve_limited_load", reject_next)
    with pytest.raises(LimitedPathError) as exc:
        continue_limited_transport(donor_root.case, donor_root.state, maximum_attempts=3)
    assert exc.value.last_result.transport_fraction == 0
    assert seen[1][0] == 0.5 and seen[2][0] == 0.25
    np.testing.assert_array_equal(seen[1][1], seen[2][1])
    assert exc.value.attempts[-1]["status"] == "rejected_stage"


def test_bounded_transport_target_stops_after_acceptance_without_endpoint_probe(
    donor_root, monkeypatch
):
    import ehl_solver.limited_continuation as module

    calls = []
    audits = []

    def audit(*_args, **_kwargs):
        audits.append(True)
        return {"numerically_accepted": True, "mass": {"relative_local_balance": 0.0}}

    def accept_one(case, state, fraction, *_args, **_kwargs):
        calls.append((fraction, state.copy()))
        outcome = replace(
            donor_root,
            case=case,
            state=state.copy(),
            transport_fraction=fraction,
        )
        return outcome, {"status": "accepted_stage", "transport_fraction": fraction}

    monkeypatch.setattr(module, "audit_limited_state", audit)
    monkeypatch.setattr(module, "_attempt", accept_one)
    step = 0.125
    with pytest.raises(LimitedPathError) as exc:
        continue_limited_transport(
            donor_root.case,
            donor_root.state,
            maximum_attempts=1,
            initial_transport_fraction=0.5,
            initial_transport_step=step,
            stop_after_target=True,
        )

    assert len(calls) == 1
    assert calls[0][0] == pytest.approx(0.625)
    np.testing.assert_array_equal(calls[0][1], donor_root.state)
    assert exc.value.last_result.transport_fraction == pytest.approx(0.625)
    assert exc.value.attempts[0]["status"] == "accepted_stage"
    assert len(audits) == 1


def test_bounded_transport_target_stops_after_failure_without_backoff(
    donor_root, monkeypatch
):
    import ehl_solver.limited_continuation as module

    calls = []

    def audit(*_args, **_kwargs):
        return {"numerically_accepted": True, "mass": {"relative_local_balance": 0.0}}

    def reject_one(_case, state, fraction, *_args, **_kwargs):
        calls.append((fraction, state.copy()))
        return (
            LimitedNewtonError("bounded target failed", state + 123.0, [], {}),
            {"status": "rejected_stage", "transport_fraction": fraction},
        )

    monkeypatch.setattr(module, "audit_limited_state", audit)
    monkeypatch.setattr(module, "_attempt", reject_one)
    with pytest.raises(LimitedPathError) as exc:
        continue_limited_transport(
            donor_root.case,
            donor_root.state,
            maximum_attempts=1,
            initial_transport_fraction=0.5,
            initial_transport_step=0.125,
            stop_after_target=True,
        )

    assert len(calls) == 1
    assert calls[0][0] == pytest.approx(0.625)
    np.testing.assert_array_equal(calls[0][1], donor_root.state)
    assert exc.value.last_result.transport_fraction == 0.5
    assert exc.value.attempts[0]["status"] == "rejected_stage"
    assert str(exc.value.last_failure) == "bounded target failed"


def test_transport_continuation_forwards_optional_correction_solver(
    donor_root, monkeypatch
):
    import ehl_solver.limited_continuation as module

    def marker(*_args, **_kwargs):
        return None

    seen = []

    def reject_stage(case, state, **kwargs):
        seen.append(kwargs["correction_solver"])
        raise LimitedNewtonError("injected stage failure", state, [], {})

    monkeypatch.setattr(module, "solve_limited_load", reject_stage)
    with pytest.raises(LimitedPathError):
        continue_limited_transport(
            donor_root.case,
            donor_root.state,
            maximum_attempts=1,
            correction_solver=marker,
        )
    assert seen == [marker]
    with pytest.raises(ValueError, match="options"):
        continue_limited_transport(
            donor_root.case,
            donor_root.state,
            correction_solver=object(),
        )


def test_stagnant_intermediate_retries_at_midpoint_from_last_accepted_root(
    donor_root, monkeypatch
):
    import ehl_solver.limited_continuation as module

    original = module.solve_limited_load
    seen = []

    def reject_stagnant(case, state, **kwargs):
        seen.append(
            (kwargs["transport_fraction"], state.copy(), kwargs["intermediate_stagnation_check"])
        )
        if kwargs["transport_fraction"] > 0:
            raise LimitedNewtonError(
                "Intermediate local mass balance stagnated", state + 123, [], {}
            )
        return original(case, state, **kwargs)

    monkeypatch.setattr(module, "solve_limited_load", reject_stagnant)
    with pytest.raises(LimitedPathError) as exc:
        continue_limited_transport(
            donor_root.case, donor_root.state, maximum_attempts=3,
            intermediate_stagnation_check=True,
        )
    assert [item[0] for item in seen] == [0, 0.5, 0.25]
    assert [item[2] for item in seen] == [False, True, True]
    np.testing.assert_array_equal(seen[1][1], seen[2][1])
    assert exc.value.attempts[1]["status"] == "rejected_stage"
    assert "stagnated" in exc.value.attempts[1]["reason"]


def test_continuation_option_and_seed_audit_failures(donor_root):
    from ehl_solver.limited_continuation import MAXIMUM_STAGE_ATTEMPTS, _options

    _options(MAXIMUM_STAGE_ATTEMPTS, None)
    with pytest.raises(ValueError):
        continue_limited_transport(
            donor_root.case, maximum_attempts=MAXIMUM_STAGE_ATTEMPTS + 1
        )
    with pytest.raises(ValueError):
        continue_limited_load(donor_root, float("nan"))
    damaged = replace(donor_root, state=donor_root.state * 1.01)
    with pytest.raises(ValueError):
        continue_limited_load(damaged, 51.0)


def test_stage_observer_isolation_and_failure(donor_root):
    calls = []

    def observer(i, case, fraction, result):
        calls.append(i)
        assert not result.state.flags.writeable
        result.audit["numerically_accepted"] = False

    with pytest.raises(LimitedPathError) as exc:
        continue_limited_transport(
            donor_root.case, donor_root.state, maximum_attempts=1, stage_observer=observer
        )
    assert calls == [0] and exc.value.last_result.audit["numerically_accepted"]

    def bad(*args):
        raise RuntimeError("checkpoint failure")

    with pytest.raises(LimitedObserverError):
        continue_limited_transport(donor_root.case, donor_root.state, stage_observer=bad)


def test_moment_control_bounds_each_tilt_update_and_absolute_tilt():
    case = FiniteRollerEHLCase(nx=9, ny=13)
    seed = finite_roller_hertz_seed(case)
    probe = LimitedLoadProbe(case, moment_target_n_m=0.0)
    state = np.r_[seed, 0.0]
    direction = np.zeros(probe.size)
    direction[-1] = 1.0
    assert fraction_to_boundary(probe, state, direction) == pytest.approx(0.1)

    state[-1] = 0.00049 / probe.angle_scale_rad
    assert fraction_to_boundary(probe, state, direction) == pytest.approx(0.0198)
    state[-1] = 0.0005 / probe.angle_scale_rad
    assert fraction_to_boundary(probe, state, direction) == 0.0
    state[-1] = 0.0005001 / probe.angle_scale_rad
    assert not probe.feasible(state)


def test_moment_path_stagnation_detects_flat_nonlinear_progress_only():
    history = [
        {"nonlinear_residual_l2": 1.0},
        {"nonlinear_residual_l2": 0.996},
        {"nonlinear_residual_l2": 0.991},
    ]
    assert _moment_path_stagnation(history, 2, 0.02) == {
        "window_corrections": 2,
        "relative_improvement": pytest.approx(0.009),
        "minimum_relative_improvement": 0.02,
        "detected": True,
    }
    improved = [
        {"nonlinear_residual_l2": 1.0},
        {"nonlinear_residual_l2": 0.98},
        {"nonlinear_residual_l2": 0.95},
    ]
    assert not _moment_path_stagnation(improved, 2, 0.02)["detected"]
