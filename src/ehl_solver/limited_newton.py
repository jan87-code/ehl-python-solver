"""Bounded experimental limited-capacity JFO/load Newton, CPU float64.

Case quantities are SI; state is interior P=p/pH,D=1-theta,h0/Href in
C order (ny,nx), +x mean entrainment; optional moment mode appends the
scaled angle. No projections or relaxed root gates.
A numerically accepted finite-grid root is not mesh/physical validation.
"""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import maximum_bipartite_matching

from ehl_solver.cavitating_newton import CavitatingLinearError, solve_cavitating_correction
from ehl_solver.limited_audit import audit_limited_state
from ehl_solver.limited_system import (
    MOMENT_ABSOLUTE_TOLERANCE_N_M,
    MOMENT_ANGLE_SCALE_RAD,
    MOMENT_MAX_ABS_TILT_RAD,
    MOMENT_MAX_ANGLE_STEP_RAD,
    MOMENT_NORMALIZED_TOLERANCE,
    LimitedLoadLinearization,
    LimitedLoadProbe,
)
from ehl_solver.property_load_newton import _content_bound_blockers
from ehl_solver.prototype import hertz_guess

_MASS_FILTER_MAX_TRIALS = 12
_MASS_FILTER_ALLOWANCE_FACTOR = 100.0
_MASS_FILTER_PROGRESS_REFINEMENTS = 4
_MASS_FILTER_PROGRESS_COMPLEMENTARITY_ALLOWANCE = 0.05
_MASS_FILTER_PROGRESS_NUMERIC_SLACK = 32 * np.finfo(np.float64).eps
_FORCE_RELATIVE_TOLERANCE = 1e-8
_COMPLEMENTARITY_TOLERANCE = 1e-10
_TRUST_REGION_MAX_TRIALS = 5
_TRUST_REGION_ACCEPTANCE_RATIO = 0.1
_TRUST_REGION_INITIAL_RADIUS_FRACTION = 0.5


@dataclass(frozen=True)
class LimitedNewtonResult:
    case: object
    state: np.ndarray
    history: tuple
    audit: dict
    transport_fraction: float = 1.0


class LimitedNewtonError(RuntimeError):
    def __init__(self, message, state, history, audit=None):
        super().__init__(message)
        self.state = np.array(state, dtype=np.float64, copy=True)
        self.history = deepcopy(tuple(history))
        self.audit = deepcopy(audit)


class LimitedObserverError(RuntimeError):
    pass


def fraction_to_boundary(probe, state, direction):
    """Original P,D tolerances and strict full-source film feasibility."""
    n = probe.n
    margin = state[: 2 * n] + 1e-10
    change = direction[: 2 * n]
    bound = 1.0
    falling = change < -margin
    if np.any(falling):
        bound = min(bound, 0.99 * float(np.min(margin[falling] / -change[falling])))
    velocity = direction[n : 2 * n]
    gap = 1 + 1e-10 - state[n : 2 * n]
    rising = velocity > gap
    if np.any(rising):
        bound = min(bound, 0.99 * float(np.min(gap[rising] / velocity[rising])))
    _, _, film = probe.fields(state)
    dh, _, _ = probe.directions(state, direction)
    gap = film - probe.system.problem.film_floor_m
    closing = dh < -gap
    if np.any(closing):
        bound = min(bound, 0.99 * float(np.min(gap[closing] / -dh[closing])))
    if probe.moment_control:
        angle = probe.angle_rad(state)
        angle_change = direction[-1] * probe.angle_scale_rad
        if angle_change != 0.0:
            bound = min(
                bound,
                MOMENT_MAX_ANGLE_STEP_RAD / abs(angle_change),
                0.99
                * (
                    MOMENT_MAX_ABS_TILT_RAD
                    - np.sign(angle_change) * angle
                )
                / abs(angle_change),
            )
    return max(0.0, bound)


def _line_search(probe, state, direction, merit, slope):
    trials = []
    bound = fraction_to_boundary(probe, state, direction)
    if not np.isfinite(slope) or slope >= 0:
        return None, trials, bound
    for k in range(24):
        alpha = 1.0 if k == 0 else bound * 2.0 ** (-(k - 1))
        trial = state + alpha * direction
        value = None
        accepted = False
        reason = "pressure/content/film infeasible"
        if alpha > 0 and probe.feasible(trial):
            try:
                r = probe.residual(trial)
            except (ValueError, FloatingPointError, OverflowError) as exc:
                reason = f"nonfinite/overflow trial residual: {type(exc).__name__}: {exc}"
            else:
                value = float(r @ r / (2 * probe.size))
                accepted = bool(
                    np.isfinite(value)
                    and value <= merit + 1e-4 * alpha * slope
                    and value < merit
                    and not np.array_equal(state, trial)
                )
                reason = (
                    "feasible Armijo candidate"
                    if accepted
                    else "Armijo/no resolved progress"
                )
        trials.append(
            dict(
                stage="full" if k == 0 else "affine_bound_backtrack",
                alpha=alpha,
                merit=value,
                accepted=False,
                reason=reason,
            )
        )
        if accepted:
            return trial, trials, bound
    return None, trials, bound


def _mass_filter_limits(current_audit, local_balance_tolerance):
    mass = current_audit["mass"]
    return {
        "relative_local_balance": max(
            _MASS_FILTER_ALLOWANCE_FACTOR * local_balance_tolerance,
            mass["relative_local_balance"],
        ),
        "relative_global_balance": max(
            _MASS_FILTER_ALLOWANCE_FACTOR * 1e-10,
            mass["relative_global_balance"],
        ),
        "force_relative_error": max(
            _MASS_FILTER_ALLOWANCE_FACTOR * _FORCE_RELATIVE_TOLERANCE,
            abs(current_audit["force_relative_error"]),
        ),
        "maximum_complementarity": max(
            _MASS_FILTER_ALLOWANCE_FACTOR * _COMPLEMENTARITY_TOLERANCE,
            mass["maximum_complementarity"],
        ),
    }


def _mass_filter_rejection_reasons(metrics, limits):
    reasons = []
    for key in (
        "relative_local_balance",
        "relative_global_balance",
        "force_relative_error",
        "maximum_complementarity",
    ):
        value = abs(metrics[key]) if key == "force_relative_error" else metrics[key]
        limit = limits[key]
        if not np.isfinite(value) or value > limit:
            reasons.append(f"{key}={value:.3e} exceeds filter bound {limit:.3e}")
    return reasons


def _mass_filter_line_search(
    probe,
    state,
    direction,
    merit,
    slope,
    current_audit,
    local_balance_tolerance,
):
    """Bounded Armijo search with separate mass, force, and JFO safeguards."""
    trials = []
    bound = fraction_to_boundary(probe, state, direction)
    if not np.isfinite(slope) or slope >= 0:
        return None, trials, bound

    alphas = [1.0]
    if 0 < bound < 1:
        alphas.append(bound)
    alpha = bound if 0 < bound <= 1 else 0.0
    while alpha > 0 and len(alphas) < _MASS_FILTER_MAX_TRIALS:
        alpha *= 0.5
        if alpha not in alphas:
            alphas.append(alpha)

    limits = _mass_filter_limits(current_audit, local_balance_tolerance)
    for index, alpha in enumerate(alphas):
        trial = state + alpha * direction
        value = None
        metrics = {"pressure_theta_film_feasible": False}
        reasons = []
        try:
            feasible = bool(probe.feasible(trial))
            if not feasible:
                reasons.append("pressure/content/film infeasible")
            else:
                residual = probe.residual(trial)
                trial_audit = audit_limited_state(probe, trial)
                mass = trial_audit["mass"]
                problem = probe.system.problem
                pressure_feasible = (
                    np.isfinite(trial_audit["minimum_pressure_pa"])
                    and trial_audit["minimum_pressure_pa"]
                    >= -1e-10 * problem.pressure_scale_pa
                )
                theta_feasible = (
                    np.isfinite(trial_audit["minimum_theta"])
                    and np.isfinite(trial_audit["maximum_theta"])
                    and trial_audit["minimum_theta"] >= -1e-10
                    and trial_audit["maximum_theta"] <= 1 + 1e-10
                )
                film_feasible = (
                    np.isfinite(trial_audit["minimum_film_m"])
                    and trial_audit["minimum_film_m"] > problem.film_floor_m
                )
                metrics = {
                    "pressure_theta_film_feasible": bool(
                        feasible
                        and pressure_feasible
                        and theta_feasible
                        and film_feasible
                    ),
                    "pressure_feasible": bool(pressure_feasible),
                    "theta_feasible": bool(theta_feasible),
                    "film_feasible": bool(film_feasible),
                    "minimum_pressure_pa": trial_audit["minimum_pressure_pa"],
                    "minimum_theta": trial_audit["minimum_theta"],
                    "maximum_theta": trial_audit["maximum_theta"],
                    "minimum_film_m": trial_audit["minimum_film_m"],
                    "relative_local_balance": mass["relative_local_balance"],
                    "relative_global_balance": mass["relative_global_balance"],
                    "force_relative_error": trial_audit["force_relative_error"],
                    "normalized_moment_residual": (
                        trial_audit["normalized_moment_residual"]
                    ),
                    "maximum_complementarity": mass["maximum_complementarity"],
                    "mass_residual_l2": float(np.linalg.norm(residual[: probe.n])),
                    "complementarity_residual_linf": float(
                        np.max(abs(residual[probe.n : 2 * probe.n]))
                    ),
                    "complementarity_branch_changes": int(
                        np.count_nonzero(
                            (state[: probe.n] >= state[probe.n : 2 * probe.n])
                            != (trial[: probe.n] >= trial[probe.n : 2 * probe.n])
                        )
                    ),
                }
                base_support = state[: probe.n] > 0.01 * np.max(state[: probe.n])
                trial_support = trial[: probe.n] > 0.01 * np.max(trial[: probe.n])
                metrics.update(
                    pressure_support_cells_before=int(np.count_nonzero(base_support)),
                    pressure_support_cells_after=int(np.count_nonzero(trial_support)),
                    pressure_support_cells_changed=int(
                        np.count_nonzero(base_support != trial_support)
                    ),
                )
                value = float(residual @ residual / (2 * probe.size))
                reasons.extend(_mass_filter_rejection_reasons(metrics, limits))
                if not metrics["pressure_theta_film_feasible"]:
                    reasons.append("pressure/theta/film feasibility failed")
                armijo = bool(
                    np.isfinite(value)
                    and value <= merit + 1e-4 * alpha * slope
                    and value < merit
                    and not np.array_equal(state, trial)
                )
                if not armijo:
                    reasons.append("Armijo/no resolved progress")
        except (ValueError, FloatingPointError, OverflowError) as exc:
            reasons.append(
                f"nonfinite/overflow trial audit: {type(exc).__name__}: {exc}"
            )
            armijo = False
        else:
            if not feasible:
                armijo = False

        accepted = bool(not reasons and armijo)
        if index == 0:
            stage = "full"
        elif alpha == bound:
            stage = "fraction_to_boundary"
        else:
            stage = "filter_backtrack"
        entry = dict(
            stage=stage,
            alpha=alpha,
            merit=value,
            accepted=False,
            reason="; ".join(reasons) if reasons else "mass-filtered Armijo candidate",
            armijo_satisfied=bool(armijo),
            filter_metrics=metrics,
            filter_limits=limits.copy(),
        )
        trials.append(entry)
        if accepted:
            entry["reason"] = "mass-filtered directional Armijo candidate"
            return trial, trials, bound
    return None, trials, bound


def _mass_filter_progress_line_search(
    probe,
    state,
    direction,
    merit,
    slope,
    current_audit,
    local_balance_tolerance,
):
    """Refine the largest feasible Armijo step with scale-aware block progress."""
    trials = []
    bound = fraction_to_boundary(probe, state, direction)
    if not np.isfinite(slope) or slope >= 0:
        return None, trials, bound

    alphas = [1.0]
    if 0 < bound < 1:
        alphas.append(bound)
    alpha = bound if 0 < bound <= 1 else 0.0
    while alpha > 0 and len(alphas) < _MASS_FILTER_MAX_TRIALS:
        alpha *= 0.5
        if alpha not in alphas:
            alphas.append(alpha)

    current_mass = current_audit["mass"]
    current_local = current_mass["relative_local_balance"]
    current_global = current_mass["relative_global_balance"]
    current_force = abs(current_audit["force_relative_error"])
    current_moment = abs(current_audit["normalized_moment_residual"])
    current_complementarity = current_mass["maximum_complementarity"]
    local_startup = current_local <= local_balance_tolerance
    global_startup = current_global <= 1e-10
    force_startup = current_force <= _FORCE_RELATIVE_TOLERANCE
    complementarity_startup = current_complementarity <= _COMPLEMENTARITY_TOLERANCE
    local_startup_limit = max(
        current_local, _MASS_FILTER_ALLOWANCE_FACTOR * local_balance_tolerance
    )
    global_startup_limit = max(
        current_global, _MASS_FILTER_ALLOWANCE_FACTOR * 1e-10
    )
    force_startup_limit = max(
        current_force, _MASS_FILTER_ALLOWANCE_FACTOR * _FORCE_RELATIVE_TOLERANCE
    )
    complementarity_startup_limit = max(
        current_complementarity,
        _MASS_FILTER_ALLOWANCE_FACTOR * _COMPLEMENTARITY_TOLERANCE,
    )
    moment_tolerance = min(
        MOMENT_NORMALIZED_TOLERANCE,
        MOMENT_ABSOLUTE_TOLERANCE_N_M / probe.moment_scale_n_m,
    )
    scales = {
        "relative_local_balance": max(current_local, local_balance_tolerance),
        "relative_global_balance": max(current_global, 1e-10),
        "force_relative_error": max(current_force, _FORCE_RELATIVE_TOLERANCE),
        "normalized_moment_residual": max(current_moment, moment_tolerance),
        "maximum_complementarity": max(
            current_complementarity, _COMPLEMENTARITY_TOLERANCE
        ),
    }

    def evaluate(alpha, index, *, refinement=False):
        trial = state + alpha * direction
        metrics = {"pressure_theta_film_feasible": False}
        reasons = []
        value = None
        armijo = False
        try:
            feasible = bool(probe.feasible(trial))
            if not feasible:
                reasons.append("pressure/content/film infeasible")
            else:
                residual = probe.residual(trial)
                trial_audit = audit_limited_state(probe, trial)
                mass = trial_audit["mass"]
                problem = probe.system.problem
                pressure_feasible = (
                    np.isfinite(trial_audit["minimum_pressure_pa"])
                    and trial_audit["minimum_pressure_pa"]
                    >= -1e-10 * problem.pressure_scale_pa
                )
                theta_feasible = (
                    np.isfinite(trial_audit["minimum_theta"])
                    and np.isfinite(trial_audit["maximum_theta"])
                    and trial_audit["minimum_theta"] >= -1e-10
                    and trial_audit["maximum_theta"] <= 1 + 1e-10
                )
                film_feasible = (
                    np.isfinite(trial_audit["minimum_film_m"])
                    and trial_audit["minimum_film_m"] > problem.film_floor_m
                )
                trial_moment = abs(trial_audit["normalized_moment_residual"])
                progress = {
                    "relative_local_balance": (
                        current_local - mass["relative_local_balance"]
                    )
                    / scales["relative_local_balance"],
                    "relative_global_balance": (
                        current_global - mass["relative_global_balance"]
                    )
                    / scales["relative_global_balance"],
                    "force_relative_error": (
                        current_force - abs(trial_audit["force_relative_error"])
                    )
                    / scales["force_relative_error"],
                    "normalized_moment_residual": (
                        current_moment - trial_moment
                    )
                    / scales["normalized_moment_residual"],
                    "maximum_complementarity": (
                        current_complementarity - mass["maximum_complementarity"]
                    )
                    / scales["maximum_complementarity"],
                }
                metrics = {
                    "pressure_theta_film_feasible": bool(
                        feasible
                        and pressure_feasible
                        and theta_feasible
                        and film_feasible
                    ),
                    "pressure_feasible": bool(pressure_feasible),
                    "theta_feasible": bool(theta_feasible),
                    "film_feasible": bool(film_feasible),
                    "minimum_pressure_pa": trial_audit["minimum_pressure_pa"],
                    "minimum_theta": trial_audit["minimum_theta"],
                    "maximum_theta": trial_audit["maximum_theta"],
                    "minimum_film_m": trial_audit["minimum_film_m"],
                    "relative_local_balance": mass["relative_local_balance"],
                    "relative_global_balance": mass["relative_global_balance"],
                    "force_relative_error": trial_audit["force_relative_error"],
                    "normalized_moment_residual": (
                        trial_audit["normalized_moment_residual"]
                    ),
                    "maximum_complementarity": mass["maximum_complementarity"],
                    "relative_progress": progress,
                    "progress_scales": scales.copy(),
                    "startup_mass_limits": {
                        "relative_local_balance": local_startup_limit,
                        "relative_global_balance": global_startup_limit,
                        "force_relative_error": force_startup_limit,
                        "maximum_complementarity": complementarity_startup_limit,
                    },
                    "mass_residual_l2": float(np.linalg.norm(residual[: probe.n])),
                    "complementarity_residual_linf": float(
                        np.max(abs(residual[probe.n : 2 * probe.n]))
                    ),
                    "complementarity_branch_changes": int(
                        np.count_nonzero(
                            (state[: probe.n] >= state[probe.n : 2 * probe.n])
                            != (trial[: probe.n] >= trial[probe.n : 2 * probe.n])
                        )
                    ),
                }
                base_support = state[: probe.n] > 0.01 * np.max(state[: probe.n])
                trial_support = trial[: probe.n] > 0.01 * np.max(trial[: probe.n])
                metrics["pressure_support_cells_changed"] = int(
                    np.count_nonzero(base_support != trial_support)
                )
                value = float(residual @ residual / (2 * probe.size))

                if local_startup:
                    if mass["relative_local_balance"] > local_startup_limit:
                        reasons.append("relative_local_balance exceeds startup allowance")
                elif progress["relative_local_balance"] < -_MASS_FILTER_PROGRESS_NUMERIC_SLACK:
                    reasons.append("relative_local_balance did not make progress")
                if global_startup:
                    if mass["relative_global_balance"] > global_startup_limit:
                        reasons.append("relative_global_balance exceeds startup allowance")
                elif progress["relative_global_balance"] < -_MASS_FILTER_PROGRESS_NUMERIC_SLACK:
                    reasons.append("relative_global_balance did not make progress")
                trial_force = abs(trial_audit["force_relative_error"])
                if force_startup:
                    if trial_force > force_startup_limit:
                        reasons.append("force_relative_error exceeds startup allowance")
                elif progress["force_relative_error"] < -_MASS_FILTER_PROGRESS_NUMERIC_SLACK:
                    reasons.append("force_relative_error did not make progress")
                if current_moment > moment_tolerance:
                    if progress["normalized_moment_residual"] <= 0:
                        reasons.append("normalized_moment_residual did not improve")
                elif (
                    progress["normalized_moment_residual"]
                    < -_MASS_FILTER_PROGRESS_NUMERIC_SLACK
                ):
                    reasons.append("normalized_moment_residual worsened")
                if complementarity_startup:
                    if (
                        mass["maximum_complementarity"]
                        > complementarity_startup_limit
                    ):
                        reasons.append(
                            "maximum_complementarity exceeds startup allowance"
                        )
                elif progress["maximum_complementarity"] < (
                    -_MASS_FILTER_PROGRESS_COMPLEMENTARITY_ALLOWANCE
                ):
                    reasons.append("maximum_complementarity worsened beyond 5%")
                scalar_metrics = (
                    mass["relative_local_balance"],
                    mass["relative_global_balance"],
                    mass["maximum_complementarity"],
                    trial_audit["force_relative_error"],
                    trial_audit["normalized_moment_residual"],
                    *progress.values(),
                )
                if not np.isfinite(scalar_metrics).all():
                    reasons.append("nonfinite scale-aware progress metric")
                if not metrics["pressure_theta_film_feasible"]:
                    reasons.append("pressure/theta/film feasibility failed")
                armijo = bool(
                    np.isfinite(value)
                    and value <= merit + 1e-4 * alpha * slope
                    and value < merit
                    and not np.array_equal(state, trial)
                )
                if not armijo:
                    reasons.append("Armijo/no resolved progress")
        except (ValueError, FloatingPointError, OverflowError) as exc:
            reasons.append(
                f"nonfinite/overflow trial audit: {type(exc).__name__}: {exc}"
            )

        accepted = bool(not reasons and armijo)
        if refinement:
            stage = "relative_progress_refinement"
        elif index == 0:
            stage = "full"
        elif alpha == bound:
            stage = "fraction_to_boundary"
        else:
            stage = "relative_progress_backtrack"
        entry = dict(
            stage=stage,
            alpha=alpha,
            merit=value,
            accepted=accepted,
            reason="; ".join(reasons) if reasons else "scale-aware progress candidate",
            armijo_satisfied=bool(armijo),
            filter_metrics=metrics,
        )
        return trial, entry

    best_trial = None
    best_entry = None
    rejected_alpha = None
    for index, alpha in enumerate(alphas):
        trial, entry = evaluate(alpha, index)
        trials.append(entry)
        if entry["accepted"]:
            best_trial, best_entry = trial, entry
            break
        rejected_alpha = alpha

    if best_trial is None:
        return None, trials, bound

    lower_alpha = best_entry["alpha"]
    upper_alpha = rejected_alpha
    for _index in range(_MASS_FILTER_PROGRESS_REFINEMENTS):
        if upper_alpha is None or upper_alpha <= lower_alpha:
            break
        alpha = 0.5 * (lower_alpha + upper_alpha)
        trial, entry = evaluate(alpha, len(trials), refinement=True)
        trials.append(entry)
        if entry["accepted"]:
            lower_alpha = alpha
            best_trial, best_entry = trial, entry
        else:
            upper_alpha = alpha

    best_entry["reason"] = "scale-aware mass-filtered Armijo candidate"
    return best_trial, trials, bound


def _scaled_trust_region_subproblem(jacobian, residual, radius):
    """Solve a small projected Gauss-Newton trust-region problem."""
    weighted_jacobian, weighted_residual = jacobian, residual
    gram = weighted_jacobian.T @ weighted_jacobian
    gradient = weighted_jacobian.T @ weighted_residual
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected_gradient = eigenvectors.T @ gradient
    cutoff = max(float(eigenvalues[-1]) * 1e-14, np.finfo(np.float64).tiny)

    def coefficients(regularization):
        denominator = eigenvalues + regularization
        values = np.zeros_like(projected_gradient)
        active = denominator > cutoff
        values[active] = -projected_gradient[active] / denominator[active]
        return eigenvectors @ values

    unconstrained = coefficients(0.0)
    if np.linalg.norm(unconstrained) <= radius:
        return unconstrained

    lower = 0.0
    upper = max(float(eigenvalues[-1]), float(np.linalg.norm(gradient)) / radius)
    upper = max(upper, np.finfo(np.float64).tiny)
    for _ in range(60):
        if np.linalg.norm(coefficients(upper)) <= radius:
            break
        upper *= 4.0
    else:
        raise FloatingPointError("Could not bracket the trust-region multiplier")

    for _ in range(60):
        middle = 0.5 * (lower + upper)
        candidate = coefficients(middle)
        if np.linalg.norm(candidate) > radius:
            lower = middle
        else:
            upper = middle
    return coefficients(upper)


def _scaled_trust_region_correction(
    probe,
    state,
    newton_direction,
    residual,
    current_audit,
    local_balance_tolerance,
):
    """Take a bounded projected trust-region step in the four state blocks."""
    if not probe.moment_control:
        raise ValueError("Trust-region globalization requires moment control")
    started = perf_counter()
    n = probe.n
    pressure_scale = max(float(np.sqrt(np.mean(state[:n] ** 2))), 1e-2)
    deficit_scale = max(float(np.sqrt(np.mean(state[n : 2 * n] ** 2))), 1e-2)
    group_specs = (
        ("pressure", slice(0, n), pressure_scale),
        ("theta_content", slice(n, 2 * n), deficit_scale),
        ("h0", slice(2 * n, 2 * n + 1), 1.0),
        ("alpha", slice(2 * n + 1, 2 * n + 2), 1.0),
    )
    basis, group_names, newton_coefficients = [], [], []
    for name, block, variable_scale in group_specs:
        values = newton_direction[block]
        group_norm = (
            float(np.sqrt(np.mean((values / variable_scale) ** 2)))
            if values.size > 1
            else float(abs(values[0]) / variable_scale)
        )
        if group_norm <= np.finfo(np.float64).tiny:
            continue
        column = np.zeros_like(newton_direction)
        column[block] = values / group_norm
        basis.append(column)
        group_names.append(name)
        newton_coefficients.append(group_norm)
    if not basis:
        return None, [], 0.0, np.zeros_like(newton_direction)

    current_mass = current_audit["mass"]
    current_local = current_mass["relative_local_balance"]
    current_global = current_mass["relative_global_balance"]
    current_force = abs(current_audit["force_relative_error"])
    current_moment = abs(current_audit["normalized_moment_residual"])
    current_complementarity = current_mass["maximum_complementarity"]
    moment_tolerance = min(
        MOMENT_NORMALIZED_TOLERANCE,
        MOMENT_ABSOLUTE_TOLERANCE_N_M / probe.moment_scale_n_m,
    )
    mass_residual_scale = max(
        float(np.linalg.norm(residual[:n])),
        np.sqrt(n) * local_balance_tolerance,
    )
    complementarity_residual_scale = max(
        float(np.linalg.norm(residual[n : 2 * n])),
        np.sqrt(n) * _COMPLEMENTARITY_TOLERANCE,
    )
    force_residual_scale = max(
        abs(float(residual[-2])), _FORCE_RELATIVE_TOLERANCE
    )
    moment_residual_scale = max(
        abs(float(residual[-1])), moment_tolerance
    )
    residual_weights = np.ones(probe.size, dtype=np.float64)
    residual_weights[:n] = 1.0 / mass_residual_scale
    residual_weights[n : 2 * n] = 1.0 / complementarity_residual_scale
    residual_weights[-2] = 1.0 / force_residual_scale
    residual_weights[-1] = 1.0 / moment_residual_scale
    weighted_residual = residual * residual_weights
    weighted_jacobian_columns = []
    jvp_started = perf_counter()
    for column in basis:
        weighted_jacobian_columns.append(
            probe.derivative(state, column) * residual_weights
        )
    jvp_seconds = perf_counter() - jvp_started
    weighted_jacobian = np.column_stack(weighted_jacobian_columns)
    full_scaled_norm = float(np.linalg.norm(newton_coefficients))
    radius = _TRUST_REGION_INITIAL_RADIUS_FRACTION * full_scaled_norm
    initial_radius = radius
    if not np.isfinite(radius) or radius <= np.finfo(np.float64).tiny:
        return None, [], 0.0, np.zeros_like(newton_direction)

    mass_startup = current_local <= local_balance_tolerance
    global_startup = current_global <= 1e-10
    force_startup = current_force <= _FORCE_RELATIVE_TOLERANCE
    complementarity_startup = current_complementarity <= _COMPLEMENTARITY_TOLERANCE
    current_weighted_merit = 0.5 * float(weighted_residual @ weighted_residual)
    trials = []
    last_direction = np.zeros_like(newton_direction)

    for _ in range(_TRUST_REGION_MAX_TRIALS):
        coefficients = _scaled_trust_region_subproblem(
            weighted_jacobian, weighted_residual, radius
        )
        direction = np.zeros_like(newton_direction)
        for coefficient, column in zip(coefficients, basis, strict=True):
            direction += coefficient * column
        last_direction = direction
        model_residual = weighted_residual + weighted_jacobian @ coefficients
        model_merit = 0.5 * float(model_residual @ model_residual)
        predicted_reduction = current_weighted_merit - model_merit
        bound = fraction_to_boundary(probe, state, direction)
        direction_scale = max(full_scaled_norm, np.finfo(np.float64).tiny)
        metrics = {
            "radius": radius,
            "scaled_step_norm": float(np.linalg.norm(coefficients)),
            "group_coefficients": dict(zip(group_names, coefficients.tolist(), strict=True)),
            "direction_change_fraction": float(
                np.linalg.norm(coefficients - np.asarray(newton_coefficients))
                / direction_scale
            ),
            "direction_cosine": float(
                np.dot(coefficients, newton_coefficients)
                / max(
                    np.linalg.norm(coefficients) * full_scaled_norm,
                    np.finfo(np.float64).tiny,
                )
            ),
            "predicted_weighted_merit": model_merit,
            "predicted_reduction": predicted_reduction,
            "initial_radius": initial_radius,
            "residual_block_scales": {
                "mass_l2": mass_residual_scale,
                "complementarity_l2": complementarity_residual_scale,
                "force_relative": force_residual_scale,
                "moment_normalized": moment_residual_scale,
            },
            "jvp_seconds": jvp_seconds,
        }
        reasons = []
        if predicted_reduction <= 0 or not np.isfinite(predicted_reduction):
            reasons.append("trust model predicts no residual reduction")
        if bound < 1.0 - _MASS_FILTER_PROGRESS_NUMERIC_SLACK:
            reasons.append("trust step exceeds fraction-to-boundary")
        trial = state + direction
        trial_audit = None
        trial_residual = None
        actual_reduction = None
        ratio = None
        feasible = bound >= 1.0 - _MASS_FILTER_PROGRESS_NUMERIC_SLACK
        if feasible:
            feasible = bool(probe.feasible(trial))
            if not feasible:
                reasons.append("pressure/content/film infeasible")
        if feasible:
            trial_residual = probe.residual(trial)
            trial_audit = audit_limited_state(probe, trial)
            weighted_trial_residual = trial_residual * residual_weights
            actual_merit = 0.5 * float(
                weighted_trial_residual @ weighted_trial_residual
            )
            actual_reduction = current_weighted_merit - actual_merit
            if predicted_reduction > 0:
                ratio = actual_reduction / predicted_reduction
            trial_mass = trial_audit["mass"]
            trial_local = trial_mass["relative_local_balance"]
            trial_global = trial_mass["relative_global_balance"]
            trial_force = abs(trial_audit["force_relative_error"])
            trial_moment = abs(trial_audit["normalized_moment_residual"])
            trial_complementarity = trial_mass["maximum_complementarity"]
            if not np.isfinite(
                [
                    actual_merit,
                    actual_reduction,
                    trial_local,
                    trial_global,
                    trial_force,
                    trial_moment,
                    trial_complementarity,
                ]
            ).all():
                reasons.append("nonfinite trust-region trial metric")
            tolerance_slack = _MASS_FILTER_PROGRESS_NUMERIC_SLACK
            local_progress = (
                current_local - trial_local
            ) / max(current_local, local_balance_tolerance)
            global_progress = (
                current_global - trial_global
            ) / max(current_global, 1e-10)
            moment_progress = (current_moment - trial_moment) / max(
                current_moment, moment_tolerance
            )
            complementarity_progress = (
                current_complementarity - trial_complementarity
            ) / max(current_complementarity, _COMPLEMENTARITY_TOLERANCE)
            local_ok = (
                trial_local <= max(current_local, 100 * local_balance_tolerance)
                if mass_startup
                else local_progress > tolerance_slack
            )
            global_ok = (
                trial_global <= max(current_global, 100 * 1e-10)
                if global_startup
                else global_progress > tolerance_slack
            )
            force_ok = (
                trial_force <= max(current_force, 100 * _FORCE_RELATIVE_TOLERANCE)
                if force_startup
                else trial_force <= current_force * (1 + tolerance_slack)
            )
            moment_ok = (
                moment_progress > tolerance_slack
                if current_moment > moment_tolerance
                else moment_progress >= -tolerance_slack
            )
            complementarity_ok = (
                trial_complementarity
                <= max(current_complementarity, 100 * _COMPLEMENTARITY_TOLERANCE)
                if complementarity_startup
                else complementarity_progress
                >= -_MASS_FILTER_PROGRESS_COMPLEMENTARITY_ALLOWANCE
            )
            branch_changes = int(
                np.count_nonzero(
                    (state[:n] >= state[n : 2 * n])
                    != (trial[:n] >= trial[n : 2 * n])
                )
            )
            support_before = state[:n] > 0.01 * np.max(state[:n])
            support_after = trial[:n] > 0.01 * np.max(trial[:n])
            metrics.update(
                actual_weighted_merit=actual_merit,
                actual_reduction=actual_reduction,
                actual_to_predicted_ratio=ratio,
                relative_local_balance=trial_local,
                relative_global_balance=trial_global,
                force_relative_error=trial_audit["force_relative_error"],
                normalized_moment_residual=trial_audit[
                    "normalized_moment_residual"
                ],
                maximum_complementarity=trial_complementarity,
                relative_local_progress=local_progress,
                relative_global_progress=global_progress,
                relative_moment_progress=moment_progress,
                relative_complementarity_progress=complementarity_progress,
                pressure_theta_film_feasible=feasible,
                minimum_film_m=trial_audit["minimum_film_m"],
                changed_complementarity_branches=branch_changes,
                changed_pressure_support_cells=int(
                    np.count_nonzero(support_before != support_after)
                ),
                actual_mass_residual_l2=float(np.linalg.norm(trial_residual[:n])),
                predicted_mass_residual_l2=float(
                    np.linalg.norm(model_residual[:n] / residual_weights[:n])
                ),
            )
            if actual_reduction <= 0:
                reasons.append("actual scaled residual did not decrease")
            if ratio is None or ratio < _TRUST_REGION_ACCEPTANCE_RATIO:
                reasons.append("actual/predicted reduction ratio below 0.1")
            if not local_ok:
                reasons.append("local mass did not make bounded progress")
            if not global_ok:
                reasons.append("global mass did not make bounded progress")
            if not force_ok:
                reasons.append("force residual regressed")
            if not moment_ok:
                reasons.append("moment residual did not improve")
            if not complementarity_ok:
                reasons.append("JFO complementarity exceeded its allowance")
        entry = {
            "stage": "scaled_trust_region",
            "radius": radius,
            "merit": (
                0.5 * float(trial_residual @ trial_residual / probe.size)
                if trial_residual is not None
                else None
            ),
            "accepted": not reasons,
            "reason": "; ".join(reasons) if reasons else "accepted trust-region step",
            "armijo_satisfied": None,
            "trust_region_metrics": metrics,
        }
        trials.append(entry)
        if entry["accepted"]:
            metrics["cumulative_jvp_seconds"] = jvp_seconds
            metrics["total_wall_seconds"] = perf_counter() - started
            entry["alpha"] = 1.0
            return trial, trials, bound, direction
        radius *= 0.5

    if trials:
        trials[-1]["trust_region_metrics"]["initial_radius"] = initial_radius
        trials[-1]["trust_region_metrics"]["cumulative_jvp_seconds"] = jvp_seconds
        trials[-1]["trust_region_metrics"]["total_wall_seconds"] = (
            perf_counter() - started
        )
    return None, trials, bound, last_direction


def _structural_content_pivots(model, full):
    """Recovery constraints for unmatched free-content columns; no state change."""
    matrix = model.frozen_matrix(model.state)
    n = model.n
    reduced = (
        matrix[:n, :n] @ diags(full.astype(float))
        + matrix[:n, n : 2 * n] @ diags((~full).astype(float))
    ).tocsr()
    reduced.eliminate_zeros()
    matching = maximum_bipartite_matching(reduced, perm_type="row")
    return np.flatnonzero((matching < 0) & (~full))


def _moment_path_stagnation(history, window, minimum_relative_improvement):
    if window is None or len(history) <= window:
        return None
    initial = float(history[-window - 1]["nonlinear_residual_l2"])
    final = float(history[-1]["nonlinear_residual_l2"])
    improvement = (initial - final) / max(initial, np.finfo(np.float64).tiny)
    return {
        "window_corrections": window,
        "relative_improvement": improvement,
        "minimum_relative_improvement": minimum_relative_improvement,
        "detected": improvement < minimum_relative_improvement,
    }


def solve_limited_load(
    case,
    initial_state=None,
    *,
    maximum_iterations=30,
    maximum_krylov_cycles=10,
    gmres_restart=60,
    workspace_limit_bytes=2**30,
    active_recovery=True,
    preconditioner="local",
    state_observer=None,
    diagnostic_observer=None,
    heartbeat_observer=None,
    correction_solver=None,
    transport_fraction=1.0,
    reference_recovery=False,
    local_balance_tolerance=1e-10,
    intermediate_stagnation_check=False,
    moment_target_n_m=None,
    globalization="armijo",
    angle_scale_rad=MOMENT_ANGLE_SCALE_RAD,
    moment_stagnation_window=None,
    moment_stagnation_minimum_improvement=0.02,
):
    """Experimental bounded solve from an explicitly unaccepted ND guess.

    At most 30 corrections, 8 frozen models/correction, 10 GMRES cycles
    with a restart length from 1 to 60 and 24 default line-search trials.
    The opt-in ``mass_filter`` globalization uses at most 12 trials. The
    ``mass_filter_progress`` experiment adds bounded scale-aware refinement;
    ``trust_region`` solves a four-block projected Gauss-Newton subproblem.
    All experiments retain the same final root gates.
    Original min/force residuals and the true one-sided derivative govern all nonlinear merit
    checks, even when a recovery model selects different complementary rows.
    An optional correction callback replaces only the linear solve; its
    returned timings are retained with that frozen-model attempt.
    """
    if (
        type(maximum_iterations) is not int
        or not 0 <= maximum_iterations <= 30
        or type(maximum_krylov_cycles) is not int
        or not 1 <= maximum_krylov_cycles <= 10
        or type(gmres_restart) is not int
        or not 1 <= gmres_restart <= 60
        or type(workspace_limit_bytes) is not int
        or workspace_limit_bytes < 1
        or isinstance(local_balance_tolerance, bool)
        or not np.isfinite(local_balance_tolerance)
        or not 0 < local_balance_tolerance <= 1e-10
        or type(reference_recovery) is not bool
        or type(intermediate_stagnation_check) is not bool
        or (
            moment_stagnation_window is not None
            and (
                type(moment_stagnation_window) is not int
                or moment_stagnation_window < 1
            )
        )
        or isinstance(moment_stagnation_minimum_improvement, bool)
        or not isinstance(moment_stagnation_minimum_improvement, (int, float, np.number))
        or not np.isfinite(moment_stagnation_minimum_improvement)
        or not 0 <= moment_stagnation_minimum_improvement < 1
        or type(active_recovery) is not bool
        or globalization
        not in ("armijo", "mass_filter", "mass_filter_progress", "trust_region")
        or preconditioner not in ("material", "local")
        or (state_observer is not None and not callable(state_observer))
        or (diagnostic_observer is not None and not callable(diagnostic_observer))
        or (heartbeat_observer is not None and not callable(heartbeat_observer))
        or (correction_solver is not None and not callable(correction_solver))
    ):
        raise ValueError("Invalid bounded Newton/Krylov/recovery/observer options")
    probe = LimitedLoadProbe(
        case,
        transport_fraction=transport_fraction,
        workspace_limit_bytes=workspace_limit_bytes,
        moment_target_n_m=moment_target_n_m,
        angle_scale_rad=angle_scale_rad,
    )
    if globalization in (
        "mass_filter",
        "mass_filter_progress",
        "trust_region",
    ) and not probe.moment_control:
        raise ValueError("Experimental globalization requires moment control")
    if intermediate_stagnation_check and not 0 < probe.transport_fraction < 1:
        raise ValueError("Stagnation rejection is only valid for intermediate transport stages")
    if moment_stagnation_window is not None and not probe.moment_control:
        raise ValueError("Moment-path stagnation checks require moment control")
    initial = hertz_guess(case, probe.system)[0] if initial_state is None else np.array(
        initial_state, dtype=np.float64, copy=True
    )
    if probe.moment_control and initial.shape == (probe.system.size,):
        state = np.r_[initial, case.axial_tilt_rad / probe.angle_scale_rad]
    else:
        state = initial
    if state.shape != (probe.size,) or not np.all(np.isfinite(state)):
        raise ValueError(
            "Finite full P,D,h0/Href[/scaled angle] initial state required"
        )
    history = []
    mass_balance_history = []
    audit = None
    guide = np.zeros_like(state)

    def report_heartbeat(stage, iteration, *, emit=True, **metrics):
        if heartbeat_observer is None:
            return
        try:
            heartbeat_observer(
                stage=stage, iteration=iteration, emit=emit, **metrics
            )
        except Exception as exc:
            raise LimitedObserverError(
                "Heartbeat observer failed; numerical solve not continued"
            ) from exc

    try:
        for iteration in range(maximum_iterations + 1):
            report_heartbeat(
                "correction_start",
                iteration,
                maximum_newton_iterations=maximum_iterations,
                maximum_gmres_iterations=maximum_krylov_cycles * gmres_restart,
            )
            report_heartbeat("audit", iteration)
            if not probe.feasible(state):
                raise RuntimeError("Initial/current state violates original feasibility")
            audit = audit_limited_state(probe, state)
            audit["requested_local_balance_tolerance"] = local_balance_tolerance
            audit["requested_tolerance_satisfied"] = (
                audit["mass"]["relative_local_balance"] <= local_balance_tolerance
            )
            if intermediate_stagnation_check:
                balance = audit["mass"]["relative_local_balance"]
                if not np.isfinite(balance):
                    raise RuntimeError(
                        "Nonfinite relative local mass balance during stagnation check"
                    )
                mass_balance_history.append(balance)
                if len(mass_balance_history) > 5:
                    previous = mass_balance_history[-6]
                    stagnant = (
                        balance > local_balance_tolerance
                        and balance > 0.9 * previous
                    )
                    audit["intermediate_stagnation"] = dict(
                        window_corrections=5,
                        previous_relative_local_balance=previous,
                        current_relative_local_balance=balance,
                        required_reduction_fraction=0.1,
                        detected=stagnant,
                    )
            report_heartbeat(
                "audit_complete",
                iteration,
                audit_mass_maximum=audit["mass"]["mass_maximum"],
                relative_local_balance=audit["mass"]["relative_local_balance"],
                force_relative_error=audit["force_relative_error"],
                requested_tolerance_satisfied=audit[
                    "requested_tolerance_satisfied"
                ],
            )
            if state_observer is not None:
                report_heartbeat("checkpoint", iteration)
                snapshot = state.copy()
                snapshot.setflags(write=False)
                try:
                    state_observer(iteration, snapshot, deepcopy(audit))
                except Exception as exc:
                    raise LimitedObserverError(
                        "State observer failed; numerical solve not continued"
                    ) from exc
                report_heartbeat("checkpoint_complete", iteration)
            if audit["numerically_accepted"] and audit["requested_tolerance_satisfied"]:
                report_heartbeat("final_audit", iteration)
                final = audit_limited_state(probe, state, direct=True)
                final["requested_local_balance_tolerance"] = local_balance_tolerance
                final["requested_tolerance_satisfied"] = (
                    final["mass"]["relative_local_balance"] <= local_balance_tolerance
                )
                audit = final
                if not final["numerically_accepted"] or not final["requested_tolerance_satisfied"]:
                    raise RuntimeError("Independent direct elastic/final SI audit disagrees")
                report_heartbeat("accepted", iteration, emit=True)
                snapshot = state.copy()
                snapshot.setflags(write=False)
                return LimitedNewtonResult(
                    case, snapshot, tuple(history), final, probe.transport_fraction
                )
            if audit.get("intermediate_stagnation", {}).get("detected", False):
                report_heartbeat(
                    "intermediate_stagnation", iteration, emit=True,
                    warning="less_than_10_percent_mass_reduction_over_5_corrections",
                    relative_local_balance=balance,
                    previous_relative_local_balance=previous,
                )
                raise RuntimeError(
                    "Intermediate local mass balance stagnated: less than 10% reduction "
                    "over 5 corrections"
                )
            if iteration == maximum_iterations:
                raise RuntimeError("Limited Newton correction budget exhausted")
            residual = probe.residual(state)
            merit = float(residual @ residual / (2 * probe.size))
            record = dict(
                iteration=iteration,
                globalization=globalization,
                merit=merit,
                nonlinear_residual_l2=float(np.linalg.norm(residual)),
                nonlinear_residual_linf=float(np.max(abs(residual))),
                mass_residual_linf=float(np.max(abs(residual[: probe.n]))),
                complementarity_residual_linf=float(
                    np.max(abs(residual[probe.n : 2 * probe.n]))
                ),
                force_residual=float(
                    residual[-2] if probe.moment_control else residual[-1]
                ),
                audit=audit,
                models=[],
            )
            if probe.moment_control:
                record["moment_residual_normalized"] = float(residual[-1])
            history.append(record)
            if probe.moment_control and moment_stagnation_window is not None:
                stagnation = _moment_path_stagnation(
                    history,
                    moment_stagnation_window,
                    moment_stagnation_minimum_improvement,
                )
                if stagnation is not None:
                    record["moment_path_stagnation"] = stagnation
                    if stagnation["detected"]:
                        report_heartbeat(
                            "moment_path_stagnation",
                            iteration,
                            emit=True,
                            **stagnation,
                        )
                        raise RuntimeError(
                            "Moment continuation stagnated: nonlinear residual "
                            f"improvement {stagnation['relative_improvement']:.3e} "
                            f"over {moment_stagnation_window} corrections is below "
                            f"{moment_stagnation_minimum_improvement:.3e}"
                        )
            report_heartbeat(
                "setup",
                iteration,
                nonlinear_residual_l2=record["nonlinear_residual_l2"],
                nonlinear_residual_linf=record["nonlinear_residual_linf"],
            )
            full = (state[: probe.n] >= state[probe.n : 2 * probe.n]).copy()
            seen = set()
            best = None
            mode = preconditioner
            reference = None
            reference_alpha = 0.0
            for recovery in range(8 if active_recovery else 1):
                report_heartbeat("model_setup", iteration, recovery=recovery)
                model = LimitedLoadLinearization(
                    case,
                    state,
                    guide,
                    preconditioner=mode,
                    active_full=full,
                    transport_fraction=probe.transport_fraction,
                    reference_state=reference,
                    workspace_limit_bytes=workspace_limit_bytes,
                    moment_target_n_m=probe.moment_target_n_m,
                    angle_scale_rad=probe.angle_scale_rad,
                )
                key = model.signature()
                if key in seen:
                    break
                seen.add(key)
                entry = dict(
                    recovery=recovery,
                    preconditioner=mode,
                    guide=guide.copy(),
                    active_full=full.copy(),
                    status="linear_pending",
                    reference_alpha=reference_alpha,
                    trials=[],
                )
                record["models"].append(entry)
                try:
                    correction_options = dict(
                        krylov_rtol=1e-9,
                        maximum_krylov_cycles=maximum_krylov_cycles,
                        gmres_restart=gmres_restart,
                        schur_tolerance=1e-10,
                    )
                    if heartbeat_observer is not None:
                        def correction_progress(_iteration=iteration, **progress):
                            stage = progress.pop("stage", "gmres")
                            emit = progress.pop("emit", False)
                            report_heartbeat(
                                stage, _iteration, emit=emit, **progress
                            )

                        correction_options["progress_callback"] = correction_progress
                    report_heartbeat("linear_solve", iteration, recovery=recovery)
                    solver = (
                        solve_cavitating_correction
                        if correction_solver is None else correction_solver
                    )
                    linear = solver(model, state, **correction_options)
                except CavitatingLinearError as exc:
                    entry.update(
                        status="linear_rejected", reason=str(exc), diagnostics=exc.diagnostics
                    )
                    report_heartbeat(
                        "linear_rejected",
                        iteration,
                        recovery=recovery,
                        warning=str(exc),
                    )
                    report_heartbeat("structural_matching", iteration, recovery=recovery, emit=True)
                    pivots = (
                        _structural_content_pivots(model, full)
                        if active_recovery
                        else np.array([], dtype=int)
                    )
                    report_heartbeat(
                        "structural_matching_complete", iteration, recovery=recovery,
                        pivot_count=len(pivots), emit=True,
                    )
                    entry["structural_content_pivots"] = pivots.tolist()
                    if len(pivots):
                        full = full.copy()
                        full[pivots] = True
                    else:
                        mode = "material" if mode == "local" else "local"
                    continue
                direction = linear.direction
                report_heartbeat("correction_verification", iteration, recovery=recovery)
                model_residual = model.residual(state)
                measured = float(
                    np.linalg.norm(model.jacobian_vector(state, direction) + model_residual)
                    / max(np.linalg.norm(model_residual), 1e-300)
                )
                entry.update(
                    status="linear_solved",
                    direction=direction.copy(),
                    linear_true_residual=measured,
                    linear_true_residuals=linear.linear_true_residuals,
                    linear_iterations=linear.linear_iterations,
                    krylov_histories=linear.krylov_histories,
                    used_bordered_fallback=linear.used_bordered_fallback,
                    schur_indicator=linear.schur_indicator,
                    field_setup_failures=linear.field_setup_failures,
                    linear_solver_timings=getattr(linear, "timings", None),
                )
                if probe.moment_control:
                    entry.update(
                        h0_correction_m=float(
                            direction[-2] * probe.system.problem.film_scale_m
                        ),
                        alpha_correction_rad=float(
                            direction[-1] * probe.angle_scale_rad
                        ),
                        field_correction_l2=float(
                            np.linalg.norm(direction[: 2 * probe.n])
                        ),
                        independently_recomputed_linear_true_residual=measured,
                    )
                if not np.isfinite(measured) or measured > 5e-9:
                    entry.update(
                        status="linear_rejected",
                        reason="Independent reconstructed correction failed",
                    )
                    mode = "material" if mode == "local" else "local"
                    continue
                report_heartbeat(
                    "line_search",
                    iteration,
                    recovery=recovery,
                    linear_iterations=linear.linear_iterations,
                    linear_true_residual=measured,
                    correction_norm_l2=float(np.linalg.norm(direction)),
                )
                slope = (
                    None
                    if globalization == "trust_region"
                    else float(
                        residual @ probe.derivative(state, direction) / probe.size
                    )
                )
                report_heartbeat(
                    "line_search_trials", iteration, recovery=recovery, emit=False
                )
                entry["slope"] = slope
                if globalization == "trust_region":
                    (
                        trial,
                        trials,
                        bound,
                        direction,
                    ) = _scaled_trust_region_correction(
                        probe,
                        state,
                        direction,
                        residual,
                        audit,
                        local_balance_tolerance,
                    )
                    entry["trust_region_step_l2"] = float(np.linalg.norm(direction))
                    entry["trust_region_applied_h0_correction_m"] = float(
                        direction[-2] * probe.system.problem.film_scale_m
                    )
                    entry["trust_region_applied_alpha_correction_rad"] = float(
                        direction[-1] * probe.angle_scale_rad
                    )
                elif globalization == "mass_filter":
                    trial, trials, bound = _mass_filter_line_search(
                        probe,
                        state,
                        direction,
                        merit,
                        slope,
                        audit,
                        local_balance_tolerance,
                    )
                elif globalization == "mass_filter_progress":
                    trial, trials, bound = _mass_filter_progress_line_search(
                        probe,
                        state,
                        direction,
                        merit,
                        slope,
                        audit,
                        local_balance_tolerance,
                    )
                else:
                    trial, trials, bound = _line_search(
                        probe, state, direction, merit, slope
                    )
                entry.update(trials=trials, fraction_to_boundary=bound)
                report_heartbeat("active_set_recovery", iteration, recovery=recovery, emit=False)
                predicted = state + direction
                proposed = full.copy()
                proposed[predicted[: probe.n] < -1e-10] = False
                proposed[predicted[probe.n : 2 * probe.n] < -1e-10] = True
                blockers = _content_bound_blockers(state, direction, probe.n)
                blockers = blockers[~full[blockers]]
                entry["content_bound_pivots"] = blockers.tolist()
                if len(blockers):
                    proposed = full.copy()
                    proposed[blockers] = True
                if trial is not None:
                    candidate = trials[-1]
                    if best is None or candidate["merit"] < best[2]["merit"]:
                        best = (trial.copy(), entry, candidate)
                    if candidate["alpha"] >= 0.1 or not active_recovery:
                        break
                guide = direction.copy()
                same_active = np.array_equal(full, proposed)
                full = proposed
                reference = None
                reference_alpha = 0.0
                if reference_recovery and same_active:
                    radii = (1e-3, 1e-4, 1e-2, 1e-5)
                    reference_alpha = min(
                        radii[(recovery // 2) % len(radii)],
                        0.5 * fraction_to_boundary(probe, state, guide),
                    )
                    candidate_reference = state + reference_alpha * guide
                    if reference_alpha > 0 and probe.feasible(candidate_reference):
                        reference = candidate_reference
                    else:
                        reference_alpha = 0.0
            if best is None:
                if diagnostic_observer is not None:
                    report_heartbeat("diagnostic_checkpoint", iteration)
                    try:
                        diagnostic_observer(iteration, record)
                    except Exception as exc:
                        raise LimitedObserverError(
                            "Diagnostic observer failed; numerical solve not continued"
                        ) from exc
                report_heartbeat(
                    "correction_failed",
                    iteration,
                    recovery_models=len(record["models"]),
                    warning="all_bounded_recovery_models_exhausted",
                )
                raise RuntimeError("All bounded limited/active recovery models exhausted")
            trial, entry, candidate = best
            candidate.update(
                accepted=True,
                reason=(
                    "Accepted bounded trust-region candidate"
                    if globalization == "trust_region"
                    else
                    "Accepted best scale-aware mass-filtered Armijo trial"
                    if globalization == "mass_filter_progress"
                    else "Accepted best mass-filtered directional Armijo trial"
                    if globalization == "mass_filter"
                    else "Accepted best feasible directional Armijo trial"
                ),
            )
            record["accepted_recovery"] = entry["recovery"]
            record["accepted_alpha"] = candidate["alpha"]
            record["accepted_merit"] = candidate["merit"]
            if probe.moment_control:
                if globalization == "trust_region":
                    record["accepted_h0_correction_m"] = entry[
                        "trust_region_applied_h0_correction_m"
                    ]
                    record["accepted_alpha_correction_rad"] = entry[
                        "trust_region_applied_alpha_correction_rad"
                    ]
                    record["accepted_trust_region_metrics"] = candidate[
                        "trust_region_metrics"
                    ]
                else:
                    record["accepted_h0_correction_m"] = (
                        candidate["alpha"] * entry["h0_correction_m"]
                    )
                    record["accepted_alpha_correction_rad"] = (
                        candidate["alpha"] * entry["alpha_correction_rad"]
                    )
                record["field_correction_l2"] = entry["field_correction_l2"]
                record["independently_recomputed_linear_true_residual"] = (
                    entry["independently_recomputed_linear_true_residual"]
                )
            guide = trial - state
            state = trial
            if diagnostic_observer is not None:
                report_heartbeat("diagnostic_checkpoint", iteration)
                try:
                    diagnostic_observer(iteration, record)
                except Exception as exc:
                    raise LimitedObserverError(
                        "Diagnostic observer failed; numerical solve not continued"
                    ) from exc
            report_heartbeat(
                "correction_complete",
                iteration,
                accepted_recovery=entry["recovery"],
                accepted_step_alpha=candidate["alpha"],
                nonlinear_residual_l2=record["nonlinear_residual_l2"],
                nonlinear_residual_linf=record["nonlinear_residual_linf"],
                correction_norm_l2=float(np.linalg.norm(entry["direction"])),
                force_residual=record["force_residual"],
                moment_residual_normalized=record.get(
                    "moment_residual_normalized"
                ),
                accepted_h0_correction_m=record.get("accepted_h0_correction_m"),
                accepted_alpha_correction_rad=record.get(
                    "accepted_alpha_correction_rad"
                ),
            )
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        if isinstance(exc, LimitedObserverError):
            raise
        raise LimitedNewtonError(str(exc), state, history, audit) from exc
    raise AssertionError("Unreachable bounded Newton exit")
