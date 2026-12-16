"""Bounded experimental limited-capacity JFO/load Newton, CPU float64.

Case quantities are SI; state is interior P=p/pH,D=1-theta,h0/Href in
C order (ny,nx), +x mean entrainment; optional moment mode appends the
scaled angle. No projections or relaxed root gates.
A numerically accepted finite-grid root is not mesh/physical validation.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import maximum_bipartite_matching

from ehl_solver.cavitating_newton import CavitatingLinearError, solve_cavitating_correction
from ehl_solver.limited_audit import audit_limited_state
from ehl_solver.limited_system import (
    MOMENT_ANGLE_SCALE_RAD,
    MOMENT_MAX_ABS_TILT_RAD,
    MOMENT_MAX_ANGLE_STEP_RAD,
    LimitedLoadLinearization,
    LimitedLoadProbe,
)
from ehl_solver.property_load_newton import _content_bound_blockers
from ehl_solver.prototype import hertz_guess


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
    angle_scale_rad=MOMENT_ANGLE_SCALE_RAD,
    moment_stagnation_window=None,
    moment_stagnation_minimum_improvement=0.02,
):
    """Experimental bounded solve from an explicitly unaccepted ND guess.

    At most 30 corrections, 8 frozen models/correction, 10 GMRES cycles
    with a restart length from 1 to 60 and 24 full/affine line-search trials.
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
                slope = float(residual @ probe.derivative(state, direction) / probe.size)
                report_heartbeat(
                    "line_search_trials", iteration, recovery=recovery, emit=False
                )
                entry["slope"] = slope
                trial, trials, bound = _line_search(probe, state, direction, merit, slope)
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
                accepted=True, reason="Accepted best feasible directional Armijo trial"
            )
            record["accepted_recovery"] = entry["recovery"]
            record["accepted_alpha"] = candidate["alpha"]
            record["accepted_merit"] = candidate["merit"]
            if probe.moment_control:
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
