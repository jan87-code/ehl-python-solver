import pytest

from ehl_solver.moment_continuation import BoundedMomentContinuation


def test_bounded_moment_continuation_advances_only_accepted_targets():
    path = BoundedMomentContinuation()
    accepted = []

    while (target := path.propose()) is not None:
        accepted.append(target)
        path.accept(target)

    assert accepted == pytest.approx(
        [0.015625, 0.046875, 0.109375, 0.234375, 0.359375, 0.484375, 0.5]
    )
    assert path.complete
    assert path.accepted_fraction == pytest.approx(0.5)
    assert path.propose() is None


def test_failed_target_is_retried_from_last_accepted_fraction_at_half_step():
    path = BoundedMomentContinuation()

    first = path.propose()
    path.reject(first)
    assert path.accepted_fraction == 0.0

    retry = path.propose()
    assert retry == pytest.approx(first / 2)
    path.accept(retry)
    assert path.accepted_fraction == pytest.approx(retry)
    assert path.consecutive_failures == 0

    next_target = path.propose()
    assert next_target == pytest.approx(retry + first)


def test_repeated_failures_stop_without_advancing_the_accepted_path():
    path = BoundedMomentContinuation(maximum_consecutive_failures=2)

    for _ in range(2):
        target = path.propose()
        path.reject(target)

    assert path.accepted_fraction == 0.0
    assert path.stop_reason == "repeated_target_failures"
    assert path.propose() is None


@pytest.mark.parametrize(
    "options",
    [
        {"initial_step_fraction": 0.0},
        {"maximum_step_fraction": 0.0},
        {"maximum_step_fraction": 0.01},
        {"minimum_step_fraction": 0.2},
        {"maximum_attempts": 0},
        {"maximum_consecutive_failures": 0},
    ],
)
def test_moment_continuation_rejects_invalid_bounds(options):
    with pytest.raises(ValueError, match="invalid bounded continuation limits"):
        BoundedMomentContinuation(**options)
