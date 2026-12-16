"""Bounded target-step controller for finite-roller moment continuation."""

import math


class BoundedMomentContinuation:
    """Track accepted target fractions and shrink steps after failed roots."""

    def __init__(
        self,
        *,
        maximum_fraction=0.5,
        initial_step_fraction=0.015625,
        maximum_step_fraction=0.125,
        minimum_step_fraction=0.00390625,
        maximum_attempts=24,
        maximum_consecutive_failures=3,
    ):
        values = (
            maximum_fraction,
            initial_step_fraction,
            maximum_step_fraction,
            minimum_step_fraction,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("continuation fractions must be finite numbers")
        if (
            maximum_fraction <= 0
            or initial_step_fraction <= 0
            or initial_step_fraction > maximum_step_fraction
            or maximum_step_fraction > maximum_fraction
            or minimum_step_fraction <= 0
            or minimum_step_fraction > initial_step_fraction
            or type(maximum_attempts) is not int
            or maximum_attempts < 1
            or type(maximum_consecutive_failures) is not int
            or maximum_consecutive_failures < 1
        ):
            raise ValueError("invalid bounded continuation limits")
        self.maximum_fraction = float(maximum_fraction)
        self.initial_step_fraction = float(initial_step_fraction)
        self.maximum_step_fraction = float(maximum_step_fraction)
        self.minimum_step_fraction = float(minimum_step_fraction)
        self.maximum_attempts = maximum_attempts
        self.maximum_consecutive_failures = maximum_consecutive_failures
        self.accepted_fraction = 0.0
        self.step_fraction = self.initial_step_fraction
        self.attempts = 0
        self.consecutive_failures = 0
        self.stop_reason = None
        self._pending_fraction = None

    @property
    def complete(self):
        return self.accepted_fraction >= self.maximum_fraction

    def propose(self):
        if self._pending_fraction is not None:
            raise RuntimeError("record the pending target before proposing another")
        if self.stop_reason is not None or self.complete:
            return None
        if self.attempts >= self.maximum_attempts:
            self.stop_reason = "maximum_attempts_reached"
            return None
        self._pending_fraction = min(
            self.accepted_fraction + self.step_fraction,
            self.maximum_fraction,
        )
        self.attempts += 1
        return self._pending_fraction

    def accept(self, fraction):
        self._check_pending(fraction)
        self.accepted_fraction = self._pending_fraction
        self._pending_fraction = None
        self.consecutive_failures = 0
        self.step_fraction = min(
            self.maximum_step_fraction,
            2.0 * self.step_fraction,
        )

    def reject(self, fraction):
        self._check_pending(fraction)
        failed_step = self._pending_fraction - self.accepted_fraction
        self._pending_fraction = None
        self.consecutive_failures += 1
        reduced_step = failed_step / 2.0
        if self.consecutive_failures >= self.maximum_consecutive_failures:
            self.stop_reason = "repeated_target_failures"
        elif reduced_step < self.minimum_step_fraction:
            self.stop_reason = "minimum_step_reached_after_failure"
        else:
            self.step_fraction = reduced_step

    def _check_pending(self, fraction):
        if self._pending_fraction is None or fraction != self._pending_fraction:
            raise ValueError("fraction does not match the pending continuation target")
