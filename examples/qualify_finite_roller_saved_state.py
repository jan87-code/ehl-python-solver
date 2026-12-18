"""Compatibility wrapper for the installed finite-roller qualification command."""

from ehl_solver.finite_roller_qualification import (
    main,
    qualify_saved_state,
    qualify_saved_state_with_profiles,
)

__all__ = [
    "main",
    "qualify_saved_state",
    "qualify_saved_state_with_profiles",
]


if __name__ == "__main__":
    raise SystemExit(main())
