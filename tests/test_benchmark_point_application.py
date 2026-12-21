from types import SimpleNamespace

import numpy as np
import pytest

from examples import benchmark_point_application as benchmark


def test_hybrid_totals_count_initialization_once_and_transfers_without_aliases():
    def timing(multiplier):
        return {
            "cuda_residual_seconds": 1.0 * multiplier,
            "cuda_jvp_seconds": 2.0 * multiplier,
            "cpu_superlu_setup_seconds": 3.0 * multiplier,
            "cpu_superlu_solve_seconds": 4.0 * multiplier,
            "cpu_matrix_assembly_seconds": 5.0 * multiplier,
            "gmres_wall_seconds": 6.0 * multiplier,
            "device_operator_initialization_seconds": 7.0,
            "cpu_residual_parity_h2d_seconds": 1000.0,
            **{key: 0.1 * multiplier for key in benchmark.TRANSFER_KEYS},
        }

    history = [{"models": [{"linear_timings": timing(1)}, {"linear_timings": timing(2)}]}]
    totals = benchmark.hybrid_totals(history)
    assert totals["cuda_jvp_seconds"] == 6.0
    assert totals["device_operator_initialization_seconds"] == 7.0
    assert totals["transfer_seconds"] == pytest.approx(1.8)
    assert totals["correction_models"] == 2


def test_field_comparison_uses_relative_norm_and_rejects_mismatched_shapes(tmp_path):
    cpu = tmp_path / "cpu.npz"
    gpu = tmp_path / "gpu.npz"
    fields = {name: np.ones((2, 2)) for name in ("pressure_pa", "film_m", "theta")}
    np.savez(cpu, **fields)
    np.savez(gpu, **{name: value * 1.1 for name, value in fields.items()})
    for difference in benchmark.compare_fields(cpu, gpu).values():
        assert difference == pytest.approx(0.1)
    np.savez(gpu, **{**fields, "film_m": np.ones((3, 3))})
    with pytest.raises(ValueError, match="film_m shapes differ"):
        benchmark.compare_fields(cpu, gpu)
    np.savez(gpu, **{**fields, "film_m": np.full((2, 2), np.nan)})
    with pytest.raises(ValueError, match="film_m contains nonfinite values"):
        benchmark.compare_fields(cpu, gpu)
    np.savez(cpu, **{name: value * 1e308 for name, value in fields.items()})
    np.savez(gpu, **{name: value * -1e308 for name, value in fields.items()})
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="relative difference is nonfinite"):
            benchmark.compare_fields(cpu, gpu)


def test_benchmark_rejects_out_of_scope_grid(tmp_path):
    with pytest.raises(ValueError, match="only 33/65"):
        benchmark.run_child(257, "cpu", tmp_path)


@pytest.mark.parametrize(
    "accepted,audited", [(False, False), (True, False)]
)
def test_benchmark_rejects_unaccepted_or_unaudited_results(
    tmp_path, monkeypatch, accepted, audited
):
    monkeypatch.setattr(benchmark, "available_physical_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(
        benchmark.application,
        "run_application",
        lambda *_args, **_kwargs: SimpleNamespace(
            accepted=accepted, independent_audit={"numerically_accepted": audited}
        ),
    )
    with pytest.raises(RuntimeError, match="failed independent acceptance"):
        benchmark.run_child(33, "cpu", tmp_path)
    assert not (tmp_path / "measurement.json").exists()
