"""Bounded cold/warm CPU and hybrid CUDA point-application characterization."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ehl_solver import application, application_backend, cavitating_newton, donor_load, hybrid_jfo
from ehl_solver.application import ApplicationRunRequest, load_point_case, preflight_run
from ehl_solver.elasticity import ElasticityOperator
from ehl_solver.resource_monitor import available_physical_memory_bytes, process_working_set_bytes

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "circular_50n.json"
TRANSFER_KEYS = (
    "state_guide_mask_h2d_seconds",
    "limiter_branch_h2d_seconds",
    "linear_rhs_h2d_seconds",
    "d2h_seconds",
    "h2d_preconditioner_seconds",
    "correction_d2h_seconds",
)


class PhaseRecorder:
    """Inclusive wall times; CUDA FFT events add profiling overhead."""

    def __init__(self):
        self.seconds = {}
        self.calls = {}
        self.cuda_fft_events = []

    def wrap(self, label, function):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.seconds[label] = self.seconds.get(label, 0.0) + time.perf_counter() - start
                self.calls[label] = self.calls.get(label, 0) + 1
        return timed

    def elasticity(self, function):
        cpu = self.wrap("cpu_fft_elasticity", function)

        def timed(operator, *args, **kwargs):
            if operator.backend.name != "torch" or operator.backend.device != "cuda":
                return cpu(operator, *args, **kwargs)
            import torch

            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = function(operator, *args, **kwargs)
            end.record()
            self.cuda_fft_events.append((start, end))
            return result
        return timed

    def install(self, stack):
        for module, name, label in (
            (application_backend, "_cuda_resources", "cuda_preflight_and_initialization"),
            (application, "audit_root", "independent_cpu_audit"),
            (donor_load.DonorWarmSystem, "residual", "cpu_jfo_residual"),
            (donor_load, "donor_fluxes", "cpu_donor_flux"),
            (donor_load, "donor_flux_direction", "cpu_donor_flux_jvp"),
            (cavitating_newton, "splu", "cpu_superlu_factorization"),
            (hybrid_jfo, "splu", "cpu_superlu_factorization"),
            (cavitating_newton, "gmres", "cpu_gmres"),
            (hybrid_jfo, "device_gmres", "cuda_gmres"),
        ):
            stack.enter_context(patch.object(module, name, self.wrap(label, getattr(module, name))))
        stack.enter_context(
            patch.object(
                ElasticityOperator, "__call__", self.elasticity(ElasticityOperator.__call__)
            )
        )

    def result(self):
        cuda_fft_seconds = 0.0
        if self.cuda_fft_events:
            import torch

            torch.cuda.synchronize()
            cuda_fft_seconds = sum(start.elapsed_time(end) for start, end in self.cuda_fft_events)
            cuda_fft_seconds /= 1000
        return {
            "inclusive_wall_seconds": self.seconds,
            "calls": self.calls,
            "cuda_fft_event_seconds": cuda_fft_seconds,
            "cuda_fft_calls": len(self.cuda_fft_events),
        }


class MemorySampler:
    def __init__(self):
        self.peak = 0
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                self.peak = max(self.peak, process_working_set_bytes())
            except (OSError, RuntimeError, ValueError) as exc:
                self.error = str(exc)
                return
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError(f"CPU memory sampling failed: {self.error}")


def hybrid_totals(history):
    models = [
        model["linear_timings"]
        for correction in history
        for model in correction["models"]
        if "linear_timings" in model
    ]
    keys = (
        "cuda_residual_seconds", "cuda_jvp_seconds", "cpu_superlu_setup_seconds",
        "cpu_superlu_solve_seconds", "cpu_matrix_assembly_seconds", "gmres_wall_seconds",
        *TRANSFER_KEYS,
    )
    totals = {key: sum(float(model[key]) for model in models) for key in keys}
    totals["transfer_seconds"] = sum(totals[key] for key in TRANSFER_KEYS)
    totals["device_operator_initialization_seconds"] = max(
        (float(model["device_operator_initialization_seconds"]) for model in models),
        default=0.0,
    )
    totals["correction_models"] = len(models)
    return totals


def run_child(grid, backend, directory):
    if grid not in (33, 65) or backend not in ("cpu", "cuda"):
        raise ValueError("benchmark supports only 33/65 grids and CPU/CUDA")
    if available_physical_memory_bytes() < 4 * 1024**3:
        raise MemoryError("At least 4 GiB available host RAM is required for this bounded probe")
    case = replace(load_point_case(CASE), nx=grid, ny=grid)
    observations = []
    for label in ("cold", "warm"):
        if label == "warm" and backend == "cuda":
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        output = directory / label
        recorder = PhaseRecorder()
        with ExitStack() as stack:
            recorder.install(stack)
            sampler = stack.enter_context(MemorySampler())
            started = time.perf_counter()
            result = application.run_application(
                ApplicationRunRequest(case, output, plots=False, backend=backend),
                progress_callback=lambda _event: None,
            )
            wall = time.perf_counter() - started
            phases = recorder.result()
        if not result.accepted or not result.independent_audit["numerically_accepted"]:
            raise RuntimeError(f"{grid} {backend} {label} failed independent acceptance")
        gpu = {}
        if backend == "cuda":
            import torch

            gpu = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                **result.report["runtime"]["backend"]["resources"],
            }
        observations.append({
            "label": label,
            "completed_monotonic": time.monotonic(),
            "application_wall_seconds": wall,
            "sampled_peak_rss_bytes": sampler.peak,
            "gpu_memory": gpu,
            "phases": phases,
            "hybrid": hybrid_totals(result.report["history"]) if backend == "cuda" else {},
            "corrections": len(result.report["history"]),
            "audit": result.independent_audit,
        })
    (directory / "measurement.json").write_text(
        json.dumps(observations, indent=2), encoding="utf-8"
    )


def compare_fields(cpu, cuda):
    differences = {}
    with np.load(cpu, allow_pickle=False) as left, np.load(cuda, allow_pickle=False) as right:
        for key in ("pressure_pa", "film_m", "theta"):
            reference = left[key]
            actual = right[key]
            if reference.shape != actual.shape:
                raise ValueError(f"{key} shapes differ")
            if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(actual)):
                raise ValueError(f"{key} contains nonfinite values")
            difference = float(
                np.linalg.norm(actual - reference)
                / max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
            )
            if not np.isfinite(difference):
                raise ValueError(f"{key} relative difference is nonfinite")
            differences[key] = difference
    return differences


def benchmark(directory):
    directory.mkdir(parents=True, exist_ok=False)
    data = {}
    for grid in (33, 65):
        data[str(grid)] = {}
        for backend in ("cpu", "cuda"):
            target = directory / f"{grid}_{backend}"
            target.mkdir()
            case = replace(load_point_case(CASE), nx=grid, ny=grid)
            check = preflight_run(
                ApplicationRunRequest(case, target / "preflight", backend=backend)
            )
            if not check.ready:
                raise RuntimeError(f"{grid} {backend} preflight blocked: {check.checks}")
            started = time.monotonic()
            command = [
                sys.executable, "-m", "examples.benchmark_point_application",
                "--child", "--grid", str(grid), "--backend", backend, "--output", str(target),
            ]
            environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            subprocess.run(command, cwd=ROOT, env=environment, check=True, timeout=180)
            observations = json.loads((target / "measurement.json").read_text(encoding="utf-8"))
            observations[0]["process_launch_to_cold_complete_seconds"] = (
                observations[0]["completed_monotonic"] - started
            )
            data[str(grid)][backend] = observations
        data[str(grid)]["parity"] = {}
        for label in ("cold", "warm"):
            differences = compare_fields(
                directory / f"{grid}_cpu" / label / "solution.npz",
                directory / f"{grid}_cuda" / label / "solution.npz",
            )
            if any(value > 5e-7 for value in differences.values()):
                raise RuntimeError(f"{grid} {label} CPU/CUDA field parity failed: {differences}")
            data[str(grid)]["parity"][label] = differences
    (directory / "summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--grid", type=int, choices=(33, 65), help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("cpu", "cuda"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        if args.grid is None or args.backend is None:
            parser.error("--child requires --grid and --backend")
        run_child(args.grid, args.backend, args.output)
    else:
        if args.grid is not None or args.backend is not None:
            parser.error("--grid and --backend are reserved for child processes")
        print(json.dumps(benchmark(args.output), indent=2))


if __name__ == "__main__":
    main()
