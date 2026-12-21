"""Backend selection for the shared application, without changing solver physics."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BackendAssessment:
    requested: str
    selected: str
    status: Literal["pass", "warning", "blocker"]
    detail: str
    resources: dict[str, object]


def _cuda_resources() -> dict[str, object]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed") from exc
    if torch.version.cuda is None or torch.version.hip is not None:
        raise RuntimeError("An NVIDIA CUDA build of PyTorch is required")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reports that CUDA is unavailable")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    sample = torch.zeros(4, dtype=torch.float64, device=f"cuda:{device}")
    torch.fft.irfft(torch.fft.rfft(sample), n=4)
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device_index": device,
        "gpu_model": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "cuda_runtime": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "gpu_memory_free_bytes": int(free),
        "gpu_memory_total_bytes": int(total),
    }


def assess_backend(
    requested: str, *, is_line: bool, fft_bytes: int,
    point_transport: str | None = None, gmres_bytes: int = 0,
) -> BackendAssessment:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("backend must be 'auto', 'cpu', or 'cuda'")
    if requested == "cpu":
        return BackendAssessment(requested, "cpu", "pass", "CPU (NumPy/SciPy).", {})
    if not is_line and point_transport != "donor":
        detail = (
            "CUDA point contact requires donor transport; arithmetic transport is unsupported. "
            + ("Auto will use CPU." if requested == "auto" else "Explicit CUDA cannot run.")
        )
        return BackendAssessment(
            requested, "cpu" if requested == "auto" else "unavailable",
            "warning" if requested == "auto" else "blocker", detail, {},
        )
    resources: dict[str, object] = {}
    try:
        resources = _cuda_resources()
        estimated_bytes = fft_bytes + gmres_bytes
        resources["gpu_workspace_estimate_bytes"] = estimated_bytes
        if estimated_bytes > int(resources["gpu_memory_free_bytes"]) // 2:
            raise MemoryError(
                f"GPU FFT/GMRES estimate {estimated_bytes} bytes exceeds half of "
                "currently free GPU memory"
            )
    except (RuntimeError, OSError, AssertionError, MemoryError) as exc:
        return BackendAssessment(
            requested, "cpu" if requested == "auto" else "unavailable",
            "warning" if requested == "auto" else "blocker",
            f"CUDA preflight failed: {exc}. "
            + ("Auto will use CPU." if requested == "auto" else "Explicit CUDA cannot run."),
            resources,
        )
    detail = (
        "CUDA float64 line elasticity FFT; Reynolds, load control and audits run on CPU. "
        "Fields transfer between CPU and GPU during coupling iterations."
        if is_line else
        "Hybrid donor JFO: CUDA float64 residual/JVP and GMRES; CPU nonlinear solve, "
        "SuperLU preconditioning and independent audit. Krylov preconditioning transfers "
        "vectors between CPU and GPU."
    )
    return BackendAssessment(requested, "cuda", "pass", detail, resources)
