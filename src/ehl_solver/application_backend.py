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


def assess_backend(requested: str, *, is_line: bool, fft_bytes: int) -> BackendAssessment:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("backend must be 'auto', 'cpu', or 'cuda'")
    if requested == "cpu":
        return BackendAssessment(requested, "cpu", "pass", "CPU (NumPy/SciPy).", {})
    if not is_line:
        detail = (
            "The shared point-contact solver has no CUDA adapter; the separate hybrid "
            "JFO research solver is not interchangeable with this application path."
        )
        return BackendAssessment(
            requested, "cpu" if requested == "auto" else "unavailable",
            "warning" if requested == "auto" else "blocker", detail, {},
        )
    resources: dict[str, object] = {}
    try:
        resources = _cuda_resources()
        if fft_bytes > int(resources["gpu_memory_free_bytes"]) // 2:
            raise MemoryError(
                f"Line FFT estimate {fft_bytes} bytes exceeds half of currently free GPU memory"
            )
    except (RuntimeError, OSError, AssertionError, MemoryError) as exc:
        return BackendAssessment(
            requested, "cpu" if requested == "auto" else "unavailable",
            "warning" if requested == "auto" else "blocker",
            f"CUDA preflight failed: {exc}. "
            + ("Auto will use CPU." if requested == "auto" else "Explicit CUDA cannot run."),
            resources,
        )
    return BackendAssessment(
        requested, "cuda", "pass",
        "CUDA float64 line elasticity FFT; Reynolds, load control and audits run on CPU. "
        "Fields transfer between CPU and GPU during coupling iterations.",
        resources,
    )
