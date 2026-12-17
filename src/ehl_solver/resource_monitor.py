"""Host-memory snapshot used by bounded solver preflights."""

import platform
from pathlib import Path


def available_physical_memory_bytes() -> int:
    """Return currently available physical RAM, or raise if unavailable."""
    if platform.system() == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("GlobalMemoryStatusEx failed")
        return int(status.ullAvailPhys)
    try:
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", maxsplit=1)
            fields[name] = int(value.strip().split()[0]) * 1024
        if "MemAvailable" not in fields:
            raise RuntimeError("Linux /proc/meminfo does not report MemAvailable")
        return fields["MemAvailable"]
    except (FileNotFoundError, OSError) as err:
        raise RuntimeError(
            "Available memory detection requires Linux /proc/meminfo "
            "or Windows GlobalMemoryStatusEx"
        ) from err
