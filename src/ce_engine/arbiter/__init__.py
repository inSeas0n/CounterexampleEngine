"""GPU resource arbitration, atomic lockfiles, and Windows Job Object lifecycle helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ce_engine.arbiter.gpu_arbiter import (
        BENIGN_GUI_PROCESS_NAMES,
        DEFAULT_CORESIDENT_FRACTION,
        DEFAULT_CORESIDENT_MIN_FREE_MIB,
        DEFAULT_EXCLUSIVE_MAX_USED_MIB,
        DEFAULT_LOCK_PATH,
        DEFAULT_OLLAMA_URL,
        DEFAULT_ROUTER_URL,
        ComputeAppInfo,
        GpuContentionError,
        GpuLease,
        GpuMode,
        GpuTelemetry,
        OllamaPsStatus,
        WindowsJobObject,
        acquire_gpu,
        atomic_file_lock,
        atomic_write_text,
        gpu_status,
    )

__all__ = [
    "BENIGN_GUI_PROCESS_NAMES",
    "DEFAULT_CORESIDENT_FRACTION",
    "DEFAULT_CORESIDENT_MIN_FREE_MIB",
    "DEFAULT_EXCLUSIVE_MAX_USED_MIB",
    "DEFAULT_LOCK_PATH",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_ROUTER_URL",
    "ComputeAppInfo",
    "GpuContentionError",
    "GpuLease",
    "GpuMode",
    "GpuTelemetry",
    "OllamaPsStatus",
    "WindowsJobObject",
    "acquire_gpu",
    "atomic_file_lock",
    "atomic_write_text",
    "gpu_status",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ce_engine.arbiter import gpu_arbiter

        return getattr(gpu_arbiter, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
