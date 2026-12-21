"""4-signal live GPU arbiter, atomic cross-process lock, and Windows Job Object guard.

Protects the RTX 4070 Ti SUPER (16 GiB GDDR6X, sm_89) against:
  1. VRAM exhaustion and silent OOM/paging when local ``llama-server`` (``:8081``)
     and PyTorch/NVRTC solvers contend for the same GPU.
  2. External high-SM CUDA workloads (e.g., ``sphere_v3_sm89.exe``,
     ``grassmann_v2_sm89.exe``, ``grassmann_subspace_sm89.exe``) that peg SM
     utilization near 99% while leaving 13+ GiB VRAM free and reporting ``[N/A]``
     per-process memory under Windows WDDM.
  3. False positives from Windows desktop GUI apps or Ollama's CPU-only
     (``-ngl 0``) internal runner while still asserting ``size_vram == 0`` on
     Ollama ``http://127.0.0.1:11434/api/ps``.
  4. Leaked child solver subprocesses via Win32 ``KILL_ON_JOB_CLOSE`` Job Objects.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import subprocess
import sys
import time
import uuid
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

GpuMode = Literal["coresident", "exclusive_burst"]

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_LOCK_PATH: Path = REPO_ROOT / "out" / "locks" / "gpu.lock"
DEFAULT_ROUTER_URL: str = "http://127.0.0.1:8081"
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_CORESIDENT_FRACTION: float = 0.45
DEFAULT_CORESIDENT_MIN_FREE_MIB: int = 7500
DEFAULT_EXCLUSIVE_MAX_USED_MIB: int = 1500
DEFAULT_MAX_UTIL_PCT: int = 15

# Windows WDDM reports desktop compositor / shell / browser apps under compute-apps
# with `[N/A]` memory; exclude known desktop GUI executables so only genuine compute
# workloads (external CUDA binaries, Python CUDA jobs, GPU llama-server) trigger blocks.
BENIGN_GUI_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "acrobatnotificationclient.exe",
        "adobenotificationclient.exe",
        "antigravity.exe",
        "applicationframehost.exe",
        "brave.exe",
        "chrome.exe",
        "code.exe",
        "crossdeviceresume.exe",
        "cursor.exe",
        "discord.exe",
        "dwm.exe",
        "explorer.exe",
        "firefox.exe",
        "lockapp.exe",
        "microsoftsecurityapp.exe",
        "msedge.exe",
        "msedgewebview2.exe",
        "nvcontainer.exe",
        "obs64.exe",
        "searchhost.exe",
        "sharex.exe",
        "shellexperiencehost.exe",
        "shellhost.exe",
        "spotify.exe",
        "startmenuexperiencehost.exe",
        "systemsettings.exe",
        "taskmgr.exe",
        "textinputhost.exe",
        "widgets.exe",
        "widgetservice.exe",
        "windowsterminal.exe",
        "wt.exe",
    }
)

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15
_JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
_JOB_OBJECT_LIMIT_JOB_TIME = 0x00000004
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x00000001
_JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x00000004
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_PROCESS_SUSPEND_RESUME = 0x0800


class GpuContentionError(RuntimeError):
    """Raised when the GPU cannot be safely acquired within the requested timeout."""


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", wintypes.DWORD),
        ("CpuRate", wintypes.DWORD),
    ]


class WindowsJobObject:
    """Context manager wrapping a Win32 Job Object with ``KILL_ON_JOB_CLOSE``."""

    def __init__(
        self,
        *,
        memory_limit_bytes: int | None = None,
        process_memory_limit_bytes: int | None = None,
        active_process_limit: int | None = None,
        cpu_time_limit_ns: int | None = None,
        cpu_rate_percent: int | None = None,
    ) -> None:
        self._handle: int | None = None
        self.memory_limit_bytes = memory_limit_bytes
        self.process_memory_limit_bytes = process_memory_limit_bytes
        self.active_process_limit = active_process_limit
        self.cpu_time_limit_ns = cpu_time_limit_ns
        self.cpu_rate_percent = cpu_rate_percent

        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

            handle = kernel32.CreateJobObjectW(None, None)
            if handle:
                info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                flags = (
                    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    | _JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
                )
                if memory_limit_bytes is not None and memory_limit_bytes > 0:
                    flags |= _JOB_OBJECT_LIMIT_JOB_MEMORY
                    info.JobMemoryLimit = int(memory_limit_bytes)
                if process_memory_limit_bytes is not None and process_memory_limit_bytes > 0:
                    flags |= _JOB_OBJECT_LIMIT_PROCESS_MEMORY
                    info.ProcessMemoryLimit = int(process_memory_limit_bytes)
                if active_process_limit is not None and active_process_limit > 0:
                    flags |= _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                    info.BasicLimitInformation.ActiveProcessLimit = int(active_process_limit)
                if cpu_time_limit_ns is not None and cpu_time_limit_ns > 0:
                    ticks = max(1, int(cpu_time_limit_ns) // 100)
                    flags |= _JOB_OBJECT_LIMIT_JOB_TIME | _JOB_OBJECT_LIMIT_PROCESS_TIME
                    info.BasicLimitInformation.PerJobUserTimeLimit = ticks
                    info.BasicLimitInformation.PerProcessUserTimeLimit = ticks
                info.BasicLimitInformation.LimitFlags = flags
                ok = kernel32.SetInformationJobObject(
                    handle,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
                if ok and cpu_rate_percent is not None and cpu_rate_percent > 0:
                    pct = max(1, min(100, int(cpu_rate_percent)))
                    cpu_info = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(
                        ControlFlags=_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE
                        | _JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                        CpuRate=pct * 100,
                    )
                    ok = kernel32.SetInformationJobObject(
                        handle,
                        _JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                        ctypes.byref(cpu_info),
                        ctypes.sizeof(cpu_info),
                    )
                if ok:
                    self._handle = int(handle)
                else:
                    kernel32.CloseHandle(handle)

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_pid(self, pid: int) -> bool:
        """Bind a child PID into this job object so ``close()`` guarantees termination."""
        if os.name != "nt" or self._handle is None or pid <= 0:
            return False
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        proc_handle = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(pid))
        if not proc_handle:
            return False
        try:
            return bool(kernel32.AssignProcessToJobObject(self._handle, proc_handle))
        finally:
            kernel32.CloseHandle(proc_handle)

    def assign_and_resume_pid(self, pid: int, *, suspended: bool = True) -> bool:
        """Atomically bind a ``CREATE_SUSPENDED`` child PID to this job object and resume it."""
        if os.name != "nt" or self._handle is None or pid <= 0:
            return False
        kernel32 = ctypes.windll.kernel32
        ntdll = ctypes.windll.ntdll
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]

        rights = _PROCESS_SET_QUOTA | _PROCESS_TERMINATE
        if suspended:
            rights |= _PROCESS_SUSPEND_RESUME
        proc_handle = kernel32.OpenProcess(rights, False, int(pid))
        if not proc_handle:
            return False
        try:
            if not bool(kernel32.AssignProcessToJobObject(self._handle, proc_handle)):
                return False
            if suspended:
                return int(ntdll.NtResumeProcess(proc_handle)) == 0
            return True
        finally:
            kernel32.CloseHandle(proc_handle)

    def close(self) -> None:
        if os.name == "nt" and self._handle is not None:
            handle = self._handle
            self._handle = None
            ctypes.windll.kernel32.CloseHandle(handle)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@contextlib.contextmanager
def atomic_file_lock(
    lock_path: Path,
    *,
    timeout_sec: float = 120.0,
    stale_sec: float = 600.0,
    poll_interval_sec: float = 0.05,
) -> Generator[None]:
    """Acquire an exclusive Windows-safe lockfile via atomic ``O_CREAT | O_EXCL``."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.05, float(timeout_sec))
    fd: int | None = None

    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"{os.getpid()} {time.time():.3f}\n".encode("ascii"))
            break
        except FileExistsError:
            try:
                st = lock_path.stat()
                if (time.time() - st.st_mtime) > stale_sec:
                    with contextlib.suppress(OSError):
                        lock_path.unlink()
                    continue
            except OSError:
                continue
            if time.monotonic() >= deadline:
                msg = f"Timed out acquiring GPU lockfile: {lock_path}"
                raise TimeoutError(msg) from None
            time.sleep(poll_interval_sec)

    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            lock_path.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via sibling temp-file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """Snapshot from ``nvidia-smi --query-gpu``."""

    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    utilization_gpu_pct: int


@dataclass(frozen=True, slots=True)
class ComputeAppInfo:
    """Parsed process entry from ``nvidia-smi --query-compute-apps``."""

    pid: int
    process_name: str
    used_memory_mib: int | None
    cmdline: str = ""
    classification: Literal[
        "self",
        "benign_gui",
        "ollama_cpu_only",
        "llama_router_gpu",
        "external_compute",
    ] = "external_compute"

    @property
    def executable_name(self) -> str:
        return Path(self.process_name).name.lower()


@dataclass(frozen=True, slots=True)
class OllamaPsStatus:
    """Snapshot from Ollama ``/api/ps`` verifying ``size_vram == 0``."""

    reachable: bool
    zero_vram: bool
    total_vram_bytes: int
    models: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""


@dataclass(slots=True)
class GpuLease:
    """Active GPU lease returned by :func:`acquire_gpu`."""

    mode: GpuMode
    lock_path: Path
    memory_fraction_cap: float | None
    status_at_acquire: dict[str, Any]
    router_unloaded: bool = False


def _parse_int_or_none(raw: str) -> int | None:
    token = raw.strip()
    if not token or token.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NONE"}:
        return None
    try:
        return int(float(token))
    except ValueError:
        return None


def _query_gpu_telemetry_live() -> GpuTelemetry:
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned empty GPU telemetry")
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 4:
        raise RuntimeError(f"Unexpected nvidia-smi GPU row: {lines[0]!r}")
    return GpuTelemetry(
        memory_total_mib=int(float(parts[0])),
        memory_used_mib=int(float(parts[1])),
        memory_free_mib=int(float(parts[2])),
        utilization_gpu_pct=int(float(parts[3])),
    )


def _query_compute_apps_live() -> list[tuple[int, str, int | None]]:
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    rows: list[tuple[int, str, int | None]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = _parse_int_or_none(parts[0])
        if pid is None:
            continue
        # Process paths rarely contain commas, but join middle tokens defensively.
        proc_name = ",".join(parts[1:-1]).strip()
        used_mib = _parse_int_or_none(parts[-1])
        rows.append((pid, proc_name, used_mib))
    return rows


def _query_process_cmdlines_live(pids: set[int]) -> dict[int, str]:
    """Fetch command lines for specific PIDs on Windows without leaking proxies."""
    if not pids or os.name != "nt":
        return {}
    pid_filter = " -or ".join(f"$_.ProcessId -eq {int(p)}" for p in sorted(pids))
    ps_cmd = (
        f"Get-CimInstance Win32_Process | Where-Object {{ {pid_filter} }} "
        "| Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    raw = (proc.stdout or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    items = parsed if isinstance(parsed, list) else [parsed]
    out: dict[int, str] = {}
    for row in items:
        if isinstance(row, dict) and row.get("ProcessId") is not None:
            out[int(row["ProcessId"])] = str(row.get("CommandLine") or "")
    return out


def _query_ollama_ps_live(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    *,
    timeout_sec: float = 3.0,
) -> OllamaPsStatus:
    base = ollama_url.rstrip("/").removesuffix("/v1")
    try:
        with httpx.Client(trust_env=False, timeout=timeout_sec) as client:
            resp = client.get(f"{base}/api/ps")
            if resp.status_code != 200:
                return OllamaPsStatus(
                    reachable=False,
                    zero_vram=True,
                    total_vram_bytes=0,
                    error=f"HTTP {resp.status_code}",
                )
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        return OllamaPsStatus(
            reachable=False,
            zero_vram=True,
            total_vram_bytes=0,
            error=str(exc),
        )
    models_out: list[dict[str, Any]] = []
    total_vram = 0
    for item in data.get("models") or ():
        vram = int(item.get("size_vram", 0) or 0)
        total_vram += vram
        models_out.append(
            {
                "name": str(item.get("name") or ""),
                "size_bytes": int(item.get("size", 0) or 0),
                "size_vram_bytes": vram,
            }
        )
    return OllamaPsStatus(
        reachable=True,
        zero_vram=(total_vram == 0),
        total_vram_bytes=total_vram,
        models=models_out,
    )


def _unload_llama_router_live(
    router_url: str = DEFAULT_ROUTER_URL,
    *,
    timeout_sec: float = 5.0,
) -> bool:
    """Request local ``llama-server`` router mode to unload active models from VRAM."""
    base = router_url.rstrip("/").removesuffix("/v1")
    try:
        with httpx.Client(trust_env=False, timeout=timeout_sec) as client:
            resp = client.post(f"{base}/models/unload", json={})
            if resp.status_code < 400:
                return True
            # Some router builds accept model-specific unload after listing /v1/models.
            models_resp = client.get(f"{base}/v1/models")
            if models_resp.status_code == 200:
                payload = models_resp.json()
                unloaded_any = False
                for entry in payload.get("data") or ():
                    model_id = entry.get("id")
                    if model_id:
                        r2 = client.post(f"{base}/models/unload", json={"model": str(model_id)})
                        unloaded_any = unloaded_any or (r2.status_code < 400)
                return unloaded_any
    except (httpx.HTTPError, ValueError):
        return False
    return False


def is_ollama_cpu_only_llama_server(process_name: str, cmdline: str) -> bool:
    """Return True iff the process is Ollama's internal CPU-only (``-ngl 0``) runner."""
    exe = Path(process_name).name.lower()
    low_cmd = cmdline.lower()
    low_path = process_name.lower()
    if exe not in {"llama-server.exe", "ollama_llama_server.exe", "ollama.exe"}:
        return False
    has_zero_ngl = (
        " -ngl 0" in f" {low_cmd} "
        or " -ngl=0" in f" {low_cmd} "
        or "--n-gpu-layers 0" in low_cmd
        or "--n-gpu-layers=0" in low_cmd
        or "--gpu-layers 0" in low_cmd
        or "--gpu-layers=0" in low_cmd
    )
    if exe == "ollama.exe" or "ollama" in low_path or "ollama" in low_cmd:
        return has_zero_ngl or exe == "ollama.exe"
    return has_zero_ngl


def _is_llama_router_process(process_name: str, cmdline: str) -> bool:
    exe = Path(process_name).name.lower()
    if exe != "llama-server.exe":
        return False
    if is_ollama_cpu_only_llama_server(process_name, cmdline):
        return False
    low_cmd = cmdline.lower()
    return (
        "8081" in low_cmd
        or "models-2tier.ini" in low_cmd
        or "--models-preset" in low_cmd
        or "llama.cpp" in process_name.lower()
    )


def classify_compute_apps(
    raw_apps: list[tuple[int, str, int | None]],
    *,
    cmdlines: dict[int, str] | None = None,
    ignore_pids: set[int] | None = None,
    benign_gui_names: frozenset[str] = BENIGN_GUI_PROCESS_NAMES,
) -> list[ComputeAppInfo]:
    """Classify ``nvidia-smi --query-compute-apps`` entries into benign vs blocking apps."""
    ignored = {os.getpid()} if ignore_pids is None else (set(ignore_pids) | {os.getpid()})
    cmd_map = cmdlines or {}
    classified: list[ComputeAppInfo] = []
    for pid, proc_name, used_mib in raw_apps:
        exe = Path(proc_name).name.lower()
        cmd = cmd_map.get(pid, "")
        if pid in ignored:
            kind: Literal[
                "self",
                "benign_gui",
                "ollama_cpu_only",
                "llama_router_gpu",
                "external_compute",
            ] = "self"
        elif exe in benign_gui_names:
            kind = "benign_gui"
        elif is_ollama_cpu_only_llama_server(proc_name, cmd):
            kind = "ollama_cpu_only"
        elif _is_llama_router_process(proc_name, cmd):
            kind = "llama_router_gpu"
        else:
            kind = "external_compute"
        classified.append(
            ComputeAppInfo(
                pid=pid,
                process_name=proc_name,
                used_memory_mib=used_mib,
                cmdline=cmd[:300],
                classification=kind,
            )
        )
    return classified


def gpu_status(
    *,
    min_free_mib: int = DEFAULT_CORESIDENT_MIN_FREE_MIB,
    exclusive_max_used_mib: int = DEFAULT_EXCLUSIVE_MAX_USED_MIB,
    max_util_pct: int = DEFAULT_MAX_UTIL_PCT,
    lock_path: Path = DEFAULT_LOCK_PATH,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ignore_pids: set[int] | None = None,
    _query_gpu_fn: Callable[[], GpuTelemetry] = _query_gpu_telemetry_live,
    _query_apps_fn: Callable[[], list[tuple[int, str, int | None]]] = _query_compute_apps_live,
    _query_cmdlines_fn: Callable[[set[int]], dict[int, str]] = _query_process_cmdlines_live,
    _query_ollama_fn: Callable[[str], OllamaPsStatus] = _query_ollama_ps_live,
) -> dict[str, Any]:
    """Collect all 4 live GPU guard signals and evaluate readiness for both VRAM modes."""
    telemetry = _query_gpu_fn()
    raw_apps = _query_apps_fn()

    # Only inspect command lines for non-GUI candidates that may be llama-server / ollama.
    inspect_pids = {
        pid
        for pid, name, _ in raw_apps
        if Path(name).name.lower() not in BENIGN_GUI_PROCESS_NAMES
    }
    cmdlines = _query_cmdlines_fn(inspect_pids) if inspect_pids else {}
    apps = classify_compute_apps(raw_apps, cmdlines=cmdlines, ignore_pids=ignore_pids)
    ollama = _query_ollama_fn(ollama_url)

    external_compute = [a for a in apps if a.classification == "external_compute"]
    llama_router_apps = [a for a in apps if a.classification == "llama_router_gpu"]
    ignored_ollama = [a for a in apps if a.classification == "ollama_cpu_only"]

    coresident_reasons: list[str] = []
    if telemetry.memory_free_mib < min_free_mib:
        coresident_reasons.append(
            f"free_vram {telemetry.memory_free_mib} MiB < min_free_mib {min_free_mib} MiB"
        )
    if telemetry.utilization_gpu_pct > max_util_pct:
        coresident_reasons.append(
            f"gpu_util {telemetry.utilization_gpu_pct}% > max_util_pct {max_util_pct}%"
        )
    if external_compute:
        names = ", ".join(f"{a.executable_name}(pid={a.pid})" for a in external_compute)
        coresident_reasons.append(f"active_external_compute_apps: {names}")
    if not ollama.zero_vram:
        coresident_reasons.append(
            f"ollama_vram_violation: size_vram={ollama.total_vram_bytes} B (must be 0)"
        )

    exclusive_reasons: list[str] = []
    if telemetry.memory_used_mib >= exclusive_max_used_mib:
        exclusive_reasons.append(
            f"used_vram {telemetry.memory_used_mib} MiB >= exclusive_max_used_mib {exclusive_max_used_mib} MiB"
        )
    if telemetry.utilization_gpu_pct > max_util_pct:
        exclusive_reasons.append(
            f"gpu_util {telemetry.utilization_gpu_pct}% > max_util_pct {max_util_pct}%"
        )
    if external_compute:
        names = ", ".join(f"{a.executable_name}(pid={a.pid})" for a in external_compute)
        exclusive_reasons.append(f"active_external_compute_apps: {names}")
    if llama_router_apps:
        names = ", ".join(f"{a.executable_name}(pid={a.pid})" for a in llama_router_apps)
        exclusive_reasons.append(f"active_llama_router_gpu: {names}")
    if not ollama.zero_vram:
        exclusive_reasons.append(
            f"ollama_vram_violation: size_vram={ollama.total_vram_bytes} B (must be 0)"
        )

    return {
        "gpu": asdict(telemetry),
        "lock_path": str(lock_path),
        "lock_held": Path(lock_path).exists(),
        "ollama": asdict(ollama),
        "active_external_compute_apps": [asdict(a) for a in external_compute],
        "llama_router_apps": [asdict(a) for a in llama_router_apps],
        "ignored_ollama_cpu_apps": [asdict(a) for a in ignored_ollama],
        "benign_gui_count": sum(1 for a in apps if a.classification == "benign_gui"),
        "thresholds": {
            "min_free_mib": min_free_mib,
            "exclusive_max_used_mib": exclusive_max_used_mib,
            "max_util_pct": max_util_pct,
        },
        "ready_coresident": len(coresident_reasons) == 0,
        "coresident_blocking_reasons": coresident_reasons,
        "ready_exclusive_burst": len(exclusive_reasons) == 0,
        "exclusive_blocking_reasons": exclusive_reasons,
    }


def _apply_torch_memory_fraction(fraction: float) -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(float(fraction), device=0)
            return float(fraction)
    except Exception:
        return None
    return None


@contextlib.contextmanager
def acquire_gpu(
    mode: GpuMode = "coresident",
    *,
    min_free_mib: int | None = None,
    exclusive_max_used_mib: int = DEFAULT_EXCLUSIVE_MAX_USED_MIB,
    max_util_pct: int = DEFAULT_MAX_UTIL_PCT,
    wait_timeout_s: float = 30.0,
    poll_interval_s: float = 0.5,
    lock_path: Path = DEFAULT_LOCK_PATH,
    stale_lock_s: float = 600.0,
    apply_torch_cap: bool = True,
    coresident_fraction: float = DEFAULT_CORESIDENT_FRACTION,
    router_url: str = DEFAULT_ROUTER_URL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ignore_pids: set[int] | None = None,
    _query_gpu_fn: Callable[[], GpuTelemetry] = _query_gpu_telemetry_live,
    _query_apps_fn: Callable[[], list[tuple[int, str, int | None]]] = _query_compute_apps_live,
    _query_cmdlines_fn: Callable[[set[int]], dict[int, str]] = _query_process_cmdlines_live,
    _query_ollama_fn: Callable[[str], OllamaPsStatus] = _query_ollama_ps_live,
    _unload_router_fn: Callable[[str], bool] = _unload_llama_router_live,
    _apply_cap_fn: Callable[[float], float | None] = _apply_torch_memory_fraction,
) -> Generator[GpuLease]:
    """Acquire exclusive file lock and verify 4-signal GPU safety before launching CUDA work."""
    if mode not in ("coresident", "exclusive_burst"):
        msg = f"Unsupported GPU mode {mode!r}; expected 'coresident' or 'exclusive_burst'"
        raise ValueError(msg)

    eff_min_free = (
        DEFAULT_CORESIDENT_MIN_FREE_MIB if min_free_mib is None else int(min_free_mib)
    )
    deadline = time.monotonic() + max(0.05, float(wait_timeout_s))

    with atomic_file_lock(
        lock_path,
        timeout_sec=max(0.1, float(wait_timeout_s)),
        stale_sec=stale_lock_s,
    ):
        router_unloaded = False
        if mode == "exclusive_burst":
            router_unloaded = bool(_unload_router_fn(router_url))

        last_status: dict[str, Any] = {}
        while True:
            last_status = gpu_status(
                min_free_mib=eff_min_free,
                exclusive_max_used_mib=exclusive_max_used_mib,
                max_util_pct=max_util_pct,
                lock_path=lock_path,
                ollama_url=ollama_url,
                ignore_pids=ignore_pids,
                _query_gpu_fn=_query_gpu_fn,
                _query_apps_fn=_query_apps_fn,
                _query_cmdlines_fn=_query_cmdlines_fn,
                _query_ollama_fn=_query_ollama_fn,
            )
            ready = (
                bool(last_status["ready_coresident"])
                if mode == "coresident"
                else bool(last_status["ready_exclusive_burst"])
            )
            if ready:
                break
            if time.monotonic() >= deadline:
                reasons = (
                    last_status["coresident_blocking_reasons"]
                    if mode == "coresident"
                    else last_status["exclusive_blocking_reasons"]
                )
                msg = (
                    f"GPU not ready for mode={mode!r} after {wait_timeout_s:.1f}s: "
                    + "; ".join(reasons)
                )
                raise GpuContentionError(msg)
            time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))

        applied_cap: float | None = None
        if mode == "coresident" and apply_torch_cap:
            applied_cap = _apply_cap_fn(coresident_fraction)

        lease = GpuLease(
            mode=mode,
            lock_path=Path(lock_path),
            memory_fraction_cap=applied_cap,
            status_at_acquire=last_status,
            router_unloaded=router_unloaded,
        )
        yield lease


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="4-signal RTX 4070 Ti SUPER GPU arbiter & contention guard.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print live 4-signal GPU status JSON and exit.",
    )
    parser.add_argument(
        "--min-free-mib",
        type=int,
        default=DEFAULT_CORESIDENT_MIN_FREE_MIB,
        help="Minimum free VRAM (MiB) for coresident readiness.",
    )
    parser.add_argument(
        "--exclusive-max-used-mib",
        type=int,
        default=DEFAULT_EXCLUSIVE_MAX_USED_MIB,
        help="Maximum used VRAM (MiB) for exclusive_burst readiness.",
    )
    parser.add_argument(
        "--max-util-pct",
        type=int,
        default=DEFAULT_MAX_UTIL_PCT,
        help="Maximum allowed external GPU utilization percentage.",
    )
    parser.add_argument(
        "--check-mode",
        choices=("coresident", "exclusive_burst"),
        default=None,
        help="Exit with code 0 iff the selected mode is currently ready, else 2.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    status = gpu_status(
        min_free_mib=args.min_free_mib,
        exclusive_max_used_mib=args.exclusive_max_used_mib,
        max_util_pct=args.max_util_pct,
    )
    print(json.dumps(status, indent=2, sort_keys=True))
    if args.check_mode == "coresident" and not status["ready_coresident"]:
        return 2
    if args.check_mode == "exclusive_burst" and not status["ready_exclusive_burst"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
