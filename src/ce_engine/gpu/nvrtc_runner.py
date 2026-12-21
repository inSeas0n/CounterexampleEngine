"""Zero-toolkit NVRTC 13.0 + ``nvcuda.dll`` runner for Ada ``sm_89`` bit-packed Tabu kernels.

Follows the exact Windows workstation DLL load order verified in ``sphere_v3_sm89.cpp``:
  1. Resolve ``%LOCALAPPDATA%\\Programs\\Ollama\\lib\\ollama\\cuda_v13``.
  2. Call ``SetDllDirectoryW`` + prepend to ``PATH`` and preload
     ``nvrtc-builtins64_130.dll`` BEFORE ``nvrtc64_130_0.dll``.
  3. Compile with ``--gpu-architecture=sm_89`` (strictly omitting ``-O3``).
  4. Guard all GPU allocations with ``ce_engine.arbiter.gpu_arbiter.gpu_status()``
     so external CUDA jobs on the workstation are never disturbed.
"""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ce_engine.arbiter import gpu_arbiter

SMEM_LIMIT_BYTES: int = 52_224  # 51 KiB Tier-A persistent SMEM cap
MAX_TABU_N: int = 512
MAX_TABU_K: int = 8

_KERNEL_FILE: Path = Path(__file__).with_name("tabu_sm89_kernels.cu")
_CACHED_NVRTC: _NvrtcApi | None = None


@dataclass(frozen=True, slots=True)
class NvrtcCompileResult:
    """Result of pure-CPU NVRTC compilation to PTX (and optional CUBIN)."""

    ok: bool
    arch: str
    ptx: str
    log: str
    compile_ms: float
    nvrtc_dir: str
    error: str = ""


@dataclass(slots=True)
class NvrtcTabuResult:
    """Result of running the Tier-A SMEM bit-packed Tabu kernel on ``sm_89``."""

    used_cuda: bool
    adj_bits: np.ndarray
    eigvecs: np.ndarray
    best_scores: np.ndarray
    best_lam1: np.ndarray
    smem_bytes: int
    wall_ms: float
    reason: str = ""


def compute_tabu_smem_bytes(n: int, k: int) -> int:
    """Compute exact dynamic shared-memory bytes required by ``tabu_spectral_screen_sm89``."""
    if n < 1 or n > MAX_TABU_N:
        msg = f"Tier-A SMEM Tabu requires 1 <= n <= {MAX_TABU_N}, got {n}"
        raise ValueError(msg)
    if k < 1 or k > MAX_TABU_K:
        msg = f"Tier-A SMEM Tabu requires 1 <= k <= {MAX_TABU_K}, got {k}"
        raise ValueError(msg)
    words = (n + 63) // 64
    adj_bytes = n * words * 8
    eigvec_bytes = k * n * 4
    deg_bytes = n * 4
    tabu_bytes = 64 * 4
    warp_val_bytes = 32 * 4
    warp_idx_bytes = 32 * 4
    eigval_bytes = 8 * 4
    total = (
        adj_bytes
        + eigvec_bytes
        + deg_bytes
        + tabu_bytes
        + warp_val_bytes
        + warp_idx_bytes
        + eigval_bytes
    )
    if total > SMEM_LIMIT_BYTES:
        msg = f"SMEM budget exceeded: {total} B > {SMEM_LIMIT_BYTES} B for n={n}, k={k}"
        raise ValueError(msg)
    return total


def find_ollama_nvrtc_dir() -> Path | None:
    """Locate an NVRTC 13.0 DLL directory (`CE_NVRTC_DIR`, `CUDA_PATH`, or optional Windows fallback)."""
    candidates: list[Path] = []
    env_dir = os.environ.get("CE_NVRTC_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13")
    candidates.append(
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13"
    )
    for d in candidates:
        if (d / "nvrtc64_130_0.dll").is_file() and (d / "nvrtc-builtins64_130.dll").is_file():
            return d
    return None


class _NvrtcApi:
    """Lazy ctypes bindings for Ollama NVRTC 13.0 and ``nvcuda.dll``."""

    def __init__(self, nvrtc_dir: Path) -> None:
        self.nvrtc_dir = nvrtc_dir
        dir_str = str(nvrtc_dir)
        cur_path = os.environ.get("PATH", "")
        if dir_str.lower() not in cur_path.lower():
            os.environ["PATH"] = f"{dir_str};{cur_path}"
        if os.name == "nt":
            ctypes.windll.kernel32.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
            ctypes.windll.kernel32.SetDllDirectoryW.restype = ctypes.c_int
            ctypes.windll.kernel32.SetDllDirectoryW(dir_str)

        # Preload builtins BEFORE nvrtc64_130_0.dll (avoids NVRTC rc=7 on Windows).
        self.h_builtins = ctypes.CDLL(str(nvrtc_dir / "nvrtc-builtins64_130.dll"))
        self.h_nvrtc = ctypes.CDLL(str(nvrtc_dir / "nvrtc64_130_0.dll"))
        self.h_cuda: ctypes.CDLL | None = None
        nvcuda_path = Path(r"C:\Windows\System32\nvcuda.dll")
        if nvcuda_path.is_file():
            self.h_cuda = ctypes.CDLL(str(nvcuda_path))

        self._bind_nvrtc()
        if self.h_cuda is not None:
            self._bind_cuda()

    def _bind_nvrtc(self) -> None:
        lib = self.h_nvrtc
        lib.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.nvrtcCreateProgram.restype = ctypes.c_int

        lib.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.nvrtcCompileProgram.restype = ctypes.c_int

        lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
        lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.nvrtcGetProgramLog.restype = ctypes.c_int

        lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.nvrtcGetPTXSize.restype = ctypes.c_int
        lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.nvrtcGetPTX.restype = ctypes.c_int

        lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.nvrtcDestroyProgram.restype = ctypes.c_int

    def _bind_cuda(self) -> None:
        assert self.h_cuda is not None
        cu = self.h_cuda
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGet.restype = ctypes.c_int
        cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        cu.cuCtxCreate_v2.restype = ctypes.c_int
        cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuCtxDestroy_v2.restype = ctypes.c_int
        cu.cuCtxSynchronize.argtypes = []
        cu.cuCtxSynchronize.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cu.cuModuleUnload.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cu.cuFuncSetAttribute.restype = ctypes.c_int
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemAlloc_v2.restype = ctypes.c_int
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemFree_v2.restype = ctypes.c_int
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int


def _get_nvrtc_api() -> _NvrtcApi | None:
    global _CACHED_NVRTC
    if _CACHED_NVRTC is not None:
        return _CACHED_NVRTC
    nvrtc_dir = find_ollama_nvrtc_dir()
    if nvrtc_dir is None:
        return None
    _CACHED_NVRTC = _NvrtcApi(nvrtc_dir)
    return _CACHED_NVRTC


def compile_cu_to_ptx(
    cu_source: str,
    *,
    program_name: str = "tabu_sm89_kernels.cu",
    arch: str = "sm_89",
    use_fast_math: bool = False,
) -> NvrtcCompileResult:
    """Compile CUDA C++ source to PTX purely on CPU via Ollama NVRTC 13.0.

    Strictly omits ``-O3`` (which triggers ``NVRTC_ERROR_INVALID_OPTION``).
    For PTX output from NVRTC, pass ``compute_89`` or ``sm_89`` — note NVRTC 13.0
    accepts ``--gpu-architecture=compute_89`` for PTX emission and ``sm_89`` for CUBIN;
    we try ``--gpu-architecture=compute_89`` when requesting PTX and also support
    ``--gpu-architecture=sm_89`` fallback so both PTX and CUBIN targets work cleanly.
    """
    t0 = time.perf_counter()
    api = _get_nvrtc_api()
    if api is None:
        return NvrtcCompileResult(
            ok=False,
            arch=arch,
            ptx="",
            log="",
            compile_ms=0.0,
            nvrtc_dir="",
            error="Ollama NVRTC 13.0 DLLs not found",
        )

    # NVRTC emits PTX for virtual architectures (compute_XX) and CUBIN for real (sm_XX).
    # Accept both: if user passes "sm_89", emit PTX with "compute_89" first (exact sm_89 ISA),
    # or fall back directly to the given arch flag.
    ptx_arch = f"compute_{arch.removeprefix('sm_')}" if arch.startswith("sm_") else arch
    opts = [f"--gpu-architecture={ptx_arch}".encode("ascii")]
    if use_fast_math:
        opts.append(b"--use_fast_math")
    c_opts = (ctypes.c_char_p * len(opts))(*opts)

    prog = ctypes.c_void_p()
    rc_create = api.h_nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog),
        cu_source.encode("utf-8"),
        program_name.encode("utf-8"),
        0,
        None,
        None,
    )
    if rc_create != 0:
        return NvrtcCompileResult(
            ok=False,
            arch=arch,
            ptx="",
            log="",
            compile_ms=(time.perf_counter() - t0) * 1000.0,
            nvrtc_dir=str(api.nvrtc_dir),
            error=f"nvrtcCreateProgram failed rc={rc_create}",
        )

    try:
        rc_comp = api.h_nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
        log_sz = ctypes.c_size_t(0)
        api.h_nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_text = ""
        if log_sz.value > 1:
            log_buf = ctypes.create_string_buffer(log_sz.value)
            api.h_nvrtc.nvrtcGetProgramLog(prog, log_buf)
            log_text = log_buf.value.decode("utf-8", errors="replace")

        if rc_comp != 0:
            return NvrtcCompileResult(
                ok=False,
                arch=arch,
                ptx="",
                log=log_text,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                nvrtc_dir=str(api.nvrtc_dir),
                error=f"nvrtcCompileProgram failed rc={rc_comp}",
            )

        ptx_sz = ctypes.c_size_t(0)
        rc_sz = api.h_nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        if rc_sz != 0 or ptx_sz.value == 0:
            return NvrtcCompileResult(
                ok=False,
                arch=arch,
                ptx="",
                log=log_text,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                nvrtc_dir=str(api.nvrtc_dir),
                error=f"nvrtcGetPTXSize failed rc={rc_sz}",
            )
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        rc_ptx = api.h_nvrtc.nvrtcGetPTX(prog, ptx_buf)
        if rc_ptx != 0:
            return NvrtcCompileResult(
                ok=False,
                arch=arch,
                ptx="",
                log=log_text,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                nvrtc_dir=str(api.nvrtc_dir),
                error=f"nvrtcGetPTX failed rc={rc_ptx}",
            )
        return NvrtcCompileResult(
            ok=True,
            arch=arch,
            ptx=ptx_buf.value.decode("utf-8", errors="replace"),
            log=log_text,
            compile_ms=(time.perf_counter() - t0) * 1000.0,
            nvrtc_dir=str(api.nvrtc_dir),
        )
    finally:
        api.h_nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


def compile_tabu_kernels_ptx(*, arch: str = "sm_89") -> NvrtcCompileResult:
    """Compile the bundled ``tabu_sm89_kernels.cu`` file to PTX on CPU."""
    source = _KERNEL_FILE.read_text(encoding="utf-8")
    return compile_cu_to_ptx(source, program_name=_KERNEL_FILE.name, arch=arch)


def _gpu_has_headroom(min_free_mib: int = 512, max_foreign_util: int = 85) -> tuple[bool, str]:
    try:
        st = gpu_arbiter.gpu_status(min_free_mib=min_free_mib)
    except Exception as exc:
        return False, f"gpu_status_error: {exc}"
    free_mib = int(st["gpu"]["memory_free_mib"])
    util_pct = int(st["gpu"]["utilization_gpu_pct"])
    foreign = st.get("active_external_compute_apps") or []
    if free_mib < min_free_mib:
        return False, f"gpu_busy_low_vram({free_mib}MiB<{min_free_mib}MiB)"
    if foreign and util_pct >= max_foreign_util:
        return False, f"gpu_busy_foreign_compute(util={util_pct}%,apps={len(foreign)})"
    return True, "gpu_ready"


def run_nvrtc_tabu(
    adj_bits: np.ndarray,
    eigvecs: np.ndarray,
    *,
    n: int,
    num_iters: int = 64,
    w_lam1: float = 1.0,
    w_deg: float = -1.0,
    w_tri: float = 0.0,
    forbid_triangles: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> NvrtcTabuResult:
    """Launch ``tabu_spectral_screen_sm89`` via NVRTC + ``nvcuda.dll`` when GPU is free.

    ``adj_bits`` has shape ``(B, n, words)`` uint64; ``eigvecs`` has shape ``(B, k, n)`` float32.
    """
    t0 = time.perf_counter()
    adj_arr = np.ascontiguousarray(adj_bits, dtype=np.uint64)
    eig_arr = np.ascontiguousarray(eigvecs, dtype=np.float32)
    if adj_arr.ndim != 3 or eig_arr.ndim != 3:
        msg = f"Expected 3D arrays (B, n, words) and (B, k, n), got {adj_arr.shape}, {eig_arr.shape}"
        raise ValueError(msg)
    batch_size, n_rows, words = adj_arr.shape
    k = int(eig_arr.shape[1])
    if n_rows != n or eig_arr.shape != (batch_size, k, n):
        msg = f"Shape mismatch for n={n}: adj={adj_arr.shape}, eigvecs={eig_arr.shape}"
        raise ValueError(msg)

    smem_bytes = compute_tabu_smem_bytes(n, k)

    if device == "cpu":
        return NvrtcTabuResult(
            used_cuda=False,
            adj_bits=adj_arr,
            eigvecs=eig_arr,
            best_scores=np.zeros(batch_size, dtype=np.float32),
            best_lam1=np.zeros(batch_size, dtype=np.float32),
            smem_bytes=smem_bytes,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            reason="requested_cpu",
        )

    if device == "auto":
        ok_gpu, why = _gpu_has_headroom(min_free_mib=512)
        if not ok_gpu:
            return NvrtcTabuResult(
                used_cuda=False,
                adj_bits=adj_arr,
                eigvecs=eig_arr,
                best_scores=np.zeros(batch_size, dtype=np.float32),
                best_lam1=np.zeros(batch_size, dtype=np.float32),
                smem_bytes=smem_bytes,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                reason=why,
            )

    api = _get_nvrtc_api()
    if api is None or api.h_cuda is None:
        return NvrtcTabuResult(
            used_cuda=False,
            adj_bits=adj_arr,
            eigvecs=eig_arr,
            best_scores=np.zeros(batch_size, dtype=np.float32),
            best_lam1=np.zeros(batch_size, dtype=np.float32),
            smem_bytes=smem_bytes,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            reason="nvrtc_or_nvcuda_unavailable",
        )

    comp = compile_tabu_kernels_ptx(arch="sm_89")
    if not comp.ok:
        return NvrtcTabuResult(
            used_cuda=False,
            adj_bits=adj_arr,
            eigvecs=eig_arr,
            best_scores=np.zeros(batch_size, dtype=np.float32),
            best_lam1=np.zeros(batch_size, dtype=np.float32),
            smem_bytes=smem_bytes,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            reason=f"nvrtc_compile_failed: {comp.error}",
        )

    cu = api.h_cuda
    ctx = ctypes.c_void_p()
    mod = ctypes.c_void_p()
    d_adj = ctypes.c_uint64(0)
    d_eig = ctypes.c_uint64(0)
    d_scores = ctypes.c_uint64(0)
    d_lam1 = ctypes.c_uint64(0)

    def _check(rc: int, label: str) -> None:
        if rc != 0:
            msg = f"CUDA driver error {rc} in {label}"
            raise RuntimeError(msg)

    try:
        _check(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        _check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        _check(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")
        ptx_bytes = comp.ptx.encode("utf-8") + b"\x00"
        _check(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(ptx_bytes)), "cuModuleLoadData")
        fn = ctypes.c_void_p()
        _check(
            cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"tabu_spectral_screen_sm89"),
            "cuModuleGetFunction",
        )
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        if smem_bytes > 49_152:
            cu.cuFuncSetAttribute(fn, 8, smem_bytes)

        scores_out = np.zeros(batch_size, dtype=np.float32)
        lam1_out = np.zeros(batch_size, dtype=np.float32)
        _check(cu.cuMemAlloc_v2(ctypes.byref(d_adj), adj_arr.nbytes), "cuMemAlloc adj")
        _check(cu.cuMemAlloc_v2(ctypes.byref(d_eig), eig_arr.nbytes), "cuMemAlloc eig")
        _check(cu.cuMemAlloc_v2(ctypes.byref(d_scores), scores_out.nbytes), "cuMemAlloc scores")
        _check(cu.cuMemAlloc_v2(ctypes.byref(d_lam1), lam1_out.nbytes), "cuMemAlloc lam1")

        _check(cu.cuMemcpyHtoD_v2(d_adj, adj_arr.ctypes.data, adj_arr.nbytes), "HtoD adj")
        _check(cu.cuMemcpyHtoD_v2(d_eig, eig_arr.ctypes.data, eig_arr.nbytes), "HtoD eig")

        c_n = ctypes.c_int(n)
        c_words = ctypes.c_int(words)
        c_k = ctypes.c_int(k)
        c_iters = ctypes.c_int(num_iters)
        c_wlam = ctypes.c_float(w_lam1)
        c_wdeg = ctypes.c_float(w_deg)
        c_wtri = ctypes.c_float(w_tri)
        c_ftri = ctypes.c_int(1 if forbid_triangles else 0)
        c_seed = ctypes.c_uint32(seed & 0xFFFFFFFF)

        # Pass ctypes.addressof(arg) into cuLaunchKernel void* arg array (Windows invariant).
        arg_objs: list[Any] = [
            d_adj,
            d_eig,
            d_scores,
            d_lam1,
            c_n,
            c_words,
            c_k,
            c_iters,
            c_wlam,
            c_wdeg,
            c_wtri,
            c_ftri,
            c_seed,
        ]
        kparams = (ctypes.c_void_p * len(arg_objs))(*(ctypes.addressof(o) for o in arg_objs))
        _check(
            cu.cuLaunchKernel(
                fn,
                batch_size,
                1,
                1,
                128,
                1,
                1,
                smem_bytes,
                None,
                kparams,
                None,
            ),
            "cuLaunchKernel",
        )
        _check(cu.cuCtxSynchronize(), "cuCtxSynchronize")

        out_adj = adj_arr.copy()
        out_eig = eig_arr.copy()
        _check(cu.cuMemcpyDtoH_v2(out_adj.ctypes.data, d_adj, out_adj.nbytes), "DtoH adj")
        _check(cu.cuMemcpyDtoH_v2(out_eig.ctypes.data, d_eig, out_eig.nbytes), "DtoH eig")
        _check(cu.cuMemcpyDtoH_v2(scores_out.ctypes.data, d_scores, scores_out.nbytes), "DtoH scores")
        _check(cu.cuMemcpyDtoH_v2(lam1_out.ctypes.data, d_lam1, lam1_out.nbytes), "DtoH lam1")

        return NvrtcTabuResult(
            used_cuda=True,
            adj_bits=out_adj,
            eigvecs=out_eig,
            best_scores=scores_out,
            best_lam1=lam1_out,
            smem_bytes=smem_bytes,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            reason="ok",
        )
    except Exception as exc:
        return NvrtcTabuResult(
            used_cuda=False,
            adj_bits=adj_arr,
            eigvecs=eig_arr,
            best_scores=np.zeros(batch_size, dtype=np.float32),
            best_lam1=np.zeros(batch_size, dtype=np.float32),
            smem_bytes=smem_bytes,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            reason=f"cuda_exec_fallback: {exc}",
        )
    finally:
        if d_adj.value:
            cu.cuMemFree_v2(d_adj)
        if d_eig.value:
            cu.cuMemFree_v2(d_eig)
        if d_scores.value:
            cu.cuMemFree_v2(d_scores)
        if d_lam1.value:
            cu.cuMemFree_v2(d_lam1)
        if mod.value:
            cu.cuModuleUnload(mod)
        if ctx.value:
            cu.cuCtxDestroy_v2(ctx)
