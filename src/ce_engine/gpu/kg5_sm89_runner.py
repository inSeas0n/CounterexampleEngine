"""Zero-toolkit NVRTC 13.0 + ``nvcuda.dll`` Dual-Precision (int16 + Independent int32)
Exact Shifted 2-Way Gray-Code Split & Column-Locked Branch-and-Bound Engine for ``sm_89``.

Guarantees:
  - Compiles ``kg5_shifted_bnb_sm89.cu`` to ``compute_89`` PTX via Ollama NVRTC 13.0
    (zero CUDA toolkit required; strictly omits ``-O3``).
  - Pre-launch fail-closed integer overflow checks (``rc = -2``) enforcing
    ``max_col_bound <= 32764`` and ``max_total_l1 < 2^30`` for ``int16``, and
    ``max_col_bound < 2^29`` / ``max_total_l1 < 2^30`` for independent ``int32``.
  - Bounded VRAM footprint via hybrid Batched-BFS / Chunked-DFS wave processing
    (``<= 4,096`` active nodes per GPU wave -> ``< 64 MiB`` device buffers).
  - Clean dual-precision parity: ``certify_shifted_bnb_gpu(..., use_i16=True)`` and
    ``certify_shifted_bnb_gpu(..., use_i16=False)`` execute completely independent
    ``int16`` and ``int32`` device kernels.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ce_engine.gpu.nvrtc_runner import (
    NvrtcCompileResult,
    _get_nvrtc_api,
    compile_cu_to_ptx,
)

M2_MAX_PAD: int = 768
THREADS_PER_BLOCK: int = 128
MAX_K_FREE: int = 60
_CU_PATH: Path = Path(__file__).with_name("kg5_shifted_bnb_sm89.cu")


@dataclass(slots=True)
class DepthSplitSpec:
    """Precomputed disjoint 2-way row split at depth ``d``."""

    depth: int
    k1: int
    k2: int
    idx1: np.ndarray
    idx2: np.ndarray
    rows1_i32: np.ndarray
    rows2_i32: np.ndarray
    sum1_i32: np.ndarray
    sum2_i32: np.ndarray
    d1_i16: np.ndarray
    d2_i16: np.ndarray
    d1_i32: np.ndarray
    d2_i32: np.ndarray


def compile_kg5_bnb_ptx(arch: str = "sm_89") -> NvrtcCompileResult:
    """Compile ``kg5_shifted_bnb_sm89.cu`` purely on CPU via NVRTC 13.0."""
    src = _CU_PATH.read_text(encoding="utf-8")
    return compile_cu_to_ptx(
        src,
        program_name="kg5_shifted_bnb_sm89.cu",
        arch=arch,
        use_fast_math=False,
    )


def check_overflow_guard(
    m_free: np.ndarray,
    orbit_s: np.ndarray,
    *,
    use_i16: bool,
) -> tuple[bool, int, int, int]:
    """Fail-closed integer overflow audit matching ``w126_kg5_shifted_bnb.cpp``.

    Returns ``(safe, max_col_bound, max_abs_entry, max_total_l1)``.
    """
    mf = np.asarray(m_free, dtype=np.int64)
    os_arr = np.asarray(orbit_s, dtype=np.int64)
    free_col_l1 = np.sum(np.abs(mf), axis=0, dtype=np.int64) if mf.size else np.zeros(os_arr.shape[1], dtype=np.int64)
    max_abs_entry = int(np.max(np.abs(mf))) if mf.size else 0
    col_bounds = np.abs(os_arr) + free_col_l1[None, :]
    max_col_bound = int(np.max(col_bounds))
    max_total_l1 = int(np.max(np.sum(col_bounds, axis=1, dtype=np.int64)))

    if use_i16:
        safe = (max_col_bound <= 32764) and (max_abs_entry * 2 <= 32764) and (max_total_l1 < (1 << 30))
    else:
        safe = (max_col_bound < (1 << 29)) and (max_abs_entry * 2 < (1 << 29)) and (max_total_l1 < (1 << 30))
    return safe, max_col_bound, max_abs_entry, max_total_l1


def _choose_chunk_split(m_nodes: int, k: int) -> tuple[int, int]:
    """Split ``k`` bits into ``(k_inner, k_outer)`` keeping SMs saturated and kernels < 5 ms."""
    if k <= 0:
        return 0, 0
    # Target >= 512 total blocks and k_inner <= 10 (<= 1,024 Gray steps/block)
    k_outer = 0
    while (k - k_outer) > 10:
        k_outer += 1
    while (m_nodes << k_outer) < 512 and (k - k_outer) > 6:
        k_outer += 1
    k_inner = k - k_outer
    return k_inner, k_outer


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        msg = f"CUDA driver error rc={rc} during {op}"
        raise RuntimeError(msg)


class _DeviceBuf:
    """Thin RAII wrapper around a ``cuMemAlloc_v2`` device buffer."""

    def __init__(self, cu: ctypes.CDLL, nbytes: int) -> None:
        self.cu = cu
        self.nbytes = max(16, int(nbytes))
        self.ptr = ctypes.c_uint64(0)
        _cu_check(cu.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes)), f"cuMemAlloc({self.nbytes})")

    def upload(self, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr)
        nb = int(c_arr.nbytes)
        if nb > self.nbytes:
            self.free()
            self.nbytes = max(nb, int(self.nbytes * 1.5))
            _cu_check(self.cu.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes)), "cuMemAlloc_grow")
        if nb > 0:
            _cu_check(
                self.cu.cuMemcpyHtoD_v2(self.ptr, ctypes.c_void_p(c_arr.ctypes.data), ctypes.c_size_t(nb)),
                "cuMemcpyHtoD",
            )

    def download(self, out: np.ndarray) -> np.ndarray:
        assert out.flags["C_CONTIGUOUS"]
        if out.nbytes > 0:
            _cu_check(
                self.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(out.ctypes.data), self.ptr, ctypes.c_size_t(out.nbytes)),
                "cuMemcpyDtoH",
            )
        return out

    def free(self) -> None:
        if self.ptr.value != 0:
            self.cu.cuMemFree_v2(self.ptr)
            self.ptr = ctypes.c_uint64(0)


class Kg5Sm89Session:
    """Persistent CUDA driver context + loaded NVRTC ``sm_89`` BnB module."""

    def __init__(self, arch: str = "sm_89") -> None:
        api = _get_nvrtc_api()
        if api is None or api.h_cuda is None:
            raise RuntimeError("NVRTC 13.0 or nvcuda.dll unavailable on this host")
        comp = compile_kg5_bnb_ptx(arch=arch)
        if not comp.ok:
            raise RuntimeError(f"NVRTC compile failed: {comp.error}\n{comp.log}")
        self.compile_ms = comp.compile_ms
        self.cu = api.h_cuda
        self.ctx = ctypes.c_void_p(0)
        self.mod = ctypes.c_void_p(0)
        self.funcs: dict[str, ctypes.c_void_p] = {}

        _cu_check(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        _cu_check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        _cu_check(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate")
        ptx_buf = ctypes.create_string_buffer(comp.ptx.encode("utf-8"))
        _cu_check(self.cu.cuModuleLoadData(ctypes.byref(self.mod), ctypes.cast(ptx_buf, ctypes.c_void_p)), "cuModuleLoadData")

        for name in (
            "fast_prune_batch_sm89",
            "gray_max_batch_i16_sm89",
            "gray_max_batch_i32_sm89",
            "prep_split_inits_i16_sm89",
            "prep_split_inits_i32_sm89",
            "shift_update_batch_sm89",
        ):
            fn = ctypes.c_void_p(0)
            _cu_check(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("ascii")), f"getFunc({name})")
            self.funcs[name] = fn

    def launch(self, name: str, grid_x: int, block_x: int, args: list[Any]) -> None:
        if grid_x <= 0:
            return
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.c_void_p(ctypes.addressof(a)) for a in args])
        _cu_check(
            self.cu.cuLaunchKernel(
                self.funcs[name],
                ctypes.c_uint(grid_x),
                ctypes.c_uint(1),
                ctypes.c_uint(1),
                ctypes.c_uint(block_x),
                ctypes.c_uint(1),
                ctypes.c_uint(1),
                ctypes.c_uint(0),
                ctypes.c_void_p(0),
                ptrs,
                ctypes.c_void_p(0),
            ),
            f"cuLaunchKernel({name}, grid={grid_x})",
        )

    def sync(self) -> None:
        _cu_check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self) -> None:
        if self.mod.value:
            self.cu.cuModuleUnload(self.mod)
            self.mod = ctypes.c_void_p(0)
        if self.ctx.value:
            self.cu.cuCtxDestroy_v2(self.ctx)
            self.ctx = ctypes.c_void_p(0)

    def __enter__(self) -> Kg5Sm89Session:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _build_splits(
    rows_pad: np.ndarray,
    row_parity: np.ndarray,
    k_free: int,
    k_leaf: int,
) -> dict[int, DepthSplitSpec]:
    splits: dict[int, DepthSplitSpec] = {}
    for d in range(k_free):
        if k_free - d <= k_leaf:
            continue
        idx1 = [i for i in range(d, k_free) if int(row_parity[i]) == 0]
        idx2 = [i for i in range(d, k_free) if int(row_parity[i]) != 0]
        while len(idx1) > len(idx2) + 1:
            idx2.append(idx1.pop())
        while len(idx2) > len(idx1) + 1:
            idx1.append(idx2.pop())
        i1 = np.array(idx1, dtype=np.int32)
        i2 = np.array(idx2, dtype=np.int32)
        r1 = np.ascontiguousarray(rows_pad[i1], dtype=np.int32)
        r2 = np.ascontiguousarray(rows_pad[i2], dtype=np.int32)
        s1 = np.ascontiguousarray(np.sum(r1, axis=0, dtype=np.int64).astype(np.int32))
        s2 = np.ascontiguousarray(np.sum(r2, axis=0, dtype=np.int64).astype(np.int32))
        splits[d] = DepthSplitSpec(
            depth=d,
            k1=len(idx1),
            k2=len(idx2),
            idx1=i1,
            idx2=i2,
            rows1_i32=r1,
            rows2_i32=r2,
            sum1_i32=s1,
            sum2_i32=s2,
            d1_i16=np.ascontiguousarray((r1 * 2).astype(np.int16)),
            d2_i16=np.ascontiguousarray((r2 * 2).astype(np.int16)),
            d1_i32=np.ascontiguousarray((r1 * 2).astype(np.int32)),
            d2_i32=np.ascontiguousarray((r2 * 2).astype(np.int32)),
        )
    return splits


def certify_shifted_bnb_gpu(
    session: Kg5Sm89Session,
    *,
    use_i16: bool,
    m_free: np.ndarray,
    row_parity: np.ndarray | None,
    orbit_s: np.ndarray,
    tail_beta: np.ndarray | None,
    init_best: int,
    k_leaf: int = 10,
    max_iters_root: int = 16,
    batch_cap: int = 4096,
    timeout_sec: float = 180.0,
    stop_on_exceed: bool = True,
    stop_path: Path | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Run dual-precision exact shifted-split BnB on RTX ``sm_89`` via NVRTC 13.0.

    Returns a receipt dictionary with exact parity fields matching ``w126_kg5_shifted_bnb.cpp``:
      ``ret`` (``-2`` on overflow guard fail-closed), ``best_orbit``, ``best_mask``,
      ``nodes``, ``pruned_fast``, ``pruned_split``, ``leaves``, ``sweeps``, ``timed_out``,
      ``certified_le_target``, and ``wall_s``.
    """
    t0 = time.perf_counter()
    mf = np.ascontiguousarray(m_free, dtype=np.int32)
    os_arr = np.ascontiguousarray(orbit_s, dtype=np.int32)
    k_free, m2 = mf.shape
    n_orbits = os_arr.shape[0]
    if k_free < 0 or k_free > MAX_K_FREE or m2 <= 0 or m2 > M2_MAX_PAD or n_orbits <= 0:
        return {"precision": "int16" if use_i16 else "int32", "ret": -1, "certified_le_target": False}

    safe, max_col_bound, max_abs_entry, max_total_l1 = check_overflow_guard(mf, os_arr, use_i16=use_i16)
    if not safe:
        return {
            "precision": "int16" if use_i16 else "int32",
            "ret": -2,
            "best_orbit": -1,
            "best_mask": 0,
            "max_col_bound": max_col_bound,
            "max_abs_entry": max_abs_entry,
            "max_total_l1": max_total_l1,
            "timed_out": False,
            "certified_le_target": False,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    m2_pad = ((m2 + 31) // 32) * 32
    rows_pad = np.zeros((max(1, k_free), m2_pad), dtype=np.int32)
    if k_free > 0:
        rows_pad[:k_free, :m2] = mf

    rp = (
        np.ascontiguousarray(row_parity, dtype=np.int32) & 1
        if row_parity is not None
        else (np.arange(k_free, dtype=np.int32) & 1)
    )

    rem_abs = np.zeros((k_free + 1, m2_pad), dtype=np.int32)
    for d in range(k_free - 1, -1, -1):
        rem_abs[d, :m2] = rem_abs[d + 1, :m2] + np.abs(rows_pad[d, :m2])

    if tail_beta is not None:
        tb = np.ascontiguousarray(tail_beta, dtype=np.int64)
    else:
        tb = np.sum(rem_abs[:, :m2], axis=1, dtype=np.int64)

    splits = _build_splits(rows_pad, rp, k_free, k_leaf)
    bound_cap = 32764 if use_i16 else (1 << 29)

    # Pre-upload static read-only tables once per call
    cu = session.cu
    d_rows_all = _DeviceBuf(cu, rows_pad.nbytes)
    d_rows_all.upload(rows_pad)
    d_rem_abs_all = _DeviceBuf(cu, rem_abs.nbytes)
    d_rem_abs_all.upload(rem_abs)

    # Upload split delta & row tables per depth
    split_dev: dict[int, tuple[_DeviceBuf, _DeviceBuf, _DeviceBuf, _DeviceBuf, _DeviceBuf, _DeviceBuf]] = {}
    for d, sp in splits.items():
        b_r1 = _DeviceBuf(cu, sp.rows1_i32.nbytes)
        b_r1.upload(sp.rows1_i32)
        b_r2 = _DeviceBuf(cu, sp.rows2_i32.nbytes)
        b_r2.upload(sp.rows2_i32)
        b_s1 = _DeviceBuf(cu, sp.sum1_i32.nbytes)
        b_s1.upload(sp.sum1_i32)
        b_s2 = _DeviceBuf(cu, sp.sum2_i32.nbytes)
        b_s2.upload(sp.sum2_i32)
        b_d1 = _DeviceBuf(cu, sp.d1_i16.nbytes if use_i16 else sp.d1_i32.nbytes)
        b_d1.upload(sp.d1_i16 if use_i16 else sp.d1_i32)
        b_d2 = _DeviceBuf(cu, sp.d2_i16.nbytes if use_i16 else sp.d2_i32.nbytes)
        b_d2.upload(sp.d2_i16 if use_i16 else sp.d2_i32)
        split_dev[d] = (b_r1, b_r2, b_s1, b_s2, b_d1, b_d2)

    # Pre-upload exact leaf delta tables for every leaf depth (handles both k_free >= k_leaf and k_free < k_leaf)
    leaf_dev: dict[int, tuple[np.ndarray, _DeviceBuf]] = {}
    for d in range(max(0, k_free - k_leaf), k_free + 1):
        k_rem = k_free - d
        lsum = np.sum(rows_pad[d:k_free], axis=0, dtype=np.int64).astype(np.int32) if k_rem > 0 else np.zeros(m2_pad, dtype=np.int32)
        ld = (rows_pad[d:k_free] * 2).astype(np.int16 if use_i16 else np.int32) if k_rem > 0 else np.zeros((1, m2_pad), dtype=np.int16 if use_i16 else np.int32)
        b_ld = _DeviceBuf(cu, ld.nbytes)
        b_ld.upload(ld)
        leaf_dev[d] = (lsum, b_ld)

    # Reusable wave buffers sized to batch_cap
    max_w = max(batch_cap, 256)
    elem_bytes = 2 if use_i16 else 4
    d_s = _DeviceBuf(cu, max_w * m2_pad * 4)
    d_t = _DeviceBuf(cu, max_w * m2_pad * 4)
    d_best_t = _DeviceBuf(cu, max_w * m2_pad * 4)
    d_init1 = _DeviceBuf(cu, max_w * m2_pad * elem_bytes)
    d_init2 = _DeviceBuf(cu, max_w * m2_pad * elem_bytes)
    d_pruned = _DeviceBuf(cu, max_w * 4)
    d_status = _DeviceBuf(cu, max_w * 4)
    d_best_ub = _DeviceBuf(cu, max_w * 8)
    d_prev_ub = _DeviceBuf(cu, max_w * 8)
    d_pack1 = _DeviceBuf(cu, max_w * 8)
    d_pack2 = _DeviceBuf(cu, max_w * 8)
    d_primal = _DeviceBuf(cu, max_w * 4)
    d_wflag = _DeviceBuf(cu, 8)

    all_bufs: list[_DeviceBuf] = [
        d_rows_all, d_rem_abs_all,
        d_s, d_t, d_best_t, d_init1, d_init2,
        d_pruned, d_status, d_best_ub, d_prev_ub, d_pack1, d_pack2, d_primal, d_wflag,
    ]
    for tup in split_dev.values():
        all_bufs.extend(tup)
    for _, b_ld in leaf_dev.values():
        all_bufs.append(b_ld)

    def iters_for_depth(d: int) -> int:
        if d == 0:
            return max(1, max_iters_root)
        if d <= 6:
            return 6
        if d <= 14:
            return 5
        if d <= 22:
            return 3
        return 2

    def check_deadline() -> bool:
        if timeout_sec > 0.0 and (time.perf_counter() - t0) >= timeout_sec:
            return True
        return bool(stop_path is not None and stop_path.exists())

    global_best = int(init_best)
    best_orbit = -1
    best_mask = 0
    exceeded = False
    timed_out = False
    nodes_acc = 0
    pruned_fast_acc = 0
    pruned_split_acc = 0
    leaves_acc = 0
    sweeps_acc = 0
    root_unpruned = 0

    try:
        # Initial depth-0 stack chunked to batch_cap (LIFO stack -> bounded memory, high GPU batching!)
        s0_full = np.zeros((n_orbits, m2_pad), dtype=np.int32)
        s0_full[:, :m2] = os_arr
        orb0_full = np.arange(n_orbits, dtype=np.int32)
        mask0_full = np.zeros(n_orbits, dtype=np.uint64)

        # Stack items: (depth, s_pad[M, m2_pad], t_hint[M, m2_pad]|None, orb[M], mask[M])
        # Push root chunks in reverse so high-L1 orbits (index 0..) run first!
        stack: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = []
        root_chunk = min(batch_cap, 256 if k_free >= 34 else batch_cap)
        for start in range(((n_orbits - 1) // root_chunk) * root_chunk, -1, -root_chunk):
            end = min(n_orbits, start + root_chunk)
            stack.append((0, s0_full[start:end], None, orb0_full[start:end], mask0_full[start:end]))

        gray_fn = "gray_max_batch_i16_sm89" if use_i16 else "gray_max_batch_i32_sm89"
        prep_fn = "prep_split_inits_i16_sm89" if use_i16 else "prep_split_inits_i32_sm89"
        zero_pack_template = np.zeros(max_w, dtype=np.uint64)
        zero_wflag = np.zeros(1, dtype=np.uint64)
        hi_ub_template = np.full(max_w, (1 << 60), dtype=np.int64)

        wave_counter = 0
        while stack:
            if check_deadline():
                timed_out = True
                break
            if stop_on_exceed and exceeded:
                break

            depth, s_wave, t_hint_wave, orb_wave, mask_wave = stack.pop()
            m_wave = int(s_wave.shape[0])
            if m_wave == 0:
                continue
            # Split oversized wave if > batch_cap
            if m_wave > batch_cap:
                mid = m_wave // 2
                stack.append((depth, s_wave[mid:], None if t_hint_wave is None else t_hint_wave[mid:], orb_wave[mid:], mask_wave[mid:]))
                stack.append((depth, s_wave[:mid], None if t_hint_wave is None else t_hint_wave[:mid], orb_wave[:mid], mask_wave[:mid]))
                continue

            wave_counter += 1
            nodes_acc += m_wave
            k_rem = k_free - depth

            # 1. Batched Fast Prune on GPU (tail_beta + sign-locked columns)
            d_s.upload(s_wave)
            rem_ptr = ctypes.c_uint64(d_rem_abs_all.ptr.value + depth * m2_pad * 4)
            rows_rem_ptr = ctypes.c_uint64(d_rows_all.ptr.value + depth * m2_pad * 4)
            session.launch(
                "fast_prune_batch_sm89",
                m_wave,
                THREADS_PER_BLOCK,
                [
                    d_s.ptr,
                    rem_ptr,
                    rows_rem_ptr,
                    ctypes.c_int32(m2),
                    ctypes.c_int32(m2_pad),
                    ctypes.c_int32(k_rem),
                    ctypes.c_int64(int(tb[depth])),
                    ctypes.c_int64(global_best),
                    d_pruned.ptr,
                ],
            )
            pruned_h = np.empty(m_wave, dtype=np.int32)
            d_pruned.download(pruned_h)
            keep_mask = pruned_h == 0
            n_fast_pruned = int(m_wave - np.count_nonzero(keep_mask))
            pruned_fast_acc += n_fast_pruned
            if n_fast_pruned == m_wave:
                continue

            s_act = np.ascontiguousarray(s_wave[keep_mask])
            t_act_hint = None if t_hint_wave is None else np.ascontiguousarray(t_hint_wave[keep_mask])
            orb_act = orb_wave[keep_mask]
            mask_act = mask_wave[keep_mask]
            m_act = int(s_act.shape[0])

            # 2. Exact Leaf Evaluation when k_rem <= k_leaf
            if k_rem <= k_leaf:
                lsum, b_ld = leaf_dev[depth]
                init_leaf = s_act + lsum[None, :]
                init_leaf[:, m2:] = 0
                d_init1.upload(init_leaf.astype(np.int16 if use_i16 else np.int32))
                d_pack1.upload(zero_pack_template[:m_act])
                ki, ko = _choose_chunk_split(m_act, k_rem)
                session.launch(
                    gray_fn,
                    m_act << ko,
                    THREADS_PER_BLOCK,
                    [
                        d_init1.ptr,
                        b_ld.ptr,
                        ctypes.c_int32(m2),
                        ctypes.c_int32(m2_pad),
                        ctypes.c_int32(ki),
                        ctypes.c_int32(ko),
                        d_pack1.ptr,
                    ],
                )
                pack_h = np.empty(m_act, dtype=np.uint64)
                d_pack1.download(pack_h)
                leaves_acc += m_act
                vals = (pack_h >> np.uint64(32)).astype(np.int64)
                max_idx = int(np.argmax(vals))
                max_v = int(vals[max_idx])
                if max_v > global_best:
                    global_best = max_v
                    best_orbit = int(orb_act[max_idx])
                    leaf_g = int(pack_h[max_idx] & np.uint64(0xFFFFFFFF))
                    best_mask = int(mask_act[max_idx]) | (leaf_g << depth)
                    if stop_on_exceed:
                        exceeded = True
                        break
                continue

            # 3. Exact Shifted 2-Way Gray-Code Split with GPU Subgradient Refinement
            sp = splits[depth]
            b_r1, b_r2, b_s1, b_s2, b_d1, b_d2 = split_dev[depth]
            ra_row = rem_abs[depth]

            # Clamp initial shift t_cur into exact overflow-safe box
            bj = bound_cap - ra_row[None, :]
            lo = np.maximum(-bj, s_act - bj)
            hi = np.minimum(bj, s_act + bj)
            if t_act_hint is None:
                t_init = np.where(s_act >= 0, (s_act + 1) // 2, (s_act - 1) // 2).astype(np.int32)
            else:
                t_init = t_act_hint
            t_cur = np.clip(t_init, lo, hi).astype(np.int32)
            t_cur[:, m2:] = 0

            max_it = iters_for_depth(depth)
            ref_scale = max(global_best, 1000)
            gap_abort = (ref_scale // 10) if depth == 0 else ((ref_scale // 14) if depth <= 6 else (ref_scale // 12))
            min_improv = 40 if depth <= 4 else (20 if depth <= 12 else 10)

            # Active compaction across iterations so pruned/aborted nodes consume zero sweeps!
            cur_idx = np.arange(m_act, dtype=np.int32)
            final_status = np.zeros(m_act, dtype=np.int32)  # 1=pruned, 2=surviving
            best_t_out = t_cur.copy()

            s_sub = s_act
            t_sub = t_cur
            best_t_sub = t_cur.copy()
            best_ub_sub = hi_ub_template[:m_act].copy()
            prev_ub_sub = hi_ub_template[:m_act].copy()

            for it in range(max_it):
                if check_deadline():
                    timed_out = True
                    break
                m_sub = int(s_sub.shape[0])
                if m_sub == 0:
                    break

                # Sub-chunk large k1/k2 sweeps so single kernel stays < 50 ms (WDDM TDR safe!)
                max_sub_chunk = m_sub
                k_big = max(sp.k1, sp.k2)
                if k_big >= 19:
                    max_sub_chunk = min(m_sub, 16)
                elif k_big >= 17:
                    max_sub_chunk = min(m_sub, 64)
                elif k_big >= 15:
                    max_sub_chunk = min(m_sub, 256)

                st_all = np.zeros(m_sub, dtype=np.int32)
                p1_all = np.empty(m_sub, dtype=np.uint64)
                p2_all = np.empty(m_sub, dtype=np.uint64)
                prim_all = np.empty(m_sub, dtype=np.int32)

                witness_hit = False
                for cs in range(0, m_sub, max_sub_chunk):
                    ce = min(m_sub, cs + max_sub_chunk)
                    mc = ce - cs

                    d_s.upload(s_sub[cs:ce])
                    d_t.upload(t_sub[cs:ce])
                    d_best_t.upload(best_t_sub[cs:ce])
                    d_best_ub.upload(best_ub_sub[cs:ce])
                    d_prev_ub.upload(prev_ub_sub[cs:ce])
                    d_status.upload(st_all[cs:ce])
                    d_wflag.upload(zero_wflag)

                    session.launch(
                        prep_fn,
                        mc,
                        THREADS_PER_BLOCK,
                        [d_s.ptr, d_t.ptr, b_s1.ptr, b_s2.ptr, ctypes.c_int32(m2), ctypes.c_int32(m2_pad), d_init1.ptr, d_init2.ptr],
                    )

                    d_pack1.upload(zero_pack_template[:mc])
                    ki1, ko1 = _choose_chunk_split(mc, sp.k1)
                    session.launch(
                        gray_fn,
                        mc << ko1,
                        THREADS_PER_BLOCK,
                        [d_init1.ptr, b_d1.ptr, ctypes.c_int32(m2), ctypes.c_int32(m2_pad), ctypes.c_int32(ki1), ctypes.c_int32(ko1), d_pack1.ptr],
                    )

                    d_pack2.upload(zero_pack_template[:mc])
                    ki2, ko2 = _choose_chunk_split(mc, sp.k2)
                    session.launch(
                        gray_fn,
                        mc << ko2,
                        THREADS_PER_BLOCK,
                        [d_init2.ptr, b_d2.ptr, ctypes.c_int32(m2), ctypes.c_int32(m2_pad), ctypes.c_int32(ki2), ctypes.c_int32(ko2), d_pack2.ptr],
                    )
                    sweeps_acc += 2 * mc

                    session.launch(
                        "shift_update_batch_sm89",
                        mc,
                        THREADS_PER_BLOCK,
                        [
                            d_s.ptr,
                            d_t.ptr,
                            d_best_t.ptr,
                            d_best_ub.ptr,
                            d_prev_ub.ptr,
                            d_status.ptr,
                            d_pack1.ptr,
                            d_pack2.ptr,
                            b_r1.ptr,
                            b_r2.ptr,
                            rem_ptr,
                            ctypes.c_int32(m2),
                            ctypes.c_int32(m2_pad),
                            ctypes.c_int32(sp.k1),
                            ctypes.c_int32(sp.k2),
                            ctypes.c_int32(it),
                            ctypes.c_int32(max_it),
                            ctypes.c_int32(bound_cap),
                            ctypes.c_int64(global_best),
                            ctypes.c_int64(gap_abort),
                            ctypes.c_int64(min_improv),
                            ctypes.c_int32(1 if stop_on_exceed else 0),
                            d_primal.ptr,
                            d_wflag.ptr,
                        ],
                    )

                    d_t.download(t_sub[cs:ce])
                    d_best_t.download(best_t_sub[cs:ce])
                    d_best_ub.download(best_ub_sub[cs:ce])
                    d_prev_ub.download(prev_ub_sub[cs:ce])
                    d_status.download(st_all[cs:ce])
                    d_pack1.download(p1_all[cs:ce])
                    d_pack2.download(p2_all[cs:ce])
                    d_primal.download(prim_all[cs:ce])
                    wf_h = np.empty(1, dtype=np.uint64)
                    d_wflag.download(wf_h)

                    if wf_h[0] != 0:
                        w_val = int(wf_h[0] >> np.uint64(32))
                        w_loc = int(wf_h[0] & np.uint64(0xFFFFFFFF))
                        if w_val > global_best:
                            global_best = w_val
                            orig_i = int(cur_idx[cs + w_loc])
                            best_orbit = int(orb_act[orig_i])
                            g1 = int(p1_all[cs + w_loc] & np.uint64(0xFFFFFFFF))
                            g2 = int(p2_all[cs + w_loc] & np.uint64(0xFFFFFFFF))
                            fmask = int(mask_act[orig_i])
                            for b in range(sp.k1):
                                if (g1 >> b) & 1:
                                    fmask |= 1 << int(sp.idx1[b])
                            for b in range(sp.k2):
                                if (g2 >> b) & 1:
                                    fmask |= 1 << int(sp.idx2[b])
                            best_mask = fmask
                            if stop_on_exceed:
                                exceeded = True
                                witness_hit = True
                                break
                    if check_deadline():
                        timed_out = True
                        break

                if witness_hit or timed_out:
                    break

                # Record finished statuses and compact still-active nodes for next subgradient iter
                done_mask = st_all != 0
                if np.any(done_mask):
                    done_orig = cur_idx[done_mask]
                    final_status[done_orig] = st_all[done_mask]
                    best_t_out[done_orig] = best_t_sub[done_mask]
                still = ~done_mask
                if not np.any(still):
                    break
                cur_idx = cur_idx[still]
                s_sub = np.ascontiguousarray(s_sub[still])
                t_sub = np.ascontiguousarray(t_sub[still])
                best_t_sub = np.ascontiguousarray(best_t_sub[still])
                best_ub_sub = np.ascontiguousarray(best_ub_sub[still])
                prev_ub_sub = np.ascontiguousarray(prev_ub_sub[still])

            if timed_out or (stop_on_exceed and exceeded):
                break

            # Any remaining active nodes after max_it survive to branching
            if cur_idx.size > 0 and np.any(final_status[cur_idx] == 0):
                rem_m = final_status[cur_idx] == 0
                final_status[cur_idx[rem_m]] = 2
                best_t_out[cur_idx[rem_m]] = best_t_sub[: cur_idx.size][rem_m]

            pruned_here = int(np.count_nonzero(final_status == 1))
            pruned_split_acc += pruned_here
            surv_mask = final_status != 1
            n_surv = int(np.count_nonzero(surv_mask))
            if depth == 0:
                root_unpruned += n_surv
            if n_surv == 0:
                continue

            # 4. Branch on row `depth`: +row (bit=0) and -row (bit=1)
            row_d = rows_pad[depth]
            half_r = np.where(row_d >= 0, (row_d + 1) // 2, (row_d - 1) // 2).astype(np.int32)
            s_surv = s_act[surv_mask]
            bt_surv = best_t_out[surv_mask]
            orb_surv = orb_act[surv_mask]
            mask_surv = mask_act[surv_mask]

            s_pos = s_surv + row_d[None, :]
            s_neg = s_surv - row_d[None, :]
            t_pos = bt_surv + half_r[None, :]
            t_neg = bt_surv - half_r[None, :]
            mask_neg = mask_surv | np.uint64(1 << depth)

            # Explore larger L1 branch first (exact parity with w126_kg5_shifted_bnb.cpp)
            l1_pos = np.sum(np.abs(s_pos[:, :m2]), axis=1, dtype=np.int64)
            l1_neg = np.sum(np.abs(s_neg[:, :m2]), axis=1, dtype=np.int64)
            pos_first = l1_pos >= l1_neg

            s_hi = np.where(pos_first[:, None], s_pos, s_neg)
            t_hi = np.where(pos_first[:, None], t_pos, t_neg)
            m_hi = np.where(pos_first, mask_surv, mask_neg)

            s_lo = np.where(pos_first[:, None], s_neg, s_pos)
            t_lo = np.where(pos_first[:, None], t_neg, t_pos)
            m_lo = np.where(pos_first, mask_neg, mask_surv)

            # Combine into <= batch_cap chunks (push low-priority first so high-priority pops first)
            s_comb = np.concatenate([s_hi, s_lo], axis=0)
            t_comb = np.concatenate([t_hi, t_lo], axis=0)
            o_comb = np.concatenate([orb_surv, orb_surv], axis=0)
            m_comb = np.concatenate([m_hi, m_lo], axis=0)

            n_ch = int(s_comb.shape[0])
            for cs in range(((n_ch - 1) // batch_cap) * batch_cap, -1, -batch_cap):
                ce = min(n_ch, cs + batch_cap)
                stack.append((depth + 1, np.ascontiguousarray(s_comb[cs:ce]), np.ascontiguousarray(t_comb[cs:ce]), o_comb[cs:ce], m_comb[cs:ce]))

            if progress_cb is not None and (wave_counter % 25 == 0):
                progress_cb(depth, nodes_acc, pruned_fast_acc, pruned_split_acc, leaves_acc, len(stack), time.perf_counter() - t0)
    finally:
        for b in all_bufs:
            b.free()

    wall_s = round(time.perf_counter() - t0, 3)
    return {
        "precision": "int16" if use_i16 else "int32",
        "ret": int(global_best),
        "best_orbit": int(best_orbit),
        "best_mask": int(best_mask),
        "nodes": int(nodes_acc),
        "pruned_fast": int(pruned_fast_acc),
        "pruned_split": int(pruned_split_acc),
        "leaves": int(leaves_acc),
        "sweeps": int(sweeps_acc),
        "timed_out": bool(timed_out),
        "root_unpruned": int(root_unpruned),
        "certified_le_target": (not timed_out) and (global_best <= init_best) and (best_orbit == -1),
        "wall_s": wall_s,
    }
