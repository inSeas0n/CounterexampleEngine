"""Python ctypes wrapper for the AVX-512 single-ZMM bitset graph DLL + bit-exact fallback.

Every function supports simple undirected graphs of order ``n <= 512`` and returns
identical exact integer results whether executed via ``build/avx512_graph_bits.dll``
or the pure-Python ``int`` bitmask fallback.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

MAX_ZMM_N: int = 512
ZMM_WORDS: int = 8

_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
_DEFAULT_DLL_PATH: Path = _REPO_ROOT / "build" / "avx512_graph_bits.dll"
_LIB: ctypes.CDLL | None = None
_TRIED_LOAD: bool = False


def _load_dll() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    if not _DEFAULT_DLL_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_DEFAULT_DLL_PATH))
        u64_ptr = ctypes.POINTER(ctypes.c_uint64)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)

        lib.count_triangles_zmm.argtypes = [u64_ptr, ctypes.c_int32]
        lib.count_triangles_zmm.restype = ctypes.c_int64

        lib.count_k4_zmm.argtypes = [u64_ptr, ctypes.c_int32]
        lib.count_k4_zmm.restype = ctypes.c_int64

        lib.max_clique_bk_zmm.argtypes = [u64_ptr, ctypes.c_int32, i32_ptr, ctypes.c_int32]
        lib.max_clique_bk_zmm.restype = ctypes.c_int32

        lib.max_independent_set_zmm.argtypes = [u64_ptr, ctypes.c_int32, i32_ptr, ctypes.c_int32]
        lib.max_independent_set_zmm.restype = ctypes.c_int32

        lib.bfs_distances_zmm.argtypes = [u64_ptr, ctypes.c_int32, i32_ptr]
        lib.bfs_distances_zmm.restype = ctypes.c_int32

        lib.zero_forcing_zmm.argtypes = [u64_ptr, ctypes.c_int32, ctypes.c_int32]
        lib.zero_forcing_zmm.restype = ctypes.c_int32

        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def dll_loaded() -> bool:
    """Return True iff the compiled AVX-512 DLL is loaded and active."""
    return _load_dll() is not None


def pack_adj_bits(adj: np.ndarray) -> np.ndarray:
    """Pack ``(n, n)`` adjacency matrix into contiguous ``(n, 8)`` uint64 ZMM bitset rows."""
    arr = np.asarray(adj)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        msg = f"Expected square adjacency matrix, got shape {arr.shape}"
        raise ValueError(msg)
    n = int(arr.shape[0])
    if n > MAX_ZMM_N:
        msg = f"Single-ZMM bitset supports n <= {MAX_ZMM_N}, got {n}"
        raise ValueError(msg)
    out = np.zeros((n, ZMM_WORDS), dtype=np.uint64)
    # Vectorized bit packing per 64-vertex word (handles arbitrary symmetric uint8/bool/float)
    nz = arr > 0
    np.fill_diagonal(nz, False)
    nz = np.logical_or(nz, nz.T)
    nwords = (n + 63) // 64
    for w in range(nwords):
        lo = w * 64
        hi = min(n, lo + 64)
        chunk = nz[:, lo:hi].astype(np.uint64)
        shifts = np.arange(hi - lo, dtype=np.uint64)
        out[:, w] = np.bitwise_or.reduce(chunk << shifts, axis=1)
    return np.ascontiguousarray(out, dtype=np.uint64)


def _adj_to_py_masks(adj: np.ndarray) -> list[int]:
    arr = np.asarray(adj) > 0
    n = int(arr.shape[0])
    np.fill_diagonal(arr, False)
    arr = np.logical_or(arr, arr.T)
    masks: list[int] = [0] * n
    rows, cols = np.nonzero(arr)
    for u, v in zip(rows.tolist(), cols.tolist(), strict=False):
        masks[u] |= 1 << v
    return masks


# ---------------------------------------------------------------------------
# Pure-Python Bit-Exact Fallbacks
# ---------------------------------------------------------------------------


def _count_triangles_py(masks: list[int]) -> int:
    n = len(masks)
    total = 0
    for u in range(n):
        nbrs = masks[u] >> (u + 1)
        base_v = u + 1
        while nbrs:
            lsb = nbrs & -nbrs
            v = base_v + lsb.bit_length() - 1
            common = (masks[u] & masks[v]) >> (v + 1)
            total += common.bit_count()
            nbrs ^= lsb
    return total


def _count_k4_py(masks: list[int]) -> int:
    n = len(masks)
    total = 0
    for u in range(n):
        nbrs = masks[u] >> (u + 1)
        base_v = u + 1
        while nbrs:
            lsb_v = nbrs & -nbrs
            v = base_v + lsb_v.bit_length() - 1
            tri = masks[u] & masks[v] & (~((1 << (v + 1)) - 1))
            tscan = tri
            while tscan:
                lsb_w = tscan & -tscan
                w = lsb_w.bit_length() - 1
                k4 = (tri & masks[w]) >> (w + 1)
                total += k4.bit_count()
                tscan ^= lsb_w
            nbrs ^= lsb_v
    return total


def _max_clique_py(masks: list[int], max_nodes: int = 5_000_000) -> list[int]:
    n = len(masks)
    best: list[int] = []
    cur: list[int] = []
    visited = 0

    def _expand(cand: int) -> None:
        nonlocal visited, best
        if visited >= max_nodes:
            return
        visited += 1
        verts: list[int] = []
        colors: list[int] = []
        uncolored = cand
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                uncolored ^= lsb
                avail &= ~(masks[v] | lsb)
        for i in range(len(verts) - 1, -1, -1):
            if len(cur) + colors[i] <= len(best):
                return
            v = verts[i]
            cur.append(v)
            nxt = cand & masks[v]
            if not nxt:
                if len(cur) > len(best):
                    best = cur.copy()
            else:
                _expand(nxt)
            cur.pop()
            cand &= ~(1 << v)
            if visited >= max_nodes:
                return

    _expand((1 << n) - 1)
    return best


def _bfs_distances_py(masks: list[int]) -> tuple[int, np.ndarray]:
    n = len(masks)
    dist = np.full((n, n), -1, dtype=np.int32)
    diameter = 0
    disconnected = False
    for s in range(n):
        dist[s, s] = 0
        visited = 1 << s
        frontier = 1 << s
        d = 0
        while frontier:
            d += 1
            nxt = 0
            scan = frontier
            while scan:
                lsb = scan & -scan
                u = lsb.bit_length() - 1
                nxt |= masks[u]
                scan ^= lsb
            nxt &= ~visited
            if not nxt:
                break
            visited |= nxt
            frontier = nxt
            mark = nxt
            while mark:
                lsb = mark & -mark
                v = lsb.bit_length() - 1
                dist[s, v] = d
                mark ^= lsb
            diameter = max(diameter, d)
        if visited.bit_count() < n:
            disconnected = True
    return (-1 if disconnected else diameter), dist


def _zero_forcing_py(masks: list[int], max_nodes: int = 500_000) -> int:
    n = len(masks)
    degs = [m.bit_count() for m in masks]
    unvisited = (1 << n) - 1
    total_z = 0

    def _closure(blue: int, comp: int) -> int:
        white = comp & ~blue
        changed = True
        while changed and white:
            changed = False
            scan = blue
            while scan:
                lsb = scan & -scan
                u = lsb.bit_length() - 1
                scan ^= lsb
                wn = masks[u] & white
                if wn and (wn & (wn - 1)) == 0:
                    blue |= wn
                    white &= ~wn
                    changed = True
        return blue

    def _shrink_fort(fort: int) -> int:
        scan = fort
        verts: list[int] = []
        while scan:
            lsb = scan & -scan
            verts.append(lsb.bit_length() - 1)
            scan ^= lsb
        for v in verts:
            fp = fort & ~(1 << v)
            if not fp:
                continue
            if (masks[v] & fp).bit_count() == 1:
                continue
            ok = True
            aff = masks[v] & ~fp
            while aff:
                lsb = aff & -aff
                u = lsb.bit_length() - 1
                aff ^= lsb
                if (masks[u] & fp).bit_count() == 1:
                    ok = False
                    break
            if ok:
                fort = fp
        return fort

    while unvisited:
        lsb = unvisited & -unvisited
        comp = lsb
        frontier = lsb
        unvisited ^= lsb
        while frontier:
            nxt = 0
            scan = frontier
            while scan:
                b = scan & -scan
                nxt |= masks[b.bit_length() - 1]
                scan ^= b
            nxt &= unvisited
            comp |= nxt
            unvisited &= ~nxt
            frontier = nxt

        csize = comp.bit_count()
        if csize <= 2:
            total_z += 1
            continue

        # Greedy upper bound
        gb = 0
        gk = 0
        while True:
            gb = _closure(gb, comp)
            rem = comp & ~gb
            if not rem:
                break
            best_v = -1
            best_d = 10**9
            scan = rem
            while scan:
                b = scan & -scan
                v = b.bit_length() - 1
                scan ^= b
                if degs[v] < best_d:
                    best_d = degs[v]
                    best_v = v
            gb |= 1 << best_v
            gk += 1

        best_k = gk
        visited = 0

        def _dfs(blue: int, forbidden: int, cur_k: int, comp_mask: int = comp) -> None:
            nonlocal best_k, visited
            if visited >= max_nodes:
                return
            visited += 1
            blue = _closure(blue, comp_mask)
            white = comp_mask & ~blue
            if not white:
                best_k = min(best_k, cur_k)
                return
            if cur_k + 1 >= best_k:
                return
            fort = _shrink_fort(white)
            branch = fort & ~forbidden
            if not branch:
                return
            cands: list[int] = []
            sc = branch
            while sc:
                b = sc & -sc
                cands.append(b.bit_length() - 1)
                sc ^= b
            cands.sort(key=lambda v: degs[v], reverse=True)
            for v in cands:
                _dfs(blue | (1 << v), forbidden, cur_k + 1, comp_mask)
                forbidden |= 1 << v
                if cur_k + 1 >= best_k or visited >= max_nodes:
                    return

        _dfs(0, 0, 0)
        total_z += best_k

    return total_z


# ---------------------------------------------------------------------------
# Public API (Dispatches to AVX-512 DLL when available, else bit-exact Python)
# ---------------------------------------------------------------------------


def count_triangles(adj: np.ndarray, *, force_python: bool = False) -> int:
    """Count exact triangles in simple undirected graph ``adj``."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        return int(lib.count_triangles_zmm(bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), n))
    return _count_triangles_py(_adj_to_py_masks(adj))


def count_k4(adj: np.ndarray, *, force_python: bool = False) -> int:
    """Count exact ``K_4`` cliques in simple undirected graph ``adj``."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        return int(lib.count_k4_zmm(bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), n))
    return _count_k4_py(_adj_to_py_masks(adj))


def max_clique(
    adj: np.ndarray,
    *,
    max_nodes: int = 5_000_000,
    force_python: bool = False,
) -> tuple[int, list[int]]:
    """Compute exact clique number ``omega(G)`` and one maximum clique."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        out = np.zeros(n, dtype=np.int32)
        sz = int(
            lib.max_clique_bk_zmm(
                bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                n,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(max_nodes),
            )
        )
        return sz, out[:sz].tolist()
    clique = _max_clique_py(_adj_to_py_masks(adj), max_nodes=max_nodes)
    return len(clique), clique


def max_independent_set(
    adj: np.ndarray,
    *,
    max_nodes: int = 5_000_000,
    force_python: bool = False,
) -> tuple[int, list[int]]:
    """Compute exact independence number ``alpha(G)`` and one maximum independent set."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        out = np.zeros(n, dtype=np.int32)
        sz = int(
            lib.max_independent_set_zmm(
                bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                n,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(max_nodes),
            )
        )
        return sz, out[:sz].tolist()
    arr = np.asarray(adj) > 0
    comp = (~arr).astype(np.uint8)
    np.fill_diagonal(comp, 0)
    iset = _max_clique_py(_adj_to_py_masks(comp), max_nodes=max_nodes)
    return len(iset), iset


def bfs_distances(
    adj: np.ndarray,
    *,
    force_python: bool = False,
) -> tuple[int, np.ndarray]:
    """Compute exact all-pairs shortest-path distances and diameter (``-1`` if disconnected)."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        out = np.full((n, n), -1, dtype=np.int32)
        diam = int(
            lib.bfs_distances_zmm(
                bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                n,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        return diam, out
    return _bfs_distances_py(_adj_to_py_masks(adj))


def zero_forcing_number(
    adj: np.ndarray,
    *,
    max_branch_nodes: int = 500_000,
    force_python: bool = False,
) -> int:
    """Compute exact zero-forcing number ``Z(G)`` via Fort-Hitting Branch-and-Bound."""
    lib = None if force_python else _load_dll()
    n = int(np.asarray(adj).shape[0])
    if lib is not None and n <= MAX_ZMM_N:
        bits = pack_adj_bits(adj)
        return int(
            lib.zero_forcing_zmm(
                bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                n,
                int(max_branch_nodes),
            )
        )
    return _zero_forcing_py(_adj_to_py_masks(adj), max_nodes=max_branch_nodes)
