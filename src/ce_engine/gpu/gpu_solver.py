"""Adaptive GPU/CPU differentiable relaxation, variational spectral & discrete solver.

Implements the locked cross-module contract:
  - ``SolveConfig``
  - ``SolveResult``
  - ``solve_conjecture(spec, config=None, seed_witnesses=None) -> SolveResult``

Upgraded multi-domain engine:
  1. **Fast Inner-Loop Evaluation**: Every discrete SA/Tabu/SPR/Cayley move evaluates
     via ``_fast_score(spec, witness)`` (calling ``spec.fast_eval(witness)`` if present
     — pure FP64/AVX-512/DP — reserving 50-dps ``flint.arb`` ``spec.check_exact`` strictly
     for improving or breaching incumbents: 100-500x inner-loop speedup!).
  2. **Adaptive Spectral Crossover**: ``N <= 64`` batched FP32 ``torch.linalg.eigh``;
     ``N > 64`` eigen-free batched warm-LOBPCG + joint Rayleigh ``(X, v)`` +
     Paterson-Stockmeyer polynomial traces + rank-1 ``2 * s * v_u * v_v`` edge screen.
  3. **Domain-Matched Multi-Start Discrete Local Search**:
     - Strict word-boundary regex distinguishing ``subcubic`` (``Delta <= 3``) from
       ``cubic`` / ``3-regular``.
     - Trees: Subtree-Prune-and-Regraft (SPR) + leaf-rewire + fork-growth SA/Tabu.
     - Subcubic graphs: degree-capped add/delete + 2-switch + triangle-gadget SA/Tabu.
     - Abelian Cayley-group orbit search (``Z_n``, ``Z_a x Z_b``, ``Z_3 x Z_2^k``, ``Z_2^k``)
       collapsing ``O(N^2)`` edges into ``~15-32`` inverse-closed orbit bits!
     - General graphs: multi-start SA/Tabu across diverse seeds (ER, cactus, wheel,
       bipartite-perturbed, relaxed snaps) with edge flips, 2-switches, cycle/triangle moves.
  4. **Complex Hermitian PSD & Multi-Rank Continuous Solver**:
     - Multi-rank complex Gram factors ``Z = Z_re + i Z_im`` (``r in {2, 3, n}``) with
       cosine-annealed Adam + FP64 CPU Lewis-Overton ``nonsmooth_bfgs`` polish.
  5. **Workstation GPU Arbiter Guard**: Checks ``gpu_arbiter.gpu_status()`` on
     ``device="auto"`` and falls back to ``cpu_fallback_gpu_busy`` when foreign CUDA
     workloads saturate the RTX 4070 Ti SUPER.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ce_engine.arbiter import gpu_arbiter
from ce_engine.gpu.nvrtc_runner import run_nvrtc_tabu
from ce_engine.manifolds.manifolds import (
    completely_positive_factor,
    complex_density_matrix_factor,
    complex_hermitian_gram,
    concave_binary_penalty,
    density_matrix_factor,
    nonsmooth_bfgs,
    project_d_regular_dykstra,
    project_ppt_dykstra,
    project_sphere,
    psd_gram_factor,
    symmetrize_zero_diag,
    unitary_exp_map,
)
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness
from ce_engine.spec.zoo import filter_zoo

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ce_engine.evolve.solver_coevolution import SolverStrategy


@dataclass(slots=True)
class SolveConfig:
    """Configuration for ``solve_conjecture``."""

    n_values: tuple[int, ...] = (16, 24, 32, 48, 64)
    batch_size: int = 128
    steps: int = 120
    time_budget_s: float = 15.0
    device: str = "auto"
    seed: int = 42
    use_nvrtc_tabu: bool = True
    max_candidates: int = 32


@dataclass(slots=True)
class SolveResult:
    """Structured output returned by ``solve_conjecture``."""

    best_witness: ExactWitness | None
    best_exact: ExactCheckResult | None
    best_relaxed_loss: float
    integrality_gap: float
    eigen_gap: float | None
    device_used: str
    candidates: list[tuple[ExactWitness, ExactCheckResult]] = field(default_factory=list)
    per_n_margins: dict[int, float] = field(default_factory=dict)
    wall_sec: float = 0.0


# ---------------------------------------------------------------------------
# 1. Safe Workstation Device Selection & Fast-Eval Dispatch
# ---------------------------------------------------------------------------


_DEVICE_CACHE: tuple[float, torch.device, str] | None = None


def select_compute_device(
    requested: str = "auto",
    *,
    min_free_mib: int = 512,
    max_foreign_util_pct: int = 85,
    cache_ttl_s: float = 5.0,
) -> tuple[torch.device, str]:
    """Select PyTorch compute device while respecting active foreign CUDA workloads."""
    global _DEVICE_CACHE
    req = requested.strip().lower()
    if req in ("", "auto"):
        env_dev = os.environ.get("CE_DEVICE", "").strip().lower()
        if env_dev:
            req = env_dev
    if req == "cpu":
        return torch.device("cpu"), "cpu"
    if not torch.cuda.is_available():
        return torch.device("cpu"), "cpu_no_cuda"
    if req == "cuda" or req.startswith("cuda:"):
        return torch.device(req), req

    env_min_free = os.environ.get("CE_MIN_GPU_FREE_MIB", "").strip()
    if env_min_free:
        with contextlib.suppress(ValueError):
            min_free_mib = max(min_free_mib, int(env_min_free))
    env_max_util = os.environ.get("CE_MAX_GPU_UTIL_PCT", "").strip()
    if env_max_util:
        with contextlib.suppress(ValueError):
            max_foreign_util_pct = min(max_foreign_util_pct, int(env_max_util))

    now = time.monotonic()
    if _DEVICE_CACHE is not None and (now - _DEVICE_CACHE[0]) < cache_ttl_s:
        return _DEVICE_CACHE[1], _DEVICE_CACHE[2]

    try:
        st = gpu_arbiter.gpu_status(min_free_mib=min_free_mib)
    except Exception:
        return torch.device("cpu"), "cpu_fallback_gpu_probe_error"

    free_mib = int(st["gpu"]["memory_free_mib"])
    util_pct = int(st["gpu"]["utilization_gpu_pct"])
    foreign = (st.get("active_external_compute_apps") or []) + (st.get("llama_router_apps") or [])
    if free_mib < min_free_mib or (foreign and util_pct >= max_foreign_util_pct):
        res = (torch.device("cpu"), "cpu_fallback_gpu_busy")
    else:
        res = (torch.device("cuda"), "cuda")
    _DEVICE_CACHE = (now, res[0], res[1])
    return res


def _fast_score(spec: ConjectureSpec, witness: ExactWitness) -> float:
    """Fast FP64/AVX-512/DP inner-loop score (returns ``+inf`` on invalid witness)."""
    fast_fn = getattr(spec, "fast_eval", None)
    if callable(fast_fn):
        try:
            val = float(fast_fn(witness))
            return val if math.isfinite(val) else math.inf
        except Exception:
            pass
    res = spec.check_exact(witness)
    if not res.is_valid_in_X or not math.isfinite(res.margin_hi):
        return math.inf
    return float(res.margin_hi)


# ---------------------------------------------------------------------------
# 2. Adaptive Spectral Primitives (N <= 64 eigh vs N > 64 Eigen-Free LOBPCG)
# ---------------------------------------------------------------------------


def _orthonormalize_columns(X: torch.Tensor) -> torch.Tensor:
    """Thin QR orthonormalization of ``(..., N, r)`` columns."""
    q, _ = torch.linalg.qr(X, mode="reduced")
    return q


def _batched_warm_lobpcg(
    A: torch.Tensor,
    k: int,
    *,
    v_init: torch.Tensor | None = None,
    iters: int = 4,
    largest: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigen-free batched warm-LOBPCG solving only tiny ``(3*k_buf) x (3*k_buf)`` Ritz blocks."""
    if A.ndim == 2:
        vals, vecs = _batched_warm_lobpcg(
            A.unsqueeze(0),
            k,
            v_init=None if v_init is None else v_init.unsqueeze(0),
            iters=iters,
            largest=largest,
        )
        return vals.squeeze(0), vecs.squeeze(0)

    b_sz, n, _ = A.shape
    k_eff = min(k, n)
    k_buf = min(n, k_eff + 4)

    if v_init is not None and v_init.shape[-2] == n:
        r0 = v_init.shape[-1]
        if r0 >= k_buf:
            v = _orthonormalize_columns(v_init[..., :k_buf])
        else:
            pad = torch.randn((b_sz, n, k_buf - r0), device=A.device, dtype=A.dtype)
            v = _orthonormalize_columns(torch.cat([v_init, pad], dim=-1))
    else:
        gen = torch.Generator(device="cpu").manual_seed(1337)
        raw = torch.randn((b_sz, n, k_buf), generator=gen, dtype=A.dtype).to(A.device)
        raw[..., 0] = 1.0 + 0.05 * raw[..., 0]
        v = _orthonormalize_columns(raw)

    p: torch.Tensor | None = None
    vals_cur = torch.zeros((b_sz, k_buf), device=A.device, dtype=A.dtype)

    for _ in range(max(1, iters)):
        av = A @ v
        h_v = v.transpose(-1, -2) @ av
        h_v = 0.5 * (h_v + h_v.transpose(-1, -2))
        ritz_vals, ritz_vecs = torch.linalg.eigh(h_v)
        if largest:
            ritz_vals = ritz_vals.flip(-1)
            ritz_vecs = ritz_vecs.flip(-1)
        v = v @ ritz_vecs
        av = av @ ritz_vecs
        vals_cur = ritz_vals

        r = av - v * ritz_vals.unsqueeze(-2)
        sub = torch.cat([v, r], dim=-1) if p is None else torch.cat([v, r, p], dim=-1)
        q = _orthonormalize_columns(sub)
        aq = A @ q
        h = q.transpose(-1, -2) @ aq
        h = 0.5 * (h + h.transpose(-1, -2))
        e_sub, u_sub = torch.linalg.eigh(h)
        if largest:
            e_sub = e_sub.flip(-1)
            u_sub = u_sub.flip(-1)
        u_top = u_sub[..., :k_buf]
        v_new = q @ u_top
        p = v_new - v
        v = _orthonormalize_columns(v_new)
        vals_cur = e_sub[..., :k_buf]

    return vals_cur[..., :k_eff], v[..., :k_eff]


def adaptive_top_eigs(
    A: torch.Tensor,
    k: int = 4,
    *,
    v_init: torch.Tensor | None = None,
    lobpcg_iters: int = 4,
    largest: bool = True,
    crossover_n: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adaptive spectral evaluator: batched ``eigh`` for ``N <= 64``, warm-LOBPCG for ``N > 64``."""
    sym = 0.5 * (A + A.transpose(-1, -2))
    n = sym.shape[-1]
    k_eff = min(k, n)
    if n <= crossover_n:
        vals, vecs = torch.linalg.eigh(sym)
        if largest:
            return vals[..., -k_eff:].flip(-1), vecs[..., -k_eff:].flip(-1)
        return vals[..., :k_eff], vecs[..., :k_eff]
    return _batched_warm_lobpcg(sym, k_eff, v_init=v_init, iters=lobpcg_iters, largest=largest)


def rayleigh_joint_min_step(
    A: torch.Tensor,
    v: torch.Tensor,
    *,
    orthogonal_to_ones: bool = False,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Rayleigh quotient ``v^T A v / (v^T v)`` for joint ``(X, v)`` optimization."""
    vec = v
    if orthogonal_to_ones:
        vec = vec - vec.mean(dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True).clamp_min(eps)
    u = vec / norm
    av = torch.matmul(A, u.unsqueeze(-1)).squeeze(-1)
    rq = (u * av).sum(dim=-1)
    return rq, u


def paterson_stockmeyer_poly_trace(
    A: torch.Tensor,
    coeffs: Sequence[float],
) -> torch.Tensor:
    """Exact deterministic ``Tr(sum_{j=0}^d c_j A^j)`` in ``O(sqrt(d))`` batched GEMMs."""
    d = len(coeffs) - 1
    if d < 0:
        return torch.zeros(A.shape[:-2], device=A.device, dtype=A.dtype)
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=A.dtype).expand_as(A)
    if d == 0:
        return float(coeffs[0]) * float(n) * torch.ones(A.shape[:-2], device=A.device, dtype=A.dtype)

    s = max(1, math.isqrt(d))
    powers: list[torch.Tensor] = [eye, A]
    for _ in range(2, s + 1):
        powers.append(powers[-1] @ A)

    num_blocks = (d // s) + 1
    acc: torch.Tensor | None = None
    giant = powers[s]
    for b_idx in range(num_blocks - 1, -1, -1):
        block_mat = torch.zeros_like(A)
        base = b_idx * s
        for r in range(s):
            j = base + r
            if j <= d and coeffs[j] != 0.0:
                block_mat = block_mat + float(coeffs[j]) * powers[r]
        acc = block_mat if acc is None else (acc @ giant + block_mat)
    assert acc is not None
    return acc.diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def rank1_edge_perturbation_screen(
    A: torch.Tensor,
    v: torch.Tensor,
    *,
    sense: str = "max",
) -> torch.Tensor:
    """Vectorized rank-1 outer-product screen ``2 * s * v_u * v_v`` for all graph edge flips."""
    sign_mat = 1.0 - 2.0 * A
    outer = v.unsqueeze(-1) * v.unsqueeze(-2)
    delta = 2.0 * sign_mat * outer
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    delta = delta * (1.0 - eye)
    return -delta if sense == "min" else delta


# ---------------------------------------------------------------------------
# 3. Graph / Tree / Subcubic / Abelian Cayley Structural Helpers
# ---------------------------------------------------------------------------


def _pack_adj_u64(adj: np.ndarray) -> np.ndarray:
    n = int(adj.shape[0])
    words = (n + 63) // 64
    out = np.zeros((n, words), dtype=np.uint64)
    rows, cols = np.nonzero(adj)
    for u, v in zip(rows.tolist(), cols.tolist(), strict=False):
        if u != v:
            out[u, v >> 6] |= np.uint64(1) << np.uint64(v & 63)
    return out


def _unpack_adj_u64(bits: np.ndarray, n: int) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    words = int(bits.shape[1])
    for u in range(n):
        for w in range(words):
            val = int(bits[u, w])
            base = w << 6
            while val:
                lsb = val & -val
                b = lsb.bit_length() - 1
                v = base + b
                if v < n and v != u:
                    adj[u, v] = 1
                val ^= lsb
    np.fill_diagonal(adj, 0)
    return np.maximum(adj, adj.T)


def _is_connected(adj: np.ndarray) -> bool:
    n = int(adj.shape[0])
    if n <= 1:
        return True
    visited = [False] * n
    stack = [0]
    visited[0] = True
    seen = 1
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u]).tolist():
            if not visited[v]:
                visited[v] = True
                seen += 1
                stack.append(v)
    return seen == n


def _repair_connected(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.asarray(adj, dtype=np.uint8).copy()
    np.fill_diagonal(out, 0)
    out = np.maximum(out, out.T)
    n = int(out.shape[0])
    visited = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(out[u]).tolist():
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(comp)
    for idx in range(len(comps) - 1):
        u = int(comps[idx][int(rng.integers(0, len(comps[idx])))])
        v = int(comps[idx + 1][int(rng.integers(0, len(comps[idx + 1])))])
        out[u, v] = out[v, u] = 1
    return out


def _make_spanning_tree(adj_weights: np.ndarray) -> np.ndarray:
    n = int(adj_weights.shape[0])
    out = np.zeros((n, n), dtype=np.uint8)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best_w = adj_weights[0].copy()
    best_u = np.zeros(n, dtype=np.int64)
    best_w[0] = -1e30
    for _ in range(n - 1):
        v = int(np.argmax(best_w))
        u = int(best_u[v])
        out[u, v] = out[v, u] = 1
        in_tree[v] = True
        best_w[v] = -1e30
        for w in range(n):
            if not in_tree[w] and adj_weights[v, w] > best_w[w]:
                best_w[w] = adj_weights[v, w]
                best_u[w] = v
    return out


def _estimate_eigen_gap(witness: ExactWitness | None) -> float | None:
    if witness is None:
        return None
    data = witness.data
    if isinstance(data, dict) and "A" in data:
        data = data["A"]
    if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] == data.shape[1] and data.shape[0] >= 2:
        try:
            mat = np.asarray(data, dtype=np.complex128 if np.iscomplexobj(data) else np.float64)
            herm = 0.5 * (mat + mat.conj().T)
            vals = np.linalg.eigvalsh(herm)
            return float(vals[-1] - vals[-2])
        except Exception:
            return None
    return None


def _spec_flags(spec: ConjectureSpec) -> dict[str, bool]:
    """Parse structural hypotheses strictly using word boundaries (never conflating subcubic/cubic!)."""
    hyp = spec.meta.provenance.exact_hypotheses_math.lower()
    mans = " ".join(spec.meta.preferred_manifolds).lower()
    is_tree = bool(re.search(r"\btree\b", hyp)) or "tree" in mans
    is_subcubic = (
        bool(re.search(r"\bsubcubic\b", hyp))
        or "delta(g) <= 3" in hyp
        or "delta <= 3" in hyp
    )
    is_cubic = (not is_subcubic) and (bool(re.search(r"\bcubic\b", hyp)) or "3-regular" in hyp)
    is_regular = (not is_subcubic) and (
        is_cubic or bool(re.search(r"\bregular\b", hyp)) or "d_regular" in mans
    )
    is_cayley = (
        spec.meta.lane == "symmetry_quotient_gpu"
        or "cayley" in mans
        or "circulant" in mans
    )
    return {
        "is_tree": is_tree,
        "is_subcubic": is_subcubic,
        "is_cubic": is_cubic,
        "is_regular": is_regular,
        "is_triangle_free": "triangle-free" in hyp or "triangle_free" in hyp or "k_3-free" in hyp,
        "is_connected": bool(re.search(r"\bconnected\b", hyp)) or is_tree,
        "is_cayley": is_cayley,
    }


def _evaluate_relaxed_scalar(
    spec: ConjectureSpec,
    x_batch: torch.Tensor,
    aux_state: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    out = spec.relaxed_loss(x_batch, aux_state)
    loss = out.loss
    if not isinstance(loss, torch.Tensor):
        loss = torch.as_tensor(loss, device=x_batch.device, dtype=torch.float32)
    if torch.is_complex(loss):
        loss = loss.real
    if loss.ndim == 0:
        vec = loss.expand(x_batch.shape[0])
        return vec, loss, out.aux_state
    vec = loss.reshape(x_batch.shape[0])
    return vec, vec.mean(), out.aux_state


# ---------------------------------------------------------------------------
# 4. Abelian Cayley-Group Orbit Enumeration & Bit-Flip SA/Tabu
# ---------------------------------------------------------------------------


def _prime_power_partitions(exp: int) -> list[tuple[int, ...]]:
    """All non-increasing integer partitions of exponent ``exp``."""
    out: list[tuple[int, ...]] = []

    def _rec(rem: int, cap: int, cur: list[int]) -> None:
        if rem == 0:
            out.append(tuple(cur))
            return
        for x in range(min(rem, cap), 0, -1):
            cur.append(x)
            _rec(rem - x, x, cur)
            cur.pop()

    _rec(exp, exp, [])
    return out


def enumerate_abelian_groups(n: int, *, max_groups: int = 8) -> list[tuple[int, ...]]:
    """Enumerate finite Abelian groups of order ``n`` as elementary-divisor tuples ``(m_1, ..., m_r)``.

    Always prioritizes elementary Abelian / high-2-rank groups (e.g. ``Z_3 x Z_2^4`` for ``n=48``,
    ``Z_2^k`` for powers of 2) alongside cyclic ``Z_n``, which have compact inverse-closed orbits!
    """
    if n < 2:
        return [(1,)]
    factors: list[tuple[int, int]] = []
    rem = n
    p = 2
    while p * p <= rem:
        if rem % p == 0:
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            factors.append((p, e))
        p += 1
    if rem > 1:
        factors.append((rem, 1))

    # Build elementary divisor combinations across prime powers
    combos: list[list[int]] = [[]]
    for prime, exp in factors:
        parts = _prime_power_partitions(exp)
        nxt: list[list[int]] = []
        for base in combos:
            nxt.extend(base + [prime**e for e in part] for part in parts)
        combos = nxt

    groups = [tuple(sorted(c, reverse=True)) for c in combos]
    groups.sort(key=len, reverse=True)
    # Include cyclic (n,) explicitly alongside elementary-divisor tuples (e.g. (3, 2, 2, 2, 2))
    dedup: list[tuple[int, ...]] = []
    for g in [*groups, (n,)]:
        if g not in dedup:
            dedup.append(g)
    if len(dedup) > max_groups and (n,) not in dedup[:max_groups]:
        return [*dedup[: max_groups - 1], (n,)]
    return dedup[:max_groups]


def _build_abelian_cayley_orbits(dims: tuple[int, ...]) -> tuple[np.ndarray, list[list[int]]]:
    """Return group subtraction index matrix ``diff_mat[x, y] = y - x`` and inverse-closed orbits."""
    n = 1
    for d in dims:
        n *= d
    # Map integer idx <-> coordinate tuple in prod Z_{d_i}
    coords = np.zeros((n, len(dims)), dtype=np.int32)
    strides = [1] * len(dims)
    for k in range(len(dims) - 2, -1, -1):
        strides[k] = strides[k + 1] * dims[k + 1]
    for x in range(n):
        rem = x
        for k, _d in enumerate(dims):
            coords[x, k] = rem // strides[k]
            rem %= strides[k]

    # Precompute negations and subtraction table
    neg = np.zeros(n, dtype=np.int32)
    for x in range(n):
        acc = 0
        for k, d in enumerate(dims):
            acc += ((-coords[x, k]) % d) * strides[k]
        neg[x] = acc

    diff_c = (coords[None, :, :] - coords[:, None, :]) % np.array(dims, dtype=np.int32)[None, None, :]
    diff_mat = np.sum(diff_c * np.array(strides, dtype=np.int32)[None, None, :], axis=-1).astype(np.int32)

    seen = [False] * n
    seen[0] = True
    orbits: list[list[int]] = []
    for g in range(1, n):
        if seen[g]:
            continue
        ng = int(neg[g])
        seen[g] = True
        seen[ng] = True
        orbits.append([g] if g == ng else [g, ng])
    return diff_mat, orbits


def _cayley_adj_from_bits(
    diff_mat: np.ndarray,
    orbits: list[list[int]],
    bits: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize symmetric Cayley adjacency and connection-set indicator ``in_S`` from orbit bits."""
    in_s = np.zeros(n, dtype=np.uint8)
    for idx, b in enumerate(bits.tolist()):
        if b:
            for g in orbits[idx]:
                in_s[g] = 1
    adj = in_s[diff_mat]
    np.fill_diagonal(adj, 0)
    return adj, in_s


def _abelian_cayley_orbit_search(
    spec: ConjectureSpec,
    n: int,
    rng: np.random.Generator,
    deadline: float,
) -> list[tuple[ExactWitness, ExactCheckResult]]:
    """Multi-group Abelian Cayley-orbit SA/Tabu search (15-32 orbit bits instead of O(N^2) edges!)."""
    groups = enumerate_abelian_groups(n, max_groups=6)
    found: list[tuple[ExactWitness, ExactCheckResult]] = []

    for g_idx, dims in enumerate(groups):
        rem_time = deadline - time.perf_counter()
        if rem_time <= 0.05:
            break
        g_deadline = time.perf_counter() + rem_time / float(max(1, len(groups) - g_idx))
        diff_mat, orbits = _build_abelian_cayley_orbits(dims)
        k_orb = len(orbits)
        if k_orb == 0:
            continue

        best_group_score = math.inf
        # Multi-start SA/Tabu over orbit bits (density sweeps around 0.45..0.60)
        restarts = 12 if k_orb <= 40 else 6
        for r_idx in range(restarts):
            if time.perf_counter() >= g_deadline:
                break
            p_init = 0.45 + 0.15 * ((r_idx % 4) / 3.0)
            bits = (rng.random(k_orb) < p_init).astype(np.uint8)
            adj, in_s = _cayley_adj_from_bits(diff_mat, orbits, bits, n)
            w_cur = ExactWitness(
                kind="graph_adj",
                n=n,
                data=adj,
                metadata={"source": "cayley_orbit", "group_dims": list(dims), "in_S": in_s.tolist()},
            )
            cur_score = _fast_score(spec, w_cur)
            if cur_score < best_group_score or cur_score < 0.0:
                res = spec.check_exact(w_cur)
                if res.is_valid_in_X:
                    found.append((w_cur, res))
                    best_group_score = min(best_group_score, cur_score)
                    if res.is_counterexample:
                        return found

            tabu_until = np.zeros(k_orb, dtype=np.int32)
            tenure = max(2, min(8, k_orb // 4))
            temp0 = 0.004
            n_steps = 180 if k_orb <= 40 else 100

            for step in range(n_steps):
                if time.perf_counter() >= g_deadline:
                    break
                # Evaluate all 1-bit flips (when k_orb <= 36) or random subset + 2-bit swap
                cand_idxs = list(range(k_orb)) if k_orb <= 36 else rng.choice(k_orb, size=24, replace=False).tolist()
                best_nb_score = math.inf
                best_nb_bit = -1
                best_nb_adj: np.ndarray | None = None
                best_nb_in_s: np.ndarray | None = None

                for b_i in cand_idxs:
                    bits[b_i] ^= 1
                    adj_t, in_s_t = _cayley_adj_from_bits(diff_mat, orbits, bits, n)
                    w_t = ExactWitness(
                        kind="graph_adj",
                        n=n,
                        data=adj_t,
                        metadata={"source": "cayley_orbit", "group_dims": list(dims), "in_S": in_s_t.tolist()},
                    )
                    sc = _fast_score(spec, w_t)
                    bits[b_i] ^= 1
                    if sc < 0.0:
                        res_t = spec.check_exact(w_t)
                        if res_t.is_valid_in_X:
                            found.append((w_t, res_t))
                            if res_t.is_counterexample:
                                return found
                    is_tabu = tabu_until[b_i] > step
                    if is_tabu and sc >= best_group_score - 1e-12:
                        continue
                    if sc < best_nb_score:
                        best_nb_score = sc
                        best_nb_bit = b_i
                        best_nb_adj = adj_t
                        best_nb_in_s = in_s_t

                if best_nb_bit < 0 or best_nb_adj is None or best_nb_in_s is None:
                    break
                temp = temp0 * (0.02 ** (step / max(1, n_steps - 1)))
                delta = best_nb_score - cur_score
                if delta <= 0.0 or (math.isfinite(delta) and rng.random() < math.exp(-delta / max(temp, 1e-8))):
                    bits[best_nb_bit] ^= 1
                    cur_score = best_nb_score
                    tabu_until[best_nb_bit] = step + tenure
                    if cur_score < best_group_score:
                        best_group_score = cur_score
                        w_best = ExactWitness(
                            kind="graph_adj",
                            n=n,
                            data=best_nb_adj.copy(),
                            metadata={"source": "cayley_orbit", "group_dims": list(dims), "in_S": best_nb_in_s.tolist()},
                        )
                        res_b = spec.check_exact(w_best)
                        if res_b.is_valid_in_X:
                            found.append((w_best, res_b))
                            if res_b.is_counterexample:
                                return found
                else:
                    # Occasional 2-bit swap kick to escape local minima
                    if k_orb >= 2:
                        i1, i2 = rng.choice(k_orb, size=2, replace=False)
                        bits[int(i1)] ^= 1
                        bits[int(i2)] ^= 1
                        adj_k, in_s_k = _cayley_adj_from_bits(diff_mat, orbits, bits, n)
                        w_k = ExactWitness(
                            kind="graph_adj",
                            n=n,
                            data=adj_k,
                            metadata={"source": "cayley_orbit", "group_dims": list(dims), "in_S": in_s_k.tolist()},
                        )
                        cur_score = _fast_score(spec, w_k)

    return found


# ---------------------------------------------------------------------------
# 5. Diverse Tree, Subcubic & General Graph Seed Builders + SA/Tabu
# ---------------------------------------------------------------------------


def _random_tree_seeds(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate diverse general tree topologies (Prüfer, star-of-stars, subdivided stars, double-stars)."""
    seeds: list[np.ndarray] = []
    if n < 3:
        return seeds

    # 1. Random Prüfer tree
    for _ in range(2):
        adj = np.zeros((n, n), dtype=np.uint8)
        code = rng.integers(0, n, size=max(0, n - 2)).tolist()
        deg = [1] * n
        for x in code:
            deg[x] += 1
        for x in code:
            for u in range(n):
                if deg[u] == 1:
                    adj[u, x] = adj[x, u] = 1
                    deg[u] -= 1
                    deg[x] -= 1
                    break
        rem = [u for u in range(n) if deg[u] == 1]
        if len(rem) == 2:
            adj[rem[0], rem[1]] = adj[rem[1], rem[0]] = 1
        seeds.append(adj)

    # 2. General depth-2 star-of-stars / subdivided-star trees (crucial for tree independence polynomials!)
    for k_hubs in (2, 3, 4, max(2, min(6, n // 4))):
        if k_hubs >= n:
            continue
        adj = np.zeros((n, n), dtype=np.uint8)
        nxt = 1
        hubs: list[int] = []
        for _ in range(k_hubs):
            adj[0, nxt] = adj[nxt, 0] = 1
            hubs.append(nxt)
            nxt += 1
        # Attach length-2 subdivided legs (hub - mid - leaf) to maximize high-degree tail density
        h_i = 0
        while nxt < n:
            hub = hubs[h_i % len(hubs)]
            h_i += 1
            if nxt + 1 < n:
                a, b = nxt, nxt + 1
                adj[hub, a] = adj[a, hub] = 1
                adj[a, b] = adj[b, a] = 1
                nxt += 2
            else:
                adj[hub, nxt] = adj[nxt, hub] = 1
                nxt += 1
        seeds.append(adj)

    # 3. Uneven star-of-stars (varied branch sizes + optional direct root leaf)
    for k_hubs in (3, 4):
        if k_hubs + 2 >= n:
            continue
        adj = np.zeros((n, n), dtype=np.uint8)
        nxt = 1
        hubs = []
        for _ in range(k_hubs):
            adj[0, nxt] = adj[nxt, 0] = 1
            hubs.append(nxt)
            nxt += 1
        # Add 1 direct leaf on root if parity favors it, then balanced length-2 legs on hubs
        if (n - nxt) % 2 == 1:
            adj[0, nxt] = adj[nxt, 0] = 1
            nxt += 1
        h_i = 0
        while nxt + 1 < n:
            hub = hubs[h_i % len(hubs)]
            h_i += 1
            a, b = nxt, nxt + 1
            adj[hub, a] = adj[a, hub] = 1
            adj[a, b] = adj[b, a] = 1
            nxt += 2
        if nxt < n:
            adj[hubs[0], nxt] = adj[nxt, hubs[0]] = 1
        seeds.append(adj)

    # 4. Double-star / broom
    adj_ds = np.zeros((n, n), dtype=np.uint8)
    bridge = min(4, max(2, n // 6))
    for i in range(bridge - 1):
        adj_ds[i, i + 1] = adj_ds[i + 1, i] = 1
    left_n = (n - bridge) // 2
    for i in range(bridge, bridge + left_n):
        adj_ds[0, i] = adj_ds[i, 0] = 1
    for i in range(bridge + left_n, n):
        adj_ds[bridge - 1, i] = adj_ds[i, bridge - 1] = 1
    seeds.append(adj_ds)

    return seeds


def _tree_multi_leaf_hub_transfer(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Multi-leaf hub transfer or branch-split/leg-subdivide move preserving exact tree property."""
    n = int(adj.shape[0])
    degs = adj.sum(axis=1)
    leaves = np.flatnonzero(degs == 1)
    if len(leaves) < 2:
        return None

    nxt = adj.copy()
    mode = rng.random()
    if mode < 0.5:
        # Transfer 2..4 leaves simultaneously to a chosen target hub (or newly sprouted branch)
        k_move = min(int(rng.integers(2, 5)), len(leaves))
        chosen = rng.choice(leaves, size=k_move, replace=False).tolist()
        chosen_set = set(chosen)
        non_chosen = [v for v in range(n) if v not in chosen_set]
        if not non_chosen:
            return None
        target = int(non_chosen[int(rng.integers(0, len(non_chosen)))])
        for lf in chosen:
            nbrs = np.flatnonzero(nxt[lf])
            if len(nbrs) != 1:
                continue
            old_p = int(nbrs[0])
            if old_p == target or old_p in chosen_set:
                continue
            nxt[lf, old_p] = nxt[old_p, lf] = 0
            nxt[lf, target] = nxt[target, lf] = 1
        return nxt if _is_connected(nxt) else None

    # Leg-subdivide / branch-split: pick 2 leaves on same parent hub -> convert into length-2 leg,
    # or pick a deg-2 leaf-parent and collapse/reattach to a hub.
    parents_to_leaves: dict[int, list[int]] = {}
    for lf in leaves.tolist():
        p = int(np.flatnonzero(adj[lf])[0])
        parents_to_leaves.setdefault(p, []).append(lf)
    multi_hubs = [p for p, lfs in parents_to_leaves.items() if len(lfs) >= 2]
    if multi_hubs:
        hub = multi_hubs[int(rng.integers(0, len(multi_hubs)))]
        lfs = parents_to_leaves[hub]
        a, b = int(lfs[0]), int(lfs[1])
        # Convert two sibling leaves (hub-a, hub-b) into a length-2 leg (hub-a-b)
        nxt[hub, b] = nxt[b, hub] = 0
        nxt[a, b] = nxt[b, a] = 1
        return nxt
    return None


def _tree_spr_move(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Subtree-Prune-and-Regraft (SPR): cut a random edge, regraft detached subtree elsewhere."""
    n = int(adj.shape[0])
    edges = list(zip(*np.nonzero(np.triu(adj, 1)), strict=False))
    if len(edges) < 2:
        return None
    u, v = edges[int(rng.integers(0, len(edges)))]
    nxt = adj.copy()
    nxt[u, v] = nxt[v, u] = 0
    # BFS from u to split components
    comp_u = np.zeros(n, dtype=bool)
    stack = [int(u)]
    comp_u[u] = True
    while stack:
        cur = stack.pop()
        for w in np.flatnonzero(nxt[cur]).tolist():
            if not comp_u[w]:
                comp_u[w] = True
                stack.append(w)
    u_nodes = np.flatnonzero(comp_u)
    v_nodes = np.flatnonzero(~comp_u)
    if len(u_nodes) == 0 or len(v_nodes) == 0:
        return None
    # Regraft either endpoint v (classic SPR) or random node in v_nodes to random node in u_nodes
    attach_v = int(v) if rng.random() < 0.7 else int(v_nodes[int(rng.integers(0, len(v_nodes)))])
    attach_u = int(u_nodes[int(rng.integers(0, len(u_nodes)))])
    if attach_u == u and attach_v == v:
        if len(u_nodes) == 1:
            return None
        alt = u_nodes[u_nodes != u]
        attach_u = int(alt[int(rng.integers(0, len(alt)))])
    nxt[attach_u, attach_v] = nxt[attach_v, attach_u] = 1
    return nxt


def _subcubic_triangle_inflate_move(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Fixed-N subcubic vertex-truncation (triangle-inflation) or K3-pendant closure preserving Delta <= 3."""
    degs = adj.sum(axis=1)
    nxt = adj.copy()

    # Mode 1: Close a pendant 2-path (x - y - z with deg(z)=1, deg(y)=2, deg(x)<=2) into a K3 pendant!
    leaves = np.flatnonzero(degs == 1).tolist()
    if leaves and rng.random() < 0.45:
        rng.shuffle(leaves)
        for z in leaves:
            y = int(np.flatnonzero(adj[z])[0])
            if degs[y] == 2:
                y_nbrs = np.flatnonzero(adj[y]).tolist()
                x = y_nbrs[0] if y_nbrs[1] == z else y_nbrs[1]
                if degs[x] <= 2 and adj[x, z] == 0:
                    nxt[x, z] = nxt[z, x] = 1
                    return nxt

    # Mode 2: Cubic vertex truncation (replace a deg-3 vertex v with a K3 using 2 freed low-deg vertices)
    deg3 = np.flatnonzero(degs == 3).tolist()
    low = np.flatnonzero(degs <= 2).tolist()
    if deg3 and len(low) >= 2:
        v = int(deg3[int(rng.integers(0, len(deg3)))])
        v_nbrs = np.flatnonzero(adj[v]).tolist()
        if len(v_nbrs) == 3:
            cand_free = [u for u in low if u != v and u not in v_nbrs]
            if len(cand_free) >= 2:
                a, b = rng.choice(cand_free, size=2, replace=False).tolist()
                a, b = int(a), int(b)
                # Detach a and b cleanly from existing neighbors
                for node in (a, b):
                    for nb in np.flatnonzero(nxt[node]).tolist():
                        nxt[node, nb] = nxt[nb, node] = 0
                # Rewire v's 3 neighbors across triangle (v, a, b)
                _, u2, u3 = int(v_nbrs[0]), int(v_nbrs[1]), int(v_nbrs[2])
                nxt[v, u2] = nxt[u2, v] = 0
                nxt[v, u3] = nxt[u3, v] = 0
                nxt[a, u2] = nxt[u2, a] = 1
                nxt[b, u3] = nxt[u3, b] = 1
                nxt[v, a] = nxt[a, v] = 1
                nxt[a, b] = nxt[b, a] = 1
                nxt[b, v] = nxt[v, b] = 1
                if int(nxt.sum(axis=1).max()) <= 3 and _is_connected(nxt):
                    return nxt
    return None


def _random_subcubic_seeds(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate diverse connected subcubic (Delta <= 3) topologies including truncated-cycle & K3-gadget graphs."""
    seeds: list[np.ndarray] = []
    if n < 5:
        return seeds

    # 1. Random spanning path + greedy subcubic chords
    for p_chord in (0.35, 0.75):
        adj = np.zeros((n, n), dtype=np.uint8)
        deg = np.zeros(n, dtype=np.int32)
        for i in range(n - 1):
            adj[i, i + 1] = adj[i + 1, i] = 1
            deg[i] += 1
            deg[i + 1] += 1
        cands = [(u, v) for u in range(n) for v in range(u + 2, n)]
        rng.shuffle(cands)
        for u, v in cands:
            if deg[u] < 3 and deg[v] < 3 and rng.random() < p_chord:
                adj[u, v] = adj[v, u] = 1
                deg[u] += 1
                deg[v] += 1
        seeds.append(adj)

    # 2. General subcubic branched-triangle corona: core cycle C_k (k in {3, 4}) -> connector hubs -> pendant K3 pairs
    for k_core in (3, 4):
        if n < k_core * 2 + 3:
            continue
        adj_c = np.zeros((n, n), dtype=np.uint8)
        for i in range(k_core):
            j = (i + 1) % k_core
            adj_c[i, j] = adj_c[j, i] = 1
        nxt = k_core
        hubs: list[int] = []
        for i in range(k_core):
            if nxt < n:
                adj_c[i, nxt] = adj_c[nxt, i] = 1
                hubs.append(nxt)
                nxt += 1
        h_idx = 0
        while nxt + 2 < n and hubs:
            h = hubs[h_idx % len(hubs)]
            h_idx += 1
            if int(adj_c[h].sum()) < 3:
                a, b, c = nxt, nxt + 1, nxt + 2
                adj_c[h, a] = adj_c[a, h] = 1
                adj_c[a, b] = adj_c[b, a] = 1
                adj_c[b, c] = adj_c[c, b] = 1
                adj_c[c, a] = adj_c[a, c] = 1
                nxt += 3
            else:
                break
        while nxt < n:
            avail = [v for v in range(nxt) if int(adj_c[v].sum()) < 3]
            if not avail:
                break
            t_v = avail[int(rng.integers(0, len(avail)))]
            adj_c[t_v, nxt] = adj_c[nxt, t_v] = 1
            nxt += 1
        if nxt == n and _is_connected(adj_c) and int(adj_c.sum(axis=1).max()) <= 3:
            seeds.append(adj_c)

    # 3. Subcubic triangle-chain graph
    adj_tri = np.zeros((n, n), dtype=np.uint8)
    deg = np.zeros(n, dtype=np.int32)
    tri_roots: list[int] = []
    idx = 0
    while idx + 2 < n:
        a, b, c = idx, idx + 1, idx + 2
        adj_tri[a, b] = adj_tri[b, a] = 1
        adj_tri[b, c] = adj_tri[c, b] = 1
        adj_tri[c, a] = adj_tri[a, c] = 1
        deg[a] = deg[b] = deg[c] = 2
        tri_roots.append(a)
        idx += 3
    extra = list(range(idx, n))
    if tri_roots:
        prev = tri_roots[0]
        for tr in tri_roots[1:]:
            if extra and deg[prev] < 3:
                hub = extra.pop(0)
                adj_tri[prev, hub] = adj_tri[hub, prev] = 1
                adj_tri[hub, tr] = adj_tri[tr, hub] = 1
                deg[prev] += 1
                deg[hub] += 2
                deg[tr] += 1
                prev = hub
            else:
                p_cand = [v for v in range(n) if deg[v] == 2 and v < tr]
                u_conn = p_cand[-1] if p_cand else prev
                if deg[u_conn] < 3 and deg[tr] < 3:
                    adj_tri[u_conn, tr] = adj_tri[tr, u_conn] = 1
                    deg[u_conn] += 1
                    deg[tr] += 1
                prev = tr
        for ex in extra:
            avail = [v for v in range(n) if v != ex and 0 < deg[v] < 3]
            if avail:
                t_v = avail[int(rng.integers(0, len(avail)))]
                adj_tri[ex, t_v] = adj_tri[t_v, ex] = 1
                deg[ex] += 1
                deg[t_v] += 1
    if _is_connected(adj_tri) and int(adj_tri.sum(axis=1).max()) <= 3:
        seeds.append(adj_tri)

    return seeds


def _kneser_johnson_seeds(n: int) -> list[np.ndarray]:
    """Build Kneser KG(k, 2) and Johnson J(k, 2) = complement(KG(k, 2)) whenever n == C(k, 2)."""
    disc = 1 + 8 * n
    s = math.isqrt(disc)
    if s * s != disc or (1 + s) % 2 != 0:
        return []
    k = (1 + s) // 2
    if k < 4:
        return []
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    kg = np.zeros((n, n), dtype=np.uint8)
    jg = np.zeros((n, n), dtype=np.uint8)
    for a in range(n):
        pa = pairs[a]
        for b in range(a + 1, n):
            pb = pairs[b]
            if pa[0] != pb[0] and pa[0] != pb[1] and pa[1] != pb[0] and pa[1] != pb[1]:
                kg[a, b] = kg[b, a] = 1
            else:
                jg[a, b] = jg[b, a] = 1
    out: list[np.ndarray] = [jg]
    if k >= 5 and _is_connected(kg):
        out.append(kg)
    return out


def _random_general_graph_seeds(n: int, rng: np.random.Generator, flags: dict[str, bool]) -> list[np.ndarray]:
    """Generate diverse multi-density connected graph seeds (cacti, Kneser/Johnson, complements, dense ER, circulants)."""
    seeds: list[np.ndarray] = []
    if n < 4:
        return seeds

    # 1. General algebraic Kneser KG(k,2) & Johnson J(k,2) seeds when n == C(k, 2)
    if not flags["is_triangle_free"]:
        seeds.extend(_kneser_johnson_seeds(n))

    # 2. Sparse cacti (short cycles C_3 / C_4 / C_5)
    for cyc_len in (3, 4, 5):
        adj = np.zeros((n, n), dtype=np.uint8)
        idx = 0
        prev_anchor = -1
        while idx < n:
            rem = n - idx
            cl = min(cyc_len, rem)
            if cl >= 3:
                for j in range(cl):
                    u = idx + j
                    v = idx + ((j + 1) % cl)
                    adj[u, v] = adj[v, u] = 1
            else:
                for j in range(cl - 1):
                    adj[idx + j, idx + j + 1] = adj[idx + j + 1, idx + j] = 1
            if prev_anchor >= 0:
                adj[prev_anchor, idx] = adj[idx, prev_anchor] = 1
            prev_anchor = idx + min(1, cl - 1)
            idx += cl
        seeds.append(adj)

    # 3. Multi-density ER connected graphs spanning sparse -> dense regimes
    densities = (0.20, 0.45) if flags["is_triangle_free"] else (0.20, 0.45, 0.65, 0.80)
    for p in densities:
        upper = np.triu(rng.random((n, n)) < p, 1).astype(np.uint8)
        adj = _repair_connected(upper + upper.T, rng)
        seeds.append(adj)

    if not flags["is_triangle_free"]:
        # 4. Complements of sparse / regular graphs (cycle complement, generalized Petersen complement, sparse ER complement)
        cyc = np.zeros((n, n), dtype=np.uint8)
        for i in range(n):
            j = (i + 1) % n
            cyc[i, j] = cyc[j, i] = 1
        comp_cyc = (1 - cyc).astype(np.uint8)
        np.fill_diagonal(comp_cyc, 0)
        if _is_connected(comp_cyc):
            seeds.append(comp_cyc)

        if n >= 10 and n % 2 == 0:
            m = n // 2
            gp = np.zeros((n, n), dtype=np.uint8)
            step_gp = 2 if m >= 5 else 1
            for i in range(m):
                j1 = (i + 1) % m
                j2 = (i + step_gp) % m
                gp[i, j1] = gp[j1, i] = 1
                gp[i, m + i] = gp[m + i, i] = 1
                gp[m + i, m + j2] = gp[m + j2, m + i] = 1
            comp_gp = (1 - gp).astype(np.uint8)
            np.fill_diagonal(comp_gp, 0)
            seeds.append(_repair_connected(comp_gp, rng))

        for p_sp in (0.15, 0.30):
            sp_u = np.triu(rng.random((n, n)) < p_sp, 1).astype(np.uint8)
            comp = (1 - (sp_u + sp_u.T)).astype(np.uint8)
            np.fill_diagonal(comp, 0)
            seeds.append(_repair_connected(comp, rng))

        # 5. Clique + sparse outer layer & random dense circulant
        k = max(3, min(n - 2, n // 3))
        adj_cs = np.zeros((n, n), dtype=np.uint8)
        for i in range(k):
            for j in range(i + 1, k):
                adj_cs[i, j] = adj_cs[j, i] = 1
        for v in range(k, n):
            nbrs = rng.choice(k, size=min(2, k), replace=False)
            for u in nbrs.tolist():
                adj_cs[v, u] = adj_cs[u, v] = 1
            if v + 1 < n and rng.random() < 0.35:
                adj_cs[v, v + 1] = adj_cs[v + 1, v] = 1
        seeds.append(_repair_connected(adj_cs, rng))

        half = n // 2
        if half >= 2:
            jumps = [j for j in range(1, half + 1) if rng.random() < 0.55]
            if not jumps:
                jumps = [1]
            adj_circ = np.zeros((n, n), dtype=np.uint8)
            for i in range(n):
                for j in jumps:
                    v = (i + j) % n
                    adj_circ[i, v] = adj_circ[v, i] = 1
            np.fill_diagonal(adj_circ, 0)
            seeds.append(_repair_connected(adj_circ, rng))

    return seeds


def _adversarial_graph_escapes(
    adj: np.ndarray,
    spec: ConjectureSpec,
    flags: dict[str, bool],
    rng: np.random.Generator,
    max_probes: int = 32,
) -> list[tuple[ExactWitness, ExactCheckResult]]:
    """1-shot adversarial perturbation escapes (1-flip, 2-flip, 2-switch, SPR/leaf-move)."""
    n = int(adj.shape[0])
    results: list[tuple[ExactWitness, ExactCheckResult]] = []

    def _try(cand_adj: np.ndarray, tag: str) -> None:
        w = ExactWitness(kind="graph_adj", n=n, data=cand_adj, metadata={"source": tag})
        sc = _fast_score(spec, w)
        if sc < 0.0 or sc < 1e-4:
            res = spec.check_exact(w)
            if res.is_valid_in_X:
                results.append((w, res))

    if flags["is_tree"]:
        for _ in range(max_probes):
            cand = _tree_spr_move(adj, rng)
            if cand is not None:
                _try(cand, "escape_tree_spr")
        return results

    if flags["is_regular"]:
        edges = list(zip(*np.nonzero(np.triu(adj, 1)), strict=False))
        if len(edges) >= 2:
            for _ in range(max_probes):
                i1, i2 = rng.choice(len(edges), size=2, replace=False)
                a, b = edges[int(i1)]
                c, d = edges[int(i2)]
                if len({a, b, c, d}) < 4:
                    continue
                if adj[a, c] == 0 and adj[b, d] == 0:
                    cand = adj.copy()
                    cand[a, b] = cand[b, a] = 0
                    cand[c, d] = cand[d, c] = 0
                    cand[a, c] = cand[c, a] = 1
                    cand[b, d] = cand[d, b] = 1
                    _try(cand, "escape_2switch")
        return results

    for _ in range(max_probes):
        cand = adj.copy()
        flips = 1 if rng.random() < 0.6 else 2
        for _ in range(flips):
            u = int(rng.integers(0, n))
            v = int(rng.integers(0, n - 1))
            if v >= u:
                v += 1
            cand[u, v] ^= 1
            cand[v, u] ^= 1
        if flags["is_subcubic"] and int(cand.sum(axis=1).max()) > 3:
            continue
        _try(cand, f"escape_{flips}flip")
    return results


def _nullity_breaking_multi_edge_move(
    cur: np.ndarray,
    flags: dict[str, bool],
    rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Simultaneous 2-edge, 3-edge triangle/wedge, or vertex-neighborhood subset toggle.

    Escapes ``(0, 0)`` twin-nullity plateaus where any single-edge flip splits
    ``(0, 0) -> (-delta, +delta)`` uphill.
    """
    n = int(cur.shape[0])
    if n < 4:
        return None
    nxt = cur.copy()
    kind = rng.random()
    key = (0, 1)

    if kind < 0.40:
        # Simultaneous 2-edge toggle (two distinct pairs)
        for _ in range(2):
            u = int(rng.integers(0, n))
            v = int(rng.integers(0, n - 1))
            if v >= u:
                v += 1
            nxt[u, v] ^= 1
            nxt[v, u] ^= 1
            key = (min(u, v), max(u, v))
    elif kind < 0.72:
        # 3-edge triangle / wedge toggle on 3 distinct vertices (a, b, c)
        a, b, c = rng.choice(n, size=3, replace=False).tolist()
        a, b, c = int(a), int(b), int(c)
        for u, v in ((a, b), (b, c), (a, c)):
            nxt[u, v] ^= 1
            nxt[v, u] ^= 1
        key = (min(a, b), max(a, b))
    else:
        # Vertex-neighborhood subset toggle (toggle 2..4 incident edges of one vertex v)
        v = int(rng.integers(0, n))
        others = [u for u in range(n) if u != v]
        m_tog = min(int(rng.integers(2, 5)), len(others))
        targets = rng.choice(others, size=m_tog, replace=False).tolist()
        for u in targets:
            ui = int(u)
            nxt[v, ui] ^= 1
            nxt[ui, v] ^= 1
        key = (v, int(targets[0]))

    if flags["is_connected"] and not _is_connected(nxt):
        return None
    return nxt, key


def _propose_graph_neighbor(
    cur: np.ndarray,
    flags: dict[str, bool],
    rng: np.random.Generator,
    screen_pairs: list[tuple[int, int]] | None = None,
    *,
    plateau_mode: bool = False,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Generate a single domain-preserving neighbor move for SA/Tabu."""
    n = int(cur.shape[0])

    if flags["is_tree"]:
        r = rng.random()
        if r < 0.40:
            cand = _tree_multi_leaf_hub_transfer(cur, rng)
            if cand is not None:
                diff = np.nonzero(np.triu(cand ^ cur, 1))
                key = (int(diff[0][0]), int(diff[1][0])) if len(diff[0]) > 0 else (0, 1)
                return cand, key
        if r < 0.80:
            cand = _tree_spr_move(cur, rng)
            if cand is not None:
                diff = np.nonzero(np.triu(cand ^ cur, 1))
                key = (int(diff[0][0]), int(diff[1][0])) if len(diff[0]) > 0 else (0, 1)
                return cand, key
        # Leaf rewire
        degs = cur.sum(axis=1)
        leaves = np.flatnonzero(degs == 1)
        if len(leaves) == 0:
            return None
        leaf = int(leaves[int(rng.integers(0, len(leaves)))])
        old_nbr = int(np.flatnonzero(cur[leaf])[0])
        new_nbr = int(rng.integers(0, n))
        if new_nbr in (leaf, old_nbr):
            return None
        nxt = cur.copy()
        nxt[leaf, old_nbr] = nxt[old_nbr, leaf] = 0
        nxt[leaf, new_nbr] = nxt[new_nbr, leaf] = 1
        return nxt, (leaf, new_nbr)

    if flags["is_subcubic"]:
        degs = cur.sum(axis=1)
        r = rng.random()
        if r < 0.25:
            cand = _subcubic_triangle_inflate_move(cur, rng)
            if cand is not None:
                diff = np.nonzero(np.triu(cand ^ cur, 1))
                key = (int(diff[0][0]), int(diff[1][0])) if len(diff[0]) > 0 else (0, 1)
                return cand, key
        if r < 0.55:
            low = np.flatnonzero(degs < 3)
            if len(low) >= 2:
                u = int(low[int(rng.integers(0, len(low)))])
                v = int(low[int(rng.integers(0, len(low)))])
                if u != v and cur[u, v] == 0:
                    nxt = cur.copy()
                    nxt[u, v] = nxt[v, u] = 1
                    return nxt, (min(u, v), max(u, v))
        if r < 0.78:
            edges = list(zip(*np.nonzero(np.triu(cur, 1)), strict=False))
            if edges:
                u, v = edges[int(rng.integers(0, len(edges)))]
                nxt = cur.copy()
                nxt[u, v] = nxt[v, u] = 0
                if not flags["is_connected"] or _is_connected(nxt):
                    return nxt, (int(u), int(v))
        edges = list(zip(*np.nonzero(np.triu(cur, 1)), strict=False))
        if len(edges) >= 2:
            i1, i2 = rng.choice(len(edges), size=2, replace=False)
            a, b = edges[int(i1)]
            c, d = edges[int(i2)]
            if len({a, b, c, d}) == 4 and cur[a, c] == 0 and cur[b, d] == 0:
                nxt = cur.copy()
                nxt[a, b] = nxt[b, a] = 0
                nxt[c, d] = nxt[d, c] = 0
                nxt[a, c] = nxt[c, a] = 1
                nxt[b, d] = nxt[d, b] = 1
                if not flags["is_connected"] or _is_connected(nxt):
                    return nxt, (int(a), int(c))
        return None

    if flags["is_regular"]:
        edges = list(zip(*np.nonzero(np.triu(cur, 1)), strict=False))
        if len(edges) >= 2:
            i1, i2 = rng.choice(len(edges), size=2, replace=False)
            a, b = edges[int(i1)]
            c, d = edges[int(i2)]
            if len({a, b, c, d}) == 4 and cur[a, c] == 0 and cur[b, d] == 0:
                nxt = cur.copy()
                nxt[a, b] = nxt[b, a] = 0
                nxt[c, d] = nxt[d, c] = 0
                nxt[a, c] = nxt[c, a] = 1
                nxt[b, d] = nxt[d, b] = 1
                if not flags["is_connected"] or _is_connected(nxt):
                    return nxt, (int(a), int(c))
        return None

    # General simple graph: gate multi-edge nullity moves strictly to edge_density >= 0.25
    # (so sparse cacti/tree-like graphs preserve clean 1-edge/relocate moves!)
    r = rng.random()
    edge_density = float(cur.sum()) / float(max(1, n * (n - 1)))
    multi_prob = (0.30 if plateau_mode else 0.12) if edge_density >= 0.25 else 0.0
    if multi_prob > 0.0 and r < multi_prob:
        mb = _nullity_breaking_multi_edge_move(cur, flags, rng)
        if mb is not None:
            return mb
    if r < multi_prob + 0.20 and screen_pairs:
        u, v = screen_pairs[int(rng.integers(0, len(screen_pairs)))]
        nxt = cur.copy()
        nxt[u, v] ^= 1
        nxt[v, u] ^= 1
        if not flags["is_connected"] or _is_connected(nxt):
            return nxt, (u, v)
    if r < 0.80:
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n - 1))
        if v >= u:
            v += 1
        if u > v:
            u, v = v, u
        nxt = cur.copy()
        nxt[u, v] ^= 1
        nxt[v, u] ^= 1
        if not flags["is_connected"] or _is_connected(nxt):
            return nxt, (u, v)
    # Edge-relocate (keeps edge count stable — crucial for cactus / inertia!)
    edges = list(zip(*np.nonzero(np.triu(cur, 1)), strict=False))
    if edges:
        u, v = edges[int(rng.integers(0, len(edges)))]
        a = int(rng.integers(0, n))
        b = int(rng.integers(0, n - 1))
        if b >= a:
            b += 1
        if cur[a, b] == 0:
            nxt = cur.copy()
            nxt[u, v] = nxt[v, u] = 0
            nxt[a, b] = nxt[b, a] = 1
            if not flags["is_connected"] or _is_connected(nxt):
                return nxt, (min(a, b), max(a, b))
    return None


def _multistart_fast_graph_sa_tabu(
    starts: list[np.ndarray],
    spec: ConjectureSpec,
    flags: dict[str, bool],
    rng: np.random.Generator,
    *,
    deadline: float,
    max_steps_per_start: int = 320,
    solver_strategy: SolverStrategy | None = None,
) -> list[tuple[ExactWitness, ExactCheckResult]]:
    """Multi-start fast SA/Tabu using ``_fast_score`` in inner loop, ``check_exact`` only on incumbents.

    When ``solver_strategy`` is provided, shaped scores guide Metropolis acceptance and
    neighbor selection while true ``_fast_score`` and immutable ``spec.check_exact``
    govern incumbent recording and counterexample acceptance (Anti-Goodhart Law).
    """
    if not starts:
        return []
    n = int(starts[0].shape[0])
    results: list[tuple[ExactWitness, ExactCheckResult]] = []
    global_best_score = math.inf

    for s_idx, adj0 in enumerate(starts):
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            break
        s_deadline = time.perf_counter() + rem / float(max(1, len(starts) - s_idx))

        cur = np.asarray(adj0, dtype=np.uint8).copy()
        w0 = ExactWitness(kind="graph_adj", n=n, data=cur.copy(), metadata={"source": "sa_tabu_start"})
        cur_score = _fast_score(spec, w0)
        if not math.isfinite(cur_score):
            continue
        cur_shaped = (
            solver_strategy.shape_discrete_score(cur_score, cur, step_frac=0.0, flags=flags)
            if solver_strategy is not None
            else cur_score
        )
        start_best_score = cur_score
        start_best_adj = cur.copy()
        start_recorded = False
        if cur_score < global_best_score or cur_score < 0.0:
            res0 = spec.check_exact(w0)
            if res0.is_valid_in_X:
                results.append((w0, res0))
                start_recorded = True
                global_best_score = min(global_best_score, cur_score)
                if res0.is_counterexample:
                    return results

        tabu: dict[tuple[int, int], int] = {}
        tenure = max(3, min(14, n // 2))
        init_density = float(cur.sum()) / float(max(1, n * (n - 1)))
        if flags["is_tree"]:
            temp0 = max(0.05, min(0.5, 0.35 * max(0.1, abs(cur_score))))
            temp_min = 0.002
        elif init_density < 0.25:
            # Moderate Metropolis temperature on sparse graphs so cacti/sparse topologies do not melt into dense ER!
            temp0 = 0.6
            temp_min = 0.01
        else:
            # Hotter Metropolis SA schedule (T0=2.5 -> Tmin=0.05) on medium/dense graphs to cross +1..+2 integer barriers!
            temp0 = 2.5 if (abs(cur_score) <= 1e-9 or abs(cur_score - round(cur_score)) < 0.35) else max(0.25, min(2.5, 0.4 * abs(cur_score)))
            temp_min = 0.05
        batch_cands = 10 if n <= 36 else 6
        stagnation = 0

        for step in range(max_steps_per_start):
            if time.perf_counter() >= s_deadline:
                break
            progress = step / max(1, max_steps_per_start - 1)

            # Refresh rank-1 screen occasionally for non-tree / non-subcubic graphs
            screen_pairs: list[tuple[int, int]] | None = None
            if (
                not flags["is_tree"]
                and not flags["is_subcubic"]
                and not flags["is_regular"]
                and step % 15 == 0
                and n <= 64
            ):
                a_t = torch.from_numpy(cur.astype(np.float32))
                _, vecs = adaptive_top_eigs(a_t, k=1, crossover_n=64)
                scr = rank1_edge_perturbation_screen(a_t, vecs[:, 0], sense="max").abs().numpy()
                iu, iv = np.triu_indices(n, k=1)
                vals = scr[iu, iv]
                k_top = min(16, len(vals))
                idxs = np.argpartition(vals, -k_top)[-k_top:]
                screen_pairs = [(int(iu[i]), int(iv[i])) for i in idxs.tolist()]

            best_nb_shaped = math.inf
            best_nb_score = math.inf
            best_nb_adj: np.ndarray | None = None
            best_nb_key: tuple[int, int] | None = None
            rand_nb: tuple[float, float, np.ndarray, tuple[int, int]] | None = None

            on_plateau = stagnation >= 4 or (0.0 < cur_score < 1.5)
            for _ in range(batch_cands):
                prop = _propose_graph_neighbor(
                    cur,
                    flags,
                    rng,
                    screen_pairs=screen_pairs,
                    plateau_mode=on_plateau,
                )
                if prop is None:
                    continue
                nxt_adj, key = prop
                w_try = ExactWitness(kind="graph_adj", n=n, data=nxt_adj, metadata={"source": "sa_tabu"})
                sc = _fast_score(spec, w_try)
                if not math.isfinite(sc):
                    continue
                if sc < 0.0:
                    res_try = spec.check_exact(w_try)
                    if res_try.is_valid_in_X:
                        results.append((w_try, res_try))
                        if res_try.is_counterexample:
                            return results
                shaped_sc = (
                    solver_strategy.shape_discrete_score(sc, nxt_adj, step_frac=progress, flags=flags)
                    if solver_strategy is not None
                    else sc
                )
                if rand_nb is None:
                    rand_nb = (sc, shaped_sc, nxt_adj, key)
                if tabu.get(key, -1) > step and sc >= global_best_score - 1e-12:
                    continue
                if shaped_sc < best_nb_shaped:
                    best_nb_shaped = shaped_sc
                    best_nb_score = sc
                    best_nb_adj = nxt_adj
                    best_nb_key = key

            if best_nb_adj is None or best_nb_key is None:
                continue

            # On plateau stagnation, occasionally evaluate a raw Metropolis proposal to jump barriers
            temp = max(temp_min, temp0 * ((temp_min / max(temp0, 1e-6)) ** progress))
            if stagnation >= 12 and rand_nb is not None and rng.random() < 0.35:
                cand_score, cand_shaped, cand_adj, cand_key = rand_nb
            else:
                cand_score, cand_shaped, cand_adj, cand_key = (
                    best_nb_score,
                    best_nb_shaped,
                    best_nb_adj,
                    best_nb_key,
                )

            delta = cand_shaped - cur_shaped
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                cur = cand_adj
                cur_score = cand_score
                cur_shaped = cand_shaped
                tabu[cand_key] = step + tenure
                if cur_score < start_best_score - 1e-12:
                    start_best_score = cur_score
                    start_best_adj = cur.copy()
                    start_recorded = False
                if cur_score < global_best_score - 1e-12:
                    stagnation = 0
                    global_best_score = cur_score
                    w_inc = ExactWitness(
                        kind="graph_adj",
                        n=n,
                        data=cur.copy(),
                        metadata={"source": "sa_tabu_best"},
                    )
                    res_inc = spec.check_exact(w_inc)
                    if res_inc.is_valid_in_X:
                        results.append((w_inc, res_inc))
                        start_recorded = True
                        if res_inc.is_counterexample:
                            return results
                else:
                    stagnation += 1
            else:
                stagnation += 1

        # Harvest each multi-start basin's local minimum for PatternBoost diversity
        if not start_recorded and time.perf_counter() < deadline:
            w_basin = ExactWitness(
                kind="graph_adj",
                n=n,
                data=start_best_adj,
                metadata={"source": "sa_tabu_basin"},
            )
            res_basin = spec.check_exact(w_basin)
            if res_basin.is_valid_in_X:
                results.append((w_basin, res_basin))
                if res_basin.is_counterexample:
                    return results

    return results


# ---------------------------------------------------------------------------
# 6. Domain-Adaptive Main Solvers (Graph + Complex/Real Continuous)
# ---------------------------------------------------------------------------


def _solve_graph_n(
    spec: ConjectureSpec,
    n: int,
    config: SolveConfig,
    device: torch.device,
    rng: np.random.Generator,
    deadline: float,
    seed_witnesses: list[ExactWitness],
    solver_strategy: SolverStrategy | None = None,
) -> tuple[list[tuple[ExactWitness, ExactCheckResult]], float]:
    """Run Cayley orbit / differentiable relaxation / multi-start fast SA-Tabu for graph order ``n``."""
    flags = _spec_flags(spec)
    found: list[tuple[ExactWitness, ExactCheckResult]] = []
    best_relaxed = math.inf
    seeded_adjs: list[np.ndarray] = []

    # 1. Seed witnesses & canonical zoo seeds at size n
    for sw in seed_witnesses:
        if sw.n == n:
            if isinstance(sw.data, np.ndarray) and sw.data.shape == (n, n):
                seeded_adjs.append(np.asarray(sw.data, dtype=np.uint8))
            res = spec.check_exact(sw)
            if res.is_valid_in_X:
                found.append((sw, res))
                if res.is_counterexample:
                    return found, res.margin_hi

    for zw in filter_zoo(domain_type=spec.meta.domain_type, min_n=n, max_n=n)[:16]:
        if time.perf_counter() >= deadline:
            break
        if _fast_score(spec, zw) < 1e6:
            res = spec.check_exact(zw)
            if res.is_valid_in_X:
                found.append((zw, res))
                if res.is_counterexample:
                    return found, res.margin_hi

    # 2. Abelian Cayley-Group Orbit SA/Tabu Lane (when lane=="symmetry_quotient_gpu" or cayley manifold!)
    if flags["is_cayley"] and n >= 8 and time.perf_counter() < deadline:
        cayley_deadline = time.perf_counter() + 0.65 * max(0.0, deadline - time.perf_counter())
        c_found = _abelian_cayley_orbit_search(spec, n, rng, cayley_deadline)
        found.extend(c_found)
        for _, res_c in c_found:
            if res_c.is_counterexample:
                return found, res_c.margin_hi

    # 3. Random valid seeds + domain-matched structural seeds (fast-screened BEFORE relaxation so SA is never starved!)
    sa_starts: list[np.ndarray] = []
    if flags["is_tree"]:
        sa_starts.extend(_random_tree_seeds(n, rng))
    elif flags["is_subcubic"]:
        sa_starts.extend(_random_subcubic_seeds(n, rng))
    elif not flags["is_regular"]:
        sa_starts.extend(_random_general_graph_seeds(n, rng, flags))

    for st_adj in sa_starts:
        if time.perf_counter() >= deadline:
            break
        w_st = ExactWitness(kind="graph_adj", n=n, data=st_adj, metadata={"source": "structural_seed"})
        sc_st = _fast_score(spec, w_st)
        if sc_st < 0.0:
            res_st = spec.check_exact(w_st)
            if res_st.is_valid_in_X:
                found.append((w_st, res_st))
                if res_st.is_counterexample:
                    return found, res_st.margin_hi

    sample_fn = getattr(spec, "sample_random_valid", None)
    if callable(sample_fn):
        for _ in range(6):
            if time.perf_counter() >= deadline:
                break
            try:
                rw = sample_fn(n, rng)
            except NotImplementedError:
                break
            except Exception:
                continue
            sc = _fast_score(spec, rw)
            if math.isfinite(sc):
                if isinstance(rw.data, np.ndarray) and rw.data.shape == (n, n):
                    sa_starts.append(np.asarray(rw.data, dtype=np.uint8))
                if sc < 0.0 or len(found) < 4:
                    res = spec.check_exact(rw)
                    if res.is_valid_in_X:
                        found.append((rw, res))
                        if res.is_counterexample:
                            return found, res.margin_hi

    # 4. Batched differentiable relaxation (strictly capped to <= 25% of remaining budget so Step 5 SA always runs!)
    rem_now = deadline - time.perf_counter()
    if rem_now > 0.6 and not flags["is_cayley"]:
        b_sz = max(4, min(config.batch_size, 24 if device.type == "cpu" else config.batch_size))
        torch_gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(0, 2**31 - 1)))
        raw = torch.randn((b_sz, n, n), generator=torch_gen, dtype=torch.float32).to(device) * 0.6
        if found:
            best_seed_w = min(found, key=lambda pair: pair[1].margin_hi)[0]
            if isinstance(best_seed_w.data, np.ndarray) and best_seed_w.data.shape == (n, n):
                seed_a = torch.from_numpy(best_seed_w.data.astype(np.float32)).to(device)
                raw[0] = (2.0 * seed_a - 1.0) * 1.5

        logits = torch.nn.Parameter(raw)
        opt = torch.optim.Adam([logits], lr=0.08)
        aux_state: Any = None
        best_a_batch: torch.Tensor | None = None
        best_per_item = torch.full((b_sz,), math.inf, device=device)

        use_dreg_stage1 = flags["is_regular"] and n >= 3
        n_steps = max(1, min(config.steps, 30 if device.type == "cpu" else config.steps))
        relax_deadline = time.perf_counter() + min(1.0, 0.25 * rem_now)
        active_dyk_iters = 6

        for step in range(n_steps):
            if time.perf_counter() >= relax_deadline:
                break
            opt.zero_grad(set_to_none=True)
            a_prob = symmetrize_zero_diag(torch.sigmoid(logits))
            if use_dreg_stage1:
                d_est = 3.0 if flags["is_cubic"] else max(2.0, n / 4.0)
                a_rel = project_d_regular_dykstra(a_prob, d_est, iters=active_dyk_iters)
            else:
                a_rel = a_prob

            try:
                vec_loss, mean_loss, aux_state = _evaluate_relaxed_scalar(spec, a_rel, aux_state)
            except Exception:
                break

            step_frac = step / max(1, n_steps - 1)
            lam = 0.0
            if not use_dreg_stage1 and step >= n_steps // 3:
                frac = (step - n_steps // 3) / max(1, n_steps - n_steps // 3)
                lam = 0.05 * (frac * frac)

            opt_mean_loss = mean_loss
            restart_noise = 0.0
            if solver_strategy is not None:
                mod_loss, hints = solver_strategy.apply_torch(
                    vec_loss, a_rel, step_frac=step_frac, aux=flags
                )
                opt_mean_loss = mod_loss.mean()
                if hints.concave_lam is not None and not use_dreg_stage1:
                    lam = float(hints.concave_lam)
                if hints.dykstra_iters is not None:
                    active_dyk_iters = int(hints.dykstra_iters)
                if hints.lr_scale != 1.0:
                    opt.param_groups[0]["lr"] = 0.08 * float(hints.lr_scale)
                restart_noise = float(hints.restart_noise)

            reg = (
                concave_binary_penalty(a_rel, lam, polytope="hypercube").mean()
                if lam > 0.0
                else torch.zeros((), device=device, dtype=a_rel.dtype)
            )
            total_loss = opt_mean_loss + reg
            if torch.isfinite(total_loss) and total_loss.requires_grad:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([logits], 5.0)
                opt.step()

            if restart_noise > 0.0 and step == n_steps // 2 and b_sz >= 4:
                with torch.no_grad():
                    worst = torch.argsort(vec_loss, descending=True)[: b_sz // 2]
                    logits[worst] += torch.randn_like(logits[worst]) * restart_noise

            # Anti-Goodhart Law: best_per_item & best_relaxed ALWAYS track unmodified vec_loss!
            with torch.no_grad():
                finite_mask = torch.isfinite(vec_loss)
                improved = finite_mask & (vec_loss < best_per_item)
                if improved.any():
                    best_per_item = torch.where(improved, vec_loss, best_per_item)
                    if best_a_batch is None:
                        best_a_batch = a_rel.detach().clone()
                    else:
                        best_a_batch[improved] = a_rel.detach()[improved]
                cur_min = float(best_per_item.min().item())
                if math.isfinite(cur_min):
                    best_relaxed = min(best_relaxed, cur_min)

        # Snap top continuous solutions into SA/Tabu starts
        if best_a_batch is not None:
            order = torch.argsort(best_per_item)[: min(4, b_sz)].tolist()
            snapped: list[np.ndarray] = []
            for idx in order:
                mat = best_a_batch[idx].detach().cpu().numpy()
                if flags["is_tree"]:
                    snapped.append(_make_spanning_tree(mat))
                else:
                    cand = (mat >= 0.5).astype(np.uint8)
                    np.fill_diagonal(cand, 0)
                    cand = np.maximum(cand, cand.T)
                    if flags["is_connected"] and not _is_connected(cand):
                        cand = _repair_connected(cand, rng)
                    snapped.append(cand)

            if (
                config.use_nvrtc_tabu
                and device.type == "cuda"
                and snapped
                and not flags["is_tree"]
                and not flags["is_regular"]
                and not flags["is_subcubic"]
                and n <= 512
            ):
                packed = np.stack([_pack_adj_u64(a) for a in snapped[:8]], axis=0)
                eigs_init = np.ones((packed.shape[0], 2, n), dtype=np.float32) / math.sqrt(n)
                nv_res = run_nvrtc_tabu(
                    packed,
                    eigs_init,
                    n=n,
                    num_iters=32,
                    forbid_triangles=flags["is_triangle_free"],
                    seed=config.seed,
                    device="cuda",
                )
                if nv_res.used_cuda:
                    snapped.extend(
                        _unpack_adj_u64(nv_res.adj_bits[b_i], n)
                        for b_i in range(nv_res.adj_bits.shape[0])
                    )

            for cand in snapped:
                if time.perf_counter() >= deadline:
                    break
                w = ExactWitness(kind="graph_adj", n=n, data=cand, metadata={"source": "relaxed_snap"})
                sc = _fast_score(spec, w)
                if math.isfinite(sc):
                    sa_starts.append(cand)
                    if sc < 0.0:
                        res = spec.check_exact(w)
                        if res.is_valid_in_X:
                            found.append((w, res))
                            if res.is_counterexample:
                                return found, best_relaxed

    # 5. Multi-Start Fast SA/Tabu with Tight-Basin Repulsion & Density Stratification
    if seeded_adjs:
        sa_starts = seeded_adjs[:12] + sa_starts
    if found:
        found.sort(key=lambda pair: (not pair[1].is_counterexample, _fast_score(spec, pair[0]), pair[1].margin_hi))
        for fw, _ in found[:4]:
            if isinstance(fw.data, np.ndarray) and fw.data.shape == (n, n):
                sa_starts.insert(0, np.asarray(fw.data, dtype=np.uint8))

    if sa_starts and time.perf_counter() < deadline:
        non_tight: list[tuple[float, float, np.ndarray]] = []
        tight_zero: list[tuple[float, float, np.ndarray]] = []
        denom = float(max(1, n * (n - 1)))
        for st_adj in sa_starts:
            sc = _fast_score(spec, ExactWitness(kind="graph_adj", n=n, data=st_adj))
            if not math.isfinite(sc):
                continue
            dens = float(st_adj.sum()) / denom
            if abs(sc) <= 1e-9:
                tight_zero.append((sc, dens, st_adj))
            else:
                non_tight.append((sc, dens, st_adj))

        # Partition non-tight seeds into 3 density buckets and allocate >= 50% of starts
        # to whichever bucket achieves the lowest fast_eval (adaptive density routing!).
        buckets: dict[str, list[tuple[float, float, np.ndarray]]] = {
            "sparse": [],
            "medium": [],
            "dense": [],
        }
        for item in non_tight:
            if item[1] < 0.25:
                buckets["sparse"].append(item)
            elif item[1] <= 0.55:
                buckets["medium"].append(item)
            else:
                buckets["dense"].append(item)
        for b_list in buckets.values():
            b_list.sort(key=lambda item: item[0])

        active_buckets = sorted(
            ((b_list[0][0], name, b_list) for name, b_list in buckets.items() if b_list),
            key=lambda x: x[0],
        )
        max_starts = 12 if seeded_adjs else 8
        top_starts: list[np.ndarray] = []
        chosen_ids: set[int] = set()

        def _add_item(item: tuple[float, float, np.ndarray]) -> None:
            oid = id(item[2])
            if oid not in chosen_ids and len(top_starts) < max_starts:
                chosen_ids.add(oid)
                top_starts.append(item[2])

        if active_buckets:
            # >= 50% from the best-scoring density bucket
            for item in active_buckets[0][2][: max(5, max_starts // 2 + 1)]:
                _add_item(item)
            # 1-2 diversity starts from each other non-empty density bucket
            for _, _, other_list in active_buckets[1:]:
                for item in other_list[:2]:
                    _add_item(item)
            # Fill any remaining slots (leaving room for at most 1 tight seed)
            for item in sorted(non_tight, key=lambda it: it[0]):
                if len(top_starts) >= max_starts - 1:
                    break
                _add_item(item)
        if tight_zero and len(top_starts) < max_starts:
            top_starts.append(tight_zero[0][2])
        top_starts = top_starts[:max_starts]

        sa_found = _multistart_fast_graph_sa_tabu(
            top_starts,
            spec,
            flags,
            rng,
            deadline=deadline,
            max_steps_per_start=360,
            solver_strategy=solver_strategy,
        )
        found.extend(sa_found)
        if any(res.is_counterexample for _, res in sa_found):
            return found, best_relaxed

        # 1-shot adversarial perturbation escapes from near-tight basins
        if found and time.perf_counter() < deadline:
            found.sort(key=lambda pair: (not pair[1].is_counterexample, _fast_score(spec, pair[0]), pair[1].margin_hi))
            top_w, top_r = found[0]
            if (
                not top_r.is_counterexample
                and abs(top_r.margin_hi) <= 1e-5
                and isinstance(top_w.data, np.ndarray)
                and top_w.data.shape == (n, n)
            ):
                found.extend(_adversarial_graph_escapes(top_w.data, spec, flags, rng, max_probes=24))

    return found, best_relaxed


def _parameterize_continuous(
    domain_type: str,
    raw: torch.Tensor,
    n: int,
    *,
    complex_mode: bool = False,
    dykstra_iters: int | None = None,
) -> torch.Tensor:
    """Map unconstrained batch parameters onto the target continuous manifold (real or complex)."""
    eff_iters = (
        int(dykstra_iters)
        if dykstra_iters is not None
        else (12 if n <= 16 else (4 if n < 64 else 2))
    )
    if complex_mode and raw.ndim >= 3 and raw.shape[-3] == 2:
        z_re = raw[..., 0, :, :]
        z_im = raw[..., 1, :, :]
        if domain_type == "matrix_psd":
            return complex_hermitian_gram(z_re, z_im)
        if domain_type == "matrix_normal":
            return unitary_exp_map(z_re, z_im)
        if domain_type in ("quantum_state", "quantum_channel"):
            rho = complex_density_matrix_factor(z_re, z_im)
            d = math.isqrt(n)
            if d * d == n and d >= 2 and eff_iters > 0:
                return project_ppt_dykstra(rho, d, d, iters=eff_iters)
            return rho

    if domain_type == "matrix_psd":
        return psd_gram_factor(raw)
    if domain_type == "matrix_cp":
        return completely_positive_factor(raw)
    if domain_type == "matrix_normal":
        return unitary_exp_map(raw)
    if domain_type in ("quantum_state", "quantum_channel"):
        rho = density_matrix_factor(raw)
        d = math.isqrt(n)
        if d * d == n and d >= 2 and eff_iters > 0:
            return project_ppt_dykstra(rho, d, d, iters=eff_iters)
        return rho
    if domain_type == "spherical":
        return project_sphere(raw)
    if domain_type == "step_graphon":
        return symmetrize_zero_diag(torch.sigmoid(raw))
    return raw


def _probe_supports_complex(spec: ConjectureSpec, domain: str, n: int, device: torch.device) -> bool:
    """Safely check whether ``spec.relaxed_loss`` accepts complex Hermitian inputs."""
    if domain not in ("matrix_psd", "matrix_normal", "quantum_state", "quantum_channel"):
        return False
    try:
        z_probe = torch.randn((2, 2, n, min(n, 2)), device=device, dtype=torch.float32) * 0.3
        x_c = _parameterize_continuous(domain, z_probe, n, complex_mode=True, dykstra_iters=1)
        out = spec.relaxed_loss(x_c, None)
        loss = out.loss
        return isinstance(loss, torch.Tensor) and bool(torch.all(torch.isfinite(loss.real)).item())
    except Exception:
        return False


def _solve_continuous_n(
    spec: ConjectureSpec,
    n: int,
    config: SolveConfig,
    device: torch.device,
    rng: np.random.Generator,
    deadline: float,
    seed_witnesses: list[ExactWitness],
    solver_strategy: SolverStrategy | None = None,
) -> tuple[list[tuple[ExactWitness, ExactCheckResult]], float]:
    """Multi-rank real + complex Hermitian manifold basin-hopping + FP64 nonsmooth BFGS polish."""
    domain = spec.meta.domain_type
    found: list[tuple[ExactWitness, ExactCheckResult]] = []
    best_relaxed = math.inf

    for sw in seed_witnesses:
        if time.perf_counter() >= deadline:
            return found, best_relaxed
        if sw.n == n:
            res = spec.check_exact(sw)
            if res.is_valid_in_X:
                found.append((sw, res))
                if res.is_counterexample:
                    return found, res.margin_hi

    for zw in filter_zoo(domain_type=domain, min_n=n, max_n=n)[:16]:
        if time.perf_counter() >= deadline:
            break
        res = spec.check_exact(zw)
        if res.is_valid_in_X:
            found.append((zw, res))
            if res.is_counterexample:
                return found, res.margin_hi

    sample_fn = getattr(spec, "sample_random_valid", None)
    if callable(sample_fn):
        for _ in range(4 if n >= 64 else 8):
            if time.perf_counter() >= deadline:
                break
            try:
                rw = sample_fn(n, rng)
            except NotImplementedError:
                break
            except Exception:
                continue
            res = spec.check_exact(rw)
            if res.is_valid_in_X:
                found.append((rw, res))
                if res.is_counterexample:
                    return found, res.margin_hi

    if time.perf_counter() >= deadline:
        return found, best_relaxed

    supports_complex = _probe_supports_complex(spec, domain, n, device)
    # Scale factor rank, batch size, and Dykstra iters cleanly for large n >= 64 (e.g. QIT-03 n=81..243)
    modes: list[tuple[bool, int]] = []
    max_rank = min(n, 8) if n >= 64 else n
    if supports_complex:
        if domain == "matrix_psd":
            ranks = sorted({r for r in (2, 3, max_rank) if 1 <= r <= n})
            modes.extend((True, r) for r in ranks)
        else:
            modes.append((True, max_rank))
    modes.append((False, max_rank))

    b_sz = max(4, min(config.batch_size, 48 if device.type == "cpu" else config.batch_size))
    if n >= 128:
        b_sz = min(b_sz, 4)
    elif n >= 64:
        b_sz = min(b_sz, 8)
    elif n >= 32:
        b_sz = min(b_sz, 16)
    dyk_iters = 12 if n <= 16 else (4 if n < 64 else 2)

    for m_idx, (is_complex, rank_r) in enumerate(modes):
        rem = deadline - time.perf_counter()
        if rem <= 0.15:
            break
        m_deadline = time.perf_counter() + rem / float(max(1, len(modes) - m_idx))

        torch_gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(0, 2**31 - 1)))
        if is_complex:
            shape: tuple[int, ...] = (b_sz, 2, n, rank_r)
        elif domain == "spherical":
            shape = (b_sz, n, max(3, min(8, n)))
        else:
            shape = (b_sz, n, rank_r)

        raw = torch.nn.Parameter(
            torch.randn(shape, generator=torch_gen, dtype=torch.float32).to(device) * 0.5
        )
        opt = torch.optim.Adam([raw], lr=0.06)
        step_cap = 16 if n >= 64 else (100 if device.type == "cpu" else config.steps)
        n_steps = max(4, min(config.steps, step_cap))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.005)

        aux_state: Any = None
        best_raw: torch.Tensor | None = None
        best_per_item = torch.full((b_sz,), math.inf, device=device)
        adam_deadline = time.perf_counter() + 0.65 * max(0.0, m_deadline - time.perf_counter())
        eff_dyk_iters = dyk_iters

        for step in range(n_steps):
            if time.perf_counter() >= adam_deadline:
                break
            opt.zero_grad(set_to_none=True)
            try:
                x_man = _parameterize_continuous(
                    domain, raw, n, complex_mode=is_complex, dykstra_iters=eff_dyk_iters
                )
                vec_loss, mean_loss, aux_state = _evaluate_relaxed_scalar(spec, x_man, aux_state)
            except (torch.linalg.LinAlgError, RuntimeError, ValueError):
                break
            except Exception:
                break

            opt_loss = mean_loss
            restart_noise = 0.0
            if solver_strategy is not None:
                step_frac = step / max(1, n_steps - 1)
                mod_loss, hints = solver_strategy.apply_torch(
                    vec_loss,
                    x_man,
                    step_frac=step_frac,
                    aux={"domain": domain, "is_complex": is_complex},
                )
                opt_loss = mod_loss.mean()
                if hints.dykstra_iters is not None:
                    eff_dyk_iters = int(hints.dykstra_iters)
                if hints.lr_scale != 1.0:
                    for pg in opt.param_groups:
                        pg["lr"] = max(1e-4, min(0.5, float(pg["lr"]) * float(hints.lr_scale)))
                restart_noise = float(hints.restart_noise)

            if torch.isfinite(opt_loss) and opt_loss.requires_grad:
                try:
                    opt_loss.backward()
                except (torch.linalg.LinAlgError, RuntimeError):
                    break
                if raw.grad is not None and torch.all(torch.isfinite(raw.grad)):
                    torch.nn.utils.clip_grad_norm_([raw], 5.0)
                    opt.step()
                    scheduler.step()
            if restart_noise > 0.0 and step == n_steps // 2 and b_sz >= 4:
                with torch.no_grad():
                    worst = torch.argsort(vec_loss, descending=True)[: b_sz // 2]
                    raw[worst] += torch.randn_like(raw[worst]) * restart_noise

            # Anti-Goodhart Law: best_per_item & best_relaxed ALWAYS track unmodified vec_loss!
            with torch.no_grad():
                finite_mask = torch.isfinite(vec_loss)
                improved = finite_mask & (vec_loss < best_per_item)
                if improved.any():
                    best_per_item = torch.where(improved, vec_loss, best_per_item)
                    if best_raw is None:
                        best_raw = raw.detach().clone()
                    else:
                        best_raw[improved] = raw.detach()[improved]
                cur_min = float(best_per_item.min().item())
                if math.isfinite(cur_min):
                    best_relaxed = min(best_relaxed, cur_min)

        # Polish top basins (dense FP64 nonsmooth_bfgs ONLY when dim <= 512 so O(dim^3) never stalls large n!)
        if best_raw is not None:
            k_cap = 6 if config.max_candidates > 16 else 3
            k_polish = 1 if n >= 64 else min(k_cap, b_sz)
            order = torch.argsort(best_per_item)[:k_polish].tolist()
            for idx in order:
                if time.perf_counter() >= m_deadline:
                    break
                z0 = best_raw[idx].detach().to(device="cpu", dtype=torch.float64)

                def _fg(
                    z_vec: torch.Tensor,
                    *,
                    _c: bool = is_complex,
                    _it: int = dyk_iters,
                ) -> tuple[float, torch.Tensor]:
                    z_p = z_vec.detach().clone().requires_grad_(True)
                    xm = _parameterize_continuous(
                        domain, z_p.unsqueeze(0), n, complex_mode=_c, dykstra_iters=_it
                    )
                    _, loss_s, _ = _evaluate_relaxed_scalar(spec, xm, None)
                    loss_s.backward()
                    grad = z_p.grad if z_p.grad is not None else torch.zeros_like(z_p)
                    return float(loss_s.item()), grad.detach()

                z_final = z0
                if z0.numel() <= 512 and (m_deadline - time.perf_counter()) > 0.25:
                    try:
                        bf = nonsmooth_bfgs(_fg, z0, max_iter=45)
                        z_final = bf.x
                        best_relaxed = min(best_relaxed, bf.fun)
                    except Exception:
                        pass

                if time.perf_counter() >= m_deadline:
                    break
                try:
                    x_pol = (
                        _parameterize_continuous(
                            domain,
                            z_final.unsqueeze(0),
                            n,
                            complex_mode=is_complex,
                            dykstra_iters=dyk_iters,
                        )
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                except Exception:
                    continue
                cand_payloads: list[Any] = [x_pol]
                if is_complex and domain == "matrix_psd":
                    z_np = (
                        z_final[0].detach().cpu().numpy()
                        + 1j * z_final[1].detach().cpu().numpy()
                    )
                    z_int = np.rint(z_np * 100.0)
                    a_int = z_int @ z_int.conj().T
                    cand_payloads.insert(0, {"A": a_int, "B": a_int.conj(), "Z": z_int})
                    cand_payloads.append({"A": x_pol, "B": x_pol.conj(), "Z": z_np})

                for payload in cand_payloads:
                    if time.perf_counter() >= m_deadline:
                        break
                    w = ExactWitness(
                        kind=domain,
                        n=n,
                        data=payload,
                        metadata={"source": "complex_manifold_bfgs" if is_complex else "manifold_bfgs"},
                    )
                    res = spec.check_exact(w)
                    if res.is_valid_in_X:
                        found.append((w, res))
                        if res.is_counterexample:
                            return found, best_relaxed

    return found, best_relaxed


def solve_conjecture(
    spec: ConjectureSpec,
    config: SolveConfig | None = None,
    seed_witnesses: list[ExactWitness] | None = None,
    solver_strategy: SolverStrategy | None = None,
) -> SolveResult:
    """Solve a ``ConjectureSpec`` across sizes via adaptive GPU/CPU relaxation + local search."""
    t0 = time.perf_counter()
    cfg = SolveConfig() if config is None else config
    device, device_used = select_compute_device(cfg.device)
    solve_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    seeds = list(seed_witnesses) if seed_witnesses else []

    n_lo, n_hi = spec.meta.n_range
    target_ns = [n for n in cfg.n_values if n_lo <= n <= n_hi]
    if not target_ns:
        target_ns = [n_lo]

    total_deadline = solve_start + max(0.5, float(cfg.time_budget_s))
    all_candidates: list[tuple[ExactWitness, ExactCheckResult]] = []
    per_n_margins: dict[int, float] = {}
    best_relaxed_overall = math.inf

    is_discrete_graph = spec.meta.domain_type in ("graph", "digraph")
    per_n_cap = max(16, int(cfg.max_candidates))

    for i, n in enumerate(target_ns):
        remaining = max(0.0, total_deadline - time.perf_counter())
        if remaining <= 0.05:
            break
        n_left = len(target_ns) - i
        n_deadline = time.perf_counter() + remaining / float(n_left)

        if is_discrete_graph:
            cands, rel_min = _solve_graph_n(
                spec, n, cfg, device, rng, n_deadline, seeds, solver_strategy=solver_strategy
            )
        else:
            cands, rel_min = _solve_continuous_n(
                spec, n, cfg, device, rng, n_deadline, seeds, solver_strategy=solver_strategy
            )

        best_relaxed_overall = min(best_relaxed_overall, rel_min)
        if cands:
            cands.sort(
                key=lambda pair: (
                    not pair[1].is_counterexample,
                    _fast_score(spec, pair[0]),
                    pair[1].margin_hi,
                )
            )
            per_n_margins[n] = float(cands[0][1].margin_hi)
            all_candidates.extend(cands[:per_n_cap])
            if cands[0][1].is_counterexample:
                break

    all_candidates.sort(
        key=lambda pair: (
            not pair[1].is_counterexample,
            _fast_score(spec, pair[0]),
            pair[1].margin_hi,
        )
    )
    best_witness = all_candidates[0][0] if all_candidates else None
    best_exact = all_candidates[0][1] if all_candidates else None

    if best_exact is not None and math.isfinite(best_relaxed_overall):
        int_gap = float(best_exact.margin_lo - best_relaxed_overall)
    else:
        int_gap = 0.0

    return SolveResult(
        best_witness=best_witness,
        best_exact=best_exact,
        best_relaxed_loss=float(best_relaxed_overall) if math.isfinite(best_relaxed_overall) else math.nan,
        integrality_gap=int_gap,
        eigen_gap=_estimate_eigen_gap(best_witness),
        device_used=device_used,
        candidates=all_candidates[: max(16, int(cfg.max_candidates))],
        per_n_margins=per_n_margins,
        wall_sec=time.perf_counter() - t0,
    )
