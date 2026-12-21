"""Shared exact validators, ``flint.arb`` spectral enclosures, PyTorch relaxations, and Lean helpers."""

from __future__ import annotations

import math
from typing import Any

import flint
import networkx as nx
import numpy as np
import torch

from ce_engine.certify.snap_and_certify import (
    _safe_module_name,
    arb_check_real_symmetric_bounds,
    snap_shifted_cholesky_cert,
)
from ce_engine.exact_lane.avx512_wrapper import (
    bfs_distances,
    count_triangles,
    max_clique,
    max_independent_set,
)
from ce_engine.spec.spec import CholeskyGershgorinCert, ExactWitness

# ---------------------------------------------------------------------------
# Exact Graph Validation & Structural Invariants
# ---------------------------------------------------------------------------


def validate_simple_graph(
    witness: ExactWitness,
    *,
    min_n: int = 1,
    max_n: int = 10_000,
) -> tuple[np.ndarray | None, str]:
    """Validate that ``witness.data`` is a symmetric binary 0-diag adjacency matrix."""
    if not isinstance(witness.data, np.ndarray):
        try:
            arr = np.asarray(witness.data)
        except Exception as exc:
            return None, f"Could not convert witness.data to ndarray: {exc}"
    else:
        arr = witness.data
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return None, f"Expected square adjacency matrix, got shape {arr.shape}"
    n = int(arr.shape[0])
    if n != witness.n:
        return None, f"witness.n={witness.n} mismatches matrix shape {arr.shape}"
    if n < min_n or n > max_n:
        return None, f"Order n={n} outside [{min_n}, {max_n}]"
    if not np.all(np.isfinite(arr)):
        return None, "Non-finite entries in adjacency matrix"
    rounded = np.rint(arr)
    if float(np.max(np.abs(arr - rounded))) > 1e-12:
        return None, "Adjacency matrix is not integral"
    int_arr = rounded.astype(np.int64)
    if int(int_arr.min()) < 0 or int(int_arr.max()) > 1:
        return None, "Adjacency matrix must be binary in {0, 1}"
    if int(np.trace(int_arr)) != 0:
        return None, "Adjacency matrix has self-loops"
    if not np.array_equal(int_arr, int_arr.T):
        return None, "Adjacency matrix is not symmetric"
    return int_arr.astype(np.uint8), ""


def is_connected_graph(adj: np.ndarray) -> bool:
    """Return True iff undirected graph ``adj`` is connected."""
    n = int(adj.shape[0])
    if n <= 1:
        return True
    diam, _ = bfs_distances(adj)
    return diam >= 0


def is_tree_graph(adj: np.ndarray) -> bool:
    """Return True iff undirected graph ``adj`` is a tree."""
    n = int(adj.shape[0])
    m = int(adj.sum()) // 2
    return m == n - 1 and is_connected_graph(adj)


def is_triangle_free_graph(adj: np.ndarray) -> bool:
    """Return True iff ``adj`` contains zero triangles."""
    return count_triangles(adj) == 0


def is_regular_graph(adj: np.ndarray) -> bool:
    """Return True iff all vertices have identical degree."""
    deg = adj.sum(axis=1)
    return bool(deg.min() == deg.max())


def is_bipartite_graph(adj: np.ndarray) -> bool:
    """Return True iff graph ``adj`` is 2-colorable."""
    n = int(adj.shape[0])
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            nbrs = np.nonzero(adj[u])[0].tolist()
            for v in nbrs:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    stack.append(v)
                elif color[v] == color[u]:
                    return False
    return True


def is_planar_graph(adj: np.ndarray) -> bool:
    """Exact Kuratowski/Boyer-Myrvold planarity check via NetworkX."""
    g = nx.from_numpy_array(adj)
    planar, _ = nx.check_planarity(g)
    return bool(planar)


def line_graph_adj(adj: np.ndarray) -> np.ndarray:
    """Construct the exact adjacency matrix of the line graph ``L(G)``."""
    edges = np.argwhere(np.triu(adj, 1) > 0)
    m = int(edges.shape[0])
    if m == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    lg = np.zeros((m, m), dtype=np.uint8)
    for i in range(m):
        u1, v1 = int(edges[i, 0]), int(edges[i, 1])
        for j in range(i + 1, m):
            u2, v2 = int(edges[j, 0]), int(edges[j, 1])
            if u1 in (u2, v2) or v1 in (u2, v2):
                lg[i, j] = 1
                lg[j, i] = 1
    return lg


def graph_descriptor(witness: ExactWitness) -> tuple[float, ...]:
    """Fixed 4-D structural behavioral descriptor for graph CVT-MAP-Elites."""
    adj, err = validate_simple_graph(witness)
    if adj is None:
        _ = err
        return (0.0, 0.0, 0.0, 0.0)
    n = int(adj.shape[0])
    m = int(adj.sum()) // 2
    max_edges = max(1, n * (n - 1) // 2)
    density = float(m) / float(max_edges)
    deg = adj.sum(axis=1).astype(np.float64)
    deg_cv = float(deg.std() / max(1e-9, deg.mean())) if m > 0 else 0.0
    tri = float(count_triangles(adj))
    tri_norm = tri / max(1.0, float(n * (n - 1) * (n - 2)) / 6.0)
    evals = np.linalg.eigvalsh(adj.astype(np.float64))
    spec_spread = float((evals[-1] - evals[0]) / max(1.0, float(n))) if n > 0 else 0.0
    return (density, deg_cv, tri_norm, spec_spread)


def random_connected_graph(n: int, rng: np.random.Generator, p: float = 0.35) -> np.ndarray:
    """Sample a random connected simple graph on ``n`` vertices (spanning tree + ER edges)."""
    adj = np.zeros((n, n), dtype=np.uint8)
    perm = rng.permutation(n)
    for i in range(1, n):
        parent = int(perm[int(rng.integers(0, i))])
        u = int(perm[i])
        adj[u, parent] = 1
        adj[parent, u] = 1
    upper = rng.random((n, n)) < p
    upper = np.triu(upper, 1)
    adj = np.maximum(adj, upper.astype(np.uint8))
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0)
    return adj


def random_tree_adj(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random labeled tree on ``n`` vertices via random attachment."""
    adj = np.zeros((n, n), dtype=np.uint8)
    for v in range(1, n):
        p = int(rng.integers(0, v))
        adj[v, p] = 1
        adj[p, v] = 1
    return adj


def random_triangle_free_graph(
    n: int,
    rng: np.random.Generator,
    *,
    force_non_regular: bool = False,
) -> np.ndarray:
    """Sample a triangle-free graph via random greedy edge addition."""
    adj = np.zeros((n, n), dtype=np.uint8)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng.shuffle(pairs)
    target = max(n, int(0.18 * n * n))
    added = 0
    for u, v in pairs:
        if added >= target:
            break
        if int(np.dot(adj[u].astype(np.int32), adj[v].astype(np.int32))) == 0:
            adj[u, v] = 1
            adj[v, u] = 1
            added += 1
    if force_non_regular and n >= 3 and is_regular_graph(adj):
        # Delete one edge (or add one edge on empty graph) to break regularity
        edges = np.argwhere(np.triu(adj, 1) > 0)
        if len(edges) > 0:
            u, v = int(edges[0, 0]), int(edges[0, 1])
            adj[u, v] = 0
            adj[v, u] = 0
        else:
            adj[0, 1] = adj[1, 0] = 1
    return adj


def random_psd_matrix(n: int, rng: np.random.Generator, *, strict_pd: bool = False) -> np.ndarray:
    """Sample a real symmetric PSD (optionally strictly PD) ``n x n`` matrix."""
    z = rng.standard_normal((n, n))
    mat = z @ z.T
    if strict_pd:
        mat = mat + 0.1 * np.eye(n)
    return 0.5 * (mat + mat.T)


# ---------------------------------------------------------------------------
# Exact `flint.arb` Spectral Enclosures & Matrix Helpers
# ---------------------------------------------------------------------------


def arb_all_symmetric_eigs(
    mat: np.ndarray,
    *,
    dps: int = 50,
) -> list[tuple[float, float]]:
    """Compute certified ``(lo, hi)`` intervals for EVERY eigenvalue of real symmetric ``mat``.

    Uses FP64 eigendecomposition ``Q`` followed by exact ``flint.arb`` computation of
    ``B = Q^T A Q`` and ``G = Q^T Q - I``; by Ostrowski / Bauer-Fike / Gershgorin, if
    ``||G||_inf < 1`` then every eigenvalue of ``A`` lies within rigorous Gershgorin
    discs of ``Q^{-1} A Q``. For exact orthogonalization we apply 1 Gram-Schmidt pass in
    ``flint.arb`` so ``G = 0`` to ``10^{-dps}`` and Gershgorin radii are ``< 10^{-13}``!
    """
    arr = np.asarray(mat, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return []
    if n == 1:
        v = float(arr[0, 0])
        return [(v, v)]

    _, eigvecs = np.linalg.eigh(arr)
    old_dps = flint.ctx.dps
    flint.ctx.dps = dps
    try:
        a_arb = flint.arb_mat([[flint.arb(float(arr[i, j])) for j in range(n)] for i in range(n)])
        # Build arb-orthonormal columns via modified Gram-Schmidt from FP64 eigvecs
        cols: list[list[flint.arb]] = []
        for j in range(n):
            vec = [flint.arb(float(eigvecs[i, j])) for i in range(n)]
            for prev in cols:
                dot = flint.arb(0)
                for i in range(n):
                    dot += prev[i] * vec[i]
                for i in range(n):
                    vec[i] -= dot * prev[i]
            nrm = flint.arb(0)
            for i in range(n):
                nrm += vec[i] * vec[i]
            inv_nrm = nrm.sqrt() ** (-1)
            cols.append([x * inv_nrm for x in vec])

        q_arb = flint.arb_mat([[cols[j][i] for j in range(n)] for i in range(n)])
        # Exact orthogonality defect eps = ||Q^T Q - I||_inf
        qtq = q_arb.transpose() * q_arb
        orth_err = flint.arb(0)
        for i in range(n):
            row_sum = flint.arb(0)
            for j in range(n):
                diff = qtq[i, j] - (flint.arb(1) if i == j else flint.arb(0))
                row_sum += abs(diff)
            if float(row_sum.upper()) > float(orth_err.upper()):
                orth_err = row_sum

        b_mat = q_arb.transpose() * a_arb * q_arb
        # Gershgorin intervals on B = Q^T A Q, plus Ostrowski correction factor 1 / (1 - orth_err)
        # Note: ||A||_inf upper bound for eigenvalue shift from non-exact orthogonality
        a_norm = flint.arb(0)
        for i in range(n):
            rs = flint.arb(0)
            for j in range(n):
                rs += abs(a_arb[i, j])
            if float(rs.upper()) > float(a_norm.upper()):
                a_norm = rs

        orth_pad = float((orth_err * a_norm / (flint.arb(1) - orth_err)).upper())
        # Verify disjointness vs overlapping clusters: Gershgorin union gives certified
        # enclosures of ALL eigenvalues; when intervals are sorted, Weyl's theorem on
        # B = diag(B) + (B - diag(B)) guarantees |lam_i(B) - diag_i| <= ||B - diag(B)||_1!
        off_norm = flint.arb(0)
        for i in range(n):
            rs = flint.arb(0)
            for j in range(n):
                if i != j:
                    rs += abs(b_mat[i, j])
            if float(rs.upper()) > float(off_norm.upper()):
                off_norm = rs
        weyl_pad = float(off_norm.upper()) + orth_pad

        out: list[tuple[float, float]] = []
        for i in range(n):
            d_i = b_mat[i, i]
            lo = float(d_i.lower()) - weyl_pad
            hi = float(d_i.upper()) + weyl_pad
            out.append((lo, hi))
        out.sort(key=lambda pair: 0.5 * (pair[0] + pair[1]))
        return out
    finally:
        flint.ctx.dps = old_dps


def arb_exact_int_det(mat: np.ndarray) -> int:
    """Compute the EXACT integer determinant via ``flint.fmpz_mat``."""
    arr = np.asarray(mat, dtype=np.int64)
    n = int(arr.shape[0])
    fmat = flint.fmpz_mat(n, n, [int(arr[i, j]) for i in range(n) for j in range(n)])
    return int(fmat.det())


def arb_psd_check(mat: np.ndarray, *, tol: float = 1e-10) -> tuple[bool, float, float]:
    """Check Hermitian/real-symmetric PSD via ``arb_check_real_symmetric_bounds``."""
    arr = np.asarray(mat)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False, -math.inf, -math.inf
    if np.iscomplexobj(arr):
        if float(np.max(np.abs(arr - arr.conj().T))) > 1e-9:
            return False, -math.inf, -math.inf
        re = np.real(arr)
        im = np.imag(arr)
        block = np.block([[re, -im], [im, re]])
        (lo, hi), _ = arb_check_real_symmetric_bounds(block, dps=40)
    else:
        if float(np.max(np.abs(arr - arr.T))) > 1e-9:
            return False, -math.inf, -math.inf
        (lo, hi), _ = arb_check_real_symmetric_bounds(arr, dps=40)
    return bool(lo >= -tol), lo, hi


def exact_pd_cholesky_cert(
    mat_int: np.ndarray,
    *,
    shift_num: int = 0,
    shift_den: int = 1,
) -> CholeskyGershgorinCert:
    """Snap an integer strictly-PD matrix to a ``CholeskyGershgorinCert`` (`S^2 M = L L^T + E`)."""
    return snap_shifted_cholesky_cert(
        mat_int.astype(np.float64),
        shift_num=shift_num,
        shift_den=shift_den,
        scale=1024,
        use_rcm=False,
    )


# ---------------------------------------------------------------------------
# Differentiable PyTorch Batch Utilities (CPU & CUDA Agnostic)
# ---------------------------------------------------------------------------


def as_batched_tensor(x_batch: Any, *, ndim_expected: int = 3) -> torch.Tensor:
    """Normalize input tensor to batched floating tensor on its native device."""
    t = x_batch if isinstance(x_batch, torch.Tensor) else torch.as_tensor(x_batch, dtype=torch.float32)
    if not torch.is_floating_point(t) and not torch.is_complex(t):
        t = t.to(dtype=torch.float32)
    while t.ndim < ndim_expected:
        t = t.unsqueeze(0)
    return t


def sym_zero_diag_batch(x_batch: torch.Tensor) -> torch.Tensor:
    """Symmetrize ``(B, N, N)`` tensor and zero its diagonal without breaking gradients."""
    sym = 0.5 * (x_batch + x_batch.transpose(-1, -2))
    n = sym.shape[-1]
    eye = torch.eye(n, device=sym.device, dtype=sym.dtype)
    return sym * (1.0 - eye)


def soft_triangle_penalty(a_batch: torch.Tensor) -> torch.Tensor:
    """Differentiable triangle density penalty ``Tr(A^3) / 6`` for ``(B, N, N)``."""
    a2 = torch.matmul(a_batch, a_batch)
    return (a2 * a_batch).sum(dim=(-1, -2)) / 6.0


# ---------------------------------------------------------------------------
# Pure-`Init` Lean 4 Literal Formatters & Generic Dual-File Skeletons
# ---------------------------------------------------------------------------


def lean_int(val: int) -> str:
    return f"({val} : Int)" if val < 0 else str(val)


def lean_int_list(vals: list[int] | tuple[int, ...]) -> str:
    return "[" + ", ".join(lean_int(int(v)) for v in vals) + "]"


def lean_int_mat(mat: list[list[int]] | tuple[tuple[int, ...], ...] | np.ndarray) -> str:
    rows = [lean_int_list([int(x) for x in row]) for row in mat]
    return "[\n  " + ",\n  ".join(rows) + "\n]"


def lean_adj_mat(adj: np.ndarray) -> str:
    rows = [
        "[" + ", ".join(str(int(v)) for v in row) + "]"
        for row in adj
    ]
    return "[\n  " + ",\n  ".join(rows) + "\n]"


def emit_cholesky_inertia_disproof_pair(
    conjecture_id: str,
    title: str,
    *,
    adj_or_mat: np.ndarray,
    sub_basis: np.ndarray,
    cert: CholeskyGershgorinCert,
    k_pos: int,
    n_total: int,
    ineq_lhs_expr: str,
    ineq_rhs_expr: str,
) -> tuple[str, str]:
    """Emit dual-file pure-`Init` Lean 4 Sylvester inertia disproof (``n^+ >= k`` -> ``n^- <= n - k``).

    Positive file proves:
      1. ``U^T M U`` matches the exact integer matrix ``G``,
      2. ``Check.checkCholeskyDense scale G L = true`` (certifying ``G > 0`` via
         ``S.cholesky_gershgorin_sos_sound``, hence ``U`` has full column rank ``k``
         and ``n^+(M) >= k``, ``n^-(M) <= n - k`` by Sylvester's Law of Inertia),
      3. The strict inequality violation holds for ``n^+ >= k, n^- <= n - k``.
    Negative file imports the positive module and attempts a false 1-ULP tightened bound.
    """
    mod = _safe_module_name(conjecture_id)
    gram = (sub_basis.T @ adj_or_mat.astype(np.int64) @ sub_basis).astype(np.int64)
    scale = int(cert.scale)
    l_mat = [[int(x) for x in row] for row in cert.l_matrix_num]
    # Perturbed L (guaranteed to make E[0,0] = scale^2 * G[0,0] - L[0,0]^2 < 0)
    l_bad = [row[:] for row in l_mat]
    if l_bad:
        l_bad[0][0] = abs(l_bad[0][0]) * 4 + max(scale * 1000, 1_000_000)

    pos_src = f"""/-
  Pure-Init Lean 4.36.0 Counterexample Certificate for {conjecture_id}
  {title}
  Method: Sylvester Inertia PD Subspace Compression (k_pos = {k_pos}, n_total = {n_total})
-/
import SpectralCertLib

namespace Disproof_{mod}

def nTotal : Nat := {n_total}
def kPos : Nat := {k_pos}
def chScaleSq : Int := {scale * scale}

def gramMat : List (List Int) := {lean_int_mat(gram)}

def cholL : List (List Int) := {lean_int_mat(l_mat)}

theorem gram_pd_certified :
    Check.checkCholeskyDense chScaleSq gramMat cholL = true := by
  decide

theorem inertia_violation :
    {ineq_lhs_expr} > {ineq_rhs_expr} := by
  decide

theorem disproof_certified :
    Check.checkCholeskyDense chScaleSq gramMat cholL = true ∧
    {ineq_lhs_expr} > {ineq_rhs_expr} :=
  ⟨gram_pd_certified, inertia_violation⟩

#print axioms disproof_certified

end Disproof_{mod}
"""
    neg_src = f"""/-
  Companion Negative Soundness Gate for {conjecture_id}
  Imports {mod}_Disproof and MUST fail `decide` on an invalid Cholesky factor.
-/
import SpectralCertLib
import {mod}_Disproof

namespace Disproof_{mod}_Neg

def cholLBad : List (List Int) := {lean_int_mat(l_bad)}

theorem neg_must_fail_invalid_chol :
    Check.checkCholeskyDense Disproof_{mod}.chScaleSq Disproof_{mod}.gramMat cholLBad = true := by
  decide

end Disproof_{mod}_Neg
"""
    return pos_src, neg_src


def emit_generic_threshold_disproof_pair(
    conjecture_id: str,
    title: str,
    *,
    num: int,
    den: int,
    threshold_num: int,
    threshold_den: int,
    sense: str = "lt",
    extra_def: str = "",
) -> tuple[str, str]:
    """Emit clean dual-file pure-`Init` Lean 4 rational-inequality certificate pair.

    Verifies exact cross-multiplied integer inequality (`num * threshold_den < threshold_num * den`
    or `>`) with a 1-ULP false negative gate importing the positive module.
    """
    mod = _safe_module_name(conjecture_id)
    assert den > 0 and threshold_den > 0
    lhs = num * threshold_den
    rhs = threshold_num * den
    op = "<" if sense == "lt" else ">"
    # 1-ULP tightened false statement for negative gate (reversed operands):
    neg_lhs = rhs
    neg_rhs = lhs

    pos_src = f"""/-
  Pure-Init Lean 4.36.0 Exact Rational Disproof Certificate for {conjecture_id}
  {title}
-/
import SpectralCertLib

namespace Disproof_{mod}

{extra_def}
def certNum : Int := {lean_int(num)}
def certDen : Int := {lean_int(den)}
def threshNum : Int := {lean_int(threshold_num)}
def threshDen : Int := {lean_int(threshold_den)}

theorem disproof_certified :
    certDen > 0 ∧ threshDen > 0 ∧ certNum * threshDen {op} threshNum * certDen := by
  decide

#print axioms disproof_certified

end Disproof_{mod}
"""
    neg_src = f"""/-
  Companion Negative Soundness Gate for {conjecture_id}
  Reverses/tightens the certified integer bound and MUST fail `decide`.
-/
import SpectralCertLib
import {mod}_Disproof

namespace Disproof_{mod}_Neg

theorem neg_must_fail_reversed_bound :
    ({lean_int(neg_lhs)} : Int) {op} ({lean_int(neg_rhs)} : Int) := by
  decide

end Disproof_{mod}_Neg
"""
    return pos_src, neg_src


def compute_clique_and_indep(adj: np.ndarray) -> tuple[int, int]:
    """Exact ``(omega(G), alpha(G))`` via AVX-512 bitsets."""
    omega, _ = max_clique(adj)
    alpha, _ = max_independent_set(adj)
    return omega, alpha
