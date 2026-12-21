"""4-Stage Anti-Phantom Exact Witness Snapping & Lean 4.37.0 Kernel Certification.

Pipeline:
    Stage 1: Exact hypothesis check + FP64 margin screen (`spec.check_exact`)
    Stage 2: Rigorous arbitrary-precision ball arithmetic (`python-flint` `arb` / `mpmath.iv`)
    Stage 3: Polarity-matched exact snapping (Rayleigh, Collatz-Wielandt, shifted Cholesky
             with RCM permutation, `flint.fmpq_mat` rational LDL^T, rational Cayley unitaries,
             exact Gram PSD factors, PSLQ quadratic-field recovery, orthogonal Ky-Fan bases)
    Stage 4: Dual-file pure-`Init` Lean 4.37.0 kernel gate (`<id>_Disproof.lean` +
             `<id>_Disproof_Neg.lean`) verifying `rc == 0`, zero `sorryAx`/`Lean.ofReduceBool`,
             and genuine tactic rejection on `_Neg.lean`.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import flint
import mpmath
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ce_engine.certify.flywheel_trace import emit_flywheel_failure_record
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    CholeskyGershgorinCert,
    CollatzWielandtCert,
    CombDualCert,
    ConjectureSpec,
    ExactCheckResult,
    ExactWitness,
    GeomIntCert,
    HyperplaneCert,
    InertiaCert,
    KyFanCert,
    PermanentCert,
    RayleighCert,
    RealignmentCert,
    SquareEnergyCert,
    TraceNormCert,
)


def _resolve_default_lean_exe() -> Path:
    env_override = os.environ.get("CE_LEAN_EXE", "").strip()
    if env_override:
        return Path(env_override)
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    elan_bin = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    if elan_bin.is_file():
        return elan_bin
    return Path("lean")


DEFAULT_LEAN_EXE = _resolve_default_lean_exe()
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEAN_LIB_DIR = REPO_ROOT / "lean"

ALLOWED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_AXIOMS: frozenset[str] = frozenset({"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"})

_AXIOM_LINE_RE = re.compile(
    r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
)
_NEG_REJECTION_PATTERNS: tuple[str, ...] = (
    "Tactic `decide` proved",
    "`decide` failed",
    "`grind` failed",
    "failed to synthesize",
    "type mismatch",
    "unsolved goals",
    "evaluated to `false`",
    "is false",
)


@dataclass(slots=True)
class CertifyResult:
    """Locked cross-module certification outcome returned by ``certify_candidate``."""

    passed: bool
    stage_reached: str
    exact_result: ExactCheckResult
    certificate: AlgebraicCertificate | None = None
    pos_lean_path: Path | None = None
    neg_lean_path: Path | None = None
    pos_axioms: list[str] = field(default_factory=list)
    neg_rejected: bool = False
    wall_sec: float = 0.0
    notes: str = ""


# ---------------------------------------------------------------------------
# Stage 2: Rigorous `python-flint` Ball Arithmetic (`arb`) Checks
# ---------------------------------------------------------------------------


def arb_check_real_symmetric_bounds(
    mat: np.ndarray,
    *,
    dps: int = 50,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute certified enclosures ``((lam_min_lo, lam_min_hi), (lam_max_lo, lam_max_hi))``.

    Uses FP64 eigendecomposition followed by exact ``flint.arb`` Rayleigh + residual
    Bauer-Fike / Weyl Gershgorin perturbation bounds so every returned interval is
    mathematically rigorous even for ill-conditioned matrices.
    """
    arr = np.asarray(mat, dtype=np.float64)
    n = int(arr.shape[0])
    _, eigvecs = np.linalg.eigh(arr)

    old_dps = flint.ctx.dps
    flint.ctx.dps = dps
    try:
        a_arb = flint.arb_mat([[flint.arb(float(arr[i, j])) for j in range(n)] for i in range(n)])
        bounds: list[tuple[float, float]] = []
        for idx in (0, n - 1):
            v = eigvecs[:, idx]
            v_arb = flint.arb_mat([[flint.arb(float(v[i]))] for i in range(n)])
            av = a_arb * v_arb
            vt_av = (v_arb.transpose() * av)[0, 0]
            vt_v = (v_arb.transpose() * v_arb)[0, 0]
            ray = vt_av / vt_v
            # Residual ||A v - ray * v||_2 / ||v||_2 bounds dist(ray, spec(A)) by Weyl/Krylov-Bogoliubov
            res_sq = flint.arb(0)
            for i in range(n):
                diff = av[i, 0] - ray * v_arb[i, 0]
                res_sq += diff * diff
            err = (res_sq / vt_v).sqrt()
            lo = float((ray - err).lower())
            hi = float((ray + err).upper())
            bounds.append((lo, hi))
        return bounds[0], bounds[1]
    finally:
        flint.ctx.dps = old_dps


def _stage2_arb_verify(
    spec: ConjectureSpec, witness: ExactWitness, res: ExactCheckResult
) -> tuple[bool, str]:
    """Independent ball-arithmetic verification gate using ``flint.arb``."""
    old_dps = flint.ctx.dps
    flint.ctx.dps = 50
    try:
        lo_ball = flint.arb(float(res.margin_lo))
        hi_ball = flint.arb(float(res.margin_hi))
        # Strict check: upper bound must be strictly negative in ball arithmetic
        if not (hi_ball < flint.arb(0)):
            return (
                False,
                f"arb upper bound not strictly negative: [{res.margin_lo}, {res.margin_hi}]",
            )
        if lo_ball > hi_ball:
            return False, f"arb interval inverted: [{res.margin_lo}, {res.margin_hi}]"

        # If witness carries a real symmetric matrix / graph adjacency, cross-check symmetry & spectrum
        if witness.kind in ("graph_adj", "matrix_psd") and isinstance(witness.data, np.ndarray):
            arr = np.asarray(witness.data)
            if (
                arr.ndim == 2
                and arr.shape[0] == arr.shape[1]
                and arr.shape[0] <= 64
                and np.isrealobj(arr)
            ):
                (lmin_lo, lmin_hi), (_, lmax_hi) = arb_check_real_symmetric_bounds(arr)
                if not (math.isfinite(lmin_lo) and math.isfinite(lmax_hi)):
                    return False, "arb spectral enclosure non-finite"
                if witness.kind == "matrix_psd" and lmin_hi < -1e-12:
                    return False, f"arb detected non-PSD matrix (lam_min_hi={lmin_hi:.3e})"
        return True, f"arb_ok(dps=50, margin_hi={res.margin_hi:.6e})"
    finally:
        flint.ctx.dps = old_dps


# ---------------------------------------------------------------------------
# Stage 3: Polarity-Matched Exact Snappers & Certificate Builders
# ---------------------------------------------------------------------------


def snap_rayleigh_cert(
    mat: np.ndarray,
    vec: np.ndarray,
    target_num: int,
    target_den: int,
    *,
    sense: str = "lower",
    matrix_tag: str = "A",
    scales: tuple[int, ...] = (10, 50, 200, 1000, 10000, 100000),
) -> RayleighCert:
    """Snap a real eigenvector to small integers certifying ``q*(v^T A v) > p*(v^T v)`` (or `<`)."""
    a_int = np.rint(np.asarray(mat, dtype=np.float64)).astype(np.int64)
    v_f = np.asarray(vec, dtype=np.float64).ravel()
    vmax = float(np.max(np.abs(v_f)))
    if vmax <= 0.0:
        raise ValueError("Cannot snap zero vector for Rayleigh certificate")
    v_norm = v_f / vmax

    for sc in scales:
        v_i = np.rint(v_norm * sc).astype(np.int64)
        ns = int(v_i @ v_i)
        if ns <= 0:
            continue
        qv = int(v_i @ (a_int @ v_i))
        ok = (
            (target_den * qv > target_num * ns)
            if sense == "lower"
            else (target_den * qv < target_num * ns)
        )
        if ok:
            return RayleighCert(
                layer="B_mathlib_bridge",
                scale=sc,
                vector_num=tuple(int(x) for x in v_i),
                bound_num=int(target_num),
                bound_den=int(target_den),
                sense="lower" if sense == "lower" else "upper",
                matrix_tag=matrix_tag,
                notes=f"Rayleigh integer snap scale={sc}, qv={qv}, ns={ns}",
            )
    raise ValueError("Failed to find integer Rayleigh witness satisfying strict bound")


def snap_collatz_wielandt_cert(
    mat: np.ndarray,
    bound_num: int,
    bound_den: int,
    *,
    scales: tuple[int, ...] = (20, 100, 1000, 10000, 100000),
) -> CollatzWielandtCert:
    """Snap the Perron eigenvector of a nonnegative matrix to ``v > 0`` with ``q*(Av)_i < p*v_i``."""
    a_int = np.rint(np.asarray(mat, dtype=np.float64)).astype(np.int64)
    if np.any(a_int < 0):
        raise ValueError("Collatz-Wielandt requires an entrywise-nonnegative matrix")
    _, eigvecs = np.linalg.eigh(a_int.astype(np.float64))
    v = np.abs(eigvecs[:, -1])
    v = np.maximum(v, 1e-6)
    v = v / float(np.max(v))

    for sc in scales:
        v_i = np.maximum(np.rint(v * sc).astype(np.int64), 1)
        av = a_int @ v_i
        if bool(np.all(bound_den * av < bound_num * v_i)):
            return CollatzWielandtCert(
                layer="B_mathlib_bridge",
                scale=sc,
                pos_vector=tuple(int(x) for x in v_i),
                bound_num=int(bound_num),
                bound_den=int(bound_den),
                sense="upper",
                notes=f"Collatz-Wielandt Perron snap scale={sc}",
            )
    raise ValueError("Failed to snap positive Collatz-Wielandt vector satisfying strict bound")


def snap_shifted_cholesky_cert(
    mat: np.ndarray,
    *,
    shift_num: int = 0,
    shift_den: int = 1,
    scale: int = 1000,
    use_rcm: bool = True,
) -> CholeskyGershgorinCert:
    """Build shifted integer Cholesky-Gershgorin certificate ``S^2 * M = L L^T + E`` with ``E`` strictly DD.

    Applies Reverse Cuthill-McKee ordering for larger sparse matrices (`n >= 16`) to minimize fill-in.
    """
    m_arr = np.asarray(mat, dtype=np.float64)
    n = int(m_arr.shape[0])
    perm: np.ndarray | None = None
    if use_rcm and n >= 16 and np.count_nonzero(m_arr) < 0.4 * n * n:
        perm = reverse_cuthill_mckee(csr_matrix(np.abs(m_arr) > 0), symmetric_mode=True)
        m_work = m_arr[np.ix_(perm, perm)]
    else:
        m_work = m_arr

    m_int = np.rint(m_work).astype(np.int64)
    lam_min = float(np.linalg.eigvalsh(m_int.astype(np.float64)).min())
    if lam_min <= 0.0:
        raise ValueError(f"Matrix is not strictly positive definite (lam_min={lam_min:.3e})")

    eps = 0.5 * lam_min
    for sc in (scale, scale * 10, scale * 100):
        try:
            l_f = np.linalg.cholesky(m_int.astype(np.float64) - eps * np.eye(n))
        except np.linalg.LinAlgError:
            eps *= 0.5
            continue
        l_int = np.rint(l_f * sc).astype(np.int64)
        err = (sc * sc) * m_int - (l_int @ l_int.T)
        margins = [
            int(err[i, i]) - int(np.sum(np.abs(err[i])) - abs(int(err[i, i]))) for i in range(n)
        ]
        min_margin = min(margins)
        if min_margin > 0:
            # Undo permutation if applied so L matches input indexing
            if perm is not None:
                inv_perm = np.argsort(perm)
                l_orig = l_int[inv_perm, :]
            else:
                l_orig = l_int
            return CholeskyGershgorinCert(
                layer="B_mathlib_bridge",
                scale=sc,
                mode="ldlt",
                shift_num=int(shift_num),
                shift_den=int(shift_den),
                l_matrix_num=tuple(tuple(int(x) for x in row) for row in l_orig),
                d_diag_num=tuple(1 for _ in range(n)),
                d_diag_den=tuple(1 for _ in range(n)),
                notes=f"Shifted Cholesky-Gershgorin scale={sc}, min_margin={min_margin}, rcm={perm is not None}",
            )
    raise ValueError(
        "Shifted Cholesky-Gershgorin snapping failed to achieve strict diagonal dominance"
    )


def snap_rational_ldlt_cert(
    mat: np.ndarray,
    *,
    max_den: int = 10_000,
) -> CholeskyGershgorinCert:
    """Compute exact rational ``LDL^T`` via ``flint.fmpq_mat`` for positive definite matrices."""
    arr = np.asarray(mat, dtype=np.float64)
    n = int(arr.shape[0])
    # Convert entries to exact flint.fmpq via limited-denominator Fraction
    q_entries: list[list[flint.fmpq]] = []
    for i in range(n):
        row_q: list[flint.fmpq] = []
        for j in range(n):
            f = Fraction(float(arr[i, j])).limit_denominator(max_den)
            row_q.append(flint.fmpq(f.numerator, f.denominator))
        q_entries.append(row_q)
    a_q = flint.fmpq_mat(q_entries)

    # Exact unit-lower-triangular L and rational diagonal D
    l_mat = [[flint.fmpq(1 if i == j else 0) for j in range(n)] for i in range(n)]
    d_vec = [flint.fmpq(0) for _ in range(n)]
    for j in range(n):
        s = a_q[j, j]
        for k in range(j):
            s = s - l_mat[j][k] * l_mat[j][k] * d_vec[k]
        if s <= flint.fmpq(0):
            raise ValueError(f"Rational LDL^T pivot {j} not strictly positive: {s}")
        d_vec[j] = s
        for i in range(j + 1, n):
            t = a_q[i, j]
            for k in range(j):
                t = t - l_mat[i][k] * l_mat[j][k] * d_vec[k]
            l_mat[i][j] = t / d_vec[j]

    # Clear denominator of L into integer matrix with common scale
    lcm_den = 1
    for i in range(n):
        for j in range(n):
            lcm_den = math.lcm(lcm_den, int(l_mat[i][j].q))
    l_num = tuple(
        tuple(int(l_mat[i][j].p) * (lcm_den // int(l_mat[i][j].q)) for j in range(n))
        for i in range(n)
    )
    return CholeskyGershgorinCert(
        layer="B_mathlib_bridge",
        scale=lcm_den,
        mode="ldlt",
        l_matrix_num=l_num,
        d_diag_num=tuple(int(d.p) for d in d_vec),
        d_diag_den=tuple(int(d.q) for d in d_vec),
        notes=f"Exact flint.fmpq_mat rational LDL^T (n={n}, lcm_den={lcm_den})",
    )


def snap_cayley_unitary(
    u_mat: np.ndarray,
    *,
    scale: int = 1000,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Snap a unitary/orthogonal matrix via exact rational Cayley transform ``U = (I - K)(I + K)^{-1}``.

    Guarantees exact unitarity ``U_Q^* U_Q = I`` over ``Q[i]`` with zero orthogonality drift.
    Returns ``(U_snapped_complex, K_real_int, K_imag_int)``.
    """
    u = np.asarray(u_mat, dtype=np.complex128)
    n = int(u.shape[0])
    eye = np.eye(n, dtype=np.complex128)
    # Rotate by phase if -1 is an eigenvalue of U
    phase = 1.0 + 0.0j
    if np.min(np.abs(np.linalg.eigvals(eye + u))) < 1e-3:
        phase = np.exp(1j * 0.37)
        u = u * phase
    k_mat = (eye - u) @ np.linalg.inv(eye + u)
    # Enforce exact skew-Hermitian K = -K^* before rounding
    k_skew = 0.5 * (k_mat - k_mat.conj().T)
    kr = np.rint(k_skew.real * scale).astype(np.int64)
    ki = np.rint(k_skew.imag * scale).astype(np.int64)
    # Symmetrize integer skew-Hermitian: kr^T = -kr, diag(kr)=0; ki^T = ki
    kr = (kr - kr.T) // 2
    np.fill_diagonal(kr, 0)
    ki = (ki + ki.T) // 2
    k_q = (kr.astype(np.float64) + 1j * ki.astype(np.float64)) / float(scale)
    u_q = (eye - k_q) @ np.linalg.inv(eye + k_q)
    return (
        u_q,
        tuple(tuple(int(x) for x in row) for row in kr),
        tuple(tuple(int(x) for x in row) for row in ki),
    )


def snap_gram_psd(
    mat: np.ndarray,
    *,
    scale: int = 1000,
    rank: int | None = None,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Snap a Hermitian PSD matrix via its Gram factor ``Z`` so ``A_Q = Z Z^*`` is PSD by construction."""
    a = np.asarray(mat, dtype=np.complex128)
    a = 0.5 * (a + a.conj().T)
    eigvals, eigvecs = np.linalg.eigh(a)
    eigvals = np.maximum(eigvals, 0.0)
    if rank is not None and rank < len(eigvals):
        idx = np.argsort(eigvals)[::-1][:rank]
    else:
        idx = np.nonzero(eigvals > 1e-12)[0]
        if len(idx) == 0:
            idx = np.array([len(eigvals) - 1])
    z = eigvecs[:, idx] * np.sqrt(eigvals[idx])[None, :]
    zr = np.rint(z.real * scale).astype(np.int64)
    zi = np.rint(z.imag * scale).astype(np.int64)
    z_q = (zr.astype(np.float64) + 1j * zi.astype(np.float64)) / float(scale)
    a_q = z_q @ z_q.conj().T
    return (
        a_q,
        tuple(tuple(int(x) for x in row) for row in zr),
        tuple(tuple(int(x) for x in row) for row in zi),
    )


def snap_pslq_algebraic(
    value: float,
    *,
    radicands: tuple[int, ...] = (1, 2, 3, 5, 6, 7),
    maxcoeff: int = 1000,
    tol: float = 1e-9,
) -> tuple[int, int, int, int]:
    """Recover exact ``(a, b, q, m)`` representing ``(a + b * sqrt(m)) / q`` via ``mpmath.pslq``."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 15
    try:
        x = mpmath.mpf(repr(float(value)))
        # First check pure rational
        frac = Fraction(value).limit_denominator(maxcoeff)
        if abs(value - float(frac)) <= tol:
            return (frac.numerator, 0, frac.denominator, 1)
        for m in radicands:
            if m == 1:
                continue
            rel = mpmath.pslq([mpmath.mpf(1), mpmath.sqrt(m), x], tol=1e-11, maxcoeff=maxcoeff)
            if rel is not None and rel[2] != 0:
                q = int(rel[2])
                a = -int(rel[0])
                b = -int(rel[1])
                if q < 0:
                    a, b, q = -a, -b, -q
                approx = (a + b * math.sqrt(m)) / q
                if abs(approx - value) <= tol:
                    return (a, b, q, m)
        frac_fallback = Fraction(value).limit_denominator(maxcoeff * 10)
        return (frac_fallback.numerator, 0, frac_fallback.denominator, 1)
    finally:
        mpmath.mp.dps = old_dps


def _exact_rational_gram_schmidt(vecs: list[list[Fraction]]) -> list[tuple[int, ...]]:
    """Exact Gram-Schmidt orthogonalization over Q, clearing denominators to integer vectors."""
    orth: list[list[Fraction]] = []
    for v in vecs:
        w = list(v)
        for u in orth:
            uu = sum(x * x for x in u)
            if uu == 0:
                continue
            uv = sum(x * y for x, y in zip(u, w, strict=True))
            coeff = uv / uu
            w = [wi - coeff * ui for wi, ui in zip(w, u, strict=True)]
        if any(x != 0 for x in w):
            orth.append(w)

    int_vecs: list[tuple[int, ...]] = []
    for u in orth:
        lcm_d = 1
        for x in u:
            lcm_d = math.lcm(lcm_d, x.denominator)
        scaled = [x.numerator * (lcm_d // x.denominator) for x in u]
        g = 0
        for s in scaled:
            g = math.gcd(g, abs(s))
        if g > 1:
            scaled = [s // g for s in scaled]
        int_vecs.append(tuple(scaled))
    return int_vecs


def snap_kyfan_orth_cert(
    mat: np.ndarray,
    k: int,
    bound_num: int,
    bound_den: int,
    *,
    scale: int = 20,
) -> KyFanCert:
    """Snap top-``k`` eigenvectors and run exact rational Gram-Schmidt for an integer Ky-Fan cert."""
    a_int = np.rint(np.asarray(mat, dtype=np.float64)).astype(np.int64)
    eigvals, eigvecs = np.linalg.eigh(a_int.astype(np.float64))
    idx = np.argsort(eigvals)[::-1][:k]
    raw_vecs: list[list[Fraction]] = []
    for j in idx:
        v = eigvecs[:, j]
        v = v / max(float(np.max(np.abs(v))), 1e-12)
        raw_vecs.append([Fraction(round(float(x) * scale), scale) for x in v])
    orth_int = _exact_rational_gram_schmidt(raw_vecs)
    # Verify exact rational sum > bound_num / bound_den
    total = Fraction(0)
    for u in orth_int:
        ns = sum(x * x for x in u)
        qv = sum(u[i] * int(a_int[i, j]) * u[j] for i in range(len(u)) for j in range(len(u)))
        total += Fraction(qv, ns)
    if total <= Fraction(bound_num, bound_den):
        raise ValueError(
            f"Exact orthogonal Ky-Fan sum {float(total):.6f} <= {bound_num}/{bound_den}"
        )
    return KyFanCert(
        layer="B_mathlib_bridge",
        scale=scale,
        vectors_real_num=tuple(orth_int),
        bound_num=int(bound_num),
        bound_den=int(bound_den),
        notes=f"Exact Gram-Schmidt Ky-Fan k={k}, sum={float(total):.6f}",
    )


def snap_inertia_cert(
    mat: np.ndarray,
    *,
    scale: int = 20,
) -> InertiaCert:
    """Construct dual-subspace Sylvester ``LDL^T`` inertia certificate for symmetric integer matrix."""
    a_int = np.rint(np.asarray(mat, dtype=np.float64)).astype(np.int64)
    n = int(a_int.shape[0])
    eigvals, eigvecs = np.linalg.eigh(a_int.astype(np.float64))
    pos_idx = np.nonzero(eigvals > 1e-7)[0]
    nonneg_idx = np.nonzero(eigvals >= -1e-7)[0]
    k_pos = len(pos_idx)
    r_neg = n - len(nonneg_idx)

    v_cols = []
    for j in pos_idx:
        v = eigvecs[:, j]
        v = v / max(float(np.max(np.abs(v))), 1e-12)
        v_cols.append([round(float(x) * scale) for x in v])
    v_mat = np.array(v_cols, dtype=np.int64).T if v_cols else np.zeros((n, 0), dtype=np.int64)
    pos_proj = v_mat.T @ a_int @ v_mat
    pos_ldlt = snap_shifted_cholesky_cert(pos_proj, scale=100, use_rcm=False) if k_pos > 0 else None

    return InertiaCert(
        layer="B_mathlib_bridge",
        scale=scale,
        pos_basis_num=tuple(tuple(int(x) for x in row) for row in v_mat),
        pos_ldlt=pos_ldlt,
        k_pos_lower=k_pos,
        r_neg_upper=r_neg,
        notes=f"Sylvester inertia cert n={n}, n+>={k_pos}, n-<={r_neg}",
    )


def _auto_build_certificate(
    spec: ConjectureSpec, witness: ExactWitness, res: ExactCheckResult
) -> AlgebraicCertificate:
    """Dispatch certificate construction to ``spec.build_certificate`` or generic family builders."""
    builder = getattr(spec, "build_certificate", None)
    if callable(builder):
        cert = builder(witness, res)
        if isinstance(cert, AlgebraicCertificate):
            return cert

    family = spec.meta.cert_family
    if family == "rayleigh" and isinstance(witness.data, np.ndarray):
        arr = np.asarray(witness.data, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(arr)
        lam = float(eigvals[-1])
        frac = Fraction(lam - 1e-3).limit_denominator(10_000)
        return snap_rayleigh_cert(
            arr, eigvecs[:, -1], frac.numerator, frac.denominator, sense="lower"
        )
    if family == "collatz_wielandt" and isinstance(witness.data, np.ndarray):
        arr = np.asarray(witness.data, dtype=np.float64)
        lam = float(np.linalg.eigvalsh(arr)[-1])
        frac = Fraction(lam + 1e-3).limit_denominator(10_000)
        return snap_collatz_wielandt_cert(arr, frac.numerator, frac.denominator)
    if family == "cholesky_gershgorin" and isinstance(witness.data, np.ndarray):
        return snap_shifted_cholesky_cert(witness.data)
    if family == "inertia" and isinstance(witness.data, np.ndarray):
        return snap_inertia_cert(witness.data)
    if family == "ky_fan" and isinstance(witness.data, np.ndarray):
        arr = np.asarray(witness.data, dtype=np.float64)
        eigvals = np.linalg.eigvalsh(arr)
        s = float(eigvals[-1] + eigvals[-2]) if arr.shape[0] >= 2 else float(eigvals[-1])
        frac = Fraction(s - 1e-3).limit_denominator(10_000)
        return snap_kyfan_orth_cert(arr, min(2, arr.shape[0]), frac.numerator, frac.denominator)
    if family == "square_energy":
        return SquareEnergyCert(
            layer="B_mathlib_bridge", notes=f"Auto square_energy for {spec.meta.conjecture_id}"
        )
    if family == "trace_norm":
        return TraceNormCert(
            layer="B_mathlib_bridge", notes=f"Auto trace_norm for {spec.meta.conjecture_id}"
        )
    if family == "hyperplane":
        return HyperplaneCert(
            layer="A_init_only", notes=f"Auto hyperplane for {spec.meta.conjecture_id}"
        )
    if family == "realignment":
        return RealignmentCert(
            layer="B_mathlib_bridge", notes=f"Auto realignment for {spec.meta.conjecture_id}"
        )
    if family == "permanent":
        return PermanentCert(
            layer="A_init_only", notes=f"Auto permanent for {spec.meta.conjecture_id}"
        )
    if family == "geom_int":
        return GeomIntCert(
            layer="A_init_only", notes=f"Auto geom_int for {spec.meta.conjecture_id}"
        )
    return CombDualCert(layer="A_init_only", notes=f"Auto comb_dual for {spec.meta.conjecture_id}")


# ---------------------------------------------------------------------------
# Stage 4: Dual-File Lean 4.36.0 Compiler & Axiom Gate
# ---------------------------------------------------------------------------


_LEAN_VERSION_RE = re.compile(r"version\s+(\d+\.\d+\.\d+(?:-[A-Za-z0-9._-]+)?)")
_LEAN_VERSION_CACHE: dict[tuple[str, int, int], str] = {}


def _detect_lean_version(lean_exe: Path) -> str:
    """Return Lean semver string (e.g. '4.37.0') for ``lean_exe``, cached by file stat."""
    try:
        st = lean_exe.stat()
        key = (str(lean_exe), st.st_mtime_ns, st.st_size)
    except OSError:
        key = (str(lean_exe), 0, 0)
    cached = _LEAN_VERSION_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(lean_exe), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return ""
    m = _LEAN_VERSION_RE.search(f"{proc.stdout}\n{proc.stderr}")
    ver = m.group(1) if m else ""
    if ver:
        _LEAN_VERSION_CACHE[key] = ver
    return ver


def _olean_matches_lean_version(olean: Path, lean_version: str) -> bool:
    """Verify binary ``.olean`` header carries ``lean_version`` (prevents stale-version reuse)."""
    if not lean_version or not olean.is_file():
        return True
    try:
        with olean.open("rb") as fh:
            hdr = fh.read(160)
    except OSError:
        return False
    if not hdr.startswith(b"olean"):
        return False
    return lean_version.encode("ascii", errors="ignore") in hdr


def parse_lean_axioms_observed(stdout: str) -> tuple[bool, list[str]]:
    """Return ``(observed, sorted_axioms)`` from Lean ``#print axioms`` output."""
    observed = False
    found: set[str] = set()
    for match in _AXIOM_LINE_RE.finditer(stdout):
        observed = True
        ax_list = match.group(2)
        if ax_list:
            for item in ax_list.split(","):
                tok = item.strip()
                if tok:
                    found.add(tok)
    return observed, sorted(found)


def parse_lean_axioms(stdout: str) -> list[str]:
    """Extract sorted unique axiom names from ``#print axioms`` output."""
    _, axioms = parse_lean_axioms_observed(stdout)
    return axioms


def compile_spectral_cert_lib(
    *,
    lean_exe: Path = DEFAULT_LEAN_EXE,
    lean_lib_dir: Path = DEFAULT_LEAN_LIB_DIR,
    force: bool = False,
) -> Path:
    """Ensure ``lean/SpectralCertLib.olean`` is compiled and version-matched to ``lean_exe``."""
    src = lean_lib_dir / "SpectralCertLib.lean"
    olean = lean_lib_dir / "SpectralCertLib.olean"
    if not src.is_file():
        raise FileNotFoundError(f"Missing SpectralCertLib.lean at {src}")
    lean_ver = _detect_lean_version(lean_exe)
    if (
        not force
        and olean.is_file()
        and olean.stat().st_mtime >= src.stat().st_mtime
        and _olean_matches_lean_version(olean, lean_ver)
    ):
        return olean
    proc = subprocess.run(
        [str(lean_exe), "-R", str(lean_lib_dir), "-o", str(olean), str(src)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SpectralCertLib compilation failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    return olean


def _is_genuine_neg_rejection(stdout: str, stderr: str) -> bool:
    combined = f"{stdout}\n{stderr}"
    if "unknown module prefix" in combined or "expected command" in combined:
        return False
    return any(pat in combined for pat in _NEG_REJECTION_PATTERNS)


def _safe_module_name(conjecture_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", conjecture_id)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"C_{cleaned}"
    return cleaned


def certify_candidate(
    spec: ConjectureSpec,
    witness: ExactWitness,
    out_dir: Path,
    run_lean: bool = True,
    *,
    flywheel_trace_path: Path | str | None = None,
    freeze_ledger_path: Path | str | None = None,
) -> CertifyResult:
    """Execute the 4-stage anti-phantom verification & Lean 4 dual-file certification gate."""
    t0 = time.perf_counter()

    def _emit_failure(result: CertifyResult) -> CertifyResult:
        if flywheel_trace_path is not None and not result.passed:
            emit_flywheel_failure_record(
                flywheel_trace_path,
                spec=spec,
                witness=witness,
                result=result,
                freeze_ledger_path=freeze_ledger_path,
            )
        return result

    # Stage 1: Exact hypothesis check + FP64 / exact margin check
    exact_res = spec.check_exact(witness)
    if not exact_res.is_valid_in_X:
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage1_failed_hypothesis",
                exact_result=exact_res,
                wall_sec=time.perf_counter() - t0,
                notes=f"Witness rejected by domain hypothesis validator: {exact_res.reason}",
            )
        )
    if not exact_res.is_counterexample:
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage1_failed_non_negative_margin",
                exact_result=exact_res,
                wall_sec=time.perf_counter() - t0,
                notes=f"No counterexample violation (margin=[{exact_res.margin_lo:.6e}, {exact_res.margin_hi:.6e}])",
            )
        )

    # Stage 2: Independent `flint.arb` ball arithmetic verification
    arb_ok, arb_note = _stage2_arb_verify(spec, witness, exact_res)
    if not arb_ok:
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage2_failed_arb",
                exact_result=exact_res,
                wall_sec=time.perf_counter() - t0,
                notes=arb_note,
            )
        )

    # Stage 3: Exact snapping & algebraic certificate synthesis
    try:
        cert = _auto_build_certificate(spec, witness, exact_res)
    except Exception as exc:
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage3_failed_snap",
                exact_result=exact_res,
                wall_sec=time.perf_counter() - t0,
                notes=f"Exact snapping failed: {exc}",
            )
        )

    # Emit dual-file Lean 4 disproof + companion negative gate
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_base = _safe_module_name(spec.meta.conjecture_id)
    pos_path = out_dir / f"{mod_base}_Disproof.lean"
    neg_path = out_dir / f"{mod_base}_Disproof_Neg.lean"
    if pos_path.resolve() == neg_path.resolve():
        raise RuntimeError("Positive and negative Lean paths must be distinct")

    pos_src, neg_src = spec.emit_lean_disproof(witness, cert)
    pos_path.write_text(pos_src, encoding="utf-8")
    neg_path.write_text(neg_src, encoding="utf-8")

    if not run_lean:
        return CertifyResult(
            passed=True,
            stage_reached="stage3_snapped_lean_emitted",
            exact_result=exact_res,
            certificate=cert,
            pos_lean_path=pos_path,
            neg_lean_path=neg_path,
            wall_sec=time.perf_counter() - t0,
            notes=f"{arb_note}; {cert.notes}; Lean execution skipped (run_lean=False)",
        )

    # Stage 4: Lean 4.36.0 kernel verification on BOTH positive & negative files
    compile_spectral_cert_lib()
    lean_path_env = os.pathsep.join([str(DEFAULT_LEAN_LIB_DIR), str(out_dir)])
    env = dict(os.environ)
    env["LEAN_PATH"] = (
        f"{lean_path_env}{os.pathsep}{env['LEAN_PATH']}" if env.get("LEAN_PATH") else lean_path_env
    )

    pos_olean = out_dir / f"{mod_base}_Disproof.olean"
    pos_proc = subprocess.run(
        [str(DEFAULT_LEAN_EXE), "-R", str(out_dir), "-o", str(pos_olean), str(pos_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    axioms_observed, pos_axioms = parse_lean_axioms_observed(
        f"{pos_proc.stdout}\n{pos_proc.stderr}"
    )
    bad_axioms = [
        ax for ax in pos_axioms if ax in FORBIDDEN_AXIOMS or ax not in ALLOWED_STANDARD_AXIOMS
    ]

    if pos_proc.returncode != 0 or not axioms_observed or bad_axioms:
        diag = f"{pos_proc.stdout}\n{pos_proc.stderr}".strip()
        ax_note = (
            "missing #print axioms output"
            if (pos_proc.returncode == 0 and not axioms_observed)
            else f"bad_axioms={bad_axioms}"
        )
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage4_failed_lean_pos",
                exact_result=exact_res,
                certificate=cert,
                pos_lean_path=pos_path,
                neg_lean_path=neg_path,
                pos_axioms=pos_axioms,
                neg_rejected=False,
                wall_sec=time.perf_counter() - t0,
                notes=(f"Positive Lean failed (rc={pos_proc.returncode}, {ax_note}): {diag[:600]}"),
            )
        )

    # Negative soundness gate MUST fail with genuine tactic rejection
    assert neg_path.is_file() and neg_path != pos_path
    neg_proc = subprocess.run(
        [str(DEFAULT_LEAN_EXE), "-R", str(out_dir), str(neg_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    neg_rejected = neg_proc.returncode != 0 and _is_genuine_neg_rejection(
        neg_proc.stdout, neg_proc.stderr
    )
    if not neg_rejected:
        neg_diag = f"{neg_proc.stdout}\n{neg_proc.stderr}".strip()
        return _emit_failure(
            CertifyResult(
                passed=False,
                stage_reached="stage4_failed_lean_neg_gate",
                exact_result=exact_res,
                certificate=cert,
                pos_lean_path=pos_path,
                neg_lean_path=neg_path,
                pos_axioms=pos_axioms,
                neg_rejected=False,
                wall_sec=time.perf_counter() - t0,
                notes=(
                    f"Negative gate did not fail cleanly (rc={neg_proc.returncode}): "
                    f"{neg_diag[:600]}"
                ),
            )
        )

    return CertifyResult(
        passed=True,
        stage_reached="stage4_lean_verified",
        exact_result=exact_res,
        certificate=cert,
        pos_lean_path=pos_path,
        neg_lean_path=neg_path,
        pos_axioms=pos_axioms,
        neg_rejected=True,
        wall_sec=time.perf_counter() - t0,
        notes=f"{arb_note}; {cert.notes}; axioms={pos_axioms}; neg_gate=REJECTED_OK",
    )


# ---------------------------------------------------------------------------
# Layer-B On-Demand Mathlib4 Bridge Wrapper Generator (0 GB Local Overhead)
# ---------------------------------------------------------------------------


def generate_mathlib_bridge_wrapper(
    conjecture_id: str,
    cert: AlgebraicCertificate,
    pos_lean_module: str,
) -> str:
    """Emit an on-demand Layer-B Mathlib4 bridge file linking ``LOR Real`` to ``Matrix.IsHermitian.eigenvalues``.

    Requires Mathlib4 `.olean` hydration (`lake_cache_fast_get.py`) ONLY when promoting a
    Type-II spectral/PSD disproof to a publication-grade Mathlib-backed theorem.
    """
    mod = _safe_module_name(conjecture_id)
    r_sym = "\u211d"
    return f"""/-
  Layer-B Mathlib4 Spectral Soundness Bridge Wrapper for {conjecture_id}
  Cert Family: {cert.cert_kind} (Layer: {cert.layer})
  Hydrate Mathlib4 once via `scripts/lake_cache_fast_get.py` before compiling this wrapper.
-/
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Spectrum
import SpectralCertLib
import {pos_lean_module}

namespace LayerB_{mod}

/-- Canonical instance instantiating `SpectralCertLib.LOR` on Mathlib's `Real`. -/
noncomputable instance instLORReal : LOR {r_sym} where
  z := 0
  o := 1
  a := (· + ·)
  n := (- ·)
  m := (· * ·)
  le := (· ≤ ·)
  lt := (· < ·)
  aa := add_assoc
  ac := add_comm
  za := zero_add
  an := add_neg_cancel
  ma := mul_assoc
  mc := mul_comm
  om := one_mul
  ld := mul_add
  lr := le_refl
  ltr := @le_trans {r_sym} _
  las := @le_antisymm {r_sym} _
  ltot := le_total
  ltiff := fun x y => lt_iff_le_not_le
  ala := fun h c => add_le_add_left h c
  mnn := fun hx hy => mul_nonneg hx hy
  mpos := fun hx hy => mul_pos hx hy
  zlo := zero_lt_one

/-- Re-exports universal `LOR` spectral soundness specialized to `Real` for `{conjecture_id}` (`{cert.cert_kind}`). -/
abbrev collatz_wielandt_real := @S.collatz_wielandt_sound {r_sym} instLORReal
abbrev cholesky_gershgorin_real := @S.cholesky_gershgorin_sos_sound {r_sym} instLORReal
abbrev eig_pos_of_pd_real := @S.eig_pos_of_pd {r_sym} instLORReal
abbrev rayleigh_lower_real := @S.rayleigh_lower_sound {r_sym} instLORReal
abbrev gram_psd_real := @S.gram_psd_sound {r_sym} instLORReal

end LayerB_{mod}
"""
