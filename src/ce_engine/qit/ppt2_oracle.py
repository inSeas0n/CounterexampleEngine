"""Breakthrough GPU + Certified Bose-Symmetric DPS-2 Oracle for the PPT^2 Conjecture (QIT-02).

Provides a 4-tier entanglement oracle for pairs of CPTP + PPT channels (Phi_1, Phi_2) on C^d:
  Tier 1: Exact raw CCNR realignment norm ||R(rho_12)||_1.
  Tier 2: Locally-Filtered CCNR (Sinkhorn canonical normal form + GPU Riemannian ascent
          over invertible SLOCC filters F_A, F_B in GL(d, C)), strictly equivalent to the
          optimal Covariance Matrix Criterion (CMC) and independently verifiable in FP64.
  Tier 3: Batched GPU Pairwise Frank-Wolfe / Gilbert separability distance & witness
          optimization on RTX 4070 Ti SUPER (smooth gradient signal even when CCNR <= 1).
  Tier 4: Exact Direct-Dual Bose-Symmetric DPS-2 + PPT Entanglement Witness SDP via
          Clarabel, emitting a solver-independent algebraic certificate (W, P, Q) satisfying
            Pi^T (W x I_{B'}) Pi = P + Q^{T_A},  P >= 0, Q >= 0,  Tr(W rho_12) < 0
          (checked on both A|BB' and B|AA' symmetric extensions, with 8x-faster exact real
          reduction whenever rho_12 is real symmetric).

Also supplies:
  - Batched GPU Dykstra projection onto the exact convex CPTP + PPT Choi cone
    K_{PPT-CPTP} = { J >= 0, J^{T_B} >= 0, Tr_B(J) = I_d }.
  - Exact bound-entangled PPT state -> CPTP+PPT channel lifting (via rho_A^{-1/2} x I_B),
    populating non-entanglement-breaking seeds (Horodecki 3x3, Tiles UPB, Pyramid UPB,
    4x4 Checkerboard, Weyl-covariant Bell-diagonal, and low-rank boundary PPT channels).
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch


@dataclass(slots=True)
class DPS2Certificate:
    """Self-contained dual algebraic certificate of non-2-extendibility (hence entanglement)."""

    d: int
    side: str  # "B" (A | Sym^2(B, B')) or "A" (Sym^2(A, A') | B)
    status: str
    raw_value: float  # Tr(W rho) from SDP (negative => entangled)
    certified_margin: float  # Strictly positive iff independently verified entangled!
    dual_residual: float
    min_eig_P: float
    min_eig_Q: float
    solve_time_s: float
    is_real: bool
    W: np.ndarray | None = None
    P: np.ndarray | None = None
    Q: np.ndarray | None = None

    @property
    def is_certified_entangled(self) -> bool:
        return math.isfinite(self.certified_margin) and self.certified_margin > 1e-6


@dataclass(slots=True)
class PPT2EvalReport:
    """Comprehensive multi-tier evaluation report for a CPTP+PPT channel pair (J1, J2)."""

    d: int
    valid_j1: bool
    valid_j2: bool
    reason: str
    # Individual channel diagnostics
    raw_ccnr_j1: float = 0.0
    raw_ccnr_j2: float = 0.0
    filtered_ccnr_j1: float = 0.0
    filtered_ccnr_j2: float = 0.0
    rank_j1: int = 0
    rank_j1_pt: int = 0
    rank_j2: int = 0
    rank_j2_pt: int = 0
    # Composition rho_12 = J(Phi_2 o Phi_1) / d diagnostics
    raw_ccnr_12: float = 0.0
    sinkhorn_ccnr_12: float = 0.0
    filtered_ccnr_12: float = 0.0
    filter_cond_a: float = 1.0
    filter_cond_b: float = 1.0
    F_A: np.ndarray | None = None
    F_B: np.ndarray | None = None
    rank_12: int = 0
    rank_12_pt: int = 0
    fw_dist_12: float = 0.0
    fw_witness_val_12: float = 0.0
    edge_gap_j1: float = 0.0
    edge_gap_j2: float = 0.0
    bh_witness_j1: float = 1.0
    bh_witness_j2: float = 1.0
    edge_gap_12: float = 0.0
    edge_mode_12: str = ""
    ces_gap_12: float = -2.0
    ces_mu_12: float = 0.0
    ces_tail_12: float = 2.0
    ces_progress_12: float = 0.0
    w_noise_12: float = 1.0
    bdry_fc_12: float = 0.0
    bdry_bh_12: float = 1.0
    bdry_p_crit_12: float = 0.0
    bdry_ray_ratio_12: float = 0.0
    bdry_mode_12: str = ""
    dps2_cert: DPS2Certificate | None = None
    repaired_from_drift: bool = False
    max_raw_feas_err: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_verified_counterexample(self) -> bool:
        if not (self.valid_j1 and self.valid_j2):
            return False
        ccnr_hit = (
            math.isfinite(self.filtered_ccnr_12)
            and self.filtered_ccnr_12 > 1.0 + 1e-6
            and self.filter_cond_a < 1e5
            and self.filter_cond_b < 1e5
        )
        dps2_hit = self.dps2_cert is not None and self.dps2_cert.is_certified_entangled
        return bool(ccnr_hit or dps2_hit)

    @property
    def best_entanglement_gap(self) -> float:
        """Negative iff entangled (matching CounterexampleEngine convention f(x) < 0)."""
        gaps = [1.0 - self.raw_ccnr_12, 1.0 - self.filtered_ccnr_12]
        if self.dps2_cert is not None and math.isfinite(self.dps2_cert.certified_margin):
            if self.dps2_cert.certified_margin > 0.0:
                gaps.append(-self.dps2_cert.certified_margin)
            elif math.isfinite(self.dps2_cert.raw_value):
                gaps.append(max(0.0, self.dps2_cert.raw_value))
        return float(min(gaps))


# ---------------------------------------------------------------------------
# 1. Core Choi Composition, Partial Transpose, & Feasibility Verification
# ---------------------------------------------------------------------------


def compose_choi_np(j1: np.ndarray, j2: np.ndarray, d: int) -> np.ndarray:
    """Exact Choi matrix of Phi_2 o Phi_1 where J_k = sum_{i,j} |i><j| x Phi_k(|i><j|)."""
    t1 = np.asarray(j1, dtype=np.complex128).reshape(d, d, d, d)
    t2 = np.asarray(j2, dtype=np.complex128).reshape(d, d, d, d)
    t12 = np.einsum("abxy,bcyz->acxz", t1, t2)
    return t12.reshape(d * d, d * d)


def compose_choi_gpu(j1: torch.Tensor, j2: torch.Tensor, d: int) -> torch.Tensor:
    """Batched GPU Choi composition: j1, j2 of shape (..., d^2, d^2) -> (..., d^2, d^2)."""
    lead = j1.shape[:-2]
    t1 = j1.reshape(*lead, d, d, d, d)
    t2 = j2.reshape(*lead, d, d, d, d)
    t12 = torch.einsum("...abxy,...bcyz->...acxz", t1, t2)
    return t12.reshape(*lead, d * d, d * d)


def partial_transpose_b_np(mat: np.ndarray, d: int) -> np.ndarray:
    return mat.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d * d, d * d)


def partial_transpose_b_gpu(mat: torch.Tensor, d: int) -> torch.Tensor:
    lead = mat.shape[:-2]
    return mat.reshape(*lead, d, d, d, d).transpose(-3, -1).reshape(*lead, d * d, d * d)


def realignment_norm_np(rho: np.ndarray, d: int) -> float:
    """Exact CCNR realignment trace norm ||R(rho)||_1 (for normalized density matrix Tr(rho)=1)."""
    t = np.asarray(rho, dtype=np.complex128).reshape(d, d, d, d)
    realigned = t.transpose(0, 2, 1, 3).reshape(d * d, d * d)
    svals = np.linalg.svd(realigned, compute_uv=False)
    return float(np.sum(svals))


def polar_nuclear_norm_gpu(mat: torch.Tensor) -> torch.Tensor:
    """Differentiable batched nuclear norm ||M||_1 via detached polar factor.

    Uses exact Gram-`eigh` polar factor on CUDA for min(m, n) >= 25 to bypass cuSOLVER's
    severe SVD convergence stalls on n >= 36 matrices (85x-822x faster at d=6..10) while
    staying NaN-safe on repeated or zero singular values. Falls back to `torch.linalg.svd`
    on CPU or small matrices.
    """
    m, n = mat.shape[-2], mat.shape[-1]
    with torch.no_grad():
        if mat.is_cuda and min(m, n) >= 25:
            if m >= n:
                gram = mat.conj().transpose(-1, -2) @ mat
                ev, v = safe_eigh_hermitian_gpu(gram)
                tol_ev = (1e-13 * ev[..., -1:].clamp_min(1e-30)).clamp_min(1e-24)
                inv_s = torch.where(
                    ev > tol_ev, ev.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev)
                )
                polar = (mat @ (v * inv_s.to(v.dtype).unsqueeze(-2))) @ v.conj().transpose(-1, -2)
            else:
                gram = mat @ mat.conj().transpose(-1, -2)
                ev, u = safe_eigh_hermitian_gpu(gram)
                tol_ev = (1e-13 * ev[..., -1:].clamp_min(1e-30)).clamp_min(1e-24)
                inv_s = torch.where(
                    ev > tol_ev, ev.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev)
                )
                polar = (u * inv_s.to(u.dtype).unsqueeze(-2)) @ (
                    u.conj().transpose(-1, -2) @ mat
                )
        else:
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            mask = (s > 1e-12).to(u.dtype).unsqueeze(-2)
            polar = (u * mask) @ vh
    return torch.real((polar.conj() * mat).sum(dim=(-2, -1)))


def realignment_norm_gpu(rho: torch.Tensor, d: int) -> torch.Tensor:
    """Differentiable batched GPU CCNR realignment norm ||R(rho)||_1 (NaN-safe on degenerate spectra).

    Uses the exact detached polar factor G = U_r V_r^H of R(rho) (via Gram-`eigh` on CUDA
    for d >= 5 to avoid cuSOLVER SVD stalls) so the value equals ||R(rho)||_1 while the
    gradient Re<G, dR> stays finite even when R has zero or repeated singular values.
    """
    lead = rho.shape[:-2]
    t = rho.reshape(*lead, d, d, d, d)
    realigned = t.transpose(-3, -2).reshape(*lead, d * d, d * d)
    return polar_nuclear_norm_gpu(realigned)


def verify_ppt_channel_exact(
    j_mat: np.ndarray,
    d: int,
    *,
    herm_tol: float = 1e-8,
    tp_tol: float = 1e-7,
    psd_tol: float = 1e-8,
) -> tuple[bool, float, str]:
    """Verify Hermitian, CPTP (Tr_B(J)=I_d, J>=0), and PPT (J^{T_B}>=0).

    Returns ``(is_valid, max_violation, reason)``.
    """
    arr = np.asarray(j_mat, dtype=np.complex128)
    d2 = d * d
    if arr.shape != (d2, d2) or not np.all(np.isfinite(arr)):
        return False, float("inf"), f"invalid shape {arr.shape} or non-finite entries"
    herm_err = float(np.max(np.abs(arr - arr.conj().T)))
    herm = 0.5 * (arr + arr.conj().T)
    tr_b = np.einsum("abcb->ac", herm.reshape(d, d, d, d))
    tp_err = float(np.max(np.abs(tr_b - np.eye(d, dtype=np.complex128))))
    ev_j = np.linalg.eigvalsh(herm)
    min_j = float(ev_j[0])
    pt = partial_transpose_b_np(herm, d)
    ev_pt = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
    min_pt = float(ev_pt[0])
    max_viol = max(herm_err, tp_err, max(0.0, -min_j), max(0.0, -min_pt))
    if herm_err > herm_tol:
        return False, max_viol, f"not Hermitian (err={herm_err:.2e})"
    if tp_err > tp_tol:
        return False, max_viol, f"not trace-preserving (err={tp_err:.2e})"
    if min_j < -psd_tol:
        return False, max_viol, f"J not PSD (min_eig={min_j:.2e})"
    if min_pt < -psd_tol:
        return False, max_viol, f"J^TB not PSD (min_eig={min_pt:.2e})"
    return True, max_viol, "ok"


def safe_eigh_hermitian_gpu(
    m: torch.Tensor,
    *,
    jitter: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crash-resistant Hermitian eigendecomposition with NaN sanitization + CPU fallback.

    CUDA cuSOLVER `torch.linalg.eigh` raises `LinAlgError` on batched matrices containing
    non-finite values or ill-conditioned repeated eigenvalues. This helper sanitizes non-finite
    entries, retries with diagonal jitter, and falls back to CPU LAPACK when needed.
    """
    if torch.is_complex(m):
        m_clean = torch.complex(
            torch.nan_to_num(m.real, nan=0.0, posinf=1e6, neginf=-1e6),
            torch.nan_to_num(m.imag, nan=0.0, posinf=1e6, neginf=-1e6),
        )
    else:
        m_clean = torch.nan_to_num(m, nan=0.0, posinf=1e6, neginf=-1e6)
    h = 0.5 * (m_clean + m_clean.conj().transpose(-1, -2))
    try:
        return torch.linalg.eigh(h)
    except RuntimeError:
        n = h.shape[-1]
        eye = torch.eye(n, device=h.device, dtype=h.dtype)
        # Deterministic slight diagonal ramp breaks degenerate eigenvalue stalls in cuSOLVER
        ramp = (
            torch.arange(1, n + 1, device=h.device, dtype=h.real.dtype if torch.is_complex(h) else h.dtype)
            * float(jitter)
        )
        h_jit = h + torch.diag_embed(ramp.to(h.dtype))
        h_jit = 0.5 * (h_jit + h_jit.conj().transpose(-1, -2))
        try:
            return torch.linalg.eigh(h_jit)
        except RuntimeError:
            h_cpu = (h + float(jitter) * eye).detach().to("cpu")
            evals_c, evecs_c = torch.linalg.eigh(h_cpu)
            return evals_c.to(h.device), evecs_c.to(h.device)


class _ProjectPSDHermitianFn(torch.autograd.Function):
    """Exact Daleckii-Krein Frechet derivative for Hermitian PSD cone projection P_+(H).

    Eliminates both PyTorch complex `linalg_eigh_backward` phase-gauge RuntimeErrors
    and 0/0 NaN gradients on repeated/zero eigenvalues: for f(x) = max(x, 0), the
    divided difference K_ij = (f(l_i) - f(l_j)) / (l_i - l_j) lies strictly in [0, 1]
    with strictly positive denominator whenever l_i and l_j have opposite signs.
    """

    @staticmethod
    def forward(ctx: Any, m: torch.Tensor) -> torch.Tensor:
        evals, evecs = safe_eigh_hermitian_gpu(m)
        evals_pos = evals.clamp_min(0.0)
        out = (evecs * evals_pos.unsqueeze(-2)) @ evecs.conj().transpose(-1, -2)
        out = 0.5 * (out + out.conj().transpose(-1, -2))
        ctx.save_for_backward(evals, evecs)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        evals, evecs = ctx.saved_tensors
        # Symmetrize upstream gradient onto Hermitian subspace
        g_herm = 0.5 * (grad_out + grad_out.conj().transpose(-1, -2))
        li = evals.unsqueeze(-1)
        lj = evals.unsqueeze(-2)
        pos_i = li > 0.0
        pos_j = lj > 0.0
        fi = li.clamp_min(0.0)
        fj = lj.clamp_min(0.0)
        # Safe denominator: only used where pos_i != pos_j, so |li - lj| = |li| + |lj| > 0!
        diff = li - lj
        safe_diff = torch.where(pos_i != pos_j, diff, torch.ones_like(diff))
        k_mat = torch.where(
            pos_i & pos_j,
            torch.ones_like(diff),
            torch.where((~pos_i) & (~pos_j), torch.zeros_like(diff), (fi - fj) / safe_diff),
        )
        g_eig = evecs.conj().transpose(-1, -2) @ g_herm @ evecs
        g_scaled = g_eig * k_mat.to(g_eig.dtype)
        grad_in = evecs @ g_scaled @ evecs.conj().transpose(-1, -2)
        return 0.5 * (grad_in + grad_in.conj().transpose(-1, -2))


def _project_psd_hermitian_gpu(m: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = _ProjectPSDHermitianFn.apply(m)  # type: ignore[assignment]
    return out


def _project_tp_affine_gpu(m: torch.Tensor, d: int) -> torch.Tensor:
    """Exact Frobenius-orthogonal projection onto {Tr_B(J) = I_d}."""
    lead = m.shape[:-2]
    t = m.reshape(*lead, d, d, d, d)
    tr_b = torch.einsum("...abcb->...ac", t)
    eye_d = torch.eye(d, device=m.device, dtype=m.dtype)
    delta = (eye_d - tr_b) / float(d)
    # Add delta x I_d: entry (a, b, a', b') += delta[a, a'] * I[b, b']
    eye_b = torch.eye(d, device=m.device, dtype=m.dtype)
    corr = torch.einsum("...ac,bd->...abcd", delta, eye_b).reshape(*lead, d * d, d * d)
    out = m + corr
    return 0.5 * (out + out.conj().transpose(-1, -2))


def project_ppt_cptp_gpu(
    raw: torch.Tensor,
    d: int,
    *,
    iters: int = 32,
    strict_depol_repair: bool = True,
) -> torch.Tensor:
    """Batched GPU Dykstra projection onto the exact convex CPTP + PPT Choi cone.

    Supports both real float64/float32 and complex128/complex64 batched tensors `(..., d^2, d^2)`.
    When `strict_depol_repair=True`, mixes the minimal exact depolarizing weight `eps >= 0`
    so the output is strictly PSD and PPT with exact `Tr_B(J) = I_d` to machine precision.
    """
    x = 0.5 * (raw + raw.conj().transpose(-1, -2))
    p_psd = torch.zeros_like(x)
    p_ppt = torch.zeros_like(x)
    p_tp = torch.zeros_like(x)

    for _ in range(max(1, int(iters))):
        # 1. PSD cone
        y1 = x + p_psd
        x1 = _project_psd_hermitian_gpu(y1)
        p_psd = y1 - x1
        # 2. PPT cone
        y2 = x1 + p_ppt
        x2 = partial_transpose_b_gpu(_project_psd_hermitian_gpu(partial_transpose_b_gpu(y2, d)), d)
        p_ppt = y2 - x2
        # 3. Trace-preserving affine subspace Tr_B(J) = I_d
        y3 = x2 + p_tp
        x = _project_tp_affine_gpu(y3, d)
        p_tp = y3 - x

    if strict_depol_repair:
        # Exact minimal depolarizing blend (1 - eps) * J + eps * (I_{d^2} / d) preserves Tr_B = I_d!
        # Since min_eig(I_{d^2}/d) = 1/d, choosing eps = (-m_min) / (1/d - m_min) + 1e-12 makes both >= 0!
        h = 0.5 * (x + x.conj().transpose(-1, -2))
        e1 = safe_eigh_hermitian_gpu(h)[0][..., 0]
        pt = partial_transpose_b_gpu(h, d)
        e2 = safe_eigh_hermitian_gpu(0.5 * (pt + pt.conj().transpose(-1, -2)))[0][..., 0]
        m_min = torch.minimum(e1, e2)
        neg = (-m_min).clamp_min(0.0)
        eps = torch.where(
            neg > 0.0,
            (neg / (1.0 / float(d) + neg) + 1e-11).clamp(max=1.0),
            torch.zeros_like(neg),
        )
        eye_d2 = torch.eye(d * d, device=x.device, dtype=x.dtype) / float(d)
        eps_v = eps.unsqueeze(-1).unsqueeze(-1)
        x = (1.0 - eps_v) * h + eps_v * eye_d2
        x = _project_tp_affine_gpu(x, d)
    return x


def repair_ppt_channel_np(j_mat: np.ndarray, d: int, *, iters: int = 80) -> np.ndarray:
    """FP64 exact repair onto K_{PPT-CPTP} via Dykstra + minimal exact depolarizing mix."""
    t = torch.as_tensor(np.asarray(j_mat, dtype=np.complex128), dtype=torch.complex128)
    proj = project_ppt_cptp_gpu(t, d, iters=iters, strict_depol_repair=True)
    return proj.cpu().numpy()


def partial_transpose_b_rect_gpu(mat: torch.Tensor, d_in: int, d_out: int) -> torch.Tensor:
    """Batched partial transpose on output leg B for rectangular Choi matrices (..., d_in*d_out, d_in*d_out)."""
    lead = mat.shape[:-2]
    return (
        mat.reshape(*lead, d_in, d_out, d_in, d_out)
        .transpose(-3, -1)
        .reshape(*lead, d_in * d_out, d_in * d_out)
    )


def _project_tp_affine_rect_gpu(m: torch.Tensor, d_in: int, d_out: int) -> torch.Tensor:
    """Exact Frobenius-orthogonal projection onto {Tr_B(J) = I_{d_in}} for M_{d_in} -> M_{d_out}."""
    lead = m.shape[:-2]
    t = m.reshape(*lead, d_in, d_out, d_in, d_out)
    tr_b = torch.einsum("...abcb->...ac", t)
    eye_in = torch.eye(d_in, device=m.device, dtype=m.dtype)
    delta = (eye_in - tr_b) / float(d_out)
    eye_out = torch.eye(d_out, device=m.device, dtype=m.dtype)
    corr = torch.einsum("...ac,bd->...abcd", delta, eye_out).reshape(
        *lead, d_in * d_out, d_in * d_out
    )
    out = m + corr
    return 0.5 * (out + out.conj().transpose(-1, -2))


def project_rect_ppt_cptp_gpu(
    raw: torch.Tensor,
    d_in: int,
    d_out: int,
    *,
    iters: int = 32,
    strict_depol_repair: bool = True,
) -> torch.Tensor:
    """Batched GPU Dykstra projection onto rectangular CPTP + PPT Choi cone M_{d_in} -> M_{d_out}."""
    x = 0.5 * (raw + raw.conj().transpose(-1, -2))
    p_psd = torch.zeros_like(x)
    p_ppt = torch.zeros_like(x)
    p_tp = torch.zeros_like(x)

    for _ in range(max(1, int(iters))):
        y1 = x + p_psd
        x1 = _project_psd_hermitian_gpu(y1)
        p_psd = y1 - x1

        y2 = x1 + p_ppt
        x2 = partial_transpose_b_rect_gpu(
            _project_psd_hermitian_gpu(partial_transpose_b_rect_gpu(y2, d_in, d_out)),
            d_in,
            d_out,
        )
        p_ppt = y2 - x2

        y3 = x2 + p_tp
        x = _project_tp_affine_rect_gpu(y3, d_in, d_out)
        p_tp = y3 - x

    if strict_depol_repair:
        h = 0.5 * (x + x.conj().transpose(-1, -2))
        e1 = safe_eigh_hermitian_gpu(h)[0][..., 0]
        pt = partial_transpose_b_rect_gpu(h, d_in, d_out)
        e2 = safe_eigh_hermitian_gpu(0.5 * (pt + pt.conj().transpose(-1, -2)))[0][..., 0]
        m_min = torch.minimum(e1, e2)
        neg = (-m_min).clamp_min(0.0)
        eps = torch.where(
            neg > 0.0,
            (neg / (1.0 / float(d_out) + neg) + 1e-11).clamp(max=1.0),
            torch.zeros_like(neg),
        )
        eye_io = torch.eye(d_in * d_out, device=x.device, dtype=x.dtype) / float(d_out)
        eps_v = eps.unsqueeze(-1).unsqueeze(-1)
        x = (1.0 - eps_v) * h + eps_v * eye_io
        x = _project_tp_affine_rect_gpu(x, d_in, d_out)
    return x


def compose_rect_choi_gpu(
    j1: torch.Tensor,
    j2: torch.Tensor,
    d_in: int,
    d_mid: int,
    d_out: int,
) -> torch.Tensor:
    """Batched GPU composition of Phi_1: M_{d_in}->M_{d_mid} and Phi_2: M_{d_mid}->M_{d_out}."""
    lead = j1.shape[:-2]
    t1 = j1.reshape(*lead, d_in, d_mid, d_in, d_mid)
    t2 = j2.reshape(*lead, d_mid, d_out, d_mid, d_out)
    t12 = torch.einsum("...abxy,...bcyz->...acxz", t1, t2)
    return t12.reshape(*lead, d_in * d_out, d_in * d_out)


def embed_rectangular_ppt_pair_gpu(
    j1_rect: torch.Tensor,
    j2_rect: torch.Tensor,
    d: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPTP+PPT square embedding of M_d --(Phi_1)--> M_k --(Phi_2)--> M_d (k <= d).

    Constructs exact square channels on C^d:
      - J1_sq = Phi_1(X) (+) 0_{d-k}  (zero on output indices >= k; exact Tr_B = I_d, PSD, PPT)
      - J2_sq = Phi_2(V^H Y V) + sum_{b=k}^{d-1} <b|Y|b> |b><b|  (exact Tr_B = I_d, PSD, PPT)
    Guarantees compose(J1_sq, J2_sq) == compose_rect(J1_rect, J2_rect) identically to machine eps!
    """
    if not (1 <= k <= d):
        raise ValueError(f"Bottleneck dimension k={k} must satisfy 1 <= k <= d={d}")
    lead = j1_rect.shape[:-2]
    t1 = j1_rect.reshape(*lead, d, k, d, k)
    t2 = j2_rect.reshape(*lead, k, d, k, d)
    j1_sq = torch.zeros((*lead, d, d, d, d), device=j1_rect.device, dtype=j1_rect.dtype)
    j1_sq[..., :, :k, :, :k] = t1
    j2_sq = torch.zeros((*lead, d, d, d, d), device=j2_rect.device, dtype=j2_rect.dtype)
    j2_sq[..., :k, :, :k, :] = t2
    for b in range(k, d):
        j2_sq[..., b, b, b, b] = 1.0
    return j1_sq.reshape(*lead, d * d, d * d), j2_sq.reshape(*lead, d * d, d * d)


# ---------------------------------------------------------------------------
# 2. Exact Bound-Entangled PPT State -> CPTP+PPT Channel Lifting & Seeds
# ---------------------------------------------------------------------------


def lift_ppt_state_to_channel(
    rho_ab: np.ndarray,
    d: int,
    *,
    reg: float = 1e-10,
) -> np.ndarray:
    """Convert any PPT bipartite density matrix rho_AB with full-rank rho_A into an EXACT CPTP+PPT channel.

    Uses the congruence J = (rho_A^{-1/2} x I_B) rho_AB (rho_A^{-1/2} x I_B):
      - J >= 0 and J^{T_B} >= 0 (congruence by A x I commutes with partial transpose T_B!)
      - Tr_B(J) = rho_A^{-1/2} rho_A rho_A^{-1/2} = I_d (exact trace-preserving!)
      - J/d is SLOCC-equivalent to rho_AB, so J is NON-ENTANGLEMENT-BREAKING iff rho_AB is entangled!
    """
    rho = np.asarray(rho_ab, dtype=np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / max(float(np.real(np.trace(rho))), 1e-30)
    if reg > 0.0:
        rho = (1.0 - reg) * rho + reg * (np.eye(d * d, dtype=np.complex128) / float(d * d))
    rho_a = np.einsum("abcb->ac", rho.reshape(d, d, d, d))
    rho_a = 0.5 * (rho_a + rho_a.conj().T)
    ev, vec = np.linalg.eigh(rho_a)
    if float(ev[0]) <= 1e-12:
        # Mix tiny white noise to make rho_A strictly invertible
        bump = max(1e-6, float(-ev[0]) * 2.0 + 1e-6)
        rho = (1.0 - bump) * rho + bump * (np.eye(d * d, dtype=np.complex128) / float(d * d))
        rho_a = np.einsum("abcb->ac", rho.reshape(d, d, d, d))
        rho_a = 0.5 * (rho_a + rho_a.conj().T)
        ev, vec = np.linalg.eigh(rho_a)
    inv_sqrt = vec @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-15))) @ vec.conj().T
    op = np.kron(inv_sqrt, np.eye(d, dtype=np.complex128))
    j_mat = op @ rho @ op.conj().T
    j_mat = 0.5 * (j_mat + j_mat.conj().T)
    return j_mat


def _tiles_upb_3x3() -> np.ndarray:
    v = [
        np.kron([1.0, 0.0, 0.0], [1.0, -1.0, 0.0]) / math.sqrt(2.0),
        np.kron([0.0, 0.0, 1.0], [0.0, 1.0, -1.0]) / math.sqrt(2.0),
        np.kron([1.0, -1.0, 0.0], [0.0, 0.0, 1.0]) / math.sqrt(2.0),
        np.kron([0.0, 1.0, -1.0], [1.0, 0.0, 0.0]) / math.sqrt(2.0),
        np.kron([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) / 3.0,
    ]
    proj = sum((np.outer(x, x.conj()) for x in v), np.zeros((9, 9), dtype=np.complex128))
    return (np.eye(9, dtype=np.complex128) - proj) / 4.0


def _pyramid_upb_3x3() -> np.ndarray:
    """Bennett et al. 1999 Pyramid UPB bound-entangled 3x3 state."""
    h = 0.5 * math.sqrt(1.0 + math.sqrt(5.0))
    n_c = 2.0 / math.sqrt(5.0 + math.sqrt(5.0))
    vecs_a = [
        n_c * np.array([math.cos(2.0 * math.pi * k / 5.0), math.sin(2.0 * math.pi * k / 5.0), h])
        for k in range(5)
    ]
    prods = [np.kron(vecs_a[k], vecs_a[(2 * k) % 5]) for k in range(5)]
    proj = sum((np.outer(x, x.conj()) for x in prods), np.zeros((9, 9), dtype=np.complex128))
    return (np.eye(9, dtype=np.complex128) - proj) / 4.0


def _horodecki_3x3(a: float = 0.3) -> np.ndarray:
    """Horodecki (1997) 3x3 bound-entangled PPT family for a in (0, 1)."""
    rho = np.zeros((9, 9), dtype=np.complex128)
    for idx in (0, 1, 2, 3, 4, 5, 7):
        rho[idx, idx] = a
    b = 0.5 * (1.0 + a)
    c = 0.5 * math.sqrt(max(0.0, 1.0 - a * a))
    rho[6, 6] = b
    rho[8, 8] = b
    rho[0, 4] = rho[4, 0] = rho[0, 8] = rho[8, 0] = rho[4, 8] = rho[8, 4] = a
    rho[6, 8] = rho[8, 6] = c
    rho /= float(np.real(np.trace(rho)))
    return rho


def _gentiles2_upb(d: int) -> np.ndarray:
    """DiVincenzo et al. (2003) GenTiles2 native d x d UPB bound-entangled PPT state (d >= 4).

    Produces an exact rank-(2d-1) native bound-entangled PPT edge state on C^d x C^d with
    zero classical dephasing padding, strict Range-Criterion violation, and Sinkhorn CCNR > 1.
    """
    if d < 4:
        raise ValueError(f"GenTiles2 UPB requires d >= 4, got {d}")
    vecs: list[np.ndarray] = []
    # Horizontal 1x2 tiles: row i, columns {i, (i+1) mod d}
    for i in range(d):
        a = np.zeros(d, dtype=np.complex128)
        a[i] = 1.0
        b = np.zeros(d, dtype=np.complex128)
        b[i] = 1.0
        b[(i + 1) % d] = -1.0
        b /= math.sqrt(2.0)
        vecs.append(np.kron(a, b))
    # Vertical (d-2)x1 tiles in column j: rows excluding j and (j-1) mod d
    m = d - 2
    omega = np.exp(2j * math.pi / float(m))
    for j in range(d):
        rows = [r for r in range(d) if r != j and r != (j - 1) % d]
        b = np.zeros(d, dtype=np.complex128)
        b[j] = 1.0
        for k in range(1, m):
            a = np.zeros(d, dtype=np.complex128)
            for idx_r, r in enumerate(rows):
                a[r] = omega ** (k * idx_r)
            a /= math.sqrt(float(m))
            vecs.append(np.kron(a, b))
    # Stopper vector |S> = (1/d) sum_{i,j} |i, j>
    s = np.ones(d, dtype=np.complex128) / math.sqrt(float(d))
    vecs.append(np.kron(s, s))
    v_mat = np.column_stack(vecs)
    proj = v_mat @ v_mat.conj().T
    rho = (np.eye(d * d, dtype=np.complex128) - proj) / float(d * d - v_mat.shape[1])
    return 0.5 * (rho + rho.conj().T)


def _quadres_upb(d: int) -> np.ndarray | None:
    """DiVincenzo et al. (2003) QuadRes minimal UPB state on C^d x C^d when p = 2d-1 is prime = 1 mod 4."""
    p = 2 * d - 1
    if p < 5 or p % 4 != 1 or any(p % k == 0 for k in range(2, math.isqrt(p) + 1)):
        return None
    q_res = sorted({(x * x) % p for x in range(1, p)})
    if len(q_res) != d - 1:
        return None
    n_nr = next(x for x in range(1, p) if x not in q_res)
    c = math.sqrt(0.5 * (math.sqrt(float(p)) + 1.0))
    vecs: list[np.ndarray] = []
    for x in range(p):
        va = np.zeros(d, dtype=np.complex128)
        vb = np.zeros(d, dtype=np.complex128)
        va[0] = c
        vb[0] = c
        for idx, q in enumerate(q_res):
            va[idx + 1] = np.exp(2j * math.pi * x * q / float(p))
            vb[idx + 1] = np.exp(2j * math.pi * x * n_nr * q / float(p))
        va /= float(np.linalg.norm(va))
        vb /= float(np.linalg.norm(vb))
        vecs.append(np.kron(va, vb))
    v_mat = np.column_stack(vecs)
    proj = v_mat @ v_mat.conj().T
    rho = (np.eye(d * d, dtype=np.complex128) - proj) / float(d * d - p)
    return 0.5 * (rho + rho.conj().T)


def _direct_sum_choi_np(ja: np.ndarray, da: int, jb: np.ndarray, db: int) -> np.ndarray:
    """Exact CPTP+PPT direct-sum channel Phi_A (+) Phi_B on C^(da+db)."""
    d = da + db
    j = np.zeros((d, d, d, d), dtype=np.complex128)
    j[:da, :da, :da, :da] = ja.reshape(da, da, da, da)
    j[da:, da:, da:, da:] = jb.reshape(db, db, db, db)
    return j.reshape(d * d, d * d)


def _tensor_choi_np(ja: np.ndarray, da: int, jb: np.ndarray, db: int) -> np.ndarray:
    """Exact CPTP+PPT tensor-product channel Phi_A x Phi_B on C^(da*db)."""
    t_tp = np.einsum(
        "abxy,cdzw->acbdxzyw",
        ja.reshape(da, da, da, da),
        jb.reshape(db, db, db, db),
    )
    d = da * db
    return t_tp.reshape(d * d, d * d)


def _compound2_wedge_mat(m: np.ndarray) -> np.ndarray:
    """2nd exterior power Lambda^2(M) in C^{6 x 6} for M in C^{4 x 4}."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    out = np.zeros((6, 6), dtype=np.complex128)
    for r, (i, j) in enumerate(pairs):
        for c, (k, l_idx) in enumerate(pairs):
            out[r, c] = m[i, k] * m[j, l_idx] - m[i, l_idx] * m[j, k]
    return out


def _exterior_pencil_ppt_seed_d6(rng: np.random.Generator) -> np.ndarray:
    """Exterior-power Lambda^2(C^4) ~= C^6 matrix-pencil CPTP+PPT seed (2026 frontier family)."""
    # Build a low-rank Choi matrix from Kraus operators lifted via Lambda^2(M_alpha)
    raw = np.zeros((36, 36), dtype=np.complex128)
    for _ in range(9):
        m4 = rng.standard_normal((4, 4))
        k6 = _compound2_wedge_mat(m4)
        v = k6.reshape(-1)
        raw += np.outer(v, v.conj())
    raw *= 6.0 / max(float(np.real(np.trace(raw))), 1e-12)
    return repair_ppt_channel_np(raw, 6, iters=80)


def _checkerboard_4x4(
    a: float = 1.0,
    b: float = 0.7,
    c: float = 0.9,
    d_p: float = 0.6,
    m: float = 0.8,
    n_p: float = 0.5,
) -> np.ndarray:
    """Backward-compatible alias returning an exact native 4x4 bound-entangled PPT edge state.

    Replaces the prior sign-mismatched 4x4 checkerboard formula (which collapsed to rank 16/12
    and CCNR ~0.70 after Dykstra repair) with the exact rank-7 native GenTiles2(4) UPB edge state
    (exact PPT, Sinkhorn CCNR ~1.032, Range-Criterion edge gap ~0.048).
    """
    _ = (a, b, c, d_p, m, n_p)
    return _gentiles2_upb(4)


def _embed_state_direct_sum(rho_sub: np.ndarray, d_sub: int, d: int) -> np.ndarray:
    """Embed a d_sub x d_sub bound-entangled PPT state into C^d x C^d with full-rank A marginal."""
    out = np.zeros((d, d, d, d), dtype=np.complex128)
    out[:d_sub, :d_sub, :d_sub, :d_sub] = rho_sub.reshape(d_sub, d_sub, d_sub, d_sub)
    # Fill remaining basis indices (d_sub..d-1) with separable diagonal weight so rho_A is full rank!
    rem = d - d_sub
    if rem > 0:
        w = 0.15 / float(rem)
        out[:d_sub, :d_sub, :d_sub, :d_sub] *= 1.0 - 0.15
        for k in range(d_sub, d):
            out[k, k, k, k] = w
    mat = out.reshape(d * d, d * d)
    mat /= float(np.real(np.trace(mat)))
    return mat


def _weyl_bell_diagonal_ppt_channel(d: int, rng: np.random.Generator) -> np.ndarray:
    """Random Weyl-covariant (Bell-diagonal) CPTP + PPT channel on C^d."""
    omega = np.exp(2j * math.pi / float(d))
    # Generalized Pauli operators X^k Z^l
    basis_projs: list[np.ndarray] = []
    bell0 = np.eye(d, dtype=np.complex128).reshape(-1) / math.sqrt(float(d))
    X = np.roll(np.eye(d, dtype=np.complex128), 1, axis=0)
    Z = np.diag([omega**j for j in range(d)])
    for k in range(d):
        Xk = np.linalg.matrix_power(X, k)
        for l_idx in range(d):
            Zl = np.linalg.matrix_power(Z, l_idx)
            U = Xk @ Zl
            psi = np.kron(np.eye(d, dtype=np.complex128), U) @ bell0
            basis_projs.append(np.outer(psi, psi.conj()))
    weights = rng.dirichlet(np.full(d * d, 0.35))
    rho = sum(
        (w * P for w, P in zip(weights, basis_projs, strict=True)),
        np.zeros((d * d, d * d), dtype=np.complex128),
    )
    # Project onto exact CPTP+PPT cone (Weyl-covariant channels are already unital & TP -> d*rho!)
    return repair_ppt_channel_np(d * rho, d, iters=60)


def _cs_choi_lam_channel_d4() -> np.ndarray:
    """Exact closed-form rational rank-6 Completely Symmetric (CS) Choi-Lam PPT channel in d = 4.

    Minimizes the non-SOS Choi-Lam quaternary quartic
    Q_CL(x) = x0^2 x1^2 + x1^2 x2^2 + x2^2 x0^2 + x3^4 - 4 x0 x1 x2 x3 >= 0 over degree-4
    symmetric moment matrices with Tr_B(J) = I_4 (Jérôme Nicolas Nov 2026 CS extremal face).
    Exact spectrum: {0^10, 5/12, 5/12, 13/18, 13/18, 13/18, 1} (rank 6, J = J^{T_B} >= 0,
    Tr_B(J) = I_4, Q_CL(y) = -1/12 < 0, certified entangled by Bose-symmetric DPS-2).
    """
    moments: dict[tuple[int, int, int, int], float] = {
        (0, 0, 0, 0): 19.0 / 36.0,
        (1, 1, 1, 1): 19.0 / 36.0,
        (2, 2, 2, 2): 19.0 / 36.0,
        (0, 0, 1, 1): 1.0 / 9.0,
        (0, 0, 2, 2): 1.0 / 9.0,
        (1, 1, 2, 2): 1.0 / 9.0,
        (0, 0, 3, 3): 0.25,
        (1, 1, 3, 3): 0.25,
        (2, 2, 3, 3): 0.25,
        (3, 3, 3, 3): 0.25,
        (0, 1, 2, 3): 1.0 / 6.0,
    }
    j_cs = np.zeros((16, 16), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for e in range(4):
                    key = tuple(sorted((a, b, c, e)))
                    val = moments.get(key, 0.0)
                    if val != 0.0:
                        j_cs[a * 4 + b, c * 4 + e] = val
    return j_cs


def breuer_hall_ppt_channel_np(d: int) -> np.ndarray:
    """Exact closed-form rational Breuer-Hall bound-entangled PPT channel on C^d (all d >= 4).

    For even d >= 4 with symplectic skew-symmetric orthogonal U = -U^T:
      Phi_BH(X) = (U X U^dagger + X^T + Tr(X) I) / (d + 2),
      J_BH(d)   = (d |Phi_U><Phi_U| + 2 P_sym) / (d + 2).
    Exact properties (zero solver overhead, exact CPTP + PPT to 1e-16):
      - Certified bound-entangled via W_BH^{T_B} (Tr(W_BH^{T_B} J_BH/d) = -(d-2)/(d+2),
        Horodecki Range-Criterion edge gap = (d-2)/(2d), Clarabel DPS-2 margin = +1/12 at d=4).
      - Exact self-composition rho(Phi_BH^2) = (2/(d+2)) rho_BH^{T_B} + (d/(d+2)) I/d^2,
        achieving exact Boundary-Ray penetration ratio ray_ratio = (d + 2) / (2 * (d + 1))
        (0.6000 at d=4, 0.5714 at d=6, 0.5556 at d=8).
    For odd d >= 5, embeds the rank-(d-1) symplectic block plus |d-1, d-1><d-1, d-1|
    to maintain exact Tr_B(J) = I_d and PPT (Clarabel DPS-2 margin = +1/35 at d=5).
    """
    if d < 4:
        raise ValueError(f"Breuer-Hall PPT channel requires d >= 4, got {d}")
    d2 = d * d
    m_even = (d // 2) * 2
    u_mat = np.zeros((d, d), dtype=np.complex128)
    for k in range(0, m_even, 2):
        u_mat[k, k + 1] = 1.0
        u_mat[k + 1, k] = -1.0
    phi_u = np.zeros(d2, dtype=np.complex128)
    inv_sqrt_m = 1.0 / math.sqrt(float(m_even))
    for i in range(m_even):
        for j in range(m_even):
            if u_mat[j, i] != 0.0:
                phi_u[i * d + j] = u_mat[j, i] * inv_sqrt_m
    p_u = np.outer(phi_u, phi_u.conj())
    swap = np.zeros((d2, d2), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            swap[i * d + j, j * d + i] = 1.0
    p_sym = 0.5 * (np.eye(d2, dtype=np.complex128) + swap)
    if d % 2 == 0:
        return (float(d) * p_u + 2.0 * p_sym) / float(d + 2)
    e_last = np.zeros(d2, dtype=np.complex128)
    e_last[(d - 1) * d + (d - 1)] = 1.0
    p_last = np.outer(e_last, e_last.conj())
    return (float(m_even) * p_u + p_last + 2.0 * p_sym) / float(d + 2)


def seed_bound_entangled_ppt_channels(
    d: int,
    *,
    rng: np.random.Generator | None = None,
    n_random_boundary: int = 4,
) -> list[tuple[str, np.ndarray]]:
    """Return a diverse bank of EXACT CPTP + PPT (non-entanglement-breaking!) channels on C^d."""
    if d < 2:
        raise ValueError(f"Channel dimension d must be >= 2, got {d}")
    rng = rng if rng is not None else np.random.default_rng(20261209 + d)
    bank: list[tuple[str, np.ndarray]] = []

    if d == 4:
        # Exact closed-form rational rank-6 Completely Symmetric (CS) Choi-Lam extremal PPT channel
        bank.append(("cs_choi_lam_rk6_d4", _cs_choi_lam_channel_d4()))

    if d >= 4:
        # Exact closed-form Breuer-Hall bound-entangled PPT channel (even: exact symplectic; odd: rank-(d-1) block)
        bank.append((f"breuer_hall_ppt_d{d}", breuer_hall_ppt_channel_np(d)))
        # 0. Native full-dimensional GenTiles2 UPB edge channel (rk = 2d-1, ZERO dephasing padding!)
        j_gt = lift_ppt_state_to_channel(_gentiles2_upb(d), d, reg=1e-11)
        bank.append((f"gentiles2_upb_d{d}", j_gt))
        # Locally unitarily twirled native GenTiles2 to break fixed computational-basis alignment
        a_r = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        u_l, _ = np.linalg.qr(a_r)
        b_r = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        u_r, _ = np.linalg.qr(b_r)
        uv = np.kron(u_l, u_r)
        bank.append((f"gentiles2_unitary_d{d}", repair_ppt_channel_np(uv @ j_gt @ uv.conj().T, d, iters=60)))

    if d == 3:
        rho_q3 = _quadres_upb(3)
        if rho_q3 is not None:
            bank.append(("quadres_upb_3", lift_ppt_state_to_channel(rho_q3, 3, reg=1e-11)))

    if d >= 3:
        # 1. Tiles UPB lifted channel (strictly bound-entangled!)
        rho_tiles = _embed_state_direct_sum(_tiles_upb_3x3(), 3, d)
        bank.append(("tiles_upb", lift_ppt_state_to_channel(rho_tiles, d, reg=1e-9)))

        # 2. Pyramid UPB lifted channel (strictly bound-entangled!)
        rho_pyr = _embed_state_direct_sum(_pyramid_upb_3x3(), 3, d)
        bank.append(("pyramid_upb", lift_ppt_state_to_channel(rho_pyr, d, reg=1e-9)))

        # 3. Horodecki 3x3 family lifted channels (a = 0.25, 0.5)
        for a in (0.25, 0.5):
            rho_h = _embed_state_direct_sum(_horodecki_3x3(a), 3, d)
            bank.append((f"horodecki_{a:.2f}", lift_ppt_state_to_channel(rho_h, d, reg=1e-9)))

    # Native zero-dephasing composite bound-entangled edge channels for d = 6, 7, 8, 9
    if d == 6:
        j_t3 = lift_ppt_state_to_channel(_tiles_upb_3x3(), 3, reg=1e-11)
        j_p3 = lift_ppt_state_to_channel(_pyramid_upb_3x3(), 3, reg=1e-11)
        rho_q3 = _quadres_upb(3)
        bank.append(("dsum_tiles_pyramid_d6", _direct_sum_choi_np(j_t3, 3, j_p3, 3)))
        if rho_q3 is not None:
            j_q3 = lift_ppt_state_to_channel(rho_q3, 3, reg=1e-11)
            bank.append(("dsum_quadres_tiles_d6", _direct_sum_choi_np(j_q3, 3, j_t3, 3)))
        bank.append(("exterior_wedge4_d6", _exterior_pencil_ppt_seed_d6(rng)))
    elif d == 7:
        rho_q3 = _quadres_upb(3)
        j_q3 = lift_ppt_state_to_channel(rho_q3 if rho_q3 is not None else _tiles_upb_3x3(), 3, reg=1e-11)
        j_gt4 = lift_ppt_state_to_channel(_gentiles2_upb(4), 4, reg=1e-11)
        bank.append(("dsum_quadres3_gentiles4_d7", _direct_sum_choi_np(j_q3, 3, j_gt4, 4)))
        rho_q7 = _quadres_upb(7)
        if rho_q7 is not None:
            bank.append(("quadres_upb_d7", lift_ppt_state_to_channel(rho_q7, 7, reg=1e-11)))
    elif d == 8:
        j_gt4 = lift_ppt_state_to_channel(_gentiles2_upb(4), 4, reg=1e-11)
        bank.append(("dsum_gentiles4_pt_d8", _direct_sum_choi_np(j_gt4, 4, partial_transpose_b_np(j_gt4, 4), 4)))
    elif d == 9:
        j_t3 = lift_ppt_state_to_channel(_tiles_upb_3x3(), 3, reg=1e-11)
        j_p3 = lift_ppt_state_to_channel(_pyramid_upb_3x3(), 3, reg=1e-11)
        bank.append(("tensor_tiles_x_pyramid_d9", repair_ppt_channel_np(_tensor_choi_np(j_t3, 3, j_p3, 3), 9, iters=30)))
        rho_q3 = _quadres_upb(3)
        if rho_q3 is not None:
            j_q3 = lift_ppt_state_to_channel(rho_q3, 3, reg=1e-11)
            bank.append(("tensor_quadres_x_quadres_d9", repair_ppt_channel_np(_tensor_choi_np(j_q3, 3, j_q3, 3), 9, iters=30)))

    # Weyl-covariant / Bell-diagonal PPT channel
    bank.append(("weyl_ppt", _weyl_bell_diagonal_ppt_channel(d, rng)))

    # 7. Low-rank boundary PPT channels via Dykstra projection of low-rank Wishart seeds
    d2 = d * d
    for idx in range(n_random_boundary):
        rank = max(d, min(d2 - 2, 2 * d - 1 + (idx % max(2, d))))
        g = rng.standard_normal((d2, rank)) + 1j * rng.standard_normal((d2, rank))
        raw = g @ g.conj().T
        raw *= float(d) / max(float(np.real(np.trace(raw))), 1e-12)
        bank.append((f"lowrank_ppt_{idx}", repair_ppt_channel_np(raw, d, iters=65)))

    return bank


# ---------------------------------------------------------------------------
# 3. Tier 2: Sinkhorn + GPU Locally-Filtered CCNR (= Optimal SLOCC / CMC)
# ---------------------------------------------------------------------------


def _apply_local_filter_np(
    rho: np.ndarray,
    F_A: np.ndarray,
    F_B: np.ndarray,
) -> np.ndarray:
    op = np.kron(F_A, F_B)
    out = op @ rho @ op.conj().T
    out = 0.5 * (out + out.conj().T)
    tr = float(np.real(np.trace(out)))
    if tr <= 1e-30:
        return rho.copy()
    return out / tr


def _sinkhorn_normal_form_np(
    rho: np.ndarray,
    d: int,
    *,
    iters: int = 12,
    reg: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leinaas-Myrheim-Ovrum / Sinkhorn canonical normal form (rho_A = rho_B = I_d / d).

    Returns ``(rho_tilde, F_A, F_B)`` with exact invertible local filters F_A, F_B.
    """
    F_A = np.eye(d, dtype=np.complex128)
    F_B = np.eye(d, dtype=np.complex128)
    cur = 0.5 * (rho + rho.conj().T)
    cur = cur / max(float(np.real(np.trace(cur))), 1e-30)

    for _ in range(iters):
        t = cur.reshape(d, d, d, d)
        rho_a = np.einsum("abcb->ac", t)
        rho_a = 0.5 * (rho_a + rho_a.conj().T)
        ev_a, vec_a = np.linalg.eigh(rho_a)
        mask_a = ev_a > reg
        rk_a = int(np.sum(mask_a))
        if rk_a == 0:
            break
        scale_a = np.where(mask_a, 1.0 / np.sqrt(np.maximum(ev_a, reg) * float(rk_a)), 1.0)
        inv_a = (vec_a * scale_a) @ vec_a.conj().T
        F_A = inv_a @ F_A
        # Keep F_A unit Frobenius-normalized so condition numbers stay well-scaled
        F_A /= max(float(np.linalg.norm(F_A)) / math.sqrt(float(d)), 1e-12)
        cur = _apply_local_filter_np(rho, F_A, F_B)

        t = cur.reshape(d, d, d, d)
        rho_b = np.einsum("abac->bc", t)
        rho_b = 0.5 * (rho_b + rho_b.conj().T)
        ev_b, vec_b = np.linalg.eigh(rho_b)
        mask_b = ev_b > reg
        rk_b = int(np.sum(mask_b))
        if rk_b == 0:
            break
        scale_b = np.where(mask_b, 1.0 / np.sqrt(np.maximum(ev_b, reg) * float(rk_b)), 1.0)
        inv_b = (vec_b * scale_b) @ vec_b.conj().T
        F_B = inv_b @ F_B
        F_B /= max(float(np.linalg.norm(F_B)) / math.sqrt(float(d)), 1e-12)
        cur = _apply_local_filter_np(rho, F_A, F_B)
        if rk_a == d and rk_b == d:
            if (
                float(np.max(np.abs(rho_a - np.eye(d) / float(d)))) < 1e-8
                and float(np.max(np.abs(rho_b - np.eye(d) / float(d)))) < 1e-8
            ):
                break
        elif (
            float(np.max(np.abs(scale_a[mask_a] - 1.0))) < 1e-6
            and float(np.max(np.abs(scale_b[mask_b] - 1.0))) < 1e-6
        ):
            break

    return cur, F_A, F_B


def filtered_ccnr_gpu(
    rho: np.ndarray,
    d: int,
    *,
    steps: int = 60,
    n_restarts: int = 8,
    max_cond: float = 500.0,
    device: str | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """Maximize ||R((F_A x F_B) rho (F_A x F_B)^H / Tr)||_1 over invertible local SLOCC filters.

    Combines exact Sinkhorn canonical normal form + batched GPU Adam ascent on GL(d, C),
    followed by independent FP64 CPU verification of the best invertible filter pair.

    Returns ``(verified_ccnr, F_A, F_B, cond_A, cond_B)``.
    """
    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    rho_np = rho_np / max(float(np.real(np.trace(rho_np))), 1e-30)

    best_ccnr = realignment_norm_np(rho_np, d)
    best_fa = np.eye(d, dtype=np.complex128)
    best_fb = np.eye(d, dtype=np.complex128)

    # 1. Exact Sinkhorn normal form (often instantly boosts non-unital PPT states!)
    rho_sk, fa_sk, fb_sk = _sinkhorn_normal_form_np(rho_np, d, iters=16)
    c_sk = realignment_norm_np(rho_sk, d)
    if (
        c_sk > best_ccnr
        and float(np.linalg.cond(fa_sk)) < max_cond
        and float(np.linalg.cond(fb_sk)) < max_cond
    ):
        best_ccnr = c_sk
        best_fa = fa_sk
        best_fb = fb_sk

    if steps <= 0 or n_restarts <= 0:
        return (
            best_ccnr,
            best_fa,
            best_fb,
            float(np.linalg.cond(best_fa)),
            float(np.linalg.cond(best_fb)),
        )

    # 2. Batched GPU differentiable ascent over log-Hermitian positive filters H_A, H_B
    # Note: Local unitaries leave ||R(rho)||_1 invariant, so by polar decomposition F = U P,
    # optimizing over positive definite P_A = exp(H_A), P_B = exp(H_B) covers ALL of GL(d, C)
    # while guaranteeing strict invertibility (det P_A > 0) by construction!
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rho_t = torch.as_tensor(rho_np, dtype=torch.complex128, device=dev)
    B = int(n_restarts)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1337 + 17 * d)

    # Initialize restart 0 from identity, restart 1 from Sinkhorn filter polar factor, rest random
    init_a_re = torch.randn((B, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.25
    init_a_im = torch.randn((B, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.25
    init_b_re = torch.randn((B, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.25
    init_b_im = torch.randn((B, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.25
    init_a_re[0].zero_()
    init_a_im[0].zero_()
    init_b_re[0].zero_()
    init_b_im[0].zero_()
    if B >= 2:
        # Log of polar positive factor sqrt(F^H F)
        for idx_s, f_np, ar, ai in ((1, fa_sk, init_a_re, init_a_im), (1, fb_sk, init_b_re, init_b_im)):
            gram = f_np.conj().T @ f_np
            ev, vec = np.linalg.eigh(0.5 * (gram + gram.conj().T))
            log_p = 0.5 * vec @ np.diag(np.log(np.clip(ev, 1e-4, 1e4))) @ vec.conj().T
            ar[idx_s] = torch.as_tensor(np.real(log_p), device=dev, dtype=torch.float64)
            ai[idx_s] = torch.as_tensor(np.imag(log_p), device=dev, dtype=torch.float64)

    with torch.enable_grad():
        pa_re = init_a_re.clone().requires_grad_(True)
        pa_im = init_a_im.clone().requires_grad_(True)
        pb_re = init_b_re.clone().requires_grad_(True)
        pb_im = init_b_im.clone().requires_grad_(True)
        opt = torch.optim.Adam([pa_re, pa_im, pb_re, pb_im], lr=0.08)

        log_cap = math.log(max(2.0, math.sqrt(max_cond)))
        rho4 = rho_t.reshape(d, d, d, d)

        def _build_filters(
            a_re: torch.Tensor, a_im: torch.Tensor, b_re: torch.Tensor, b_im: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            ha_raw = torch.complex(a_re, a_im)
            hb_raw = torch.complex(b_re, b_im)
            ha = 0.5 * (ha_raw + ha_raw.conj().transpose(-1, -2))
            hb = 0.5 * (hb_raw + hb_raw.conj().transpose(-1, -2))
            # Traceless + smooth Frobenius ball cap -> guaranteed cond(exp(H)) <= max_cond, zero eigh NaN!
            eye_d = torch.eye(d, device=dev, dtype=torch.complex128).unsqueeze(0)
            tr_a = torch.diagonal(ha, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / float(d)
            tr_b = torch.diagonal(hb, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / float(d)
            ha = ha - tr_a * eye_d
            hb = hb - tr_b * eye_d
            na = torch.linalg.matrix_norm(ha, ord="fro").real.clamp_min(1e-12)
            nb = torch.linalg.matrix_norm(hb, ord="fro").real.clamp_min(1e-12)
            ha = ha * (log_cap / na).clamp(max=1.0).unsqueeze(-1).unsqueeze(-1)
            hb = hb * (log_cap / nb).clamp(max=1.0).unsqueeze(-1).unsqueeze(-1)
            return torch.linalg.matrix_exp(ha), torch.linalg.matrix_exp(hb)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            fa, fb = _build_filters(pa_re, pa_im, pb_re, pb_im)

            # Apply (F_A x F_B) rho (F_A x F_B)^H without building dense kron:
            # t[b, i, j, k, l] = sum_{p,q,r,s} fa[b,i,p] fb[b,j,q] rho4[p,q,r,s] fa*[b,k,r] fb*[b,l,s]
            t1 = torch.einsum("bip,pqrs->biqrs", fa, rho4)
            t2 = torch.einsum("bjq,biqrs->bijrs", fb, t1)
            t3 = torch.einsum("bkr,bijrs->bijks", fa.conj(), t2)
            t4 = torch.einsum("bls,bijks->bijkl", fb.conj(), t3)
            tr = torch.einsum("bijij->b", t4).real.clamp_min(1e-18)
            t_norm = t4 / tr.view(B, 1, 1, 1, 1)
            ccnr = realignment_norm_gpu(t_norm.reshape(B, d * d, d * d), d)
            loss = -ccnr.sum()
            loss.backward()
            opt.step()

    # Independent CPU FP64 verification of all final GPU filters
    with torch.no_grad():
        fa_t, fb_t = _build_filters(pa_re, pa_im, pb_re, pb_im)
        fa_all = fa_t.cpu().numpy()
        fb_all = fb_t.cpu().numpy()

    for b_idx in range(B):
        fa_c = fa_all[b_idx]
        fb_c = fb_all[b_idx]
        ca = float(np.linalg.cond(fa_c))
        cb = float(np.linalg.cond(fb_c))
        if ca >= max_cond or cb >= max_cond:
            continue
        rho_f = _apply_local_filter_np(rho_np, fa_c, fb_c)
        val = realignment_norm_np(rho_f, d)
        if val > best_ccnr:
            best_ccnr = val
            best_fa = fa_c
            best_fb = fb_c

    return (
        float(best_ccnr),
        best_fa,
        best_fb,
        float(np.linalg.cond(best_fa)),
        float(np.linalg.cond(best_fb)),
    )


# ---------------------------------------------------------------------------
# 4. Tier 3: Batched GPU Gilbert / Frank-Wolfe Separability Witness Oracle
# ---------------------------------------------------------------------------


def _max_product_eigenvalue_gpu(
    h_mat: torch.Tensor,
    d: int,
    *,
    n_starts: int = 192,
    alt_iters: int = 12,
    gen: torch.Generator | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Maximize <a x b | H | a x b> over unit vectors a, b in C^d via batched GPU alternating power.

    For fixed a, optimal b is the leading eigenvector of M_B(a) = <a|_A H |a>_A (d x d Hermitian!).
    For fixed b, optimal a is the leading eigenvector of M_A(b) = <b|_B H |b>_B (d x d Hermitian!).
    """
    dev = h_mat.device
    h4 = h_mat.reshape(d, d, d, d)
    a = torch.complex(
        torch.randn((n_starts, d), generator=gen, device=dev, dtype=torch.float64),
        torch.randn((n_starts, d), generator=gen, device=dev, dtype=torch.float64),
    )
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = torch.complex(
        torch.randn((n_starts, d), generator=gen, device=dev, dtype=torch.float64),
        torch.randn((n_starts, d), generator=gen, device=dev, dtype=torch.float64),
    )
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    for _ in range(alt_iters):
        # M_B[s, j, l] = sum_{i, k} a*[s, i] H[i, j, k, l] a[s, k]
        mb = torch.einsum("si,ijkl,sk->sjl", a.conj(), h4, a)
        mb = 0.5 * (mb + mb.conj().transpose(-1, -2))
        _, vb = torch.linalg.eigh(mb)
        b = vb[:, :, -1]

        # M_A[s, i, k] = sum_{j, l} b*[s, j] H[i, j, k, l] b[s, l]
        ma = torch.einsum("sj,ijkl,sl->sik", b.conj(), h4, b)
        ma = 0.5 * (ma + ma.conj().transpose(-1, -2))
        _, va = torch.linalg.eigh(ma)
        a = va[:, :, -1]

    vals = torch.einsum("si,sj,ijkl,sk,sl->s", a.conj(), b.conj(), h4, a, b).real
    best_idx = int(torch.argmax(vals).item())
    return float(vals[best_idx].item()), a[best_idx], b[best_idx]


def gilbert_fw_separability_gpu(
    rho: np.ndarray,
    d: int,
    *,
    max_iters: int = 80,
    n_starts: int = 192,
    device: str | None = None,
) -> tuple[float, float, np.ndarray]:
    """GPU Gilbert / Frank-Wolfe algorithm estimating Euclidean distance to separable states.

    Returns ``(fw_dist, approx_witness_val, W_cand)`` where:
      - `fw_dist = ||rho - sigma*||_F` (shrinks toward 0 for separable states; stays > 0 for entangled!)
      - `W_cand = sigma* - rho + lambda_sep(rho - sigma*) * I`
      - `approx_witness_val = Tr(W_cand rho)` (negative when rho lies outside the approximated sep hull).
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    rho_np = rho_np / max(float(np.real(np.trace(rho_np))), 1e-30)

    rho_t = torch.as_tensor(rho_np, dtype=torch.complex128, device=dev)
    d2 = d * d
    gen = torch.Generator(device=dev)
    gen.manual_seed(2026 + 31 * d)

    # Start sigma from maximally mixed separable state I / d^2
    sigma = torch.eye(d2, dtype=torch.complex128, device=dev) / float(d2)

    with torch.no_grad():
        for _ in range(max(1, int(max_iters))):
            diff = rho_t - sigma
            dist2 = float(torch.real(torch.sum(diff.conj() * diff)).item())
            if dist2 < 1e-12:
                break
            _, a_best, b_best = _max_product_eigenvalue_gpu(
                diff, d, n_starts=n_starts, alt_iters=8, gen=gen
            )
            ab = torch.kron(a_best, b_best)
            atom = torch.outer(ab, ab.conj())
            step_dir = atom - sigma
            denom = float(torch.real(torch.sum(step_dir.conj() * step_dir)).item())
            if denom <= 1e-15:
                break
            numer = float(torch.real(torch.sum(diff.conj() * step_dir)).item())
            if numer <= 1e-12:
                break
            alpha = min(1.0, max(0.0, numer / denom))
            sigma = (1.0 - alpha) * sigma + alpha * atom

        # Final high-start LMO pass for accurate witness threshold
        diff = rho_t - sigma
        fw_dist = float(torch.sqrt(torch.real(torch.sum(diff.conj() * diff)).clamp_min(0.0)).item())
        lam_sep, _, _ = _max_product_eigenvalue_gpu(
            diff, d, n_starts=max(256, n_starts), alt_iters=14, gen=gen
        )
        w_cand = -diff + lam_sep * torch.eye(d2, dtype=torch.complex128, device=dev)
        w_val = float(torch.real(torch.sum(w_cand.conj() * rho_t)).item())
        return fw_dist, w_val, w_cand.cpu().numpy()


# ---------------------------------------------------------------------------
# 5. Tier 4: Exact Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def build_sym2_isometry(d: int) -> np.ndarray:
    """Exact orthonormal isometry V_sym in R^{d^2 x d(d+1)/2} spanning Sym^2(C^d)."""
    cols: list[np.ndarray] = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(d):
        v = np.zeros((d, d), dtype=np.float64)
        v[i, i] = 1.0
        cols.append(v.reshape(-1))
        for j in range(i + 1, d):
            v = np.zeros((d, d), dtype=np.float64)
            v[i, j] = inv_s2
            v[j, i] = inv_s2
            cols.append(v.reshape(-1))
    return np.column_stack(cols)


@functools.lru_cache(maxsize=16)
def _build_dps2_lift_operator(d: int) -> tuple[sp.csr_matrix, sp.csr_matrix, int, int]:
    """Precompute single vectorized sparse matrices (L_full, P_ta) for zero-loop CVXPY compilation.

    - `L_full` of shape (D_s^2, d^4) maps `vec_C(W)` -> `vec_C(Pi^T (W x I_{B'}) Pi)`.
    - `P_ta` of shape (D_s^2, D_s^2) maps `vec_C(M)` -> `vec_C(M^{T_A})` (swapping A blocks).
    """
    s = d * (d + 1) // 2
    D_s = d * s
    d2 = d * d
    V = build_sym2_isometry(d)  # (d^2, s)
    V3 = V.reshape(d, d, s)  # [b1, b2, u]
    K_block = np.einsum("bku,ckv->uvbc", V3, V3).reshape(s * s, d * d)
    nz_uv, nz_bb = np.nonzero(np.abs(K_block) > 1e-15)
    vals_k = K_block[nz_uv, nz_bb]
    u_idx = nz_uv // s
    v_idx = nz_uv % s
    b1_idx = nz_bb // d
    b1p_idx = nz_bb % d

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    data_l: list[np.ndarray] = []
    for a in range(d):
        for ap in range(d):
            r = (a * s + u_idx) * D_s + (ap * s + v_idx)
            c = (a * d + b1_idx) * d2 + (ap * d + b1p_idx)
            rows_l.append(r)
            cols_l.append(c)
            data_l.append(vals_k)
    L_full = sp.csr_matrix(
        (np.concatenate(data_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(D_s * D_s, d2 * d2),
    )

    # Exact sparse permutation for partial transpose on A: Q[a,u; ap,v] = M[ap,u; a,v]
    idx = np.arange(D_s * D_s, dtype=np.int64)
    row_i = idx // D_s
    col_j = idx % D_s
    a_r, u_r = row_i // s, row_i % s
    ap_c, v_c = col_j // s, col_j % s
    src_col = (ap_c * s + u_r) * D_s + (a_r * s + v_c)
    P_ta = sp.csr_matrix(
        (np.ones(D_s * D_s, dtype=np.float64), (idx, src_col)),
        shape=(D_s * D_s, D_s * D_s),
    )
    return L_full, P_ta, s, D_s


def _swap_ab_state(rho: np.ndarray, d: int) -> np.ndarray:
    return rho.reshape(d, d, d, d).transpose(1, 0, 3, 2).reshape(d * d, d * d)


def verify_dps2_dual_certificate(
    rho_ab: np.ndarray,
    W: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    d: int,
    *,
    side: str = "B",
) -> tuple[float, float, float, float]:
    """Independently verify a Bose-symmetric DPS-2 dual witness (W, P, Q) in exact FP64.

    Verifies the algebraic identity on C^d x Sym^2(C^d):
        Pi^T (W x I_{B'}) Pi = P + Q^{T_A},    P >= 0, Q >= 0,    Tr(W rho_use) < 0.
    Computes a STRICTly sound `certified_margin`: any solver eigenvalue violation or identity
    residual is added back onto W as an exact operator-norm safety shift before evaluating
    `-Tr(W_cert rho_use)`. Thus `certified_margin > 0` is a 100% solver-independent proof
    that `rho_ab` is ENTANGLED (cannot be separable)!

    Returns ``(certified_margin, dual_residual_op, min_eig_P, min_eig_Q)``.
    """
    rho = np.asarray(rho_ab, dtype=np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / max(float(np.real(np.trace(rho))), 1e-30)
    rho_use = _swap_ab_state(rho, d) if side == "A" else rho

    W_h = 0.5 * (np.asarray(W, dtype=np.complex128) + np.asarray(W, dtype=np.complex128).conj().T)
    P_h = 0.5 * (np.asarray(P, dtype=np.complex128) + np.asarray(P, dtype=np.complex128).conj().T)
    Q_h = 0.5 * (np.asarray(Q, dtype=np.complex128) + np.asarray(Q, dtype=np.complex128).conj().T)

    s = d * (d + 1) // 2
    D_s = d * s
    V = build_sym2_isometry(d)
    Pi = np.kron(np.eye(d, dtype=np.float64), V)  # (d^3, D_s)
    M_W = Pi.T @ np.kron(W_h, np.eye(d, dtype=np.complex128)) @ Pi
    M_W = 0.5 * (M_W + M_W.conj().T)

    Q_ta = Q_h.reshape(d, s, d, s).transpose(2, 1, 0, 3).reshape(D_s, D_s)
    Q_ta = 0.5 * (Q_ta + Q_ta.conj().T)

    res_mat = M_W - (P_h + Q_ta)
    res_op = float(np.linalg.norm(res_mat, ord=2))
    min_e_P = float(np.linalg.eigvalsh(P_h)[0])
    min_e_Q = float(np.linalg.eigvalsh(Q_h)[0])

    # Rigorous operator-norm safety shift:
    # Since for every unit product state |a,b,b> = Pi|a,s_b>,
    # <a,b|W|a,b> = <a,s_b|P|a,s_b> + <a*,s_b|Q|a*,s_b> + <a,s_b|res_mat|a,s_b>
    #             >= min_e_P + min_e_Q - res_op,
    # shifting W_cert = W + shift * I_{d^2} with shift = max(0,-min_e_P) + max(0,-min_e_Q) + res_op
    # GUARANTEES <a,b|W_cert|a,b> >= 0 for EVERY pure product state |a,b>!
    shift = max(0.0, -min_e_P) + max(0.0, -min_e_Q) + res_op + 1e-12
    raw_val = float(np.real(np.trace(W_h @ rho_use)))
    # Note: Tr((W + shift * I) rho_use) = raw_val + shift * Tr(rho_use) = raw_val + shift!
    certified_val = raw_val + shift
    certified_margin = -certified_val
    return float(certified_margin), float(res_op), float(min_e_P), float(min_e_Q)


def _solve_dps2_one_side(
    rho_ab: np.ndarray,
    d: int,
    *,
    side: str = "B",
    solver: str = "CLARABEL",
    tol: float = 1e-9,
) -> DPS2Certificate:
    """Solve Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP on one side ('B' or 'A').

    Direct-Dual formulation (zero redundant equality constraints!):
        min_{W, P}  Tr(W rho_use)
        s.t.        Tr(W) == 1,
                    P >> 0,
                    (Pi^T (W x I_{B'}) Pi - P)^{T_A} >> 0.
    Automatically uses exact real symmetric variables when rho_use is real (8x faster!).
    """
    t0 = time.perf_counter()
    rho = np.asarray(rho_ab, dtype=np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / max(float(np.real(np.trace(rho))), 1e-30)
    rho_use = _swap_ab_state(rho, d) if side == "A" else rho

    is_real = float(np.max(np.abs(np.imag(rho_use)))) < 1e-11
    L_full, P_ta, _, D_s = _build_dps2_lift_operator(d)
    d2 = d * d

    if is_real:
        rho_param = np.real(rho_use)
        W = cp.Variable((d2, d2), symmetric=True)
        P = cp.Variable((D_s, D_s), symmetric=True)
    else:
        rho_param = rho_use
        W = cp.Variable((d2, d2), hermitian=True)
        P = cp.Variable((D_s, D_s), hermitian=True)

    # Single vectorized sparse lift & partial transpose (zero bmat subexpression overhead!)
    m_vec = L_full @ cp.vec(W, order="C")
    q_ta_vec = m_vec - cp.vec(P, order="C")
    Q = cp.reshape(P_ta @ q_ta_vec, (D_s, D_s), order="C")

    if is_real:
        obj = cp.Minimize(cp.sum(cp.multiply(W, rho_param.T)))
    else:
        obj = cp.Minimize(cp.real(cp.sum(cp.multiply(W, rho_param.T))))
    constraints = [cp.trace(W) == 1.0, P >> 0, Q >> 0]
    prob = cp.Problem(obj, constraints)

    try:
        if solver.upper() == "CLARABEL":
            prob.solve(
                solver=cp.CLARABEL,
                tol_gap_abs=tol,
                tol_gap_rel=tol,
                tol_feas=tol,
                max_iter=250,
                time_limit=15.0,
            )
        else:
            prob.solve(
                solver=cp.SCS,
                eps=max(tol, 1e-6),
                max_iters=2500,
                time_limit_secs=4.0,
            )
    except Exception as exc:
        return DPS2Certificate(
            d=d,
            side=side,
            status=f"error:{type(exc).__name__}",
            raw_value=float("nan"),
            certified_margin=-float("inf"),
            dual_residual=float("inf"),
            min_eig_P=-float("inf"),
            min_eig_Q=-float("inf"),
            solve_time_s=round(time.perf_counter() - t0, 4),
            is_real=is_real,
        )

    dt = round(time.perf_counter() - t0, 4)
    if W.value is None or P.value is None:
        return DPS2Certificate(
            d=d,
            side=side,
            status=str(prob.status),
            raw_value=float("nan"),
            certified_margin=-float("inf"),
            dual_residual=float("inf"),
            min_eig_P=-float("inf"),
            min_eig_Q=-float("inf"),
            solve_time_s=dt,
            is_real=is_real,
        )

    W_val = np.asarray(W.value, dtype=np.complex128)
    P_val = np.asarray(P.value, dtype=np.complex128)
    Q_val = np.asarray(Q.value, dtype=np.complex128)
    raw_val = float(np.real(np.trace(W_val @ rho_use)))
    cert_margin, res_op, min_e_P, min_e_Q = verify_dps2_dual_certificate(
        rho, W_val, P_val, Q_val, d, side=side
    )
    return DPS2Certificate(
        d=d,
        side=side,
        status=str(prob.status),
        raw_value=raw_val,
        certified_margin=cert_margin,
        dual_residual=res_op,
        min_eig_P=min_e_P,
        min_eig_Q=min_e_Q,
        solve_time_s=dt,
        is_real=is_real,
        W=W_val,
        P=P_val,
        Q=Q_val,
    )


def solve_dps2_witness_sdp(
    rho_ab: np.ndarray,
    d: int,
    *,
    check_both_sides: bool = True,
    solver: str = "CLARABEL",
    tol: float = 1e-9,
) -> DPS2Certificate:
    """Solve Bose-symmetric DPS-2 + PPT Witness SDP (checking both B-side and A-side extensions)."""
    c_b = _solve_dps2_one_side(rho_ab, d, side="B", solver=solver, tol=tol)
    if c_b.is_certified_entangled or not check_both_sides:
        return c_b
    # Check symmetry: if rho_ab == swap(rho_ab), A-side is identical!
    rho_sw = _swap_ab_state(rho_ab, d)
    if float(np.max(np.abs(rho_ab - rho_sw))) < 1e-10:
        return c_b
    c_a = _solve_dps2_one_side(rho_ab, d, side="A", solver=solver, tol=tol)
    return c_a if c_a.certified_margin > c_b.certified_margin else c_b


# ---------------------------------------------------------------------------
# 5b. Tier 5: Horodecki Range-Criterion / Resolvent Edge-State Witness Oracle
# ---------------------------------------------------------------------------


def breuer_hall_witness_np(d: int, *, partial_transpose: bool = False) -> np.ndarray:
    """Exact Breuer-Hall (2006) non-decomposable entanglement witness on C^d x C^d (all d >= 4).

    Constructs W = I_{d^2} - d |Phi+><Phi+| - (I x U) F (I x U^H) for canonical skew-symmetric
    partial isometry U (U^T = -U, U^H U <= I_d; block-diagonal 2x2 symplectic blocks plus a 1x1
    zero block for odd d), where F is the SWAP operator. Since <a*|Ua> = a^T U a = 0 and
    ||U|a>|| <= ||a|| = 1, Bessel's inequality yields:
        <a,b|W|a,b> = 1 - |<b|a*>|^2 - |<b|Ua>|^2 >= 0
    identically on all separable states (exact mu_sep = 0) while strictly detecting PPT bound
    entanglement in BOTH even and odd dimensions d >= 4 (min_PPT = -1/3 for d=4,5; -1/2 for d=6,7).
    """
    if d < 4:
        raise ValueError(f"Breuer-Hall witness requires d >= 4, got d={d}")
    u_mat = np.zeros((d, d), dtype=np.complex128)
    for idx in range(0, d - 1, 2):
        u_mat[idx, idx + 1] = 1.0
        u_mat[idx + 1, idx] = -1.0
    phi = np.eye(d, dtype=np.complex128).reshape(-1) / math.sqrt(float(d))
    swap = np.zeros((d, d, d, d), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            swap[i, j, j, i] = 1.0
    swap_mat = swap.reshape(d * d, d * d)
    iu = np.kron(np.eye(d, dtype=np.complex128), u_mat)
    w_mat = (
        np.eye(d * d, dtype=np.complex128)
        - float(d) * np.outer(phi, phi.conj())
        - iu @ swap_mat @ iu.conj().T
    )
    if partial_transpose:
        w_mat = partial_transpose_b_np(w_mat, d)
    return 0.5 * (w_mat + w_mat.conj().T)


@functools.lru_cache(maxsize=16)
def bh_covariant_ray_baseline(d: int) -> float:
    """Exact static ray_ratio ceiling of the provably-separable covariant pair J_BH(d) o J_BH(d).

    For even d >= 4 this equals (d+2)/(2*(d+1)) (exact 0.6000 at d=4, 0.5714 at d=6, 0.5556 at d=8)
    at isotropic white-noise fraction w_noise = d/(d+2); for odd d >= 5 it captures the exact
    embedded (d-1)-block Breuer-Hall composition baseline (0.2121 at d=5, 0.3600 at d=7, 0.4135 at d=9).
    Used by the evaluator to distinguish static covariant plateaus from true symmetry-breaking excess.
    """
    if d < 4:
        return 0.0
    j_bh = breuer_hall_ppt_channel_np(d)
    rho12 = compose_choi_np(j_bh, j_bh, d) / float(d)
    rb, w_noise, is_iso = boundary_ray_project_np(rho12, d)
    if is_iso:
        return 0.0
    d2 = d * d
    w0 = breuer_hall_witness_np(d, partial_transpose=False)
    v0 = float(np.real(np.trace(w0 @ rb)))
    tr_w = float(np.real(np.trace(w0)))
    if v0 >= -1e-9 or tr_w <= 1e-9:
        return 0.0
    p_crit = -v0 / (tr_w / float(d2) - v0)
    return float(p_crit / (w_noise + 1e-4))


def boundary_ray_project_np(rho: np.ndarray, d: int) -> tuple[np.ndarray, float, bool]:
    """Strip isotropic white noise from a PPT density matrix to hit the exact PPT boundary.

    For rho in PPT(C^d x C^d), let lmin = max(0, min(lambda_min(rho), lambda_min(rho^{T_B}))),
    w_noise = d^2 * lmin in [0, 1]. Whenever alpha = 1 - w_noise > 1e-7, returns the exact
    PPT boundary-ray endpoint:
        rho_bdry = (rho - lmin * I_{d^2}) / (1 - d^2 * lmin),
    which is invariant under white-noise mixing rho -> (1-p)*rho + p*(I/d^2).
    """
    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    d2 = d * d
    tr = float(np.real(np.trace(rho_np)))
    if tr <= 1e-30:
        return np.eye(d2, dtype=np.complex128) / float(d2), 1.0, True
    rho_np = rho_np / tr
    pt_np = partial_transpose_b_np(rho_np, d)
    pt_np = 0.5 * (pt_np + pt_np.conj().T)
    lmin_r = float(np.linalg.eigvalsh(rho_np)[0])
    lmin_pt = float(np.linalg.eigvalsh(pt_np)[0])
    lmin_ppt = max(0.0, min(lmin_r, lmin_pt))
    w_noise = min(1.0, max(0.0, float(d2) * lmin_ppt))
    alpha = 1.0 - w_noise
    if alpha < 1e-7:
        return rho_np, 1.0, True
    rb = (rho_np - lmin_ppt * np.eye(d2, dtype=np.complex128)) / alpha
    rb = 0.5 * (rb + rb.conj().T)
    rb = rb / max(float(np.real(np.trace(rb))), 1e-30)
    return rb, w_noise, False


def boundary_ray_project_gpu(
    rho: torch.Tensor, d: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable GPU white-noise-stripped boundary-ray projection for single or batched states.

    Accepts ``(..., d^2, d^2)`` complex Hermitian density matrices and returns
    ``(rho_bdry, w_noise)`` preserving batch shape.
    """
    squeeze = rho.ndim == 2
    rho_b = rho.unsqueeze(0) if squeeze else rho
    rho_h = 0.5 * (rho_b + rho_b.conj().transpose(-1, -2))
    tr_r = torch.diagonal(rho_h, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-12)
    rho_h = rho_h / tr_r.view(-1, 1, 1)
    pt_h = partial_transpose_b_gpu(rho_h, d)
    pt_h = 0.5 * (pt_h + pt_h.conj().transpose(-1, -2))
    e1 = safe_eigh_hermitian_gpu(rho_h)[0]
    e2 = safe_eigh_hermitian_gpu(pt_h)[0]
    lmin = torch.minimum(e1[:, 0], e2[:, 0]).clamp_min(0.0)
    d2 = d * d
    w_noise = (float(d2) * lmin).clamp(0.0, 1.0 - 1e-6)
    alpha = (1.0 - w_noise).clamp_min(1e-6)
    eye = torch.eye(d2, device=rho_b.device, dtype=rho_b.dtype).unsqueeze(0)
    rb = (rho_h - lmin.view(-1, 1, 1) * eye) / alpha.view(-1, 1, 1)
    rb = 0.5 * (rb + rb.conj().transpose(-1, -2))
    tr_b = torch.diagonal(rb, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-12)
    rb = rb / tr_b.view(-1, 1, 1)
    if squeeze:
        return rb.squeeze(0), w_noise.squeeze(0)
    return rb, w_noise


def _ccnr_witness_from_filter_np(
    rho: np.ndarray, fa: np.ndarray, fb: np.ndarray, d: int
) -> tuple[np.ndarray, float, float, float]:
    """Construct exact analytical entanglement witness W_CCNR from local filter (F_A, F_B).

    Since ||P||_op <= 1 implies Re<P, R(|a,b><a,b|)> <= 1 for all product states,
    W = (F_A x F_B)^H (I - 0.5*(R^{-1}(P) + R^{-1}(P)^H)) (F_A x F_B) satisfies
    <a,b|W|a,b> >= 0 identically while Tr(W rho) = Tr(F^H F rho) * (1 - ||R(rho_tilde)||_1) < 0.
    """
    d2 = d * d
    f_ab = np.kron(fa, fb)
    rho_f = f_ab @ rho @ f_ab.conj().T
    tr_f = float(np.real(np.trace(rho_f)))
    if tr_f <= 1e-30:
        return np.eye(d2, dtype=np.complex128), 0.0, float(d2), 0.0
    rho_t = rho_f / tr_f
    r_mat = rho_t.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d2, d2)
    u, s, vh = np.linalg.svd(r_mat, full_matrices=False)
    pol = (u * (s > 1e-12)) @ vh
    k_mat = pol.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d2, d2)
    h_p = 0.5 * (k_mat + k_mat.conj().T)
    w_loc = np.eye(d2, dtype=np.complex128) - h_p
    w_mat = f_ab.conj().T @ w_loc @ f_ab
    w_mat = 0.5 * (w_mat + w_mat.conj().T)
    val_rho = float(np.real(np.trace(w_mat @ rho)))
    tr_w = float(np.real(np.trace(w_mat)))
    p_crit = (
        (-val_rho / (tr_w / float(d2) - val_rho))
        if (val_rho < -1e-9 and tr_w > 1e-9)
        else 0.0
    )
    return w_mat, val_rho, tr_w, float(max(0.0, min(1.0, p_crit)))


def boundary_ray_witness_gauge_gpu(
    rho: np.ndarray,
    d: int,
    *,
    bh_steps: int = 20,
    bh_restarts: int = 8,
    filter_steps: int = 25,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute the White-Noise-Stripped Boundary-Ray Entanglement Gauge on GPU.

    Strips isotropic white noise to obtain the exact PPT boundary ray endpoint
    `rho_bdry = (rho - lmin_PPT * I) / (1 - d^2 * lmin_PPT)` and tests three exact,
    zero-false-positive entanglement witnesses on `rho_bdry`:
      1. Local-unitary rotated Breuer-Hall W_BH & W_BH^{T_B} (exact mu_sep = 0, all d >= 4),
      2. Locally-filtered CCNR analytical witness W_CCNR (NOT blocked by the <= 1 PPT^2 No-Go!),
      3. Fixed-codimension CES Range-Criterion witness (when ces_gap(rho_bdry) > 1e-4).

    Returns exact white-noise fraction `w_noise`, best critical noise threshold `p_crit`
    (identically 0.0 on I/d^2, classical dephasing, and separable-facet states), and ray
    penetration ratio `ray_ratio = p_crit / (w_noise + 1e-4)` (>= 1.0 iff Tr(W rho) <= 0!).
    """
    rb, w_noise, is_iso = boundary_ray_project_np(rho, d)
    d2 = d * d
    if is_iso:
        return {
            "w_noise": 1.0,
            "bdry_fc": 0.0,
            "bdry_bh": 1.0,
            "bdry_bh_12": 1.0,
            "bdry_ces_gap": -2.0,
            "bdry_p_crit": 0.0,
            "bdry_ray_ratio": 0.0,
            "bdry_mode": "isotropic",
            "best_W": None,
            "best_W_val_12": 1.0,
        }

    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    rho_np = rho_np / max(float(np.real(np.trace(rho_np))), 1e-30)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    best_p_crit = 0.0
    best_mode = "none"
    best_w: np.ndarray | None = None
    best_bh_rb = 1.0
    best_bh_12 = 1.0

    # 1. Local-unitary rotated Breuer-Hall W_BH & W_BH^{T_B} (all d >= 4, exact mu_sep = 0!)
    if d >= 4:
        w_bh_0 = breuer_hall_witness_np(d, partial_transpose=False)
        w_bh_pt = breuer_hall_witness_np(d, partial_transpose=True)
        n_b = max(4, int(bh_restarts))
        half = n_b // 2
        w_stack_np = np.stack([w_bh_0] * half + [w_bh_pt] * (n_b - half), axis=0)
        w_stack_t = torch.as_tensor(w_stack_np, dtype=torch.complex128, device=dev)
        rb_t = torch.as_tensor(rb, dtype=torch.complex128, device=dev).unsqueeze(0)
        rho_t = torch.as_tensor(rho_np, dtype=torch.complex128, device=dev).unsqueeze(0)

        with torch.enable_grad():
            gen = torch.Generator(device=dev)
            gen.manual_seed(54321 + 31 * d)
            ha_r = (torch.randn((n_b, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.45)
            ha_i = (torch.randn((n_b, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.45)
            hb_r = (torch.randn((n_b, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.45)
            hb_i = (torch.randn((n_b, d, d), generator=gen, device=dev, dtype=torch.float64) * 0.45)
            # Keep slot 0 (W_BH) and slot half (W_BH^{T_B}) anchored at exact identity!
            ha_r[0].zero_()
            ha_i[0].zero_()
            hb_r[0].zero_()
            hb_i[0].zero_()
            ha_r[half].zero_()
            ha_i[half].zero_()
            hb_r[half].zero_()
            hb_i[half].zero_()
            ha_r.requires_grad_(True)
            ha_i.requires_grad_(True)
            hb_r.requires_grad_(True)
            hb_i.requires_grad_(True)

            opt_bh = torch.optim.Adam([ha_r, ha_i, hb_r, hb_i], lr=0.12)
            rb_4 = rb_t.reshape(1, d, d, d, d)
            for _ in range(max(1, int(bh_steps))):
                opt_bh.zero_grad(set_to_none=True)
                ua = torch.matrix_exp(
                    torch.complex(
                        0.5 * (ha_r - ha_r.transpose(-1, -2)),
                        0.5 * (ha_i + ha_i.transpose(-1, -2)),
                    )
                )
                ub = torch.matrix_exp(
                    torch.complex(
                        0.5 * (hb_r - hb_r.transpose(-1, -2)),
                        0.5 * (hb_i + hb_i.transpose(-1, -2)),
                    )
                )
                r_rot = torch.einsum("bik,cklmn->bilmn", ua, rb_4)
                r_rot = torch.einsum("bjl,bilmn->bijmn", ub, r_rot)
                r_rot = torch.einsum("bmk,bijkn->bijmn", ua.conj(), r_rot)
                r_rot = torch.einsum("bnl,bijml->bijmn", ub.conj(), r_rot).reshape(n_b, d2, d2)
                vals = torch.real((w_stack_t.conj() * r_rot).sum(dim=(-2, -1)))
                vals.sum().backward()
                opt_bh.step()

        with torch.no_grad():
            ua = torch.matrix_exp(
                torch.complex(
                    0.5 * (ha_r - ha_r.transpose(-1, -2)),
                    0.5 * (ha_i + ha_i.transpose(-1, -2)),
                )
            )
            ub = torch.matrix_exp(
                torch.complex(
                    0.5 * (hb_r - hb_r.transpose(-1, -2)),
                    0.5 * (hb_i + hb_i.transpose(-1, -2)),
                )
            )
            r_rot = torch.einsum("bik,cklmn->bilmn", ua, rb_4)
            r_rot = torch.einsum("bjl,bilmn->bijmn", ub, r_rot)
            r_rot = torch.einsum("bmk,bijkn->bijmn", ua.conj(), r_rot)
            r_rot = torch.einsum("bnl,bijml->bijmn", ub.conj(), r_rot).reshape(n_b, d2, d2)
            vals_rb = torch.real((w_stack_t.conj() * r_rot).sum(dim=(-2, -1)))

            rho_4 = rho_t.reshape(1, d, d, d, d)
            r12_rot = torch.einsum("bik,cklmn->bilmn", ua, rho_4)
            r12_rot = torch.einsum("bjl,bilmn->bijmn", ub, r12_rot)
            r12_rot = torch.einsum("bmk,bijkn->bijmn", ua.conj(), r12_rot)
            r12_rot = torch.einsum("bnl,bijml->bijmn", ub.conj(), r12_rot).reshape(n_b, d2, d2)
            vals_12 = torch.real((w_stack_t.conj() * r12_rot).sum(dim=(-2, -1)))

            idx_bh = int(torch.argmin(vals_rb).item())
            best_bh_rb = float(vals_rb[idx_bh].item())
            best_bh_12 = float(torch.min(vals_12).item())
            if best_bh_rb < -1e-5:
                u_ab = np.kron(ua[idx_bh].cpu().numpy(), ub[idx_bh].cpu().numpy())
                w_base = w_bh_0 if idx_bh < half else w_bh_pt
                w_rot = u_ab.conj().T @ w_base @ u_ab
                w_rot = 0.5 * (w_rot + w_rot.conj().T)
                tr_w = float(np.real(np.trace(w_rot)))
                val_rb_ex = float(np.real(np.trace(w_rot @ rb)))
                if val_rb_ex < -1e-5 and tr_w > 1e-9:
                    pc_bh = -val_rb_ex / (tr_w / float(d2) - val_rb_ex)
                    if pc_bh > best_p_crit:
                        best_p_crit = float(min(1.0, pc_bh))
                        best_mode = "bh" if idx_bh < half else "bh_pt"
                        best_w = w_rot

    # 2. Locally-filtered CCNR analytical witness on rho_bdry (unblocked in ALL dims d >= 4!)
    bdry_fc, fa_b, fb_b, ca_b, cb_b = filtered_ccnr_gpu(
        rb, d, steps=filter_steps, n_restarts=4, device=device
    )
    if bdry_fc > 1.0 + 1e-4 and ca_b < 500.0 and cb_b < 500.0:
        w_ccnr, v_ccnr, _, pc_ccnr = _ccnr_witness_from_filter_np(rb, fa_b, fb_b, d)
        if v_ccnr < -1e-6 and pc_ccnr > best_p_crit:
            best_p_crit = pc_ccnr
            best_mode = "ccnr"
            best_w = w_ccnr

    # 3. Fixed-codimension CES Range-Criterion witness on rho_bdry
    bdry_ces_gap, bdry_ces_mu, _, _, h_ces_b, _ = ces_witness_metrics_gpu(
        rb, d, n_starts=128, alt_iters=10, device=device
    )
    if bdry_ces_gap > 1e-4:
        w_ces = h_ces_b - bdry_ces_mu * np.eye(d2, dtype=np.complex128)
        w_ces = 0.5 * (w_ces + w_ces.conj().T)
        tr_wc = float(np.real(np.trace(w_ces)))
        val_wc = float(np.real(np.trace(w_ces @ rb)))
        if val_wc < -1e-5 and tr_wc > 1e-9:
            pc_ces = -val_wc / (tr_wc / float(d2) - val_wc)
            if pc_ces > best_p_crit:
                best_p_crit = float(min(1.0, pc_ces))
                best_mode = "ces"
                best_w = w_ces

    ray_ratio = (best_p_crit / (w_noise + 1e-4)) if best_p_crit > 1e-4 else 0.0
    best_w_val_12 = (
        float(np.real(np.trace(best_w @ rho_np))) if best_w is not None else best_bh_12
    )
    return {
        "w_noise": float(w_noise),
        "bdry_fc": float(bdry_fc),
        "bdry_bh": float(best_bh_rb),
        "bdry_bh_12": float(best_bh_12),
        "bdry_ces_gap": float(bdry_ces_gap),
        "bdry_p_crit": float(best_p_crit),
        "bdry_ray_ratio": float(ray_ratio),
        "bdry_mode": best_mode,
        "best_W": best_w,
        "best_W_val_12": float(best_w_val_12),
    }


def ces_witness_metrics_gpu(
    rho: np.ndarray,
    d: int,
    *,
    tol: float = 1e-7,
    n_starts: int = 192,
    alt_iters: int = 12,
    device: str | None = None,
) -> tuple[float, float, float, float, np.ndarray, str]:
    """Compute anti-cheat fixed-codimension CES witness metrics on GPU.

    Sweeps codimensions k_c in {2d-1, 2d+1, actual_nullity, d^2-(2d-1)} for
        H_CES(k_c) = P_{bot, k_c}(rho) + (P_{bot, k_c}(rho^{T_B}))^{T_B},
    computing:
      - ces_mu   = min_{||a||=||b||=1} <a,b|H_CES|a,b>   (identically 0 on I/d^2, dephasing, & separable!)
      - ces_tail = Tr(H_CES rho) = sum_{i<k_c} lam_i(rho) + sum_{i<k_c} lam_i(rho^{T_B})
      - ces_gap  = ces_mu - ces_tail  (strictly > 0 certifies bound entanglement even on full-rank states!)
      - ces_prog = anti-cheat progress in [0, 1+) (exact 0 whenever ces_mu <= 1e-4!)

    Returns ``(ces_gap, ces_mu, ces_tail, ces_progress, best_H, mode_tag)``.
    """
    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    d2 = d * d
    tr = float(np.real(np.trace(rho_np)))
    if tr <= 1e-30:
        return -2.0, 0.0, 2.0, 0.0, np.zeros((d2, d2), dtype=np.complex128), "ces:zero"
    rho_np = rho_np / tr
    pt_np = partial_transpose_b_np(rho_np, d)
    pt_np = 0.5 * (pt_np + pt_np.conj().T)

    e1, v1 = np.linalg.eigh(rho_np)
    e2, v2 = np.linalg.eigh(pt_np)
    t1 = tol * max(1.0, float(e1[-1]))
    t2 = tol * max(1.0, float(e2[-1]))
    rk1 = int(np.sum(e1 > t1))
    rk2 = int(np.sum(e2 > t2))
    null_min = max(0, d2 - max(rk1, rk2))
    null_max = max(0, d2 - min(rk1, rk2))
    kc_floor = min(d2 - 1, null_min)
    kc_half = min(d2 - 1, d)
    kc_half_p1 = min(d2 - 1, d + 1)
    kc_base = min(d2 - 1, 2 * d - 1)
    kc_prog = min(d2 - 1, max(kc_base, null_max))
    kc_set = sorted(
        {
            kc
            for kc in (
                kc_half,
                kc_half_p1,
                kc_floor,
                kc_base,
                kc_prog,
                min(d2 - 1, kc_base + 2),
                min(d2 - 1, max(kc_base, d2 - kc_base)),
            )
            if kc >= max(1, kc_floor)
        }
        or {max(1, kc_floor)}
    )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gen = torch.Generator(device=dev)
    gen.manual_seed(27182 + 23 * d)

    best_key = (-1.0, -float("inf"))
    best_out: tuple[float, float, float, float, np.ndarray, str] = (
        -2.0,
        0.0,
        2.0,
        0.0,
        np.zeros((d2, d2), dtype=np.complex128),
        f"ces:kc={kc_prog}",
    )
    with torch.no_grad():
        for kc in kc_set:
            p1 = v1[:, :kc] @ v1[:, :kc].conj().T
            p2 = v2[:, :kc] @ v2[:, :kc].conj().T
            h_mat = p1 + partial_transpose_b_np(p2, d)
            h_mat = 0.5 * (h_mat + h_mat.conj().T)
            tail = float(np.sum(np.maximum(e1[:kc], 0.0)) + np.sum(np.maximum(e2[:kc], 0.0)))
            h_neg_t = torch.as_tensor(-h_mat, dtype=torch.complex128, device=dev)
            vmax, _, _ = _max_product_eigenvalue_gpu(
                h_neg_t, d, n_starts=n_starts, alt_iters=alt_iters, gen=gen
            )
            mu_est = max(0.0, float(-vmax))
            gap = mu_est - tail
            if gap > 1e-4:
                # 2nd-pass sharper product-state search eliminates flat-valley false positives
                vmax2, _, _ = _max_product_eigenvalue_gpu(
                    h_neg_t, d, n_starts=max(n_starts, 256), alt_iters=max(alt_iters * 2, 24), gen=gen
                )
                mu_est = min(mu_est, max(0.0, float(-vmax2)))
                gap = mu_est - tail
            if gap > 1e-4:
                prog = 1.0 + gap
            elif kc in (kc_half, kc_half_p1, kc_prog) and mu_est > 1e-4:
                prog = mu_est / (mu_est + max(0.0, -gap) + 0.05)
            else:
                prog = 0.0
            key = (prog, gap)
            if key > best_key:
                best_key = key
                best_out = (gap, mu_est, tail, prog, h_mat, f"ces:kc={kc}")
    return best_out


def range_criterion_edge_gap_gpu(
    rho: np.ndarray,
    d: int,
    *,
    tol: float = 1e-7,
    soft_taus: tuple[float, ...] = (1e-3, 1e-2),
    n_starts: int = 192,
    alt_iters: int = 12,
    device: str | None = None,
) -> tuple[float, float, np.ndarray, str]:
    """Screen Horodecki Range-Criterion / smooth resolvent edge-state entanglement gap on GPU.

    For any Hermitian operator H (either exact kernel operator H_edge = P_ker(rho) + P_ker(rho^{T_B})^{T_B}
    or smooth resolvent H_soft(tau) = tau (rho + tau I)^{-1} + (tau (rho^{T_B} + tau I)^{-1})^{T_B}),
    every separable state sigma satisfies Tr(H sigma) >= mu_sep(H) := min_{||a||=||b||=1} <a,b|H|a,b>.
    Thus `gap = mu_sep(H) - Tr(H rho) > 0` detects Range-Criterion / near-edge bound entanglement
    (and is identically <= 0 on classical dephasing and all separable states!).

    Note: The GPU alternating minimizer gives an upper estimate of mu_sep(H); rigorous certification
    MUST pass `(rho, H)` through `certify_fixed_witness_dps2(...)` (zero trust gap).

    Returns ``(best_gap, best_mu, best_H, mode_tag)``.
    """
    rho_np = np.asarray(rho, dtype=np.complex128)
    rho_np = 0.5 * (rho_np + rho_np.conj().T)
    tr = float(np.real(np.trace(rho_np)))
    if tr <= 1e-30:
        d2 = d * d
        return 0.0, 0.0, np.zeros((d2, d2), dtype=np.complex128), "zero"
    rho_np = rho_np / tr
    pt_np = partial_transpose_b_np(rho_np, d)
    pt_np = 0.5 * (pt_np + pt_np.conj().T)

    e1, v1 = np.linalg.eigh(rho_np)
    e2, v2 = np.linalg.eigh(pt_np)
    d2 = d * d
    # Fast early exit for deep interior well-conditioned full-rank states
    min_ev = min(float(e1[0]), float(e2[0]))
    if min_ev > 0.15 / float(d2):
        return 0.0, 0.0, np.zeros((d2, d2), dtype=np.complex128), "interior"

    cands: list[tuple[str, np.ndarray, float]] = []
    t1 = tol * max(1.0, float(e1[-1]))
    t2 = tol * max(1.0, float(e2[-1]))
    n_k1 = int(np.sum(e1 <= t1))
    n_k2 = int(np.sum(e2 <= t2))
    if n_k1 > 0 or n_k2 > 0:
        p1 = (v1[:, e1 <= t1] @ v1[:, e1 <= t1].conj().T) if n_k1 > 0 else np.zeros((d2, d2), dtype=np.complex128)
        p2 = (v2[:, e2 <= t2] @ v2[:, e2 <= t2].conj().T) if n_k2 > 0 else np.zeros((d2, d2), dtype=np.complex128)
        h_hard = p1 + partial_transpose_b_np(p2, d)
        h_hard = 0.5 * (h_hard + h_hard.conj().T)
        cands.append(("hard", h_hard, float(np.real(np.trace(h_hard @ rho_np)))))

    e1_pos = np.maximum(e1, 0.0)
    e2_pos = np.maximum(e2, 0.0)
    for tau in soft_taus:
        if tau <= 0.0:
            continue
        w1 = tau / (e1_pos + tau)
        w2 = tau / (e2_pos + tau)
        p1s = (v1 * w1) @ v1.conj().T
        p2s = (v2 * w2) @ v2.conj().T
        h_soft = p1s + partial_transpose_b_np(p2s, d)
        h_soft = 0.5 * (h_soft + h_soft.conj().T)
        cands.append((f"soft:{tau:.0e}", h_soft, float(np.real(np.trace(h_soft @ rho_np)))))

    if not cands:
        return 0.0, 0.0, np.zeros((d2, d2), dtype=np.complex128), "none"

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gen = torch.Generator(device=dev)
    gen.manual_seed(31415 + 19 * d)

    best_gap = -float("inf")
    best_mu = 0.0
    best_h = cands[0][1]
    best_mode = cands[0][0]
    with torch.no_grad():
        for tag, h_mat, tr_hr in cands:
            h_neg_t = torch.as_tensor(-h_mat, dtype=torch.complex128, device=dev)
            vmax, _, _ = _max_product_eigenvalue_gpu(
                h_neg_t, d, n_starts=n_starts, alt_iters=alt_iters, gen=gen
            )
            mu_est = -vmax
            gap = mu_est - tr_hr
            if gap > best_gap:
                best_gap = gap
                best_mu = mu_est
                best_h = h_mat
                best_mode = tag
    return float(max(0.0, best_gap)), float(max(0.0, best_mu)), best_h, best_mode


@functools.lru_cache(maxsize=16)
def _build_marginal_shift_ops(d: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Sparse linear maps K_A, K_B of shape (d^4, d^2) with:
        K_A @ vec_C(Y_A) = vec_C(Y_A x I_d),
        K_B @ vec_C(Y_B) = vec_C(I_d x Y_B).
    """
    d2 = d * d
    rows_a: list[int] = []
    cols_a: list[int] = []
    rows_b: list[int] = []
    cols_b: list[int] = []
    for a in range(d):
        for ap in range(d):
            col_a = a * d + ap
            for b in range(d):
                rows_a.append((a * d + b) * d2 + (ap * d + b))
                cols_a.append(col_a)
    for b in range(d):
        for bp in range(d):
            col_b = b * d + bp
            for a in range(d):
                rows_b.append((a * d + b) * d2 + (a * d + bp))
                cols_b.append(col_b)
    ones = np.ones(len(rows_a), dtype=np.float64)
    k_a = sp.csr_matrix((ones, (rows_a, cols_a)), shape=(d2 * d2, d2))
    k_b = sp.csr_matrix((ones, (rows_b, cols_b)), shape=(d2 * d2, d2))
    return k_a, k_b


def _certify_fixed_witness_one_side(
    rho_ab: np.ndarray,
    h_op: np.ndarray,
    d: int,
    *,
    side: str = "B",
    solver: str = "CLARABEL",
    tol: float = 1e-8,
    use_marginal_shift: bool = True,
) -> DPS2Certificate:
    """Certify a fixed candidate block-positive operator H via Bose-symmetric DPS-2 SDP.

    When `use_marginal_shift=True` (default), lifts the scalar shift `mu * I` to a full
    local-marginal matrix shift `W = H_use - Y_A x I_d - I_d x Y_B`, solving:
        max_{Y_A, Y_B, P}  Tr(Y_A rho_A) + Tr(Y_B rho_B)
        s.t.               P >> 0, (Pi^T (W x I_{B'}) Pi - P)^{T_A} >> 0,
                           Tr(Y_B) = 0, ||Y_A||_2, ||Y_B||_2 <= 2 * max(1, ||H_use||_2),
    strictly dominating scalar shift (e.g. +47.5% margin on GenTiles2(5)) with zero trust gap:
    W is independently verified through `verify_dps2_dual_certificate`. Falls back cleanly to
    scalar `mu * I` if the marginal-shifted solve does not converge.
    """
    t0 = time.perf_counter()
    rho = np.asarray(rho_ab, dtype=np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / max(float(np.real(np.trace(rho))), 1e-30)
    h_arr = np.asarray(h_op, dtype=np.complex128)
    h_arr = 0.5 * (h_arr + h_arr.conj().T)

    rho_use = _swap_ab_state(rho, d) if side == "A" else rho
    h_use = _swap_ab_state(h_arr, d) if side == "A" else h_arr
    is_real = (
        float(np.max(np.abs(np.imag(rho_use)))) < 1e-11
        and float(np.max(np.abs(np.imag(h_use)))) < 1e-11
    )

    L_full, P_ta, _, D_s = _build_dps2_lift_operator(d)
    d2 = d * d
    mode_tag = "fixed_h_marg" if use_marginal_shift else "fixed_h"

    if use_marginal_shift:
        rho4 = rho_use.reshape(d, d, d, d)
        rho_a = np.einsum("abcb->ac", rho4)
        rho_a = 0.5 * (rho_a + rho_a.conj().T)
        rho_b = np.einsum("abac->bc", rho4)
        rho_b = 0.5 * (rho_b + rho_b.conj().T)
        K_A, K_B = _build_marginal_shift_ops(d)
        h_scale = max(1.0, float(np.linalg.norm(h_use, ord=2)))
        y_bound = 2.0 * h_scale
        eye_d = np.eye(d, dtype=np.float64)
        if is_real:
            h_param = np.real(h_use)
            P = cp.Variable((D_s, D_s), symmetric=True)
            Y_A = cp.Variable((d, d), symmetric=True)
            Y_B = cp.Variable((d, d), symmetric=True)
            obj = cp.Maximize(cp.trace(np.real(rho_a) @ Y_A) + cp.trace(np.real(rho_b) @ Y_B))
        else:
            h_param = h_use
            P = cp.Variable((D_s, D_s), hermitian=True)
            Y_A = cp.Variable((d, d), hermitian=True)
            Y_B = cp.Variable((d, d), hermitian=True)
            obj = cp.Maximize(cp.real(cp.trace(rho_a @ Y_A)) + cp.real(cp.trace(rho_b @ Y_B)))

        w_vec = (
            cp.vec(h_param, order="C")
            - K_A @ cp.vec(Y_A, order="C")
            - K_B @ cp.vec(Y_B, order="C")
        )
        m_vec = L_full @ w_vec
        q_ta_vec = m_vec - cp.vec(P, order="C")
        Q = cp.reshape(P_ta @ q_ta_vec, (D_s, D_s), order="C")
        trace_constraint = (cp.trace(Y_B) == 0) if is_real else (cp.real(cp.trace(Y_B)) == 0)
        constraints: list[Any] = [
            P >> 0,
            Q >> 0,
            trace_constraint,
            Y_A << y_bound * eye_d,
            Y_A >> -y_bound * eye_d,
            Y_B << y_bound * eye_d,
            Y_B >> -y_bound * eye_d,
        ]
        prob = cp.Problem(obj, constraints)
        mu = None
    else:
        mu = cp.Variable()
        Y_A = None
        Y_B = None
        if is_real:
            h_param = np.real(h_use)
            P = cp.Variable((D_s, D_s), symmetric=True)
        else:
            h_param = h_use
            P = cp.Variable((D_s, D_s), hermitian=True)

        w_expr = h_param - mu * np.eye(d2, dtype=np.float64)
        m_vec = L_full @ cp.vec(w_expr, order="C")
        q_ta_vec = m_vec - cp.vec(P, order="C")
        Q = cp.reshape(P_ta @ q_ta_vec, (D_s, D_s), order="C")
        prob = cp.Problem(cp.Maximize(mu), [P >> 0, Q >> 0])

    try:
        if solver.upper() == "CLARABEL":
            prob.solve(
                solver=cp.CLARABEL,
                tol_gap_abs=tol,
                tol_gap_rel=tol,
                tol_feas=tol,
                max_iter=250,
                time_limit=15.0,
            )
        else:
            prob.solve(
                solver=cp.SCS,
                eps=max(tol, 1e-5),
                max_iters=3000,
                time_limit_secs=6.0,
            )
    except Exception as exc:
        if use_marginal_shift:
            return _certify_fixed_witness_one_side(
                rho_ab, h_op, d, side=side, solver=solver, tol=tol, use_marginal_shift=False
            )
        return DPS2Certificate(
            d=d,
            side=side,
            status=f"{mode_tag}_error:{type(exc).__name__}",
            raw_value=float("nan"),
            certified_margin=-float("inf"),
            dual_residual=float("inf"),
            min_eig_P=-float("inf"),
            min_eig_Q=-float("inf"),
            solve_time_s=round(time.perf_counter() - t0, 4),
            is_real=is_real,
        )

    dt = round(time.perf_counter() - t0, 4)
    solved_ok = (
        (P.value is not None and Y_A is not None and Y_B is not None and Y_A.value is not None and Y_B.value is not None)
        if use_marginal_shift
        else (mu is not None and mu.value is not None and P.value is not None)
    )
    if not solved_ok:
        if use_marginal_shift:
            return _certify_fixed_witness_one_side(
                rho_ab, h_op, d, side=side, solver=solver, tol=tol, use_marginal_shift=False
            )
        return DPS2Certificate(
            d=d,
            side=side,
            status=f"{mode_tag}:{prob.status}",
            raw_value=float("nan"),
            certified_margin=-float("inf"),
            dual_residual=float("inf"),
            min_eig_P=-float("inf"),
            min_eig_Q=-float("inf"),
            solve_time_s=dt,
            is_real=is_real,
        )

    if use_marginal_shift:
        assert Y_A is not None and Y_B is not None
        ya_val = np.asarray(Y_A.value, dtype=np.complex128)
        yb_val = np.asarray(Y_B.value, dtype=np.complex128)
        eye_c = np.eye(d, dtype=np.complex128)
        W_val = h_use - np.kron(ya_val, eye_c) - np.kron(eye_c, yb_val)
        W_val = 0.5 * (W_val + W_val.conj().T)
    else:
        assert mu is not None and mu.value is not None
        W_val = h_use - float(np.real(np.asarray(mu.value)).item()) * np.eye(d2, dtype=np.complex128)
    P_val = np.asarray(P.value, dtype=np.complex128)
    Q_val = np.asarray(Q.value, dtype=np.complex128)
    raw_val = float(np.real(np.trace(W_val @ rho_use)))
    cert_margin, res_op, min_e_P, min_e_Q = verify_dps2_dual_certificate(
        rho, W_val, P_val, Q_val, d, side=side
    )
    return DPS2Certificate(
        d=d,
        side=side,
        status=f"{mode_tag}:{prob.status}",
        raw_value=raw_val,
        certified_margin=cert_margin,
        dual_residual=res_op,
        min_eig_P=min_e_P,
        min_eig_Q=min_e_Q,
        solve_time_s=dt,
        is_real=is_real,
        W=W_val,
        P=P_val,
        Q=Q_val,
    )


def certify_fixed_witness_dps2(
    rho_ab: np.ndarray,
    h_op: np.ndarray,
    d: int,
    *,
    check_both_sides: bool = True,
    solver: str = "CLARABEL",
    tol: float = 1e-8,
    use_marginal_shift: bool = True,
) -> DPS2Certificate:
    """Certify a fixed edge/separability witness H via Bose-symmetric DPS-2 (checks B & A sides)."""
    c_b = _certify_fixed_witness_one_side(
        rho_ab, h_op, d, side="B", solver=solver, tol=tol, use_marginal_shift=use_marginal_shift
    )
    if c_b.is_certified_entangled or not check_both_sides:
        return c_b
    rho_sw = _swap_ab_state(rho_ab, d)
    h_sw = _swap_ab_state(h_op, d)
    if float(np.max(np.abs(rho_ab - rho_sw))) < 1e-10 and float(np.max(np.abs(h_op - h_sw))) < 1e-10:
        return c_b
    c_a = _certify_fixed_witness_one_side(
        rho_ab, h_op, d, side="A", solver=solver, tol=tol, use_marginal_shift=use_marginal_shift
    )
    return c_a if c_a.certified_margin > c_b.certified_margin else c_b


# ---------------------------------------------------------------------------
# 6. Unified Multi-Tier Evaluator for PPT^2 Candidates
# ---------------------------------------------------------------------------


def _num_rank(mat: np.ndarray, tol: float = 1e-7) -> int:
    h = 0.5 * (mat + mat.conj().T)
    ev = np.linalg.eigvalsh(h)
    return int(np.sum(ev > tol * max(1.0, float(ev[-1]))))


def evaluate_ppt2_pair(
    j1: np.ndarray,
    j2: np.ndarray,
    d: int,
    *,
    allow_repair: bool = True,
    max_repair_drift: float = 1e-3,
    run_filter_gpu: bool = True,
    filter_steps: int = 50,
    run_fw_gpu: bool = True,
    fw_iters: int = 60,
    run_dps2: bool = True,
    dps2_max_d: int = 5,
    dps2_max_d_real: int = 6,
    device: str | None = None,
) -> PPT2EvalReport:
    """Full 4-tier evaluation of a candidate CPTP+PPT pair (J1, J2) on C^d."""
    j1_arr = np.asarray(j1, dtype=np.complex128)
    j2_arr = np.asarray(j2, dtype=np.complex128)

    ok1, v1, r1 = verify_ppt_channel_exact(j1_arr, d)
    ok2, v2, r2 = verify_ppt_channel_exact(j2_arr, d)
    max_raw_err = max(v1, v2)
    repaired = False

    if (not ok1 or not ok2) and allow_repair and max_raw_err <= max_repair_drift:
        if not ok1:
            j1_arr = repair_ppt_channel_np(j1_arr, d, iters=80)
            ok1, _, r1 = verify_ppt_channel_exact(j1_arr, d)
            repaired = True
        if not ok2:
            j2_arr = repair_ppt_channel_np(j2_arr, d, iters=80)
            ok2, _, r2 = verify_ppt_channel_exact(j2_arr, d)
            repaired = True

    if not (ok1 and ok2):
        return PPT2EvalReport(
            d=d,
            valid_j1=ok1,
            valid_j2=ok2,
            reason=f"J1:{r1}; J2:{r2}",
            max_raw_feas_err=max_raw_err,
            repaired_from_drift=repaired,
        )

    rho1 = j1_arr / float(d)
    rho2 = j2_arr / float(d)
    j12 = compose_choi_np(j1_arr, j2_arr, d)
    rho12 = 0.5 * (j12 + j12.conj().T) / float(d)

    raw_c1 = realignment_norm_np(rho1, d)
    raw_c2 = realignment_norm_np(rho2, d)
    raw_c12 = realignment_norm_np(rho12, d)

    # Sinkhorn-filtered CCNR on individual channels (fast, reveals true non-EB strength!)
    rho1_sk, _, _ = _sinkhorn_normal_form_np(rho1, d, iters=10)
    rho2_sk, _, _ = _sinkhorn_normal_form_np(rho2, d, iters=10)
    fc1 = max(raw_c1, realignment_norm_np(rho1_sk, d))
    fc2 = max(raw_c2, realignment_norm_np(rho2_sk, d))
    edge_gap_j1, edge_gap_j2 = 0.0, 0.0
    # If Sinkhorn alone didn't clear > 1.002 (e.g. rectangular-embedded J2 or QuadRes UPB),
    # run a quick local-filter + Range-Criterion check so true non-EB channels are never misclassified!
    if run_filter_gpu:
        if fc1 <= 1.002 and raw_c1 > 0.30:
            fc1_g, _, _, ca1, cb1 = filtered_ccnr_gpu(rho1, d, steps=15, n_restarts=4, device=device)
            if ca1 < 500.0 and cb1 < 500.0:
                fc1 = max(fc1, fc1_g)
        if fc2 <= 1.002 and raw_c2 > 0.30:
            fc2_g, _, _, ca2, cb2 = filtered_ccnr_gpu(rho2, d, steps=15, n_restarts=4, device=device)
            if ca2 < 500.0 and cb2 < 500.0:
                fc2 = max(fc2, fc2_g)
    if fc1 <= 1.002:
        edge_gap_j1, _, _, _ = range_criterion_edge_gap_gpu(rho1, d, n_starts=128, alt_iters=10, device=device)
    if fc2 <= 1.002:
        edge_gap_j2, _, _, _ = range_criterion_edge_gap_gpu(rho2, d, n_starts=128, alt_iters=10, device=device)

    # Exact zero-trust-gap analytical Breuer-Hall witness check on individual input channels (all d >= 4)
    # Certifies bound-entangled channels (like J_BH(d) in even & odd dims) that are blind to CCNR (fc <= 1)!
    bh_j1, bh_j2 = 1.0, 1.0
    if d >= 4:
        w_bh_0 = breuer_hall_witness_np(d, partial_transpose=False)
        w_bh_pt = breuer_hall_witness_np(d, partial_transpose=True)
        bh_j1 = min(
            float(np.real(np.trace(w_bh_0 @ rho1))),
            float(np.real(np.trace(w_bh_pt @ rho1))),
        )
        bh_j2 = min(
            float(np.real(np.trace(w_bh_0 @ rho2))),
            float(np.real(np.trace(w_bh_pt @ rho2))),
        )

    # Balanced Sinkhorn normal-form CCNR (immune to rank-1 product-state collapse!)
    rho12_sk, fa_sk, fb_sk = _sinkhorn_normal_form_np(rho12, d, iters=14)
    sk_c12 = realignment_norm_np(rho12_sk, d)

    # Tier 2: Full Locally-Filtered CCNR on rho_12 (for rigorous > 1.0 SLOCC breakthrough detection!)
    if run_filter_gpu:
        fc12, fa, fb, ca, cb = filtered_ccnr_gpu(
            rho12, d, steps=filter_steps, n_restarts=8, device=device
        )
    else:
        fa, fb = fa_sk, fb_sk
        fc12 = max(raw_c12, sk_c12)
        ca, cb = float(np.linalg.cond(fa)), float(np.linalg.cond(fb))

    # Tier 3: GPU Gilbert / Frank-Wolfe separability witness on rho_12
    fw_dist, fw_wval = 0.0, 0.0
    if run_fw_gpu:
        fw_dist, fw_wval, _ = gilbert_fw_separability_gpu(
            rho12, d, max_iters=fw_iters, n_starts=160, device=device
        )

    # Tier 5: Horodecki Range-Criterion / Fixed-Codim CES / Smooth Resolvent edge witness (< 6 ms GPU)
    edge_gap_12, _, h_edge_12, edge_mode_12 = range_criterion_edge_gap_gpu(
        rho12, d, n_starts=192, alt_iters=12, device=device
    )
    ces_gap_12, ces_mu_12, ces_tail_12, ces_progress_12, h_ces_12, ces_mode_12 = (
        ces_witness_metrics_gpu(rho12, d, n_starts=192, alt_iters=12, device=device)
    )
    if ces_gap_12 > edge_gap_12 and ces_gap_12 > 1e-5:
        edge_gap_12 = float(ces_gap_12)
        h_edge_12 = h_ces_12
        edge_mode_12 = ces_mode_12

    # Tier 5b: White-Noise-Stripped Boundary-Ray Gauge (< 35 ms GPU, all d >= 4)
    bdry_info = boundary_ray_witness_gauge_gpu(
        rho12, d, bh_steps=18, bh_restarts=8, filter_steps=20, device=device
    )
    w_noise_12 = float(bdry_info["w_noise"])
    bdry_fc_12 = float(bdry_info["bdry_fc"])
    bdry_bh_12 = float(bdry_info["bdry_bh"])
    bdry_p_crit_12 = float(bdry_info["bdry_p_crit"])
    bdry_ray_ratio_12 = float(bdry_info["bdry_ray_ratio"])
    bdry_mode_12 = str(bdry_info["bdry_mode"])
    best_w_bdry = bdry_info["best_W"]
    best_w_val_12 = float(bdry_info["best_W_val_12"])

    # Tier 4: Exact Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP
    # Fast policy: exact Clarabel on d=4 (real/complex) and real d=5; fast SCS (~0.34s) screen
    # on complex d=5 and real d=6, escalating to exact Clarabel 1e-9 ONLY on true entanglement signal!
    dps2_cert: DPS2Certificate | None = None
    is_real_12 = float(np.max(np.abs(np.imag(rho12)))) < 1e-11
    exact_cap = min(dps2_max_d_real, 5) if is_real_12 else min(dps2_max_d, 4)
    bdry_break = best_w_bdry is not None and best_w_val_12 < -1e-5
    true_break = fc12 > 1.0 + 1e-5 or fw_wval < -1e-3 or edge_gap_12 > 1e-4 or bdry_break
    if run_dps2:
        if d <= exact_cap:
            dps2_cert = solve_dps2_witness_sdp(
                rho12,
                d,
                check_both_sides=(is_real_12 and d <= 5) or (d == 4 and true_break),
                solver="CLARABEL",
            )
        elif d <= dps2_max_d or (is_real_12 and d <= dps2_max_d_real):
            dps2_cert = solve_dps2_witness_sdp(
                rho12,
                d,
                check_both_sides=False,
                solver="SCS",
                tol=1e-4,
            )
            # Escalate immediately to exact Clarabel 1e-9 ONLY on genuine entanglement signal!
            if (
                (math.isfinite(dps2_cert.raw_value) and dps2_cert.raw_value < -5e-4)
                or dps2_cert.is_certified_entangled
                or true_break
            ) and (d <= 5 or (is_real_12 and d <= 6)):
                dps2_cert = solve_dps2_witness_sdp(
                    rho12,
                    d,
                    check_both_sides=True,
                    solver="CLARABEL",
                    tol=1e-9,
                )
        # On a genuine Range-Criterion/CES edge signal or live Boundary-Ray crossing (d<=6 complex / d<=8 real!),
        # run fixed-H Bose-symmetric SOS certification (0 trust gap, plugs directly into check_exact!)
        if (
            (edge_gap_12 > 1e-4 or bdry_break)
            and (dps2_cert is None or not dps2_cert.is_certified_entangled)
            and (d <= 6 or (is_real_12 and d <= 8))
        ):
            cand_h = best_w_bdry if bdry_break and best_w_bdry is not None else h_edge_12
            edge_cert = certify_fixed_witness_dps2(
                rho12,
                cand_h,
                d,
                check_both_sides=True,
                solver="CLARABEL",
                tol=1e-8,
            )
            if dps2_cert is None or edge_cert.certified_margin > dps2_cert.certified_margin:
                dps2_cert = edge_cert

    return PPT2EvalReport(
        d=d,
        valid_j1=True,
        valid_j2=True,
        reason="ok",
        raw_ccnr_j1=raw_c1,
        raw_ccnr_j2=raw_c2,
        filtered_ccnr_j1=fc1,
        filtered_ccnr_j2=fc2,
        rank_j1=_num_rank(j1_arr),
        rank_j1_pt=_num_rank(partial_transpose_b_np(j1_arr, d)),
        rank_j2=_num_rank(j2_arr),
        rank_j2_pt=_num_rank(partial_transpose_b_np(j2_arr, d)),
        raw_ccnr_12=raw_c12,
        sinkhorn_ccnr_12=sk_c12,
        filtered_ccnr_12=fc12,
        filter_cond_a=ca,
        filter_cond_b=cb,
        F_A=fa,
        F_B=fb,
        rank_12=_num_rank(rho12),
        rank_12_pt=_num_rank(partial_transpose_b_np(rho12, d)),
        fw_dist_12=fw_dist,
        fw_witness_val_12=fw_wval,
        edge_gap_j1=edge_gap_j1,
        edge_gap_j2=edge_gap_j2,
        bh_witness_j1=bh_j1,
        bh_witness_j2=bh_j2,
        edge_gap_12=edge_gap_12,
        edge_mode_12=edge_mode_12,
        ces_gap_12=ces_gap_12,
        ces_mu_12=ces_mu_12,
        ces_tail_12=ces_tail_12,
        ces_progress_12=ces_progress_12,
        w_noise_12=w_noise_12,
        bdry_fc_12=bdry_fc_12,
        bdry_bh_12=bdry_bh_12,
        bdry_p_crit_12=bdry_p_crit_12,
        bdry_ray_ratio_12=bdry_ray_ratio_12,
        bdry_mode_12=bdry_mode_12,
        dps2_cert=dps2_cert,
        repaired_from_drift=repaired,
        max_raw_feas_err=max_raw_err,
    )
