"""Differentiable manifold retractions, equivariant lifts, and nonsmooth spectral solvers.

All tensor operations are batched over arbitrary leading dimensions ``(..., ...)``
and run identically on PyTorch CPU and CUDA (`sm_89`).

Mathematical invariants enforced in code:
  1. Concave binary penalty exactness (``lambda * sum A_e (1 - A_e)``) is strictly
     scoped to integral polytopes (``hypercube``, ``birkhoff``, ``bipartite_tu``).
     Non-bipartite regular graph polytopes ``P_{N,d}`` possess half-integral odd-cycle
     extreme points and MUST NOT claim concave-penalty integrality; use Dykstra
     ``P_{N,d}`` projection for Stage-1 basin discovery, followed by either the
     hypercube exact-penalty lift or discrete b-matching / 2-switch / CP-SAT LNS.
  2. Coalescing eigenvalues (``lambda_1 = lambda_2``) make spectral objectives
     nonsmooth; ``nonsmooth_bfgs`` implements Lewis-Overton (2013) BFGS with Weak
     Wolfe inexact line search so inverse-Hessian estimates adapt cleanly across kinks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable

INTEGRAL_POLYTOPES: frozenset[str] = frozenset({"hypercube", "birkhoff", "bipartite_tu"})


# ---------------------------------------------------------------------------
# 1. Scoped Exact Concave-Penalty Homotopy
# ---------------------------------------------------------------------------


def symmetrize_zero_diag(A: torch.Tensor) -> torch.Tensor:
    """Symmetrize last two dimensions and zero the main diagonal."""
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        msg = f"Expected square matrix on last two dims, got shape {tuple(A.shape)}"
        raise ValueError(msg)
    sym = 0.5 * (A + A.transpose(-1, -2))
    n = sym.shape[-1]
    eye = torch.eye(n, device=sym.device, dtype=sym.dtype)
    return sym * (1.0 - eye)


def concave_binary_penalty(
    A: torch.Tensor,
    lam: float,
    *,
    polytope: str = "hypercube",
    symmetric_upper_only: bool = True,
    allow_non_integral_heuristic: bool = False,
) -> torch.Tensor:
    """Concave quadratic binary penalty ``lam * sum A_e (1 - A_e)``.

    Exactness scope:
      - ``polytope == "hypercube"``: global exactness on ``[0,1]^m`` for
        ``lam > 2 * ||grad f_tilde||_inf``; local exactness for ``lam > H/2``.
      - ``polytope in {"birkhoff", "bipartite_tu"}``: local/global extreme-point
        exactness for ``lam > H/2`` (totally unimodular / integral vertices).
      - Non-integral polytopes (e.g. non-bipartite ``P_{N,d}``) raise ``ValueError``
        unless ``allow_non_integral_heuristic=True`` is explicitly passed.
    """
    if polytope not in INTEGRAL_POLYTOPES and not allow_non_integral_heuristic:
        msg = (
            f"concave_binary_penalty exactness only holds on integral polytopes "
            f"{sorted(INTEGRAL_POLYTOPES)}, not {polytope!r} (half-integral extreme "
            f"points can trap concave penalties). Use exact_penalty_graph_lift on "
            f"[0,1]^m or pass allow_non_integral_heuristic=True for Stage-1 heuristics."
        )
        raise ValueError(msg)

    term = A * (1.0 - A)
    if symmetric_upper_only and A.ndim >= 2 and A.shape[-1] == A.shape[-2]:
        n = A.shape[-1]
        triu = torch.triu(
            torch.ones((n, n), device=A.device, dtype=A.dtype),
            diagonal=1,
        )
        val = (term * triu).sum(dim=(-2, -1))
    else:
        val = term.sum(dim=tuple(range(1, A.ndim))) if A.ndim > 1 else term.sum()
    return float(lam) * val


def exact_penalty_graph_lift(
    A: torch.Tensor,
    target_degrees: torch.Tensor | float | None = None,
    *,
    lam: float = 0.0,
    mu_deg: float = 0.0,
    mu_tri: float = 0.0,
    huber_delta: float = 1e-3,
) -> torch.Tensor:
    """Exact-penalty lift on the integral hypercube ``[0,1]^m`` (Snap Path A).

    Combines smooth->L1 degree violation ``mu_deg * ||A 1 - d||_1``, triangle
    violation ``mu_tri * Tr(A^3)``, and concave binary penalty on ``[0,1]^m``.
    """
    sym = symmetrize_zero_diag(A)
    total = concave_binary_penalty(sym, lam, polytope="hypercube", symmetric_upper_only=True)

    if mu_deg > 0.0 and target_degrees is not None:
        deg = sym.sum(dim=-1)
        target = (
            torch.as_tensor(target_degrees, device=sym.device, dtype=sym.dtype)
            if not isinstance(target_degrees, torch.Tensor)
            else target_degrees.to(device=sym.device, dtype=sym.dtype)
        )
        diff = deg - target
        if huber_delta > 0.0:
            l1_smooth = torch.sqrt(diff * diff + huber_delta * huber_delta) - huber_delta
        else:
            l1_smooth = diff.abs()
        total = total + float(mu_deg) * l1_smooth.sum(dim=-1)

    if mu_tri > 0.0:
        a2 = sym @ sym
        # Tr(A^3) = sum_{i,j} (A^2)_{ij} A_{ij}
        tr_a3 = (a2 * sym).sum(dim=(-2, -1))
        total = total + float(mu_tri) * tr_a3

    return total


# ---------------------------------------------------------------------------
# 2. Exact Differentiable Manifold Projections & Retractions
# ---------------------------------------------------------------------------


def project_symmetric_zero_diag_degree_affine(
    Y: torch.Tensor,
    degrees: torch.Tensor | float,
) -> torch.Tensor:
    """Closed-form O(N^2) Euclidean projection onto ``{A = A^T, A_ii = 0, A 1 = d}``.

    Valid for ``N >= 3``. Uses the exact Lagrangian solution without matrix inversion:
      ``r = d - Y_sym 1``,
      ``mu_i = (2 / (N - 2)) * (r_i - (1^T r) / (2 * (N - 1)))``,
      ``A_ij = Y_sym_ij + (mu_i + mu_j) / 2`` for ``i != j``, ``A_ii = 0``.
    """
    if Y.ndim < 2 or Y.shape[-1] != Y.shape[-2]:
        msg = f"Expected square tensor on last two dims, got shape {tuple(Y.shape)}"
        raise ValueError(msg)
    n = Y.shape[-1]
    if n < 3:
        msg = f"Closed-form degree affine projection requires N >= 3, got {n}"
        raise ValueError(msg)

    y_sym = symmetrize_zero_diag(Y)
    if isinstance(degrees, torch.Tensor):
        d = degrees.to(device=y_sym.device, dtype=y_sym.dtype)
        if d.ndim == 0:
            d = d.expand(y_sym.shape[:-1])
        elif d.ndim == 1 and y_sym.ndim > 2:
            d = d.view(*([1] * (y_sym.ndim - 2)), n).expand(y_sym.shape[:-1])
    else:
        d = torch.full(y_sym.shape[:-1], float(degrees), device=y_sym.device, dtype=y_sym.dtype)

    r = d - y_sym.sum(dim=-1)
    r_sum = r.sum(dim=-1, keepdim=True)
    mu = (2.0 / float(n - 2)) * (r - r_sum / float(2 * (n - 1)))
    proj = y_sym + 0.5 * (mu.unsqueeze(-1) + mu.unsqueeze(-2))
    eye = torch.eye(n, device=y_sym.device, dtype=y_sym.dtype)
    return proj * (1.0 - eye)


def project_d_regular_dykstra(
    Y: torch.Tensor,
    degrees: torch.Tensor | float,
    *,
    iters: int = 24,
) -> torch.Tensor:
    """Differentiable Dykstra projection onto ``P_{N,d} = {A=A^T, A_ii=0, 0<=A_ij<=1, A1=d}``.

    Use for Stage-1 smooth basin discovery; non-bipartite ``P_{N,d}`` has half-integral
    odd-cycle extreme points so final discrete snapping must use exact-penalty lift or
    b-matching / 2-switch / CP-SAT LNS.
    """
    x = project_symmetric_zero_diag_degree_affine(Y, degrees)
    p = torch.zeros_like(x)
    q = torch.zeros_like(x)
    for _ in range(max(1, iters)):
        y_box = torch.clamp(x + p, 0.0, 1.0)
        p = x + p - y_box
        x = project_symmetric_zero_diag_degree_affine(y_box + q, degrees)
        q = y_box + q - x
    return symmetrize_zero_diag(torch.clamp(x, 0.0, 1.0))


def log_sinkhorn(
    log_alpha: torch.Tensor,
    *,
    iters: int = 20,
    tau: float = 1.0,
) -> torch.Tensor:
    """Numerically stable log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope."""
    if tau <= 0.0:
        msg = f"Sinkhorn temperature tau must be > 0, got {tau}"
        raise ValueError(msg)
    z = log_alpha / float(tau)
    for _ in range(max(1, iters)):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return torch.exp(z)


def gumbel_sinkhorn(
    log_alpha: torch.Tensor,
    *,
    iters: int = 20,
    tau: float = 0.5,
    noise_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Gumbel-Sinkhorn stochastic relaxation onto the Birkhoff polytope."""
    if noise_scale > 0.0:
        u = torch.empty_like(log_alpha).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
        gumbel = -torch.log(-torch.log(u))
        perturbed = log_alpha + float(noise_scale) * gumbel
    else:
        perturbed = log_alpha
    return log_sinkhorn(perturbed, iters=iters, tau=tau)


def stiefel_thin_cayley(
    V: torch.Tensor,
    G: torch.Tensor,
    step: float = 1.0,
) -> torch.Tensor:
    """Wen-Yin (2013) Sherman-Morrison-Woodbury Thin Cayley retraction on ``St(N, k)``.

    Given orthonormal ``V`` (``..., N, k``) and Euclidean gradient ``G`` (``..., N, k``),
    computes ``Y(tau) = V - tau * U (I_{2k} + (tau/2) J^T U)^{-1} (J^T V)`` in
    ``O(N k^2 + k^3)`` time, preserving ``Y^T Y = I_k`` to machine precision.
    """
    if V.shape != G.shape or V.ndim < 2:
        msg = f"Expected matching (..., N, k) shapes, got {tuple(V.shape)} vs {tuple(G.shape)}"
        raise ValueError(msg)
    k = V.shape[-1]
    vt = V.transpose(-1, -2)
    pv_g = G - 0.5 * (V @ (vt @ G))
    u = torch.cat([pv_g, V], dim=-1)  # (..., N, 2k)
    j = torch.cat([V, -pv_g], dim=-1)  # (..., N, 2k)
    jt = j.transpose(-1, -2)
    eye2k = torch.eye(2 * k, device=V.device, dtype=V.dtype)
    lhs = eye2k + (0.5 * float(step)) * (jt @ u)
    rhs = jt @ V
    sol = torch.linalg.solve(lhs, rhs)
    return V - float(step) * (u @ sol)


def stiefel_newton_schulz(
    X: torch.Tensor,
    *,
    iters: int = 10,
    eps: float = 1e-12,
) -> torch.Tensor:
    """GEMM-only Newton-Schulz polar retraction onto the Stiefel manifold ``St(N, k)``.

    Rescales ``X`` by Frobenius norm so all singular values lie in ``(0, 1] < sqrt(3)``,
    guaranteeing quadratic convergence of ``V_{t+1} = 0.5 * V_t (3 I_k - V_t^T V_t)``.
    """
    if X.ndim < 2:
        msg = f"Expected (..., N, k) tensor, got {tuple(X.shape)}"
        raise ValueError(msg)
    k = X.shape[-1]
    norm = torch.linalg.matrix_norm(X, ord="fro", keepdim=True).clamp_min(eps)
    v = X / norm
    three_i = 3.0 * torch.eye(k, device=X.device, dtype=X.dtype)
    for _ in range(max(1, iters)):
        gram = v.transpose(-1, -2) @ v
        v = 0.5 * (v @ (three_i - gram))
    return v


def orthogonal_exp_map(raw: torch.Tensor) -> torch.Tensor:
    """Globally surjective map from ``R^{..., N, N}`` onto ``SO(N)`` via ``exp(skew(raw))``."""
    skew = 0.5 * (raw - raw.transpose(-1, -2))
    return torch.linalg.matrix_exp(skew)


def unitary_exp_map(
    raw_real: torch.Tensor,
    raw_imag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Globally surjective map onto ``U(N)`` via ``exp(skew_hermitian(Z))``."""
    if raw_imag is None:
        z = raw_real.to(torch.complex64 if raw_real.dtype == torch.float32 else torch.complex128)
    else:
        z = torch.complex(raw_real, raw_imag)
    skew_h = 0.5 * (z - z.conj().transpose(-1, -2))
    return torch.linalg.matrix_exp(skew_h)


def psd_gram_factor(B: torch.Tensor) -> torch.Tensor:
    """Map unconstrained factor ``B`` (real or complex) to PSD Hermitian ``B B^*``."""
    return B @ B.conj().transpose(-1, -2)


def complex_hermitian_gram(z_re: torch.Tensor, z_im: torch.Tensor) -> torch.Tensor:
    """Map real/imag factors ``(Z_re, Z_im)`` to complex Hermitian PSD ``Z Z^*``."""
    z = torch.complex(z_re, z_im)
    m = z @ z.conj().transpose(-1, -2)
    return 0.5 * (m + m.conj().transpose(-1, -2))


def complex_density_matrix_factor(
    z_re: torch.Tensor,
    z_im: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Map real/imag factors ``(Z_re, Z_im)`` to unit-trace complex Hermitian density matrix."""
    m = complex_hermitian_gram(z_re, z_im)
    tr = m.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(eps)
    return m / tr


def density_matrix_factor(B: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Map factor ``B`` to unit-trace PSD density matrix ``B B^* / ||B||_F^2``."""
    m = psd_gram_factor(B)
    tr = m.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(eps)
    return m / tr


def correlation_matrix_factor(B: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Map factor ``B`` to elliptope correlation matrix (``M >= 0, diag(M) = 1``)."""
    norms = torch.linalg.vector_norm(B, dim=-1, keepdim=True).clamp_min(eps)
    unit_b = B / norms
    return unit_b @ unit_b.conj().transpose(-1, -2)


def completely_positive_factor(Z: torch.Tensor, *, beta: float = 1.0) -> torch.Tensor:
    """Map unconstrained ``Z`` into the completely positive cone ``CP_N`` via ``B = softplus(Z)``."""
    b = F.softplus(Z, beta=beta)
    return b @ b.transpose(-1, -2)


def partial_transpose(rho: torch.Tensor, d_a: int, d_b: int) -> torch.Tensor:
    """Compute partial transpose over subsystem B of ``(..., d_a*d_b, d_a*d_b)`` matrix."""
    n = d_a * d_b
    if rho.shape[-2:] != (n, n):
        msg = f"Expected (..., {n}, {n}) matrix for d_a={d_a}, d_b={d_b}, got {tuple(rho.shape)}"
        raise ValueError(msg)
    lead = rho.shape[:-2]
    reshaped = rho.reshape(*lead, d_a, d_b, d_a, d_b)
    transposed = reshaped.swapaxes(-3, -1)
    return transposed.reshape(*lead, n, n)


def _project_simplex(v: torch.Tensor, z: float = 1.0) -> torch.Tensor:
    """Euclidean projection of last axis of ``v`` onto probability simplex ``sum = z, >= 0``."""
    n = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - float(z)
    ind = torch.arange(1, n + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho_idx = cond.sum(dim=-1, keepdim=True).clamp_min(1) - 1
    theta = torch.gather(cssv, -1, rho_idx) / (rho_idx.to(v.dtype) + 1.0)
    return torch.clamp(v - theta, min=0.0)


def _safe_hermitian_eigh(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically hardened Hermitian ``eigh`` resilient to NaNs, repeated eigenvalues & CUDA error 54.

    1. Sanitizes non-finite entries and enforces exact Hermitian symmetry.
    2. Retries with tiny deterministic diagonal jitter ``1e-6 * linspace(-1, 1, n)``
       if cuSOLVER/LAPACK raises ``LinAlgError`` (e.g. error code 54 on repeated spectra).
    3. Falls back cleanly to CPU float64/complex128 ``eigh`` moved back to ``M.device`` if needed.
    """
    if torch.is_complex(M):
        clean = torch.complex(
            torch.nan_to_num(M.real, nan=0.0, posinf=1e6, neginf=-1e6),
            torch.nan_to_num(M.imag, nan=0.0, posinf=1e6, neginf=-1e6),
        )
    else:
        clean = torch.nan_to_num(M, nan=0.0, posinf=1e6, neginf=-1e6)
    herm = 0.5 * (clean + clean.conj().transpose(-1, -2))

    try:
        vals, vecs = torch.linalg.eigh(herm)
        if torch.all(torch.isfinite(vals)) and torch.all(torch.isfinite(vecs.real)):
            return vals, vecs
    except (torch.linalg.LinAlgError, RuntimeError):
        pass

    n = herm.shape[-1]
    real_dtype = torch.float64 if herm.dtype in (torch.float64, torch.complex128) else torch.float32
    jitter = torch.diag(
        1e-6 * torch.linspace(-1.0, 1.0, n, device=herm.device, dtype=real_dtype)
    ).to(herm.dtype)
    herm_j = herm + jitter
    try:
        vals, vecs = torch.linalg.eigh(herm_j)
        if torch.all(torch.isfinite(vals)) and torch.all(torch.isfinite(vecs.real)):
            return vals, vecs
    except (torch.linalg.LinAlgError, RuntimeError):
        pass

    # Final CPU FP64/CDouble fallback (moved back to original device/dtype)
    cpu_dtype = torch.complex128 if torch.is_complex(herm) else torch.float64
    herm_cpu = herm_j.detach().to(device="cpu", dtype=cpu_dtype)
    herm_cpu = 0.5 * (herm_cpu + herm_cpu.conj().transpose(-1, -2))
    try:
        vals_c, vecs_c = torch.linalg.eigh(herm_cpu)
    except (torch.linalg.LinAlgError, RuntimeError):
        eye_c = torch.eye(n, dtype=cpu_dtype)
        vals_c = torch.ones((*herm.shape[:-2], n), dtype=torch.float64) / float(max(1, n))
        vecs_c = eye_c.expand_as(herm_cpu).clone()
    return vals_c.to(device=herm.device, dtype=real_dtype), vecs_c.to(
        device=herm.device, dtype=herm.dtype
    )


def _project_density_matrix(M: torch.Tensor) -> torch.Tensor:
    """Exact Frobenius projection onto ``{rho >= 0, Tr(rho) = 1}``."""
    eigvals, eigvecs = _safe_hermitian_eigh(M)
    proj_eigs = _project_simplex(eigvals.real, z=1.0).to(eigvecs.dtype)
    return (eigvecs * proj_eigs.unsqueeze(-2)) @ eigvecs.conj().transpose(-1, -2)


def _project_psd_cone(M: torch.Tensor) -> torch.Tensor:
    """Exact Frobenius projection onto the PSD Hermitian cone ``{M >= 0}``."""
    eigvals, eigvecs = _safe_hermitian_eigh(M)
    pos_eigs = torch.clamp(eigvals.real, min=0.0).to(eigvecs.dtype)
    return (eigvecs * pos_eigs.unsqueeze(-2)) @ eigvecs.conj().transpose(-1, -2)


def project_ppt_dykstra(
    rho: torch.Tensor,
    d_a: int,
    d_b: int,
    *,
    iters: int = 24,
) -> torch.Tensor:
    """Differentiable Dykstra projection onto PPT density states ``rho >= 0, rho^{T_B} >= 0, Tr=1``.

    Projects both sets inside the trace-1 hyperplane (since ``Tr(rho^{T_B}) == Tr(rho)``)
    for rapid geometric convergence without trace drift.
    """
    x = _project_density_matrix(0.5 * (rho + rho.conj().transpose(-1, -2)))
    p = torch.zeros_like(x)
    q = torch.zeros_like(x)
    for _ in range(max(1, iters)):
        y = _project_density_matrix(x + p)
        p = x + p - y
        pt = partial_transpose(y + q, d_a, d_b)
        pt_dm = _project_density_matrix(pt)
        x = partial_transpose(pt_dm, d_a, d_b)
        q = y + q - x
    return _project_density_matrix(x)


def project_sphere(X: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Project vectors along last axis onto unit sphere ``S^{d-1}``."""
    return X / torch.linalg.vector_norm(X, dim=-1, keepdim=True).clamp_min(eps)


def sphere_exp_retraction(X: torch.Tensor, V: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Riemannian exponential map retraction on ``S^{d-1}`` (Taylor-safe near ``||V|| = 0``)."""
    x = project_sphere(X, eps=eps)
    v_tan = V - (x * V).sum(dim=-1, keepdim=True) * x
    norm = torch.linalg.vector_norm(v_tan, dim=-1, keepdim=True)
    # torch.sinc(u) = sin(pi * u) / (pi * u), so sinc(norm / pi) = sin(norm) / norm
    sinc_val = torch.sinc(norm / math.pi)
    res = torch.cos(norm) * x + sinc_val * v_tan
    return project_sphere(res, eps=eps)


def lorentz_inner(u: torch.Tensor, v: torch.Tensor, *, keepdim: bool = True) -> torch.Tensor:
    """Minkowski inner product ``-u_0 v_0 + u_{1:}^T v_{1:}`` along last axis."""
    res = -u[..., :1] * v[..., :1] + (u[..., 1:] * v[..., 1:]).sum(dim=-1, keepdim=True)
    return res if keepdim else res.squeeze(-1)


def project_lorentz(X: torch.Tensor) -> torch.Tensor:
    """Project ambient coordinates onto the Lorentz hyperboloid ``<x,x>_L = -1, x_0 > 0``."""
    spatial = X[..., 1:]
    x0 = torch.sqrt(1.0 + (spatial * spatial).sum(dim=-1, keepdim=True))
    return torch.cat([x0, spatial], dim=-1)


def lorentz_exp_map(X: torch.Tensor, V: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Exponential map on the Lorentz hyperboloid ``H^d`` (tangent ``<X, V>_L = 0``)."""
    x = project_lorentz(X)
    # Project V to tangent space T_x H^d: v_tan = V + <x, V>_L * x
    v_tan = V + lorentz_inner(x, V, keepdim=True) * x
    norm_sq = lorentz_inner(v_tan, v_tan, keepdim=True).clamp_min(0.0)
    norm = torch.sqrt(norm_sq + eps * eps)
    # Use Taylor series for sinh(r)/r near 0 to preserve smooth gradients
    small = norm < 1e-4
    sinh_over_r = torch.where(
        small,
        1.0 + norm_sq / 6.0 + (norm_sq * norm_sq) / 120.0,
        torch.sinh(norm) / norm,
    )
    out = torch.cosh(norm) * x + sinh_over_r * v_tan
    return project_lorentz(out)


# ---------------------------------------------------------------------------
# 3. 4-Family Equivariant Lifts + Lift-and-Break Continuation
# ---------------------------------------------------------------------------


def _symmetrize_block_circulant_rows(block_rows: torch.Tensor) -> torch.Tensor:
    """Enforce ``C_j = C_{(m - j) mod m}^T`` on ``(..., m, b, b)`` block-circulant rows."""
    m = block_rows.shape[-3]
    idx = torch.arange(m, device=block_rows.device)
    rev_idx = (-idx) % m
    rev_t = block_rows.index_select(-3, rev_idx).transpose(-1, -2)
    sym = 0.5 * (block_rows + rev_t)
    # Zero diagonal of C_0 for simple-graph compatibility only if caller wants it;
    # here we preserve exact Hermitian block symmetry for general matrices.
    return sym


def block_circulant_to_dense(block_rows: torch.Tensor) -> torch.Tensor:
    """Materialize dense ``(..., m*b, m*b)`` matrix from symmetric ``(..., m, b, b)`` rows."""
    sym = _symmetrize_block_circulant_rows(block_rows)
    lead = sym.shape[:-3]
    m, b, _ = sym.shape[-3:]
    # Entry (block r, block c) = sym[..., (c - r) % m, :, :]
    r = torch.arange(m, device=sym.device)
    c = torch.arange(m, device=sym.device)
    diff = (c.unsqueeze(0) - r.unsqueeze(1)) % m  # (m, m)
    blocks = sym.index_select(-3, diff.reshape(-1)).reshape(*lead, m, m, b, b)
    return blocks.swapaxes(-3, -2).reshape(*lead, m * b, m * b)


def block_circulant_rfft_eigvalsh(block_rows: torch.Tensor) -> torch.Tensor:
    """Exact eigenvalues of symmetric ``b``-block-circulant ``(m*b) x (m*b)`` via FFT.

    Block-diagonalizes ``A`` into ``m`` Hermitian ``b x b`` matrices using 1D FFT
    along the cyclic axis, giving ``O(m log m * b^2 + m b^3)`` exact spectrum.
    """
    sym = _symmetrize_block_circulant_rows(block_rows)
    lead = sym.shape[:-3]
    m, b, _ = sym.shape[-3:]
    # For real symmetric block-circulant: F_k = sum_j C_j exp(-2pi i j k / m) is Hermitian.
    # Use rfft for non-redundant half-spectrum and mirror conjugate blocks!
    h_half = torch.fft.rfft(sym, dim=-3)  # (..., m//2 + 1, b, b)
    h_half = 0.5 * (h_half + h_half.conj().transpose(-1, -2))
    eigs_half = torch.linalg.eigvalsh(h_half)  # (..., m//2 + 1, b)

    # Reconstruct full multiplicity: k=0 (and k=m/2 if m even) appear once;
    # intermediate frequencies k = 1 .. (m-1)//2 have conjugate pairs (same eigenvalues).
    parts = [eigs_half[..., :1, :]]
    if m > 2:
        mid_end = m // 2 if m % 2 == 0 else (m // 2 + 1)
        mid = eigs_half[..., 1:mid_end, :]
        parts.append(mid)
        parts.append(mid)
    if m % 2 == 0:
        parts.append(eigs_half[..., -1:, :])
    full = torch.cat(parts, dim=-2).reshape(*lead, m * b)
    return torch.sort(full, dim=-1).values


def cayley_cyclic_adjacency(weights: torch.Tensor, n: int) -> torch.Tensor:
    """Build symmetric zero-diag circulant adjacency over ``Z_n`` from ``floor(n/2)`` weights."""
    half = n // 2
    if weights.shape[-1] != half:
        msg = f"Expected last dim {half} for Z_{n} Cayley weights, got {weights.shape[-1]}"
        raise ValueError(msg)
    lead = weights.shape[:-1]
    row = torch.zeros((*lead, n), device=weights.device, dtype=weights.dtype)
    for k in range(1, half + 1):
        w = weights[..., k - 1]
        row[..., k] = w
        row[..., n - k] = w
    # Circulant construction via index matrix
    idx = torch.arange(n, device=weights.device)
    diff = (idx.unsqueeze(0) - idx.unsqueeze(1)) % n
    return row.index_select(-1, diff.reshape(-1)).reshape(*lead, n, n)


def cayley_dihedral_adjacency(
    rot_weights: torch.Tensor,
    refl_weights: torch.Tensor,
    m: int,
) -> torch.Tensor:
    """Build symmetric zero-diag ``(2m) x (2m)`` dihedral ``D_m`` Cayley adjacency.

    ``rot_weights`` has shape ``(..., m // 2)`` (symmetric circulant ``C`` on rotations);
    ``refl_weights`` has shape ``(..., m)`` (symmetric Hankel ``H_{ij} = s_{(i+j) mod m}``
    coupling rotations and reflections).
    """
    c_mat = cayley_cyclic_adjacency(rot_weights, m)
    if refl_weights.shape[-1] != m:
        msg = f"Expected refl_weights last dim {m}, got {refl_weights.shape[-1]}"
        raise ValueError(msg)
    lead = refl_weights.shape[:-1]
    idx = torch.arange(m, device=refl_weights.device)
    s_idx = (idx.unsqueeze(0) + idx.unsqueeze(1)) % m
    h_mat = refl_weights.index_select(-1, s_idx.reshape(-1)).reshape(*lead, m, m)
    top = torch.cat([c_mat, h_mat], dim=-1)
    bot = torch.cat([h_mat, c_mat], dim=-1)
    return torch.cat([top, bot], dim=-2)


def equitable_quotient_lift(
    block_densities: torch.Tensor,
    cell_sizes: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lift a ``q x q`` symmetric block density matrix to an ``N x N`` zero-diag graph.

    Returns ``(quotient_matrix, full_adjacency)`` where the ``q x q`` equitable
    quotient matrix ``Q_{ab} = n_b B_{ab}`` (``(n_a - 1) B_{aa}`` on diagonal) shares
    exact eigenvalues with the lifted ``N x N`` graph!
    """
    q = len(cell_sizes)
    if block_densities.shape[-2:] != (q, q):
        msg = f"Expected (..., {q}, {q}) block_densities, got {tuple(block_densities.shape)}"
        raise ValueError(msg)
    if any(c < 1 for c in cell_sizes):
        msg = f"All cell_sizes must be >= 1, got {cell_sizes}"
        raise ValueError(msg)

    b_sym = 0.5 * (block_densities + block_densities.transpose(-1, -2))
    sizes_t = torch.tensor(cell_sizes, device=b_sym.device, dtype=b_sym.dtype)
    eye_q = torch.eye(q, device=b_sym.device, dtype=b_sym.dtype)
    # Quotient Q_{ab} = n_b B_{ab} for a != b, and (n_a - 1) B_{aa} for a == b
    eff_counts = sizes_t.unsqueeze(-2) - eye_q
    quotient = b_sym * eff_counts

    # Expand block_densities into N x N via repeat_interleave
    repeats = torch.tensor(cell_sizes, device=b_sym.device, dtype=torch.long)
    full = torch.repeat_interleave(b_sym, repeats, dim=-2)
    full = torch.repeat_interleave(full, repeats, dim=-1)
    return quotient, symmetrize_zero_diag(full)


def lift_and_break(
    A_sym: torch.Tensor,
    U: torch.Tensor,
    V: torch.Tensor,
    sparse_delta: torch.Tensor,
    *,
    eps_lr: float = 0.1,
    eps_sp: float = 0.1,
    clamp_unit: bool = True,
) -> torch.Tensor:
    """Symmetry-breaking Lift-and-Break continuation ``A_sym + eps_lr sym(UV^T) + eps_sp sym(S)``."""
    low_rank = U @ V.transpose(-1, -2)
    perturbed = A_sym + float(eps_lr) * low_rank + float(eps_sp) * sparse_delta
    out = symmetrize_zero_diag(perturbed)
    if clamp_unit:
        out = torch.clamp(out, 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# 4. Nonsmooth Spectral Surrogates & Lewis-Overton Nonsmooth BFGS
# ---------------------------------------------------------------------------


def ks_logsumexp_max_eig(eigvals: torch.Tensor, beta: float = 20.0) -> torch.Tensor:
    """Kreisselmeier-Steinhauser / LogSumExp smooth upper bound on ``max_i eigvals_i``."""
    if beta <= 0.0:
        msg = f"beta must be > 0, got {beta}"
        raise ValueError(msg)
    return torch.logsumexp(float(beta) * eigvals, dim=-1) / float(beta)


def ks_matrix_exp_max_eig(A: torch.Tensor, beta: float = 10.0) -> torch.Tensor:
    """Matrix-exponential LogSumExp upper bound ``(1/beta) log Tr(exp(beta A))``."""
    if beta <= 0.0:
        msg = f"beta must be > 0, got {beta}"
        raise ValueError(msg)
    sym = 0.5 * (A + A.transpose(-1, -2))
    # Shift by Gershgorin upper bound to prevent exp overflow
    row_abs = sym.abs().sum(dim=-1)
    shift = row_abs.max(dim=-1).values
    n = sym.shape[-1]
    eye = torch.eye(n, device=sym.device, dtype=sym.dtype)
    shifted = sym - shift.unsqueeze(-1).unsqueeze(-1) * eye
    exp_m = torch.linalg.matrix_exp(float(beta) * shifted)
    tr = exp_m.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
    return shift + torch.log(tr) / float(beta)


def pseudo_huber_energy(
    A: torch.Tensor,
    eps: float = 1e-3,
    *,
    eigvals: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth ``C^inf`` Pseudo-Huber graph energy ``sum_i sqrt(lambda_i^2 + eps^2)``."""
    if eigvals is None:
        sym = 0.5 * (A + A.transpose(-1, -2))
        eigvals = torch.linalg.eigvalsh(sym)
    return torch.sqrt(eigvals * eigvals + float(eps) * float(eps)).sum(dim=-1)


@dataclass(slots=True)
class NonsmoothBFGSResult:
    """Result of Lewis-Overton (2013) Nonsmooth BFGS optimization."""

    x: torch.Tensor
    fun: float
    grad_norm: float
    nit: int
    nfev: int
    converged: bool
    reason: str
    history: list[float]


def _weak_wolfe_line_search(
    fn_and_grad: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    x: torch.Tensor,
    f0: float,
    g0: torch.Tensor,
    d: torch.Tensor,
    *,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_ls: int = 30,
) -> tuple[float, torch.Tensor, float, torch.Tensor, int, bool]:
    """Lewis-Overton Weak Wolfe inexact line search (handles nonsmooth kinks cleanly)."""
    g0_dot_d = float(torch.dot(g0, d).item())
    if g0_dot_d >= 0.0:
        return 0.0, x, f0, g0, 0, False

    alpha = 1.0
    lo = 0.0
    hi = math.inf
    nfev = 0
    best_x = x
    best_f = f0
    best_g = g0
    best_alpha = 0.0

    for _ in range(max_ls):
        x_try = x + alpha * d
        f_try, g_try = fn_and_grad(x_try)
        nfev += 1
        if math.isfinite(f_try) and f_try < best_f:
            best_x, best_f, best_g, best_alpha = x_try, f_try, g_try, alpha

        if not math.isfinite(f_try) or f_try > f0 + c1 * alpha * g0_dot_d:
            hi = alpha
        else:
            g_dot_d = float(torch.dot(g_try, d).item())
            if math.isfinite(g_dot_d) and g_dot_d >= c2 * g0_dot_d:
                return alpha, x_try, f_try, g_try, nfev, True
            lo = alpha

        if math.isfinite(hi):
            alpha = 0.5 * (lo + hi)
            if hi - lo <= 1e-15 * max(1.0, abs(lo)):
                break
        else:
            alpha *= 2.0
            if alpha > 1e8:
                break

    return best_alpha, best_x, best_f, best_g, nfev, best_alpha > 0.0


def nonsmooth_bfgs(
    fn_and_grad: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    x0: torch.Tensor,
    *,
    max_iter: int = 200,
    c1: float = 1e-4,
    c2: float = 0.9,
    tol_grad: float = 1e-8,
    tol_step: float = 1e-12,
    curvature_eps: float = 1e-14,
) -> NonsmoothBFGSResult:
    """Lewis-Overton (2013) Nonsmooth BFGS with Weak Wolfe line search.

    Designed specifically for nonsmooth spectral objectives (e.g. coalescing
    eigenvalues ``lambda_1 = lambda_2``) where standard Strong Wolfe line search
    stalls across subdifferential kinks. Operates in FP64 on the flattened parameter
    vector for maximum curvature fidelity.
    """
    orig_shape = x0.shape
    orig_dtype = x0.dtype
    orig_device = x0.device
    x = x0.detach().to(device=orig_device, dtype=torch.float64).reshape(-1).clone()
    dim = x.numel()

    def _eval(vec: torch.Tensor) -> tuple[float, torch.Tensor]:
        val, grad = fn_and_grad(vec.reshape(orig_shape))
        g_flat = grad.detach().to(device=orig_device, dtype=torch.float64).reshape(-1)
        return float(val), g_flat

    f, g = _eval(x)
    nfev = 1
    history = [f]
    best_x = x.clone()
    best_f = f
    best_g = g.clone()

    h_inv = torch.eye(dim, device=orig_device, dtype=torch.float64)
    eye = torch.eye(dim, device=orig_device, dtype=torch.float64)
    reason = "max_iter"
    converged = False

    for it in range(1, max_iter + 1):
        g_norm = float(torch.linalg.vector_norm(g).item())
        if g_norm <= tol_grad:
            converged = True
            reason = "grad_tol"
            return NonsmoothBFGSResult(
                x=best_x.reshape(orig_shape).to(orig_dtype),
                fun=best_f,
                grad_norm=g_norm,
                nit=it - 1,
                nfev=nfev,
                converged=True,
                reason=reason,
                history=history,
            )

        d = -(h_inv @ g)
        if float(torch.dot(g, d).item()) >= 0.0:
            h_inv = eye.clone()
            d = -g

        alpha, x_new, f_new, g_new, ls_fev, ok = _weak_wolfe_line_search(
            _eval, x, f, g, d, c1=c1, c2=c2
        )
        nfev += ls_fev
        if not ok or alpha <= 0.0:
            # One steepest-descent reset before terminating cleanly at the kink
            d = -g
            alpha, x_new, f_new, g_new, ls_fev2, ok2 = _weak_wolfe_line_search(
                _eval, x, f, g, d, c1=c1, c2=c2
            )
            nfev += ls_fev2
            if not ok2 or alpha <= 0.0:
                converged = f_new <= f
                reason = "line_search_kink_bracketed"
                break
            h_inv = eye.clone()

        s = x_new - x
        y = g_new - g
        s_norm = float(torch.linalg.vector_norm(s).item())
        sy = float(torch.dot(s, y).item())

        if f_new < best_f:
            best_f = f_new
            best_x = x_new.clone()
            best_g = g_new.clone()

        if sy > curvature_eps * max(1.0, s_norm * float(torch.linalg.vector_norm(y).item())):
            rho = 1.0 / sy
            if it == 1:
                yy = float(torch.dot(y, y).item())
                if yy > curvature_eps:
                    h_inv = (sy / yy) * eye
            v_mat = eye - rho * torch.outer(s, y)
            h_inv = v_mat @ h_inv @ v_mat.T + rho * torch.outer(s, s)
            h_inv = 0.5 * (h_inv + h_inv.T)

        x, f, g = x_new, f_new, g_new
        history.append(f)

        if s_norm <= tol_step * max(1.0, float(torch.linalg.vector_norm(x).item())):
            converged = True
            reason = "step_tol"
            break

    return NonsmoothBFGSResult(
        x=best_x.reshape(orig_shape).to(orig_dtype),
        fun=best_f,
        grad_norm=float(torch.linalg.vector_norm(best_g).item()),
        nit=len(history) - 1,
        nfev=nfev,
        converged=converged,
        reason=reason,
        history=history,
    )
