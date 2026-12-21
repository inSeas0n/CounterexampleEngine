"""Unit tests for manifolds, nonsmooth BFGS, adaptive GPU/CPU solver, and NVRTC sm_89 PTX."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from ce_engine.gpu.gpu_solver import (
    SolveConfig,
    _spec_flags,
    adaptive_top_eigs,
    enumerate_abelian_groups,
    paterson_stockmeyer_poly_trace,
    rank1_edge_perturbation_screen,
    rayleigh_joint_min_step,
    select_compute_device,
    solve_conjecture,
)
from ce_engine.gpu.nvrtc_runner import (
    SMEM_LIMIT_BYTES,
    compile_tabu_kernels_ptx,
    compute_tabu_smem_bytes,
    find_ollama_nvrtc_dir,
)
from ce_engine.manifolds.manifolds import (
    block_circulant_rfft_eigvalsh,
    block_circulant_to_dense,
    cayley_cyclic_adjacency,
    cayley_dihedral_adjacency,
    completely_positive_factor,
    complex_density_matrix_factor,
    complex_hermitian_gram,
    concave_binary_penalty,
    correlation_matrix_factor,
    density_matrix_factor,
    equitable_quotient_lift,
    exact_penalty_graph_lift,
    gumbel_sinkhorn,
    ks_logsumexp_max_eig,
    ks_matrix_exp_max_eig,
    lift_and_break,
    log_sinkhorn,
    lorentz_exp_map,
    lorentz_inner,
    nonsmooth_bfgs,
    orthogonal_exp_map,
    partial_transpose,
    project_d_regular_dykstra,
    project_lorentz,
    project_ppt_dykstra,
    project_sphere,
    project_symmetric_zero_diag_degree_affine,
    psd_gram_factor,
    pseudo_huber_energy,
    sphere_exp_retraction,
    stiefel_newton_schulz,
    stiefel_thin_cayley,
    unitary_exp_map,
)
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    BaseConjectureSpec,
    ConjectureMeta,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
    RelaxedLossOut,
)


def test_concave_penalty_scoping_and_exact_lift() -> None:
    torch.manual_seed(0)
    a = torch.rand((4, 8, 8))
    a = 0.5 * (a + a.transpose(-1, -2))
    a.diagonal(dim1=-2, dim2=-1).zero_()

    pen = concave_binary_penalty(a, lam=2.0, polytope="hypercube")
    assert pen.shape == (4,)
    assert torch.all(pen > 0.0)

    # Integral vertices have zero concave penalty
    a_bin = (a > 0.5).float()
    assert torch.allclose(concave_binary_penalty(a_bin, lam=5.0, polytope="hypercube"), torch.zeros(4))

    # Non-bipartite P_{N,d} MUST reject exact concave-penalty claims unless explicitly heuristic
    with pytest.raises(ValueError, match="integral polytopes"):
        concave_binary_penalty(a, lam=1.0, polytope="d_regular_simple")
    pen_heur = concave_binary_penalty(
        a, lam=1.0, polytope="d_regular_simple", allow_non_integral_heuristic=True
    )
    assert pen_heur.shape == (4,)

    lift = exact_penalty_graph_lift(a, target_degrees=3.0, lam=0.5, mu_deg=1.0, mu_tri=0.2)
    assert lift.shape == (4,)
    assert torch.all(torch.isfinite(lift))


def test_d_regular_dykstra_and_sinkhorn() -> None:
    torch.manual_seed(1)
    y = torch.randn((3, 10, 10), requires_grad=True)
    aff = project_symmetric_zero_diag_degree_affine(y, degrees=3.0)
    assert torch.allclose(aff, aff.transpose(-1, -2), atol=1e-6)
    assert torch.allclose(aff.diagonal(dim1=-2, dim2=-1), torch.zeros(3, 10), atol=1e-6)
    assert torch.allclose(aff.sum(dim=-1), torch.full((3, 10), 3.0), atol=1e-5)

    p_reg = project_d_regular_dykstra(y, degrees=3.0, iters=60)
    assert float(p_reg.detach().min()) >= -1e-6
    assert float(p_reg.detach().max()) <= 1.0 + 1e-6
    assert torch.allclose(p_reg.sum(dim=-1), torch.full((3, 10), 3.0), atol=1e-4)
    p_reg.sum().backward()
    assert y.grad is not None and torch.all(torch.isfinite(y.grad))

    log_a = torch.randn((2, 8, 8))
    birk = log_sinkhorn(log_a, iters=30, tau=0.8)
    assert torch.allclose(birk.sum(dim=-1), torch.ones(2, 8), atol=1e-5)
    assert torch.allclose(birk.sum(dim=-2), torch.ones(2, 8), atol=1e-5)

    g_birk = gumbel_sinkhorn(log_a, iters=25, tau=0.5, noise_scale=0.5)
    assert torch.allclose(g_birk.sum(dim=-1), torch.ones(2, 8), atol=1e-4)


def test_stiefel_orthogonal_unitary_cones_and_geometry() -> None:
    torch.manual_seed(2)
    # Stiefel Thin Cayley & Newton-Schulz
    x = torch.randn((2, 16, 4), dtype=torch.float64)
    v = stiefel_newton_schulz(x, iters=12)
    eye4 = torch.eye(4, dtype=torch.float64).expand(2, 4, 4)
    assert torch.allclose(v.transpose(-1, -2) @ v, eye4, atol=1e-6)

    g = torch.randn_like(v)
    v_next = stiefel_thin_cayley(v, g, step=0.5)
    assert torch.allclose(v_next.transpose(-1, -2) @ v_next, eye4, atol=1e-10)

    # SO(N) and U(N)
    raw = torch.randn((2, 6, 6), dtype=torch.float64)
    q = orthogonal_exp_map(raw)
    eye6 = torch.eye(6, dtype=torch.float64).expand(2, 6, 6)
    assert torch.allclose(q.transpose(-1, -2) @ q, eye6, atol=1e-10)
    assert torch.allclose(torch.linalg.det(q), torch.ones(2, dtype=torch.float64), atol=1e-10)

    u = unitary_exp_map(raw, torch.randn_like(raw))
    assert torch.allclose(u.conj().transpose(-1, -2) @ u, eye6.to(torch.complex128), atol=1e-10)

    # PSD, Density, Correlation, CP, PPT
    b = torch.randn((2, 6, 4), dtype=torch.float64)
    psd = psd_gram_factor(b)
    assert float(torch.linalg.eigvalsh(psd).min()) >= -1e-10

    rho = density_matrix_factor(b)
    assert torch.allclose(rho.diagonal(dim1=-2, dim2=-1).sum(dim=-1), torch.ones(2, dtype=torch.float64), atol=1e-10)

    corr = correlation_matrix_factor(b)
    assert torch.allclose(corr.diagonal(dim1=-2, dim2=-1), torch.ones(2, 6, dtype=torch.float64), atol=1e-10)

    cp = completely_positive_factor(b)
    assert float(cp.min()) >= 0.0
    assert float(torch.linalg.eigvalsh(cp).min()) >= -1e-10

    # PPT Dykstra on 2x2 (4x4 state)
    raw_q = torch.randn((2, 4, 4), dtype=torch.float64)
    ppt = project_ppt_dykstra(raw_q @ raw_q.transpose(-1, -2), d_a=2, d_b=2, iters=40)
    assert float(torch.linalg.eigvalsh(ppt).min()) >= -1e-6
    assert float(torch.linalg.eigvalsh(partial_transpose(ppt, 2, 2)).min()) >= -1e-6
    assert torch.allclose(ppt.diagonal(dim1=-2, dim2=-1).sum(dim=-1), torch.ones(2, dtype=torch.float64), atol=1e-5)

    # Sphere & Lorentz
    pts = project_sphere(torch.randn((2, 8, 5), dtype=torch.float64))
    moved_s = sphere_exp_retraction(pts, torch.randn_like(pts) * 0.3)
    assert torch.allclose(torch.linalg.vector_norm(moved_s, dim=-1), torch.ones(2, 8, dtype=torch.float64), atol=1e-10)
    # Zero tangent check (no 0/0 NaN)
    zero_s = sphere_exp_retraction(pts, torch.zeros_like(pts))
    assert torch.allclose(zero_s, pts, atol=1e-10)

    hyp = project_lorentz(torch.randn((2, 6, 4), dtype=torch.float64))
    assert torch.allclose(lorentz_inner(hyp, hyp, keepdim=False), -torch.ones(2, 6, dtype=torch.float64), atol=1e-10)
    moved_h = lorentz_exp_map(hyp, torch.randn_like(hyp) * 0.2)
    assert torch.allclose(lorentz_inner(moved_h, moved_h, keepdim=False), -torch.ones(2, 6, dtype=torch.float64), atol=1e-8)


def test_equivariant_lifts_and_block_circulant_fft_parity() -> None:
    torch.manual_seed(3)
    # 1. Block-circulant FFT exact spectrum vs dense eigh (m=9, b=4 -> N=36)
    blocks = torch.randn((2, 9, 4, 4), dtype=torch.float64)
    eigs_fft = block_circulant_rfft_eigvalsh(blocks)
    dense = block_circulant_to_dense(blocks)
    eigs_dense = torch.linalg.eigvalsh(dense)
    assert torch.allclose(eigs_fft, eigs_dense, atol=1e-10)

    # Even m=8, b=3 -> N=24
    blocks_even = torch.randn((2, 8, 3, 3), dtype=torch.float64)
    assert torch.allclose(
        block_circulant_rfft_eigvalsh(blocks_even),
        torch.linalg.eigvalsh(block_circulant_to_dense(blocks_even)),
        atol=1e-10,
    )

    # 2. Cyclic & dihedral Cayley lifts
    c_adj = cayley_cyclic_adjacency(torch.tensor([1.0, 0.0, 1.0, 0.0]), n=9)
    assert c_adj.shape == (9, 9)
    assert torch.allclose(c_adj, c_adj.T)
    assert torch.allclose(c_adj.diagonal(), torch.zeros(9))

    d_adj = cayley_dihedral_adjacency(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]), m=6)
    assert d_adj.shape == (12, 12)
    assert torch.allclose(d_adj, d_adj.T)

    # 3. Equitable quotient lift: every quotient eigenvalue is an exact eigenvalue of full A
    b_dens = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    q_mat, full_a = equitable_quotient_lift(b_dens, (4, 3, 5))
    q_eigs = torch.linalg.eigvals(q_mat).real
    a_eigs = torch.linalg.eigvalsh(full_a)
    for ev in q_eigs.tolist():
        assert float((a_eigs - ev).abs().min()) < 1e-9

    # 4. Lift-and-Break perturbation
    broken = lift_and_break(
        full_a,
        torch.randn(12, 2, dtype=torch.float64),
        torch.randn(12, 2, dtype=torch.float64),
        torch.randn(12, 12, dtype=torch.float64),
    )
    assert torch.allclose(broken, broken.T)
    assert float(broken.min()) >= 0.0 and float(broken.max()) <= 1.0


def test_nonsmooth_spectral_surrogates_and_lewis_overton_bfgs_coalescing_eigs() -> None:
    torch.manual_seed(4)
    a = torch.randn((5, 5), dtype=torch.float64)
    a = 0.5 * (a + a.T)
    eigs = torch.linalg.eigvalsh(a)
    lmax = float(eigs[-1])

    ks_e = float(ks_logsumexp_max_eig(eigs, beta=15.0))
    ks_m = float(ks_matrix_exp_max_eig(a, beta=15.0))
    assert lmax - 1e-10 <= ks_e <= lmax + math.log(5) / 15.0 + 1e-10
    assert abs(ks_e - ks_m) < 1e-9

    exact_energy = float(eigs.abs().sum())
    ph_energy = float(pseudo_huber_energy(a, eps=1e-3))
    assert exact_energy <= ph_energy <= exact_energy + 5 * 1e-3 + 1e-10

    # Classic Overton coalescing-eigenvalue benchmark:
    # A(x1, x2) = Q^T diag(1 + x1, 1 - x1 + x2, 1 - x2) Q
    # Unique global minimum at (0, 0) where lambda_1 = lambda_2 = lambda_3 = 1 (triple degeneracy!)
    q_orth = orthogonal_exp_map(torch.tensor([[0.0, 0.7, -0.4], [-0.7, 0.0, 0.9], [0.4, -0.9, 0.0]], dtype=torch.float64))

    def _fg(x_vec: torch.Tensor) -> tuple[float, torch.Tensor]:
        xv = x_vec.detach().clone().requires_grad_(True)
        d_vec = torch.stack([1.0 + xv[0], 1.0 - xv[0] + xv[1], 1.0 - xv[1]])
        mat = q_orth.T @ torch.diag(d_vec) @ q_orth
        mat = 0.5 * (mat + mat.T)
        vals, vecs = torch.linalg.eigh(mat)
        top_val = vals[-1]
        v_top = vecs[:, -1].detach()
        # Subgradient via Rayleigh quotient at top eigenvector (smooth everywhere off kink)
        sub_val = v_top @ mat @ v_top
        sub_val.backward()
        assert xv.grad is not None
        return float(top_val.item()), xv.grad.detach()

    res = nonsmooth_bfgs(_fg, torch.tensor([2.3, -1.7], dtype=torch.float64), max_iter=120)
    assert res.fun < 1.0 + 1e-5
    assert float(torch.linalg.vector_norm(res.x)) < 1e-4


def test_adaptive_spectral_crossover_and_paterson_stockmeyer_and_rank1() -> None:
    torch.manual_seed(5)
    # N <= 64 (exact eigh path)
    a32 = torch.randn((3, 32, 32), dtype=torch.float32)
    a32 = 0.5 * (a32 + a32.transpose(-1, -2))
    v32, _ = adaptive_top_eigs(a32, k=3, crossover_n=64)
    ref32 = torch.linalg.eigvalsh(a32)[..., -3:].flip(-1)
    assert torch.allclose(v32, ref32, atol=1e-4)

    # N > 64 (eigen-free batched warm-LOBPCG path)
    # Build well-separated spiked symmetric matrices for crisp LOBPCG parity check
    u_spk = torch.randn((2, 96, 3), dtype=torch.float32)
    u_spk, _ = torch.linalg.qr(u_spk, mode="reduced")
    a96 = (u_spk * torch.tensor([12.0, 8.0, 5.0]).view(1, 1, 3)) @ u_spk.transpose(-1, -2)
    noise = torch.randn((2, 96, 96), dtype=torch.float32) * 0.05
    a96 = a96 + 0.5 * (noise + noise.transpose(-1, -2))
    v96, vecs96 = adaptive_top_eigs(a96, k=3, lobpcg_iters=6, crossover_n=64)
    ref96 = torch.linalg.eigvalsh(a96)[..., -3:].flip(-1)
    assert torch.allclose(v96, ref96, atol=2e-3)

    # Rayleigh joint-min step
    rq, u_norm = rayleigh_joint_min_step(a96, vecs96[..., 0])
    assert torch.allclose(rq, v96[..., 0], atol=2e-3)
    assert torch.allclose(torch.linalg.vector_norm(u_norm, dim=-1), torch.ones(2), atol=1e-5)

    # Paterson-Stockmeyer trace polynomial parity
    coeffs = [1.0, -0.5, 0.25, 0.1, -0.02, 0.005, 0.001]
    a_small = a32[0, :12, :12].double()
    ps_tr = float(paterson_stockmeyer_poly_trace(a_small, coeffs))
    eigs_s = torch.linalg.eigvalsh(a_small)
    exact_tr = sum(c * float((eigs_s**p).sum()) for p, c in enumerate(coeffs))
    assert abs(ps_tr - exact_tr) < 1e-8

    # Rank-1 edge perturbation screen
    adj = torch.zeros((8, 8))
    for i in range(8):
        adj[i, (i + 1) % 8] = 1.0
        adj[(i + 1) % 8, i] = 1.0
    _, vecs = torch.linalg.eigh(adj)
    v_top = vecs[:, -1]
    scr = rank1_edge_perturbation_screen(adj, v_top, sense="max")
    assert float(scr.diagonal().abs().max()) == 0.0
    # Adding non-edge (0, 2) increases lambda_1 for C_8 since v_top > 0
    assert float(scr[0, 2]) > 0.0
    # Deleting edge (0, 1) decreases lambda_1
    assert float(scr[0, 1]) < 0.0


def test_nvrtc_sm89_ptx_compilation_and_smem_budget() -> None:
    assert compute_tabu_smem_bytes(128, 8) < 10_000
    assert compute_tabu_smem_bytes(512, 8) <= SMEM_LIMIT_BYTES
    with pytest.raises(ValueError):
        compute_tabu_smem_bytes(513, 4)

    nvrtc_dir = find_ollama_nvrtc_dir()
    assert nvrtc_dir is not None, "Expected Ollama CUDA 13 NVRTC directory on workstation"
    res = compile_tabu_kernels_ptx(arch="sm_89")
    assert res.ok, f"NVRTC sm_89 compilation failed: {res.error}\n{res.log}"
    assert "tabu_spectral_screen_sm89" in res.ptx
    assert "rank1_edge_screen_sm89" in res.ptx
    assert ".target sm_89" in res.ptx


class _SyntheticSpectralFalseSpec(BaseConjectureSpec):
    """False synthetic graph conjecture: ``3.0 - lambda_1(G) >= 0`` (violated by dense graphs)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="TEST-SPEC-GRAPH",
                title="Synthetic false spectral bound",
                domain="spectral_graph",
                citation="unit-test",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(),
                exact_hypotheses_math="connected simple graph",
                lean_statement_stub="True",
                polarity_slack="Universal-Strict",
                n_min_open=8,
                known_tight_families=(),
            ),
            domain_type="graph",
            n_range=(8, 32),
            cert_family="rayleigh",
            max_lean_kernel_n=32,
            preferred_manifolds=("hypercube",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj = np.asarray(witness.data, dtype=np.float64)
        lmax = float(np.linalg.eigvalsh(adj)[-1])
        margin = 3.0 - lmax
        return ExactCheckResult(is_valid_in_X=True, margin_lo=margin - 1e-9, margin_hi=margin + 1e-9)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        vals, _ = adaptive_top_eigs(x_batch, k=1, crossover_n=64)
        return RelaxedLossOut(loss=3.0 - vals.squeeze(-1), aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        adj = np.asarray(witness.data, dtype=np.float64)
        return (float(adj.mean()),)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


def test_solve_conjecture_end_to_end_and_device_safety() -> None:
    dev, label = select_compute_device("cpu")
    assert dev.type == "cpu" and label == "cpu"

    spec = _SyntheticSpectralFalseSpec()
    res = solve_conjecture(
        spec,
        SolveConfig(n_values=(8, 12), batch_size=8, steps=15, time_budget_s=4.0, device="auto", use_nvrtc_tabu=False),
    )
    assert res.best_witness is not None
    assert res.best_exact is not None
    assert res.best_exact.is_counterexample
    assert res.device_used in ("cuda", "cpu", "cpu_fallback_gpu_busy", "cpu_no_cuda")


def test_subcubic_vs_cubic_flags_and_complex_gram_and_cayley_orbits() -> None:
    # 1. Complex Hermitian Gram & density factors
    torch.manual_seed(9)
    zr = torch.randn((2, 5, 2), dtype=torch.float64)
    zi = torch.randn((2, 5, 2), dtype=torch.float64)
    a_c = complex_hermitian_gram(zr, zi)
    assert torch.is_complex(a_c)
    assert torch.allclose(a_c, a_c.conj().transpose(-1, -2), atol=1e-12)
    assert float(torch.linalg.eigvalsh(a_c).min()) >= -1e-10
    assert float(a_c.imag.abs().max()) > 1e-3

    rho_c = complex_density_matrix_factor(zr, zi)
    assert torch.allclose(
        rho_c.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1),
        torch.ones(2, dtype=torch.float64),
        atol=1e-10,
    )

    # 2. Subcubic vs cubic word-boundary flag parsing (regression test for #31)
    spec_sub = _SyntheticSpectralFalseSpec()
    spec_sub.meta = ConjectureMeta(
        provenance=ProvenanceCard(
            conjecture_id="TEST-SUBCUBIC",
            title="Subcubic flag test",
            domain="SGT",
            citation="test",
            verified_open_date="2026-12-08",
            prior_refutation_checks=(),
            exact_hypotheses_math="Connected subcubic simple graph G != K_4 (Delta(G) <= 3)",
            lean_statement_stub="True",
            polarity_slack="Universal-Strict",
            n_min_open=6,
            known_tight_families=(),
        ),
        domain_type="graph",
        n_range=(6, 24),
        cert_family="comb_dual",
        max_lean_kernel_n=24,
        preferred_manifolds=("hypercube_concave",),
        lane="concave_discrete_gpu",
    )
    f_sub = _spec_flags(spec_sub)
    assert f_sub["is_subcubic"] is True
    assert f_sub["is_cubic"] is False
    assert f_sub["is_regular"] is False

    spec_cub = _SyntheticSpectralFalseSpec()
    spec_cub.meta = ConjectureMeta(
        provenance=ProvenanceCard(
            conjecture_id="TEST-CUBIC",
            title="Cubic flag test",
            domain="SGT",
            citation="test",
            verified_open_date="2026-12-08",
            prior_refutation_checks=(),
            exact_hypotheses_math="Connected cubic simple graph",
            lean_statement_stub="True",
            polarity_slack="Universal-Strict",
            n_min_open=6,
            known_tight_families=(),
        ),
        domain_type="graph",
        n_range=(6, 24),
        cert_family="comb_dual",
        max_lean_kernel_n=24,
        preferred_manifolds=("d_regular_dykstra",),
        lane="concave_discrete_gpu",
    )
    f_cub = _spec_flags(spec_cub)
    assert f_cub["is_subcubic"] is False
    assert f_cub["is_cubic"] is True
    assert f_cub["is_regular"] is True

    # 3. Abelian group enumeration for N=48 includes elementary Abelian Z_3 x Z_2^4 and cyclic Z_48
    g48 = enumerate_abelian_groups(48, max_groups=6)
    assert (3, 2, 2, 2, 2) in g48
    assert (48,) in g48


class _SyntheticComplexOnlySpec(BaseConjectureSpec):
    """Synthetic PSD conjecture violated ONLY by complex Hermitian matrices (``||Im(A)||_F^2 > 0.1 * ||A||_F^2``)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="TEST-COMPLEX-PSD",
                title="Synthetic complex-only PSD breach",
                domain="MAT",
                citation="test",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(),
                exact_hypotheses_math="Hermitian PSD A in C^{n x n}",
                lean_statement_stub="True",
                polarity_slack="Universal-Strict",
                n_min_open=4,
                known_tight_families=(),
            ),
            domain_type="matrix_psd",
            n_range=(4, 4),
            cert_family="permanent",
            max_lean_kernel_n=4,
            preferred_manifolds=("psd_gram",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        raw = witness.data["A"] if isinstance(witness.data, dict) else witness.data
        a = np.asarray(raw, dtype=np.complex128)
        if float(np.linalg.eigvalsh(0.5 * (a + a.conj().T)).min()) < -1e-7:
            return ExactCheckResult(False, math.nan, math.nan, reason="not_psd")
        im_norm = float(np.sum(a.imag * a.imag))
        tot_norm = max(1e-12, float(np.sum(np.abs(a) ** 2)))
        margin = 0.05 - im_norm / tot_norm
        return ExactCheckResult(True, margin - 1e-9, margin + 1e-9)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        if torch.is_complex(x_batch):
            im_sq = (x_batch.imag * x_batch.imag).sum(dim=(-1, -2))
            tot_sq = (x_batch.real * x_batch.real + x_batch.imag * x_batch.imag).sum(dim=(-1, -2)).clamp_min(1e-6)
            loss = 0.05 - im_sq / tot_sq
        else:
            loss = torch.full((x_batch.shape[0],), 0.05, device=x_batch.device, dtype=x_batch.dtype)
        return RelaxedLossOut(loss=loss, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        _ = witness
        return (0.0,)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


def test_complex_psd_solver_discovers_strictly_complex_breach() -> None:
    spec = _SyntheticComplexOnlySpec()
    res = solve_conjecture(
        spec,
        SolveConfig(n_values=(4,), batch_size=12, steps=25, time_budget_s=4.0, device="cpu", use_nvrtc_tabu=False),
    )
    assert res.best_witness is not None
    assert res.best_exact is not None
    assert res.best_exact.is_counterexample


def test_round3_tree_hub_transfer_subcubic_truncate_and_scale_invariant_ranking() -> None:
    from ce_engine.gpu.gpu_solver import (
        _is_connected,
        _random_subcubic_seeds,
        _random_tree_seeds,
        _subcubic_triangle_inflate_move,
        _tree_multi_leaf_hub_transfer,
    )

    rng = np.random.default_rng(123)
    # 1. Tree multi-leaf hub transfer preserves exact tree invariants
    trees = _random_tree_seeds(26, rng)
    assert len(trees) >= 5
    for tr in trees:
        assert int(tr.sum()) // 2 == 25 and _is_connected(tr)
    moved = None
    for tr in trees:
        moved = _tree_multi_leaf_hub_transfer(tr, rng)
        if moved is not None:
            break
    assert moved is not None
    assert int(moved.sum()) // 2 == 25 and _is_connected(moved)

    # 2. Subcubic triangle-inflation & branched-corona seeds preserve Delta <= 3 and connectivity
    sub_seeds = _random_subcubic_seeds(24, rng)
    assert len(sub_seeds) >= 3
    for sc in sub_seeds:
        assert int(sc.sum(axis=1).max()) <= 3 and _is_connected(sc)
    inf = None
    for _ in range(12):
        inf = _subcubic_triangle_inflate_move(sub_seeds[0], rng)
        if inf is not None:
            break
    assert inf is not None
    assert int(inf.sum(axis=1).max()) <= 3 and _is_connected(inf)

    # 3. Scale-invariant cross-size ranking favors better fast_eval over smaller raw integer margin
    class _ScaleInvariantRankSpec(_SyntheticSpectralFalseSpec):
        def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
            # Raw integer margin grows with n (n=8 -> 8.0, n=12 -> 120.0)
            m = 8.0 if witness.n == 8 else 120.0
            return ExactCheckResult(is_valid_in_X=True, margin_lo=m, margin_hi=m)

        def fast_eval(self, witness: ExactWitness) -> float:
            # Scale-invariant ratio favors n=12 (0.15) over n=8 (0.50)
            return 0.50 if witness.n == 8 else 0.15

    res = solve_conjecture(
        _ScaleInvariantRankSpec(),
        SolveConfig(n_values=(8, 12), batch_size=4, steps=4, time_budget_s=1.5, device="cpu", use_nvrtc_tabu=False),
    )
    assert res.best_witness is not None
    assert res.best_witness.n == 12


def test_round4_nullity_breaking_moves_and_kneser_johnson_seeds() -> None:
    from ce_engine.gpu.gpu_solver import (
        _is_connected,
        _kneser_johnson_seeds,
        _nullity_breaking_multi_edge_move,
        _random_general_graph_seeds,
    )

    # 1. Kneser KG(6, 2) and Johnson J(6, 2) at N = 15 = C(6, 2)
    kj15 = _kneser_johnson_seeds(15)
    assert len(kj15) == 2
    jg, kg = kj15
    assert jg.shape == (15, 15) and kg.shape == (15, 15)
    # J(6,2) is 8-regular, KG(6,2) is 6-regular, and they are exact graph complements!
    assert np.all(jg.sum(axis=1) == 8)
    assert np.all(kg.sum(axis=1) == 6)
    eye = np.eye(15, dtype=np.uint8)
    assert np.array_equal(jg + kg + eye, np.ones((15, 15), dtype=np.uint8))

    # 2. Multi-edge nullity-breaking moves produce valid symmetric connected graphs differing by >= 2 edges
    rng = np.random.default_rng(77)
    flags = {"is_connected": True, "is_triangle_free": False}
    seeds = _random_general_graph_seeds(15, rng, flags)
    assert len(seeds) >= 8
    multi_seen = False
    for _ in range(20):
        res = _nullity_breaking_multi_edge_move(kg, flags, rng)
        if res is not None:
            nxt, _ = res
            assert np.array_equal(nxt, nxt.T)
            assert _is_connected(nxt)
            changed_edges = int(np.sum(np.triu(nxt ^ kg, 1)))
            if changed_edges >= 2:
                multi_seen = True
                break
    assert multi_seen


def test_safe_hermitian_eigh_repeated_spectrum_and_nan_resilience() -> None:
    from ce_engine.manifolds.manifolds import _safe_hermitian_eigh

    # Heavily degenerate 81x81 complex Hermitian matrix (all eigenvalues repeated) + NaN entry
    eye81 = torch.eye(81, dtype=torch.complex64).unsqueeze(0).repeat(2, 1, 1)
    eye81[0, 3, 5] = torch.complex(torch.tensor(float("nan")), torch.tensor(0.0))
    vals, vecs = _safe_hermitian_eigh(eye81)
    assert torch.all(torch.isfinite(vals))
    assert torch.all(torch.isfinite(vecs.real))

    ppt = project_ppt_dykstra(eye81, d_a=9, d_b=9, iters=2)
    assert torch.all(torch.isfinite(ppt.real))
    assert torch.allclose(
        ppt.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1),
        torch.ones(2, dtype=torch.float32),
        atol=1e-4,
    )
