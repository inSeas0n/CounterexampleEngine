"""Gen-0 GPU Ansatz & Bi-Level Optimization Seed for AlphaEvolve on PPT^2 (QIT-02, d = 4..9).

Goal:
  Construct pairs of CPTP + PPT quantum channels (Phi_1, Phi_2) on C^d (for d in [4, 9])
  whose composition Phi_2 o Phi_1 is NOT entanglement-breaking — i.e., the normalized Choi state
      rho_12 = J(Phi_2 o Phi_1) / d
  is ENTANGLED (bound-entangled, since rho_12 is always PPT).

Key mathematical structure:
  - A channel Phi on C^d is CPTP + PPT iff its Choi matrix J in M_{d^2}(C) satisfies:
      J = J^H,  J >= 0,  J^{T_B} >= 0,  Tr_B(J) = I_d.
  - Composition: J12[a, c, a', c'] = sum_{b, b'} J1[a, b, a', b'] * J2[b, c, b', c'].
  - Entanglement witnesses certified by the evaluator:
      1) Raw CCNR realignment norm: ||R(rho_12)||_1 > 1.
      2) Locally-filtered CCNR (= optimal SLOCC / Covariance Matrix Criterion):
         ||R((F_A x F_B) rho_12 (F_A x F_B)^H / Tr)||_1 > 1 for invertible F_A, F_B in GL(d, C).
      3) Exact Bose-symmetric DPS-2 + PPT dual witness:
         Pi^T (W x I_{B'}) Pi = P + Q^{T_A},  P >= 0, Q >= 0,  Tr(W rho_12) < 0.
  - Every bound-entangled PPT channel MUST be non-entanglement-breaking and near the extremal
    boundary of the PPT cone (low rank(J) and low rank(J^{T_B})).

The evolved function `search_ppt2_channels(dims, time_budget_s, device)` MUST return:
  dict[int, dict[str, np.ndarray]] mapping each d in dims to {"J1": J1_np, "J2": J2_np}
  where J1_np, J2_np are complex128 (or float64) arrays of shape (d*d, d*d).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from ce_engine.qit.ppt2_oracle import (
    compose_choi_gpu,
    project_ppt_cptp_gpu,
    realignment_norm_gpu,
    safe_eigh_hermitian_gpu,
    seed_bound_entangled_ppt_channels,
)


# EVOLVE-BLOCK-START
def _sinkhorn_filter_batched_gpu(rho: torch.Tensor, d: int, iters: int = 4) -> torch.Tensor:
    """Envelope-theorem Sinkhorn normal-form filter (detached invertible F_A, F_B applied cleanly)."""
    B = rho.shape[0]
    eye = torch.eye(d, device=rho.device, dtype=rho.dtype)
    eps = 1e-4
    with torch.no_grad():
        fa = eye.unsqueeze(0).expand(B, d, d).clone()
        fb = eye.unsqueeze(0).expand(B, d, d).clone()
        cur = 0.5 * (rho.detach() + rho.detach().conj().transpose(-1, -2))
        for _ in range(iters):
            t = cur.reshape(B, d, d, d, d)
            rho_a = torch.einsum("bacdc->bad", t)
            rho_a = 0.5 * (rho_a + rho_a.conj().transpose(-1, -2)) + eps * eye
            ea, va = safe_eigh_hermitian_gpu(rho_a)
            inv_a = (va * ea.clamp_min(eps).rsqrt().unsqueeze(-2)) @ va.conj().transpose(-1, -2)
            fa = inv_a @ fa
            fa = fa / (torch.linalg.matrix_norm(fa, ord="fro").real.clamp_min(1e-9).view(B, 1, 1) / (d**0.5))

            t1 = torch.einsum("bip,bpqrs->biqrs", inv_a, t)
            t2 = torch.einsum("bkr,biqrs->biqks", inv_a.conj(), t1)
            tr1 = torch.einsum("bijij->b", t2).real.clamp_min(1e-12)
            t = t2 / tr1.view(B, 1, 1, 1, 1)

            rho_b = torch.einsum("bacad->bcd", t)
            rho_b = 0.5 * (rho_b + rho_b.conj().transpose(-1, -2)) + eps * eye
            eb, vb = safe_eigh_hermitian_gpu(rho_b)
            inv_b = (vb * eb.clamp_min(eps).rsqrt().unsqueeze(-2)) @ vb.conj().transpose(-1, -2)
            fb = inv_b @ fb
            fb = fb / (torch.linalg.matrix_norm(fb, ord="fro").real.clamp_min(1e-9).view(B, 1, 1) / (d**0.5))

            t3 = torch.einsum("bjq,biqrs->bijrs", inv_b, t)
            t4 = torch.einsum("bls,bijrs->bijrl", inv_b.conj(), t3)
            tr2 = torch.einsum("bijij->b", t4).real.clamp_min(1e-12)
            cur = (t4 / tr2.view(B, 1, 1, 1, 1)).reshape(B, d * d, d * d)

    # Apply detached local SLOCC filter (F_A x F_B) differentiably to rho!
    t0 = rho.reshape(B, d, d, d, d)
    t1 = torch.einsum("bip,bpqrs->biqrs", fa, t0)
    t2 = torch.einsum("bjq,biqrs->bijrs", fb, t1)
    t3 = torch.einsum("bkr,bijrs->bijks", fa.conj(), t2)
    t4 = torch.einsum("bls,bijks->bijkl", fb.conj(), t3)
    tr = torch.einsum("bijij->b", t4).real.clamp_min(1e-12)
    return (t4 / tr.view(B, 1, 1, 1, 1)).reshape(B, d * d, d * d)


def _adversarial_witness_step_gpu(
    rho_batch: torch.Tensor,
    d: int,
    n_starts: int = 32,
) -> torch.Tensor:
    """Compute per-replica candidate witness W_b = -rho_b + lambda_sep(rho_b) * I on GPU."""
    B = rho_batch.shape[0]
    dev = rho_batch.device
    h4 = rho_batch.detach().reshape(B, d, d, d, d)
    # Batched alternating power iteration over (B, n_starts, d)
    a = torch.complex(
        torch.randn((B, n_starts, d), device=dev, dtype=torch.float64),
        torch.randn((B, n_starts, d), device=dev, dtype=torch.float64),
    )
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = torch.complex(
        torch.randn((B, n_starts, d), device=dev, dtype=torch.float64),
        torch.randn((B, n_starts, d), device=dev, dtype=torch.float64),
    )
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    for _ in range(6):
        mb = torch.einsum("bsi,bijkl,bsk->bsjl", a.conj(), h4, a)
        mb = 0.5 * (mb + mb.conj().transpose(-1, -2))
        _, vb = safe_eigh_hermitian_gpu(mb)
        b = vb[..., -1]

        ma = torch.einsum("bsj,bijkl,bsl->bsik", b.conj(), h4, b)
        ma = 0.5 * (ma + ma.conj().transpose(-1, -2))
        _, va = safe_eigh_hermitian_gpu(ma)
        a = va[..., -1]

    vals = torch.einsum("bsi,bsj,bijkl,bsk,bsl->bs", a.conj(), b.conj(), h4, a, b).real
    best_idx = vals.argmax(dim=-1)  # (B,)
    idx_exp = best_idx.view(B, 1, 1).expand(B, 1, d)
    a_star = a.gather(1, idx_exp).squeeze(1)
    b_star = b.gather(1, idx_exp).squeeze(1)
    ab = torch.einsum("bi,bj->bij", a_star, b_star).reshape(B, d * d)
    sigma_atom = torch.einsum("bi,bj->bij", ab, ab.conj())
    return sigma_atom


def _optimize_dim_gpu(
    d: int,
    budget_s: float,
    device: torch.device,
    seed: int = 20261209,
) -> dict[str, np.ndarray]:
    """Batched GPU Dykstra + Filtered-CCNR + Witness-Adversarial ascent for dimension d."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 101 * d)
    bank = seed_bound_entangled_ppt_channels(d, rng=rng, n_random_boundary=6)

    # Batch size tuned to saturate RTX 4070 Ti SUPER smoothly across d=4..9
    B = 24 if d <= 5 else (16 if d <= 7 else 10)
    d2 = d * d
    j1_list: list[np.ndarray] = []
    j2_list: list[np.ndarray] = []

    for b_idx in range(B):
        s1 = bank[b_idx % len(bank)][1]
        s2 = s1.copy() if b_idx < B // 3 else bank[(b_idx * 3 + 1) % len(bank)][1]
        # Add small complex Hermitian perturbation to escape symmetric saddle points
        noise1 = (rng.standard_normal((d2, d2)) + 1j * rng.standard_normal((d2, d2))) * 0.08
        noise1 = 0.5 * (noise1 + noise1.conj().T)
        noise2 = (rng.standard_normal((d2, d2)) + 1j * rng.standard_normal((d2, d2))) * 0.08
        noise2 = 0.5 * (noise2 + noise2.conj().T)
        j1_list.append(s1 + noise1)
        j2_list.append(s2 + noise2)

    z1_init = torch.as_tensor(np.stack(j1_list, axis=0), dtype=torch.complex128, device=device)
    z2_init = torch.as_tensor(np.stack(j2_list, axis=0), dtype=torch.complex128, device=device)

    p1_re = z1_init.real.clone().requires_grad_(True)
    p1_im = z1_init.imag.clone().requires_grad_(True)
    p2_re = z2_init.real.clone().requires_grad_(True)
    p2_im = z2_init.imag.clone().requires_grad_(True)

    opt = torch.optim.Adam([p1_re, p1_im, p2_re, p2_im], lr=0.04)

    best_score = -1.0
    best_j1 = bank[0][1].copy()
    best_j2 = bank[0][1].copy()

    dyk_iters = 10 if d <= 6 else 7
    step = 0
    while (time.perf_counter() - t0) < budget_s * 0.85 and step < 40:
        step += 1
        opt.zero_grad(set_to_none=True)
        raw1 = torch.complex(p1_re, p1_im)
        raw2 = torch.complex(p2_re, p2_im)
        # Project onto K_{PPT-CPTP} (differentiable through unrolled Dykstra!)
        j1 = project_ppt_cptp_gpu(raw1, d, iters=dyk_iters, strict_depol_repair=False)
        j2 = project_ppt_cptp_gpu(raw2, d, iters=dyk_iters, strict_depol_repair=False)

        j12 = compose_choi_gpu(j1, j2, d)
        rho12 = 0.5 * (j12 + j12.conj().transpose(-1, -2)) / float(d)

        # Primary objective: Sinkhorn-filtered CCNR + raw CCNR + adversarial non-separability margin
        rho12_sk = _sinkhorn_filter_batched_gpu(rho12, d, iters=3)
        ccnr_raw = realignment_norm_gpu(rho12, d)
        ccnr_sk = realignment_norm_gpu(rho12_sk, d)

        # Encourage individual channels to remain strongly bound-entangled (low purity / high CCNR)
        ccnr_1 = realignment_norm_gpu(j1 / float(d), d)
        ccnr_2 = realignment_norm_gpu(j2 / float(d), d)

        # Every 4 steps, also add an explicit adversarial product-state separation term
        if step % 4 == 0:
            with torch.no_grad():
                atom = _adversarial_witness_step_gpu(rho12, d, n_starts=24)
            # Push rho12 away from its closest pure product state!
            dist2 = torch.real(((rho12 - atom).conj() * (rho12 - atom)).sum(dim=(-2, -1)))
            obj = ccnr_sk + 0.35 * ccnr_raw + 0.20 * dist2 + 0.05 * (ccnr_1 + ccnr_2)
        else:
            obj = ccnr_sk + 0.35 * ccnr_raw + 0.05 * (ccnr_1 + ccnr_2)

        loss = -obj.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p1_re, p1_im, p2_re, p2_im], max_norm=5.0)
        opt.step()

        # Track best strictly projected replica periodically
        if step % 8 == 0 or step == 1:
            with torch.no_grad():
                scores = torch.maximum(ccnr_raw, ccnr_sk)
                idx = int(torch.argmax(scores).item())
                sc = float(scores[idx].item())
                if sc > best_score:
                    best_score = sc
                    best_j1 = (
                        project_ppt_cptp_gpu(
                            j1[idx], d, iters=40, strict_depol_repair=True
                        )
                        .cpu()
                        .numpy()
                    )
                    best_j2 = (
                        project_ppt_cptp_gpu(
                            j2[idx], d, iters=40, strict_depol_repair=True
                        )
                        .cpu()
                        .numpy()
                    )

    # Final exact projection of top-3 replicas and select highest strictly valid filtered CCNR
    with torch.no_grad():
        raw1 = torch.complex(p1_re, p1_im)
        raw2 = torch.complex(p2_re, p2_im)
        j1_f = project_ppt_cptp_gpu(raw1, d, iters=48, strict_depol_repair=True)
        j2_f = project_ppt_cptp_gpu(raw2, d, iters=48, strict_depol_repair=True)
        j12_f = compose_choi_gpu(j1_f, j2_f, d)
        rho12_f = 0.5 * (j12_f + j12_f.conj().transpose(-1, -2)) / float(d)
        rho12_f_sk = _sinkhorn_filter_batched_gpu(rho12_f, d, iters=5)
        scores_f = torch.maximum(
            realignment_norm_gpu(rho12_f, d),
            realignment_norm_gpu(rho12_f_sk, d),
        )
        top_idx = int(torch.argmax(scores_f).item())
        if float(scores_f[top_idx].item()) >= best_score:
            best_j1 = j1_f[top_idx].cpu().numpy()
            best_j2 = j2_f[top_idx].cpu().numpy()

    return {"J1": best_j1, "J2": best_j2}


def search_ppt2_channels(
    dims: tuple[int, ...] = (4, 5, 6, 7, 8, 9),
    time_budget_s: float = 35.0,
    device: str | None = None,
) -> dict[int, dict[str, Any]]:
    """Generate candidate CPTP + PPT channel pairs (J1, J2) for each dimension d in dims."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out: dict[int, dict[str, Any]] = {}
    t_start = time.perf_counter()
    # Weight budget slightly heavier on d=4, 5, 6 (exact DPS-2 certified!) and d=7, 8, 9
    weights = {d: (1.4 if d <= 6 else 0.9) for d in dims}
    tot_w = sum(weights.values())

    for d in dims:
        rem = time_budget_s - (time.perf_counter() - t_start)
        if rem < 1.5:
            break
        alloc = min(rem, max(2.0, time_budget_s * weights[d] / tot_w))
        out[int(d)] = _optimize_dim_gpu(int(d), alloc, dev)
    return out
# EVOLVE-BLOCK-END
