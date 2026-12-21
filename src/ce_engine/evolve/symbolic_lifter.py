"""Multi-group inverse structural distillation, PatternBoost-to-Program symbolic lifting,
and automated low-dimensional anisotropic manifold discovery (generalizing Lambda_17*(s)).

Closes the upward **PatternBoost -> AlphaEvolve** loop:
  1. Inspects elite local-search / PatternBoost near-misses across four structural axes:
     - 1-WL equitable quotient & weighted block blowup structure,
     - Multi-group Cayley/Schreier symmetry (Z_n circulant, 2D Z_a x Z_b, Dihedral D_{n/2}),
     - Local gadget & cut motifs (subcubic Delta<=3 triangles/diamonds, tree hub-leaf comets),
     - Continuous covariance/cloud eigenspace anisotropy (automated det(T)=1 stretch manifold).
  2. Automatically synthesizes clean, compact (20-45 LOC), AST-sandbox-validated
     ``generate(n, theta)`` Python programs that capture the distilled structure and
     extrapolate cleanly to arbitrary larger orders ``N = 96, 128, 256, 512``!
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ce_engine.evolve.ast_sandbox import (
    EVOLVE_END_MARKER,
    EVOLVE_START_MARKER,
    validate_generator_source,
)
from ce_engine.evolve.telemetry import _dft_circulant_analysis, _wl1_equitable_quotient
from ce_engine.spec.spec import ConjectureSpec, ExactWitness

# ---------------------------------------------------------------------------
# 1. Multi-Group Symmetry & Motif Detection (Z_n, Z_a x Z_b, D_{n/2}, Gadgets)
# ---------------------------------------------------------------------------


def _dihedral_block_score(adj: np.ndarray) -> dict[str, Any]:
    """Measure dihedral D_m (2-block circulant + Hankel/circulant cross-block) symmetry."""
    a = np.asarray(adj, dtype=np.float64)
    n = int(a.shape[0])
    if n < 6 or n % 2 != 0:
        return {"score": 0.0, "m": 0, "cross_mode": "none", "jumps_a": [], "jumps_b": [], "jumps_ab": []}
    m = n // 2
    norm_a = float(np.linalg.norm(a))
    if norm_a <= 1e-12:
        return {"score": 0.0, "m": m, "cross_mode": "none", "jumps_a": [], "jumps_b": [], "jumps_ab": []}

    aa = a[:m, :m]
    bb = a[m:, m:]
    ab = a[:m, m:]
    idx = np.arange(m)

    def _proj_circ(blk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row = np.array([float(np.mean(blk[idx, (idx + s) % m])) for s in range(m)], dtype=np.float64)
        proj = np.stack([np.roll(row, i) for i in range(m)], axis=0)
        return proj, row

    def _proj_hankel_circ(blk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Anti-circulant / reflection-equivariant block: blk[i, (-i + s) % m] constant in s
        row = np.array([float(np.mean(blk[idx, (s - idx) % m])) for s in range(m)], dtype=np.float64)
        proj = np.empty_like(blk)
        for i in range(m):
            proj[i] = row[(idx + i) % m]
        return proj, row

    paa, raa = _proj_circ(aa)
    pbb, rbb = _proj_circ(bb)
    pab_c, rab_c = _proj_circ(ab)
    pab_h, rab_h = _proj_hankel_circ(ab)

    err_c = float(np.linalg.norm(ab - pab_c))
    err_h = float(np.linalg.norm(ab - pab_h))
    if err_h < err_c:
        pab, rab, mode = pab_h, rab_h, "reflection_hankel"
    else:
        pab, rab, mode = pab_c, rab_c, "circulant_prism"

    full_proj = np.block([[paa, pab], [pab.T, pbb]])
    res = float(np.linalg.norm(a - full_proj)) / norm_a
    score = float(np.clip(1.0 - res, 0.0, 1.0))
    return {
        "score": round(score, 6),
        "m": m,
        "cross_mode": mode,
        "jumps_a": [int(s) for s in range(1, m // 2 + 1) if raa[s] >= 0.5][:6],
        "jumps_b": [int(s) for s in range(1, m // 2 + 1) if rbb[s] >= 0.5][:6],
        "jumps_ab": [int(s) for s in range(m) if rab[s] >= 0.5][:6],
    }


def _abelian_2d_cayley_score(adj: np.ndarray) -> dict[str, Any]:
    """Detect 2D Abelian Cayley Z_a x Z_b shift-invariance over nontrivial factorizations n = a*b."""
    a_mat = np.asarray(adj, dtype=np.float64)
    n = int(a_mat.shape[0])
    norm_a = float(np.linalg.norm(a_mat))
    if n < 6 or norm_a <= 1e-12:
        return {"score": 0.0, "a": 1, "b": n, "generators": []}

    best = {"score": 0.0, "a": 1, "b": n, "generators": []}
    for fa in range(2, math.isqrt(n) + 1):
        if n % fa != 0:
            continue
        fb = n // fa
        t4 = a_mat.reshape(fa, fb, fa, fb)
        gen_vals = np.zeros((fa, fb), dtype=np.float64)
        ix = np.arange(fa)
        iy = np.arange(fb)
        for dx in range(fa):
            for dy in range(fb):
                gen_vals[dx, dy] = float(
                    np.mean(t4[ix[:, None], iy[None, :], (ix[:, None] + dx) % fa, (iy[None, :] + dy) % fb])
                )
        proj = np.empty_like(t4)
        for x in range(fa):
            for y in range(fb):
                proj[x, y] = np.roll(np.roll(gen_vals, x, axis=0), y, axis=1)
        res = float(np.linalg.norm(a_mat - proj.reshape(n, n))) / norm_a
        sc = float(np.clip(1.0 - res, 0.0, 1.0))
        if sc > float(best["score"]):
            gens = [
                [int(dx), int(dy)]
                for dx in range(fa)
                for dy in range(fb)
                if (dx != 0 or dy != 0) and gen_vals[dx, dy] >= 0.5
            ][:8]
            best = {"score": round(sc, 6), "a": fa, "b": fb, "generators": gens}
    return best


def _local_motif_summary(adj: np.ndarray) -> dict[str, Any]:
    """Extract degree, tree/subcubic, triangle/diamond, and hub-leaf motif invariants."""
    a = (np.asarray(adj) > 0.5).astype(np.int64)
    n = int(a.shape[0])
    if n == 0:
        return {"n": 0, "edges": 0, "is_tree_like": False, "is_subcubic": False}
    np.fill_diagonal(a, 0)
    a = np.maximum(a, a.T)
    degs = a.sum(axis=1)
    edges = int(degs.sum()) // 2
    max_deg = int(degs.max())
    min_deg = int(degs.min())
    leaf_frac = float(np.mean(degs == 1))
    deg3_frac = float(np.mean(degs == 3))
    hub_count = int(np.sum(degs >= max(4, n // 4)))

    af = a.astype(np.float64)
    a2 = af @ af
    triangles = round(float(np.trace(a2 @ af)) / 6.0)
    # Count K4-e diamonds: edges (u, v) sharing >= 2 common neighbors
    us, vs = np.nonzero(np.triu(a, k=1))
    diamonds = 0
    for u, v in zip(us, vs, strict=True):
        cn = int(a2[u, v])
        if cn >= 2:
            diamonds += cn * (cn - 1) // 2

    return {
        "n": n,
        "edges": edges,
        "density": round(float(2 * edges) / float(max(1, n * (n - 1))), 5),
        "min_deg": min_deg,
        "max_deg": max_deg,
        "leaf_frac": round(leaf_frac, 4),
        "deg3_frac": round(deg3_frac, 4),
        "hub_count": hub_count,
        "triangles": triangles,
        "diamonds": diamonds,
        "is_tree_like": (edges == n - 1 and min_deg >= 1),
        "is_subcubic": (max_deg <= 3),
    }


def _distill_grothendieck_frame(data: dict[str, Any]) -> dict[str, Any]:
    """Distill spherical cap, Procrustes rotation, gain & threshold structure from a QIT-04 witness."""
    try:
        m_arr = np.asarray(data["M"], dtype=np.float64)
        u_raw = np.asarray(data["U"], dtype=np.float64)
        v_raw = np.asarray(data["V"], dtype=np.float64)
    except Exception:
        return {"family": "unstructured_combinatorial", "n": 0, "invariants": {}, "prompt_summary": "unstructured_combinatorial"}

    if (
        m_arr.ndim != 2
        or m_arr.shape[0] != m_arr.shape[1]
        or m_arr.shape[0] < 4
        or u_raw.shape != (m_arr.shape[0], 3)
        or v_raw.shape != (m_arr.shape[0], 3)
        or not (np.all(np.isfinite(m_arr)) and np.all(np.isfinite(u_raw)) and np.all(np.isfinite(v_raw)))
    ):
        return {
            "family": "unstructured_combinatorial",
            "n": int(m_arr.shape[0]) if m_arr.ndim >= 1 else 0,
            "invariants": {},
            "prompt_summary": "unstructured_combinatorial (invalid shape or non-finite)",
        }

    m = int(m_arr.shape[0])
    m_abs = np.abs(m_arr)
    m_norm = float(np.linalg.norm(m_arr))
    if m_norm <= 1e-12 or float(np.sum(m_abs)) <= 1e-12:
        return {"family": "unstructured_combinatorial", "n": m, "invariants": {}, "prompt_summary": f"unstructured_combinatorial m={m}"}

    u_norms = np.linalg.norm(u_raw, axis=1, keepdims=True)
    v_norms = np.linalg.norm(v_raw, axis=1, keepdims=True)
    if float(np.min(u_norms)) <= 1e-9 or float(np.min(v_norms)) <= 1e-9:
        return {"family": "unstructured_combinatorial", "n": m, "invariants": {}, "prompt_summary": f"unstructured_combinatorial m={m}"}

    u = u_raw / u_norms
    v = v_raw / v_norms
    gram = u @ v.T
    g_norm = float(np.linalg.norm(gram))
    if g_norm <= 1e-12:
        return {"family": "unstructured_combinatorial", "n": m, "invariants": {}, "prompt_summary": f"unstructured_combinatorial m={m}"}

    raw_corr = float(np.sum(m_arr * gram)) / (m_norm * g_norm)
    corr_align = abs(raw_corr)
    sign_flip = raw_corr < 0.0

    # Orthogonal Procrustes alignment U -> V in R^3
    p_u, _, qt_v = np.linalg.svd(u.T @ v)
    rot = p_u @ qt_v
    is_reflection = bool(float(np.linalg.det(rot)) < 0.0)
    if is_reflection:
        p_fix = p_u.copy()
        p_fix[:, -1] *= -1.0
        rot_so3 = p_fix @ qt_v
    else:
        rot_so3 = rot
    cos_tw = float(np.clip(0.5 * (float(np.trace(rot_so3)) - 1.0), -1.0, 1.0))
    twist = float(math.acos(cos_tw))

    # Spherical cap coherence & elevation span along principal axis of U
    centroid = np.mean(u, axis=0)
    cap_coherence = float(np.linalg.norm(centroid))
    if cap_coherence > 0.08:
        axis = centroid / cap_coherence
    else:
        _, _, vt_u = np.linalg.svd(u - centroid, full_matrices=False)
        axis = vt_u[0]
    z_proj = u @ axis
    z_lo = float(np.clip(np.min(z_proj), -0.98, 0.85))
    z_hi = float(np.clip(np.max(z_proj), z_lo + 0.12, 1.0))

    # Threshold, sparsity & integer gain extraction
    nz_mask = m_abs > 0.5
    nz_frac = float(np.mean(nz_mask))
    g_abs_nz = np.abs(gram[nz_mask])
    if g_abs_nz.size > 0:
        thresh = float(np.clip(np.quantile(g_abs_nz, 0.12), 0.05, 0.85))
        gain_ratios = m_abs[nz_mask] / np.maximum(g_abs_nz, 0.15)
        gain = float(np.clip(np.median(gain_ratios), 1.0, 6.0))
    else:
        thresh = 0.25
        gain = 2.0

    min_corr = 0.30 if m >= 8 else 0.35
    fam = "grothendieck_spherical_frame" if corr_align >= min_corr else "unstructured_combinatorial"

    return {
        "family": fam,
        "n": m,
        "corr_align": round(corr_align, 5),
        "sign_flip": sign_flip,
        "is_reflection": is_reflection,
        "twist": round(twist, 5),
        "cap_coherence": round(cap_coherence, 5),
        "z_lo": round(z_lo, 5),
        "z_hi": round(z_hi, 5),
        "thresh": round(thresh, 5),
        "gain": round(gain, 5),
        "nz_frac": round(nz_frac, 5),
        "invariants": {
            "corr_align": round(corr_align, 5),
            "twist_norm": round(twist / math.pi, 5),
            "cap_coherence": round(cap_coherence, 5),
            "thresh": round(thresh, 5),
            "gain_norm": round(gain / 6.0, 5),
            "nz_frac": round(nz_frac, 5),
        },
        "prompt_summary": (
            f"family={fam}; m={m}; corr_align={corr_align:.3f}; twist={twist:.3f}; "
            f"cap={cap_coherence:.3f}; z=[{z_lo:.2f},{z_hi:.2f}]; thresh={thresh:.3f}; "
            f"gain={gain:.2f}; nz_frac={nz_frac:.3f}"
        ),
    }


def _distill_quantum_channel_pair(data: dict[str, Any]) -> dict[str, Any]:
    """Distill Stiefel-Kraus rank, non-unitality, phase twist & Schmidt skew from QIT-01R."""
    try:
        k_phi = [np.asarray(k, dtype=np.complex128) for k in data["K_phi"]]
        k_psi = [np.asarray(k, dtype=np.complex128) for k in data["K_psi"]]
        psi = np.asarray(data["psi_state"], dtype=np.complex128).ravel()
    except Exception:
        return {"family": "unstructured_quantum_channel", "n": 0, "invariants": {}, "prompt_summary": "unstructured_quantum_channel"}

    if not k_phi or not k_psi:
        return {"family": "unstructured_quantum_channel", "n": 0, "invariants": {}, "prompt_summary": "unstructured_quantum_channel"}
    d = int(k_phi[0].shape[0]) if k_phi[0].ndim == 2 else 0
    if (
        d < 2
        or psi.size != d * d
        or not np.all(np.isfinite(psi))
        or float(np.linalg.norm(psi)) <= 1e-12
        or any(k.shape != (d, d) or not np.all(np.isfinite(k)) for k in (*k_phi, *k_psi))
    ):
        return {"family": "unstructured_quantum_channel", "n": d, "invariants": {}, "prompt_summary": f"unstructured_quantum_channel d={d}"}

    eye_d = np.eye(d, dtype=np.complex128)

    def _chan_stats(ks: list[np.ndarray]) -> tuple[float, float, float, float, float]:
        cptp_sum = sum((k.conj().T @ k for k in ks), np.zeros((d, d), dtype=np.complex128))
        cptp_err = float(np.linalg.norm(cptp_sum - eye_d))
        unital_sum = sum((k @ k.conj().T for k in ks), np.zeros((d, d), dtype=np.complex128))
        non_unital = float(np.linalg.norm(unital_sum - eye_d)) / math.sqrt(float(d))
        k0 = ks[0]
        off_entries = np.array([k0[i, (i + 1) % d] for i in range(d)], dtype=np.complex128)
        off_mean = complex(np.mean(off_entries))
        phase = float(np.angle(off_mean)) if abs(off_mean) > 1e-9 else float(np.angle(np.trace(k0)))
        off_mag = float(np.linalg.norm(k0 - np.diag(np.diag(k0)))) / max(1e-12, float(np.linalg.norm(k0)))
        damp = float(np.clip(0.5 * non_unital + 0.5 * off_mag, 0.05, 0.95))
        return cptp_err, non_unital, phase, off_mag, damp

    err_p, nu_p, ang_p, off_p, damp_p = _chan_stats(k_phi)
    err_q, nu_q, ang_q, off_q, damp_q = _chan_stats(k_psi)
    if max(err_p, err_q) > 1e-2:
        return {"family": "unstructured_quantum_channel", "n": d, "invariants": {}, "prompt_summary": f"unstructured_quantum_channel d={d} (non-CPTP)"}

    psi_unit = psi / float(np.linalg.norm(psi))
    psi_mat = psi_unit.reshape(d, d)
    schmidt = np.linalg.svd(psi_mat, compute_uv=False)
    schmidt_skew = float(schmidt[1] / max(1e-12, float(schmidt[0]))) if schmidt.size >= 2 else 0.0
    psi_off = complex(psi_mat[0, 1]) if d >= 2 else 0.0j
    psi_phase = float(np.angle(psi_off)) if abs(psi_off) > 1e-6 else float(np.angle(psi_mat[1, 1] * np.conj(psi_mat[0, 0])))

    is_trivial = max(nu_p, nu_q) < 1e-4 and max(off_p, off_q) < 1e-4 and schmidt_skew < 1e-4
    fam = "unstructured_quantum_channel" if is_trivial else "stiefel_kraus_channel_pair"
    r_phi = max(2, min(6, len(k_phi)))
    r_psi = max(2, min(6, len(k_psi)))

    return {
        "family": fam,
        "n": d,
        "r_phi": r_phi,
        "r_psi": r_psi,
        "non_unital_phi": round(nu_p, 5),
        "non_unital_psi": round(nu_q, 5),
        "ang_phi": round(ang_p, 5),
        "ang_psi": round(ang_q, 5),
        "damp_phi": round(damp_p, 5),
        "damp_psi": round(damp_q, 5),
        "schmidt_skew": round(schmidt_skew, 5),
        "psi_phase": round(psi_phase, 5),
        "invariants": {
            "non_unital_phi": round(min(nu_p, 2.0), 5),
            "non_unital_psi": round(min(nu_q, 2.0), 5),
            "damp_phi": round(damp_p, 5),
            "damp_psi": round(damp_q, 5),
            "schmidt_skew": round(schmidt_skew, 5),
            "rank_norm": round(float(r_phi + r_psi) / 12.0, 5),
        },
        "prompt_summary": (
            f"family={fam}; d={d}; ranks=({r_phi},{r_psi}); non_unital=({nu_p:.3f},{nu_q:.3f}); "
            f"damp=({damp_p:.3f},{damp_q:.3f}); schmidt_skew={schmidt_skew:.3f}"
        ),
    }


def _distill_normal_pencil(data: dict[str, Any]) -> dict[str, Any]:
    """Distill unitary geodesic/Fourier structure & non-collinear spectral ellipses from MAT-02."""
    try:
        u = np.asarray(data["U"], dtype=np.complex128)
    except Exception:
        return {"family": "unstructured_normal_pencil", "n": 0, "invariants": {}, "prompt_summary": "unstructured_normal_pencil"}

    if u.ndim != 2 or u.shape[0] != u.shape[1] or u.shape[0] < 3 or not np.all(np.isfinite(u)):
        return {"family": "unstructured_normal_pencil", "n": 0, "invariants": {}, "prompt_summary": "unstructured_normal_pencil"}

    n = int(u.shape[0])
    unit_err = float(np.max(np.abs(u.conj().T @ u - np.eye(n))))
    if unit_err > 1e-3:
        return {"family": "unstructured_normal_pencil", "n": n, "invariants": {}, "prompt_summary": f"unstructured_normal_pencil n={n} (non-unitary)"}

    perm_dist = float(1.0 - np.mean(np.max(np.abs(u), axis=1)))
    idx = np.arange(n, dtype=np.float64)
    dft = np.exp(2j * np.pi * np.outer(idx, idx) / float(n)) / math.sqrt(float(n))
    dft_overlap = float(abs(np.trace(u.conj().T @ dft)) / float(n))
    eigs_u = np.linalg.eigvals(u)
    eig_angles = np.angle(eigs_u)
    phase_mean = float(np.angle(np.mean(eigs_u))) if abs(np.mean(eigs_u)) > 1e-9 else 0.0
    phase_spread = float(np.std(eig_angles))

    def _spec_stats(arr_raw: Any, default_r: float) -> tuple[float, float, float]:
        if arr_raw is None:
            return default_r, 0.30, 0.50
        v = np.asarray(arr_raw, dtype=np.complex128).ravel()
        if v.size != n or not np.all(np.isfinite(v)):
            return default_r, 0.30, 0.50
        mags = np.abs(v)
        mean_r = max(0.2, min(4.0, float(np.mean(mags))))
        rad_mod = float(np.clip(float(np.std(mags)) / max(1e-9, mean_r), 0.05, 0.85))
        pts = np.column_stack([np.real(v) - float(np.mean(np.real(v))), np.imag(v) - float(np.mean(np.imag(v)))])
        sv = np.linalg.svd(pts, compute_uv=False)
        noncol = float(sv[1] / max(1e-9, float(sv[0]))) if sv.size >= 2 else 0.0
        return mean_r, rad_mod, noncol

    r_a, mod_a, noncol_a = _spec_stats(data.get("alpha"), 1.0)
    r_b, mod_b, noncol_b = _spec_stats(data.get("beta"), 1.1)

    has_spectra = "alpha" in data and "beta" in data
    both_collinear = has_spectra and noncol_a < 0.02 and noncol_b < 0.02
    fam = (
        "unstructured_normal_pencil"
        if (perm_dist < 0.02 or both_collinear)
        else "geodesic_unitary_normal_pencil"
    )
    use_dft = dft_overlap >= 0.35

    return {
        "family": fam,
        "n": n,
        "perm_dist": round(perm_dist, 5),
        "dft_overlap": round(dft_overlap, 5),
        "use_dft": use_dft,
        "phase_mean": round(phase_mean, 5),
        "phase_spread": round(phase_spread, 5),
        "r_a": round(r_a, 5),
        "mod_a": round(mod_a, 5),
        "noncol_a": round(noncol_a, 5),
        "r_b": round(r_b, 5),
        "mod_b": round(mod_b, 5),
        "noncol_b": round(noncol_b, 5),
        "invariants": {
            "perm_dist": round(perm_dist, 5),
            "dft_overlap": round(dft_overlap, 5),
            "phase_spread_norm": round(min(phase_spread / math.pi, 1.0), 5),
            "noncol_a": round(noncol_a, 5),
            "noncol_b": round(noncol_b, 5),
            "mod_mean": round(0.5 * (mod_a + mod_b), 5),
        },
        "prompt_summary": (
            f"family={fam}; n={n}; perm_dist={perm_dist:.3f}; dft_overlap={dft_overlap:.3f}; "
            f"noncol=({noncol_a:.3f},{noncol_b:.3f}); radii=({r_a:.2f},{r_b:.2f})"
        ),
    }


def distill_rich_structure(witness: ExactWitness) -> dict[str, Any]:
    """Run multi-group symmetry, equitable quotient, and local-motif distillation."""
    if (
        witness.kind in ("graph_adj", "digraph_adj")
        and isinstance(witness.data, np.ndarray)
        and witness.data.ndim == 2
    ):
        adj = (np.asarray(witness.data) > 0.5).astype(np.uint8)
        n = int(adj.shape[0])
        wl1 = _wl1_equitable_quotient(adj)
        dft = _dft_circulant_analysis(adj)
        dih = _dihedral_block_score(adj)
        ab2 = _abelian_2d_cayley_score(adj)
        motifs = _local_motif_summary(adj)

        # Pick strongest genuine algebraic classification (strict thresholds prevent false positives on random ER!)
        circ_sc = float(dft["shift_invariance_score"])
        dih_sc = float(dih["score"])
        ab2_sc = float(ab2["score"])
        k_wl = int(wl1["num_colors"])

        if motifs["is_tree_like"]:
            family = "rooted_tree_grammar"
        elif motifs["is_subcubic"] and (motifs["triangles"] > 0 or motifs["diamonds"] > 0 or motifs["deg3_frac"] >= 0.5):
            family = "subcubic_gadget_grammar"
        elif ab2_sc >= 0.85 and ab2_sc >= circ_sc + 0.03 and ab2["generators"]:
            family = "abelian_2d_cayley"
        elif dih_sc >= 0.85 and dih_sc >= circ_sc + 0.03 and (dih["jumps_a"] or dih["jumps_ab"]):
            family = "dihedral_cayley"
        elif circ_sc >= 0.85 and dft["dominant_jumps"]:
            family = "circulant_cayley"
        elif 2 <= k_wl <= min(8, max(2, n // 3)) and wl1.get("is_equitable_exact", False):
            family = "equitable_quotient_blowup"
        elif 2 <= k_wl <= min(6, max(2, n // 4)):
            family = "approximate_quotient_blowup"
        else:
            family = "unstructured_or_generic"

        return {
            "family": family,
            "n": n,
            "wl1": wl1,
            "dft_cyclic": dft,
            "dihedral": dih,
            "abelian_2d": ab2,
            "motifs": motifs,
            "invariants": {
                "density": round(float(motifs["density"]), 5),
                "cyclic_score": round(circ_sc, 5),
                "dihedral_score": round(dih_sc, 5),
                "abelian2d_score": round(ab2_sc, 5),
                "wl1_color_frac": round(float(k_wl) / float(max(1, n)), 5),
                "leaf_frac": round(float(motifs["leaf_frac"]), 5),
            },
            "prompt_summary": (
                f"family={family}; n={n}; wl1_colors={k_wl}; "
                f"cyclic={circ_sc:.3f}; dihedral={dih_sc:.3f}; abelian2d={ab2_sc:.3f}; "
                f"deg=[{motifs['min_deg']}..{motifs['max_deg']}], tri={motifs['triangles']}, diam={motifs['diamonds']}"
            ),
        }

    # ------------------------------------------------------------------
    # Continuous / combinatorial dict witnesses (QIT-04, QIT-01R, MAT-02)
    # ------------------------------------------------------------------
    if isinstance(witness.data, dict):
        if {"M", "U", "V"}.issubset(witness.data):
            return _distill_grothendieck_frame(witness.data)
        if {"K_phi", "K_psi", "psi_state"}.issubset(witness.data):
            return _distill_quantum_channel_pair(witness.data)
        if {"U", "alpha", "beta"}.issubset(witness.data):
            return _distill_normal_pencil(witness.data)
        return {
            "family": f"generic_{witness.kind}",
            "n": witness.n,
            "invariants": {},
            "prompt_summary": f"generic_{witness.kind} n={witness.n}",
        }

    # Continuous matrix/channel/state structural distillation
    if isinstance(witness.data, np.ndarray) and witness.data.ndim == 2:
        arr = np.asarray(witness.data, dtype=np.complex128)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return {
                "family": "degenerate_matrix",
                "shape": list(arr.shape),
                "invariants": {},
                "prompt_summary": f"degenerate_matrix shape={list(arr.shape)}",
            }
        # Unitary matrix (bare MAT-02 witness)
        if arr.shape[0] == arr.shape[1] and arr.shape[0] >= 3:
            n_dim = int(arr.shape[0])
            unit_err = float(np.max(np.abs(arr.conj().T @ arr - np.eye(n_dim))))
            is_herm_check = float(np.linalg.norm(arr - arr.conj().T)) <= 1e-5 * max(
                1.0, float(np.linalg.norm(arr))
            )
            if unit_err <= 1e-4 and not is_herm_check:
                return _distill_normal_pencil({"U": arr})

        svals = np.linalg.svd(arr, compute_uv=False)
        eff_rank = int(np.sum(svals > 1e-5 * max(1.0, float(svals[0])))) if svals.size else 0
        norm_arr = max(1.0, float(np.linalg.norm(arr)))
        is_herm = bool(
            arr.shape[0] == arr.shape[1]
            and np.linalg.norm(arr - arr.conj().T) <= 1e-5 * norm_arr
        )
        herm_mat = 0.5 * (arr + arr.conj().T) if is_herm else None
        eigs = np.linalg.eigvalsh(herm_mat) if herm_mat is not None else np.array([], dtype=np.float64)
        min_eig = float(eigs[0]) if eigs.size else -1.0
        max_eig = float(eigs[-1]) if eigs.size else 0.0
        is_psd = bool(is_herm and eigs.size >= 3 and min_eig >= -1e-6 * max(1.0, max_eig) and max_eig > 1e-12)

        manifold: AnisotropicManifoldReport | None = None
        if is_psd and herm_mat is not None:
            # Extract anisotropic covariance/eigenvalue manifold on positive-shifted real part
            # plus exact Hermitian eigenspectrum diagnostics.
            real_sym = 0.5 * (np.real(herm_mat) + np.real(herm_mat).T)
            real_eigs = np.linalg.eigvalsh(real_sym)
            if float(real_eigs[0]) > 1e-12:
                manifold = extract_anisotropic_manifold(real_sym)
            else:
                # Shift minimally to preserve eigengaps when near-singular PSD
                shift = max(1e-9, abs(float(real_eigs[0])) + 1e-6 * max(1.0, max_eig))
                manifold = extract_anisotropic_manifold(real_sym + shift * np.eye(arr.shape[0]))

        # Spectral decay, ridge, phase twist & parity contrast for Hermitian PSD lifting
        n_dim = int(arr.shape[0])
        desc_eigs = np.maximum(eigs[::-1], 0.0) if eigs.size else np.zeros(1, dtype=np.float64)
        mean_eig = max(1e-12, float(np.mean(desc_eigs)))
        top_eig = max(1e-12, float(desc_eigs[0]))
        aniso_ratio = float(top_eig / max(1e-12, float(desc_eigs[-1]))) if desc_eigs.size >= 2 else 1.0
        rel_spread = float(np.max(np.abs(desc_eigs - mean_eig)) / mean_eig) if desc_eigs.size >= 2 else 0.0
        aniso_rank = int(np.sum(desc_eigs > 0.05 * top_eig)) if desc_eigs.size else 1
        # Estimate geometric spectral decay rate across leading eigenvalues
        decay_terms = [
            float(np.clip(desc_eigs[k_idx + 1] / desc_eigs[k_idx], 0.12, 0.96))
            for k_idx in range(min(4, max(0, desc_eigs.size - 1)))
            if desc_eigs[k_idx] > 1e-9 and desc_eigs[k_idx + 1] > 1e-12
        ]
        decay_ratio = float(np.median(decay_terms)) if decay_terms else 0.55
        ridge_ratio = float(np.clip(float(desc_eigs[-1]) / mean_eig, 0.0, 0.45)) if is_psd else 0.0

        phase_step = 0.0
        off_diag_ratio = 0.0
        if is_herm and herm_mat is not None and n_dim >= 3:
            cyc_vals = np.array([herm_mat[i, (i + 1) % n_dim] for i in range(n_dim)], dtype=np.complex128)
            cyc_mean = complex(np.mean(cyc_vals))
            if abs(cyc_mean) > 1e-9:
                phase_step = float(np.angle(cyc_mean))
            diag_vec = np.diag(herm_mat)
            diag_norm = max(1e-12, float(np.linalg.norm(diag_vec)))
            off_norm = float(np.linalg.norm(herm_mat - np.diag(diag_vec)))
            off_diag_ratio = float(off_norm / diag_norm)

        if is_herm and eff_rank <= max(1, n_dim // 2) and is_psd and off_diag_ratio >= 0.02:
            fam = "low_rank_hermitian"
        elif is_psd and rel_spread >= 0.08 and aniso_ratio >= 1.25 and off_diag_ratio >= 0.02:
            fam = "anisotropic_hermitian_psd"
        elif is_psd and rel_spread < 0.02:
            fam = "isotropic_hermitian"
        else:
            fam = "continuous_matrix"

        return {
            "family": fam,
            "n": n_dim,
            "shape": list(arr.shape),
            "effective_rank": eff_rank,
            "aniso_rank": max(2, min(6, aniso_rank)),
            "is_hermitian": is_herm,
            "is_psd": is_psd,
            "decay_ratio": round(decay_ratio, 5),
            "ridge_ratio": round(ridge_ratio, 5),
            "phase_step": round(phase_step, 5),
            "off_diag_ratio": round(off_diag_ratio, 5),
            "anisotropy_ratio": round(min(aniso_ratio, 1e12), 6),
            "anisotropic_manifold": manifold.to_dict() if manifold is not None else None,
            "invariants": {
                "eff_rank_frac": round(float(eff_rank) / float(max(1, n_dim)), 5),
                "decay_ratio": round(decay_ratio, 5),
                "ridge_ratio": round(ridge_ratio, 5),
                "off_diag_ratio": round(min(off_diag_ratio, 5.0), 5),
                "log_anisotropy": round(math.log10(max(1.0, min(aniso_ratio, 1e12))), 5),
                "abs_phase_step": round(abs(phase_step) / math.pi, 5),
            },
            "prompt_summary": (
                f"family={fam}; shape={list(arr.shape)}; eff_rank={eff_rank}; "
                f"decay={decay_ratio:.3f}; ridge={ridge_ratio:.3f}; "
                f"phase={phase_step:.3f}; off_diag={off_diag_ratio:.3f}; aniso={min(aniso_ratio, 1e9):.3g}"
            ),
        }

    return {
        "family": f"generic_{witness.kind}",
        "n": witness.n,
        "invariants": {},
        "prompt_summary": f"generic_{witness.kind} n={witness.n}",
    }


# ---------------------------------------------------------------------------
# 2. Automated Anisotropic Covariance-Eigenspace Manifold Discovery (Lambda_17*(s) Generalizer)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AnisotropicManifoldReport:
    """Extracted low-dimensional volume-preserving deformation manifold from a covariance matrix."""

    dim: int
    eigenvalues: list[float]
    cluster_dims: list[int]
    cluster_means: list[float]
    cluster_projectors: list[np.ndarray] = field(repr=False)
    is_white: bool = True
    anisotropy_ratio: float = 1.0
    max_rel_deviation: float = 0.0
    predicted_stretches: list[float] = field(default_factory=list)
    dof: int = 0

    def build_deformation(self, stretches: list[float] | tuple[float, ...]) -> np.ndarray:
        """Build exact ``det(T) == 1`` symmetric deformation ``T(s_1..s_{K-1})`` across eigenspaces.

        The largest (reference) cluster receives stretch ``1.0`` before global volume normalization,
        while each outlier cluster ``j`` receives relative stretch ``s_j > 0``.
        """
        n = self.dim
        if self.dof == 0 or not self.cluster_projectors:
            return np.eye(n, dtype=np.float64)
        t_mat = np.eye(n, dtype=np.float64)
        log_det = 0.0
        for idx in range(self.dof):
            s_val = max(0.25, min(4.0, float(stretches[idx]))) if idx < len(stretches) else 1.0
            proj = self.cluster_projectors[idx]
            d_j = self.cluster_dims[idx]
            t_mat = t_mat + (s_val - 1.0) * proj
            log_det += float(d_j) * math.log(s_val)
        scale = math.exp(-log_det / float(n))
        return scale * t_mat

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "eigenvalues": [round(x, 8) for x in self.eigenvalues],
            "cluster_dims": list(self.cluster_dims),
            "cluster_means": [round(x, 8) for x in self.cluster_means],
            "is_white": self.is_white,
            "anisotropy_ratio": round(self.anisotropy_ratio, 6),
            "max_rel_deviation": round(self.max_rel_deviation, 6),
            "predicted_stretches": [round(x, 6) for x in self.predicted_stretches],
            "dof": self.dof,
        }


def extract_anisotropic_manifold(
    cov_matrix: np.ndarray,
    *,
    rel_gap_tol: float = 0.015,
    whiteness_tol: float = 0.008,
    max_dof: int = 4,
) -> AnisotropicManifoldReport:
    """Automatically extract low-dimensional ``det(T)=1`` eigenspace stretch manifold from ``C``.

    Generalizes the ``Lambda_17*(s)`` discovery (16D hyperplane + 1D axis) to arbitrary
    multi-mode anisotropic covariance spectra (1D, 2D, 3D, or multi-cluster subspaces) while
    strictly declaring ``is_white=True, dof=0`` on isotropic / white lattices (zero false alarms).
    """
    c = np.asarray(cov_matrix, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0:
        raise ValueError(f"Expected non-empty square covariance matrix, got shape {c.shape}")
    c = 0.5 * (c + c.T)
    n = int(c.shape[0])
    eigs, vecs = np.linalg.eigh(c)
    mean_ev = float(np.mean(eigs))
    if mean_ev <= 1e-15:
        return AnisotropicManifoldReport(
            dim=n,
            eigenvalues=[float(x) for x in eigs],
            cluster_dims=[n],
            cluster_means=[mean_ev],
            cluster_projectors=[],
            is_white=True,
            anisotropy_ratio=1.0,
            max_rel_deviation=0.0,
            predicted_stretches=[],
            dof=0,
        )

    rel_dev = float(np.max(np.abs(eigs - mean_ev)) / mean_ev)
    aniso_ratio = float(eigs[-1] / max(1e-15, float(eigs[0])))
    if rel_dev < whiteness_tol:
        return AnisotropicManifoldReport(
            dim=n,
            eigenvalues=[float(x) for x in eigs],
            cluster_dims=[n],
            cluster_means=[mean_ev],
            cluster_projectors=[],
            is_white=True,
            anisotropy_ratio=aniso_ratio,
            max_rel_deviation=rel_dev,
            predicted_stretches=[],
            dof=0,
        )

    # Partition sorted eigenvalues at relative gaps > rel_gap_tol (up to max_dof + 1 clusters)
    rel_gaps = [(i, float(eigs[i + 1] - eigs[i]) / mean_ev) for i in range(n - 1)]
    sig_splits = sorted(
        [i + 1 for i, g in sorted(rel_gaps, key=lambda kv: -kv[1]) if g >= rel_gap_tol][:max_dof]
    )
    if not sig_splits:
        # Continuous smooth spread (no sharp discrete gap) -> split at largest single eigengap
        best_i = max(rel_gaps, key=lambda kv: kv[1])[0]
        sig_splits = [best_i + 1]

    bounds = [0, *sig_splits, n]
    clusters: list[tuple[int, float, np.ndarray]] = []
    for lo, hi in itertools.pairwise(bounds):
        sub_u = vecs[:, lo:hi]
        proj = sub_u @ sub_u.T
        clusters.append((hi - lo, float(np.mean(eigs[lo:hi])), proj))

    # Reference cluster = largest eigenspace (e.g., 16D Barnes-Wall hyperplane in Lambda_17*)
    ref_idx = max(range(len(clusters)), key=lambda i: (clusters[i][0], -abs(clusters[i][1] - mean_ev)))
    ref_mean = max(1e-15, clusters[ref_idx][1])

    # Order non-reference clusters by descending relative deviation from reference
    non_ref = [c_item for i, c_item in enumerate(clusters) if i != ref_idx]
    non_ref.sort(key=lambda item: -abs(item[1] - ref_mean))
    non_ref = non_ref[:max_dof]

    out_dims = [item[0] for item in non_ref]
    out_means = [item[1] for item in non_ref]
    out_projs = [item[2] for item in non_ref]
    # Zamir-Feder MM fixed-point prediction: stretching axis by s changes error along axis by ~s^2 -> s* = sqrt(ref/eig)
    pred_s = [math.sqrt(ref_mean / max(1e-15, m)) for m in out_means]

    return AnisotropicManifoldReport(
        dim=n,
        eigenvalues=[float(x) for x in eigs],
        cluster_dims=[*out_dims, clusters[ref_idx][0]],
        cluster_means=[*out_means, clusters[ref_idx][1]],
        cluster_projectors=out_projs,
        is_white=False,
        anisotropy_ratio=aniso_ratio,
        max_rel_deviation=rel_dev,
        predicted_stretches=pred_s,
        dof=len(out_projs),
    )


# ---------------------------------------------------------------------------
# 3. PatternBoost-to-Program Symbolic Lifter (Elite Witness -> AST-Safe generate(n, theta))
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LiftedProgram:
    """AST-validated symbolic parametric generator synthesized from a PatternBoost elite."""

    name: str
    family: str
    source_code: str
    init_theta: tuple[float, ...]
    blueprint: dict[str, Any]


def lift_witness_to_program(
    witness: ExactWitness,
    spec: ConjectureSpec | None = None,
) -> LiftedProgram | None:
    """Distill an elite near-miss into a compact, AST-sandboxed ``generate(n, theta)`` program.

    Returns ``None`` if no structured algebraic/combinatorial pattern is detected above
    the false-positive threshold or if the synthesized code fails AST validation.
    """
    _ = spec
    info = distill_rich_structure(witness)
    fam = str(info.get("family", "unstructured_or_generic"))

    src: str | None = None
    theta: tuple[float, ...] = (0.35, 0.50, 0.25)
    name = f"lifted_{fam}"

    if fam == "circulant_cayley":
        jumps = info["dft_cyclic"]["dominant_jumps"][:5]
        n0 = max(3, int(info["n"]))
        ratios = [round(float(j) / float(n0), 4) for j in jumps] or [0.1, 0.3]
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted cyclic Cayley / circulant generator from PatternBoost elite
    scale = max(0.5, min(1.5, 0.5 + abs(float(theta[0]))))
    shift = float(theta[1]) - 0.5
    extra = int(round(abs(float(theta[2])) * 3.0))
    base_ratios = {ratios!r}
    adj = np.zeros((n, n), dtype=np.uint8)
    jumps = set()
    for r in base_ratios:
        j = max(1, min(n // 2, int(round(n * (r * scale + 0.08 * shift)))))
        jumps.add(j)
    for k in range(extra):
        jumps.add(max(1, min(n // 2, 1 + (k * 2 + 1) % max(1, n // 2))))
    for i in range(n):
        for j in jumps:
            u = (i + j) % n
            if u != i:
                adj[i, u] = adj[u, i] = 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.0)

    elif fam == "dihedral_cayley":
        dih = info["dihedral"]
        m0 = max(3, int(dih["m"]))
        ra = [round(j / float(m0), 4) for j in (dih["jumps_a"][:3] or [1])]
        rb = [round(j / float(m0), 4) for j in (dih["jumps_b"][:3] or [1])]
        rab = [round(j / float(m0), 4) for j in (dih["jumps_ab"][:3] or [0])]
        use_hankel = dih["cross_mode"] == "reflection_hankel"
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted Dihedral D_m (2-block Cayley / generalized Petersen) ansatz
    m = max(2, n // 2)
    scale = max(0.6, min(1.4, 0.6 + abs(float(theta[0])) * 0.8))
    twist = int(round(float(theta[1]) * m)) % m
    use_ref = {use_hankel!r} if float(theta[2]) >= 0.0 else (not {use_hankel!r})
    ra = {ra!r}
    rb = {rb!r}
    rab = {rab!r}
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(m):
        for r in ra:
            j = max(1, min(m - 1, int(round(m * r * scale))))
            u = (i + j) % m
            if u != i:
                adj[i, u] = adj[u, i] = 1
        for r in rb:
            j = max(1, min(m - 1, int(round(m * r * scale))))
            u = (i + j) % m
            if u != i and m + u < n and m + i < n:
                adj[m + i, m + u] = adj[m + u, m + i] = 1
        for r in rab:
            off = (int(round(m * r)) + twist) % m
            target = ((off - i) % m) if use_ref else ((i + off) % m)
            if m + target < n:
                adj[i, m + target] = adj[m + target, i] = 1
    if 2 * m < n:
        adj[0, n - 1] = adj[n - 1, 0] = 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.0, 0.50)

    elif fam == "abelian_2d_cayley":
        ab2 = info["abelian_2d"]
        a0 = max(2, int(ab2["a"]))
        b0 = max(2, int(ab2["b"]))
        gen_ratios = [[round(gx / float(a0), 4), round(gy / float(b0), 4)] for gx, gy in ab2["generators"][:4]]
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted 2D Abelian Z_a x Z_b Cayley generator
    divs = [d for d in range(2, int(n ** 0.5) + 1) if n % d == 0]
    a = divs[min(len(divs) - 1, int(round(abs(float(theta[0])) * len(divs))))] if divs else 2
    b = max(1, n // a)
    sc = max(0.5, min(1.5, 0.5 + abs(float(theta[1]))))
    gen_r = {gen_ratios!r}
    adj = np.zeros((n, n), dtype=np.uint8)
    gens = set()
    for rx, ry in gen_r:
        dx = int(round(rx * a * sc)) % a
        dy = int(round(ry * b * sc)) % b
        if dx != 0 or dy != 0:
            gens.add((dx, dy))
            gens.add(((-dx) % a, (-dy) % b))
    for x in range(a):
        for y in range(b):
            u = x * b + y
            if u >= n:
                continue
            for dx, dy in gens:
                v = ((x + dx) % a) * b + ((y + dy) % b)
                if v < n and u != v:
                    adj[u, v] = adj[v, u] = 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.25)

    elif fam in ("equitable_quotient_blowup", "approximate_quotient_blowup"):
        wl1 = info["wl1"]
        sizes = list(wl1["color_class_sizes"])[:5]
        k = len(sizes)
        q_mat = wl1["quotient_matrix"]
        tot = float(max(1, sum(sizes)))
        fracs = [round(s / tot, 4) for s in sizes]
        # Compact edge-pair list + clique-part flags (stays strictly under 32 literal numbers!)
        clique_flags = [
            1 if (sizes[i] > 1 and i < len(q_mat) and i < len(q_mat[i]) and q_mat[i][i] >= 0.5 * (sizes[i] - 1)) else 0
            for i in range(k)
        ]
        pair_edges: list[tuple[int, int]] = [
            (i, j)
            for i in range(k)
            for j in range(i + 1, k)
            if i < len(q_mat) and j < len(q_mat[i]) and q_mat[i][j] >= 0.45 * max(1, sizes[j])
        ][:8]
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted equitable-quotient weighted blowup from PatternBoost elite
    base_w = {fracs!r}
    k = min(len(base_w), n)
    skew = max(0.25, min(2.5, 0.5 + abs(float(theta[0])) * 1.5))
    tilt = float(theta[1]) - 0.5
    raw = [max(0.02, base_w[i] * (skew ** (i - k * 0.5)) + 0.05 * tilt * (i % 2)) for i in range(k)]
    s_raw = sum(raw)
    rem = max(0, n - k)
    sizes = [1 + int(round(rem * w / s_raw)) for w in raw]
    while sum(sizes) > n:
        sizes[max(range(k), key=lambda idx: sizes[idx])] -= 1
    while sum(sizes) < n:
        sizes[0] += 1
    offs = []
    cur = 0
    for s in sizes:
        offs.append((cur, cur + s))
        cur += s
    adj = np.zeros((n, n), dtype=np.uint8)
    cliques = {clique_flags!r}
    for i in range(k):
        a0, a1 = offs[i]
        if cliques[i] and (a1 - a0) > 1:
            adj[a0:a1, a0:a1] = 1
            for u in range(a0, a1):
                adj[u, u] = 0
    for i, j in {pair_edges!r}:
        if i < k and j < k:
            a0, a1 = offs[i]
            b0, b1 = offs[j]
            adj[a0:a1, b0:b1] = 1
            adj[b0:b1, a0:a1] = 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.33, 0.50, 0.25)

    elif fam == "subcubic_gadget_grammar":
        motifs = info["motifs"]
        prefer_diamond = motifs["diamonds"] > 0
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted Xu-style port-glued subcubic (Delta <= 3) gadget necklace grammar
    use_diamond = {prefer_diamond!r} if float(theta[0]) >= 0.0 else (not {prefer_diamond!r})
    close_ring = abs(float(theta[1])) > 0.25
    g_sz = 4 if use_diamond else 3
    adj = np.zeros((n, n), dtype=np.uint8)
    deg = [0] * n
    def add_e(u: int, v: int) -> None:
        if u != v and 0 <= u < n and 0 <= v < n and not adj[u, v] and deg[u] < 3 and deg[v] < 3:
            adj[u, v] = adj[v, u] = 1
            deg[u] += 1
            deg[v] += 1
    cur = 0
    prev_port = -1
    first_port = -1
    while cur + g_sz <= n:
        if g_sz == 4:
            # K4 - e diamond gadget with 2 free degree-2 ports (cur, cur+3)
            add_e(cur, cur + 1)
            add_e(cur, cur + 2)
            add_e(cur + 1, cur + 2)
            add_e(cur + 1, cur + 3)
            add_e(cur + 2, cur + 3)
            out_port = cur + 3
        else:
            # K3 triangle gadget with free ports
            add_e(cur, cur + 1)
            add_e(cur + 1, cur + 2)
            add_e(cur + 2, cur)
            out_port = cur + 2
        if first_port < 0:
            first_port = cur
        if prev_port >= 0:
            add_e(prev_port, cur)
        prev_port = out_port
        cur += g_sz
    if close_ring and prev_port >= 0 and first_port >= 0 and prev_port != first_port:
        add_e(prev_port, first_port)
    while cur < n:
        for u in range(cur):
            if deg[u] < 3:
                add_e(u, cur)
                break
        cur += 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.60, 0.20)

    elif fam == "rooted_tree_grammar":
        motifs = info["motifs"]
        lf = max(0.15, min(0.90, float(motifs["leaf_frac"])))
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted multi-hub tree grammar matching elite leaf-fraction={lf:.3f}
    leaf_frac = max(0.10, min(0.92, {lf:.4f} + 0.25 * (float(theta[0]) - 0.5)))
    skew = max(0.10, min(0.95, abs(float(theta[1]))))
    spine_ratio = max(0.05, min(0.90, abs(float(theta[2]))))
    adj = np.zeros((n, n), dtype=np.uint8)
    if n <= 2:
        if n == 2:
            adj[0, 1] = adj[1, 0] = 1
        return adj
    n_leaves = max(2, min(n - 2, int(round(n * leaf_frac))))
    n_int = max(2, n - n_leaves)
    spine = max(2, min(n_int, int(round(2 + spine_ratio * max(0, n_int - 2)))))
    for i in range(spine - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    cur = spine
    hubs = [0, spine - 1]
    while cur < n_int:
        parent = (cur - spine) % spine
        adj[parent, cur] = adj[cur, parent] = 1
        hubs.append(cur)
        cur += 1
    rem = n - cur
    ws = [skew ** i for i in range(len(hubs))]
    tot = sum(ws)
    for h, w in zip(hubs, ws):
        cnt = int(round(rem * w / tot))
        for _ in range(cnt):
            if cur >= n:
                break
            adj[h, cur] = adj[cur, h] = 1
            cur += 1
    while cur < n:
        adj[hubs[0], cur] = adj[cur, hubs[0]] = 1
        cur += 1
    return adj
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.65, 0.35)

    elif fam == "low_rank_hermitian":
        r0 = max(2, min(6, int(info.get("effective_rank", 3))))
        ph0 = round(float(info.get("phase_step", 0.55)), 4)
        dec0 = round(float(info.get("decay_ratio", 0.72)), 4)
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted rank-{r0} Hermitian Gram manifold (phase={ph0}, decay={dec0})
    dim = max(3, int(n))
    phase = {ph0} + 1.2 * (float(theta[0]) - 0.5)
    decay = max(0.12, min(0.96, {dec0} + 0.35 * (float(theta[1]) - 0.5)))
    tilt = float(theta[2]) * 1.5707963
    idx = np.arange(dim, dtype=np.float64)
    cols = []
    for k in range({r0}):
        ang = phase * ((idx * (k + 1)) / float(dim)) + tilt * k
        cols.append((decay ** k) * (np.cos(ang) + 1j * np.sin(ang + 0.2 * k)))
    z = np.stack(cols, axis=1)
    g = z @ z.conj().T
    g = 0.5 * (g + g.conj().T)
    return g * (float(dim) / max(1e-12, float(np.real(np.trace(g)))))
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.25)

    elif fam == "anisotropic_hermitian_psd":
        r0 = max(2, min(6, int(info.get("aniso_rank", 4))))
        dec0 = round(float(info.get("decay_ratio", 0.65)), 4)
        ridge0 = round(float(info.get("ridge_ratio", 0.08)), 4)
        ph0 = round(float(info.get("phase_step", 0.60)), 4)
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Symbolically lifted anisotropic Hermitian PSD Gram + ridge manifold (MAT-01)
    dim = max(3, int(n))
    phase = {ph0} + 1.5 * (float(theta[0]) - 0.5)
    decay = max(0.12, min(0.96, {dec0} + 0.35 * (float(theta[1]) - 0.5)))
    ridge = max(0.002, min(0.50, {ridge0} * (0.4 + 1.2 * abs(float(theta[2])))))
    idx = np.arange(dim, dtype=np.float64)
    cols = []
    for k in range({r0}):
        parity = np.where(((np.arange(dim) ^ k) & 1) == 0, 1.0, -1.0)
        ang = phase * ((idx * (k + 1)) % dim) / float(dim) + 0.35 * k
        cols.append((decay ** k) * parity * np.exp(1j * ang))
    v = np.stack(cols, axis=1)
    a = v @ v.conj().T + ridge * np.eye(dim, dtype=np.complex128)
    a = 0.5 * (a + a.conj().T)
    return a * (float(dim) / max(1e-12, float(np.real(np.trace(a)))))
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.50)

    elif fam == "grothendieck_spherical_frame":
        z_lo = round(float(info.get("z_lo", 0.0)), 4)
        z_hi = round(float(info.get("z_hi", 1.0)), 4)
        twist0 = round(float(info.get("twist", 0.25)), 4)
        thresh0 = round(float(info.get("thresh", 0.30)), 4)
        gain0 = round(float(info.get("gain", 2.0)), 4)
        ref_sign = -1.0 if bool(info.get("is_reflection", False)) else 1.0
        pol_sign = -1.0 if bool(info.get("sign_flip", False)) else 1.0
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Symbolically lifted spherical-cap Procrustes Grothendieck frame (QIT-04, m <= 128)
    m = max(4, min(128, int(n)))
    gain = max(1.0, min(6.0, {gain0} * (0.65 + 0.70 * abs(float(theta[0])))))
    thresh = max(0.05, min(0.85, {thresh0} + 0.35 * (float(theta[1]) - 0.5)))
    twist = {twist0} + 0.85 * (float(theta[2]) - 0.5)
    k = np.arange(m, dtype=np.float64)
    ga = 2.399963229728653
    z = {z_hi} - ({z_hi} - {z_lo}) * ((k + 0.5) / float(m))
    z = np.clip(z, -0.995, 0.995)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    u = np.stack([r * np.cos(ga * k), r * np.sin(ga * k), z], axis=1)
    c_t, s_t = np.cos(twist), np.sin(twist)
    rot = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, {ref_sign}]])
    v = u @ rot.T
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    gram = ({pol_sign}) * (u @ v.T)
    m_int = np.where(np.abs(gram) >= thresh, np.rint(gain * gram), 0.0).astype(np.int64)
    if int(np.abs(m_int).sum()) == 0:
        m_int = np.rint(2.0 * gram).astype(np.int64)
    if int(np.abs(m_int).sum()) == 0:
        m_int[0, 0] = 1
    return {{"M": m_int, "U": u, "V": v}}
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.50)

    elif fam == "stiefel_kraus_channel_pair":
        r_phi = max(2, min(5, int(info.get("r_phi", 3))))
        r_psi = max(2, min(5, int(info.get("r_psi", 3))))
        ang_p = round(float(info.get("ang_phi", 0.7)), 4)
        ang_q = round(float(info.get("ang_psi", 1.1)), 4)
        damp_p = round(float(info.get("damp_phi", 0.35)), 4)
        damp_q = round(float(info.get("damp_psi", 0.35)), 4)
        sch_s = round(float(info.get("schmidt_skew", 0.75)), 4)
        psi_ph = round(float(info.get("psi_phase", 0.3)), 4)
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Symbolically lifted Stiefel-QR Kraus channel pair + Schmidt state (QIT-01R)
    d = max(2, min(4, int(n)))
    a = {ang_p} + 1.4 * (float(theta[0]) - 0.5)
    b = {ang_q} + 1.4 * (float(theta[1]) - 0.5)
    scale = max(0.15, min(1.6, 0.5 + abs(float(theta[2]))))
    def _build_stiefel(r_k: int, ang: float, damp: float) -> list:
        blocks = np.zeros((r_k * d, d), dtype=np.complex128)
        for k in range(r_k):
            for i in range(d):
                j = (i + k) % d
                blocks[k * d + i, j] = np.exp(1j * ang * (i + 1) * (k + 1) * 0.5)
                blocks[k * d + i, (j + 1) % d] += damp * scale * np.exp(-1j * (ang + 0.4 * k))
        q, _ = np.linalg.qr(blocks, mode="reduced")
        return [q[k * d : (k + 1) * d, :] for k in range(r_k)]
    psi = np.zeros(d * d, dtype=np.complex128)
    for i in range(d):
        w_i = 1.0 if i == 0 else ({sch_s} ** i)
        psi[i * d + i] = w_i * np.exp(1j * a * i * 0.25)
        psi[i * d + ((i + 1) % d)] += 0.22 * scale * np.exp(1j * ({psi_ph} - b * 0.2 * i))
    psi /= max(1e-12, float(np.linalg.norm(psi)))
    return {{
        "K_phi": _build_stiefel({r_phi}, a, {damp_p}),
        "K_psi": _build_stiefel({r_psi}, b, {damp_q}),
        "psi_state": psi,
    }}
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.50)

    elif fam == "geodesic_unitary_normal_pencil":
        use_dft = bool(info.get("use_dft", False))
        ph_m = round(float(info.get("phase_mean", 0.4)), 4)
        ph_s = round(max(0.15, min(1.8, float(info.get("phase_spread", 0.7)))), 4)
        r_a = round(float(info.get("r_a", 1.0)), 4)
        mod_a = round(float(info.get("mod_a", 0.30)), 4)
        r_b = round(float(info.get("r_b", 1.1)), 4)
        mod_b = round(float(info.get("mod_b", 0.32)), 4)
        src = f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Symbolically lifted geodesic Cayley/Fourier unitary + non-collinear spectra (MAT-02)
    dim = max(4, min(7, int(n)))
    a = {ph_m} + 1.8 * (float(theta[0]) - 0.5)
    b = {ph_s} + 1.4 * (float(theta[1]) - 0.5)
    c = float(theta[2]) * 3.14159265
    idx = np.arange(dim, dtype=np.float64)
    eig_a = {r_a} * (1.0 + {mod_a} * np.cos(1.6 * idx + a)) * np.exp(
        1j * (2.0 * np.pi * idx / float(dim) + 0.30 * np.sin(a + 0.7 * idx))
    )
    eig_b = {r_b} * (1.0 + {mod_b} * np.sin(1.3 * idx + b)) * np.exp(
        1j * (2.0 * np.pi * 1.25 * idx / float(dim) + 0.45 + 0.25 * np.cos(b - 0.5 * idx))
    )
    h = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(dim):
        j = (i + 1) % dim
        val = (0.35 + 0.25 * np.sin(c + 0.6 * i)) * np.exp(1j * (a + 0.5 * i))
        h[i, j] += val
        h[j, i] -= val.conj()
    eye = np.eye(dim, dtype=np.complex128)
    u = np.linalg.solve(eye + h, eye - h)
    if {use_dft!r}:
        dft = np.exp(2j * np.pi * np.outer(idx, idx) / float(dim)) / np.sqrt(float(dim))
        u = dft @ np.diag(np.exp(1j * (c * idx / float(dim)))) @ u
    return {{"U": u, "alpha": eig_a, "beta": eig_b}}
{EVOLVE_END_MARKER}
"""
        theta = (0.50, 0.50, 0.35)

    if src is None:
        return None
    rep = validate_generator_source(src)
    if not rep.ok:
        return None
    return LiftedProgram(
        name=name,
        family=fam,
        source_code=src,
        init_theta=theta,
        blueprint=info,
    )


__all__ = [
    "AnisotropicManifoldReport",
    "LiftedProgram",
    "distill_rich_structure",
    "extract_anisotropic_manifold",
    "lift_witness_to_program",
]
