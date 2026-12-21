"""Soundness, exactness, and hard-negative tests for upgraded QIT-01R, QIT-04, and MAT-01 verifiers."""

from __future__ import annotations

import math

import numpy as np

from ce_engine.conjectures.registry import get_spec
from ce_engine.conjectures.tier1_open.specs import (
    Tier1QIT04GrothendieckRecords,
    _apply_kraus,
    _build_purity_swap_operator,
    _max_output_purity_certified_upper,
    _max_output_purity_single,
    _nonabelian_subgroup_irreps,
    _normalized_subgroup_immanant,
)
from ce_engine.spec.spec import ExactWitness


def test_qit01r_rejects_all_d2_qubits_and_certifies_d3_sdp_upper_bound() -> None:
    """King & Koldan (JMP 2006) settled ALL d=2 qubits; d=3 uses dual-certified PPT SDP upper bound."""
    spec = get_spec("QIT-01R")
    assert spec.meta.n_range == (3, 3)
    assert spec.meta.provenance.n_min_open == 3

    # Hard-negative 1: Unital d=2 still rejected with King (2002) reason.
    eye2 = np.eye(2, dtype=np.complex128)
    bell2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    res_u2 = spec.check_exact(
        ExactWitness(kind="quantum_channel", n=2, data={"K_phi": [eye2], "K_psi": [eye2], "psi_state": bell2})
    )
    assert res_u2.is_valid_in_X is False
    assert "unital" in res_u2.reason.lower()

    # Hard-negative 2: Non-unital d=2 (amplitude damping) ALSO rejected per King & Koldan (JMP 2006).
    gamma = 0.5
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    res_nu2 = spec.check_exact(
        ExactWitness(kind="quantum_channel", n=2, data={"K_phi": [k0, k1], "K_psi": [k0, k1], "psi_state": bell2})
    )
    assert res_nu2.is_valid_in_X is False
    assert "king & koldan" in res_nu2.reason.lower()

    # Exact identity & certified upper bound check on d=3 depolarizing + random rank-3 CPTP channels.
    rng = np.random.default_rng(20261216)
    d = 3
    m = rng.standard_normal((3 * d, d)) + 1j * rng.standard_normal((3 * d, d))
    q, _ = np.linalg.qr(m)
    ks = [q[i * d : (i + 1) * d, :] for i in range(3)]
    w_op = _build_purity_swap_operator(ks, d)
    ub = _max_output_purity_certified_upper(ks, d)
    lb = _max_output_purity_single(ks, d)
    assert lb <= ub <= 1.0 + 1e-9
    # Verify Tr(W_Phi (rho x rho)) == Tr(Phi(rho)^2) <= ub across 25 random pure states.
    for _ in range(25):
        v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        v /= float(np.linalg.norm(v))
        rho = np.outer(v, v.conj())
        out = _apply_kraus(ks, rho)
        pur = float(np.real(np.trace(out @ out)))
        pur_w = float(np.real(np.trace(w_op @ np.kron(rho, rho))))
        assert abs(pur - pur_w) < 1e-12
        assert pur <= ub + 1e-9

    # Hard-negative 3: Product state on d=3 MUST NEVER produce a fake negative margin_hi!
    v_opt = rng.standard_normal(d) + 1j * rng.standard_normal(d)
    v_opt /= float(np.linalg.norm(v_opt))
    psi_prod = np.kron(v_opt, v_opt)
    res_d3 = spec.check_exact(
        ExactWitness(kind="quantum_channel", n=3, data={"K_phi": ks, "K_psi": ks, "psi_state": psi_prod})
    )
    assert res_d3.is_valid_in_X is True
    assert res_d3.is_counterexample is False
    assert res_d3.margin_hi >= -1e-9
    assert isinstance(res_d3.exact_value, dict)
    assert res_d3.exact_value["nu1_hi"] >= res_d3.exact_value["nu1_lo"]


def test_qit04_vectorized_and_cpsat_exact_unlock_m_gt_18() -> None:
    """QIT-04 unlocks m > 18 via exact CP-SAT while matching exhaustive brute force bit-for-bit."""
    spec = get_spec("QIT-04")
    assert spec.meta.n_range == (4, 128)
    rng = np.random.default_rng(77)

    # 1. Exact parity on m=10 between vectorized enumeration and independent scalar loop.
    m10 = rng.integers(-2, 3, size=(10, 10), dtype=np.int64)
    scalar_best = 0
    for mask in range(1 << 9):
        x = np.array([1] + [-1 if ((mask >> i) & 1) else 1 for i in range(9)], dtype=np.int64)
        scalar_best = max(scalar_best, int(np.sum(np.abs(x @ m10))))
    lo10, hi10, ex10 = Tier1QIT04GrothendieckRecords._exact_classical_bound_interval(m10)
    assert lo10 == hi10 == scalar_best and ex10 is True

    # 2. Exact CP-SAT solves m=20 block-structured CHSH-lift matrix (previously rejected by m<=18 cap!).
    chsh = np.array([[1, 1], [1, -1]], dtype=np.int64)
    m20 = np.kron(np.eye(10, dtype=np.int64), chsh)  # exact beta_cl = 10 * 2 = 20
    lo20, hi20, ex20 = Tier1QIT04GrothendieckRecords._exact_classical_bound_interval(m20)
    assert lo20 == 20 and hi20 == 20 and ex20 is True

    # Construct matching optimal quantum vectors on each 2x2 CHSH block -> Q = 10 * 2*sqrt(2), ratio = sqrt(2).
    u2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    v2 = np.array([[inv_s2, inv_s2, 0.0], [inv_s2, -inv_s2, 0.0]], dtype=np.float64)
    u20 = np.vstack([u2 for _ in range(10)])
    v20 = np.vstack([v2 for _ in range(10)])
    res20 = spec.check_exact(ExactWitness(kind="combinatorial", n=20, data={"M": m20, "U": u20, "V": v20}))
    assert res20.is_valid_in_X is True
    assert res20.is_counterexample is False
    assert isinstance(res20.exact_value, dict)
    assert res20.exact_value["beta_cl"] == 20
    assert res20.exact_value["beta_cl_exact"] is True
    assert abs(float(res20.exact_value["ratio"]) - math.sqrt(2.0)) < 1e-9

    # Hard-negative: m > 128 rejected fail-closed.
    m129 = np.eye(129, dtype=np.int64)
    u129 = np.tile(np.array([[1.0, 0.0, 0.0]]), (129, 1))
    res129 = spec.check_exact(ExactWitness(kind="combinatorial", n=129, data={"M": m129, "U": u129, "V": u129}))
    assert res129.is_valid_in_X is False


def test_mat01_nonabelian_subgroups_orthogonality_and_n8_frontier() -> None:
    """MAT-01 tests orthogonality-verified non-abelian subgroups including PGL(2,5), GL(3,2), AGL(1,8), PSL(2,7)."""
    spec = get_spec("MAT-01")
    assert spec.meta.provenance.n_min_open == 8

    labels_by_n: dict[int, set[str]] = {}
    for n in (4, 6, 7, 8):
        irreps = _nonabelian_subgroup_irreps(n)
        labels_by_n[n] = {lbl for lbl, _deg, _pairs in irreps}
        assert any(lbl.startswith(f"D_{n}:") for lbl in labels_by_n[n])
        assert "S_4:irrep2_22" in labels_by_n[n]
        assert "S_4:irrep3_31" in labels_by_n[n]
    assert "PGL(2,5):irrep5_std" in labels_by_n[6]
    assert "GL(3,2):irrep6_std" in labels_by_n[7]
    assert "AGL(1,8):irrep7_std" in labels_by_n[8]
    assert "PSL(2,7):irrep7_std" in labels_by_n[8]

    # Exact identity check on A = I_n: per(I_n) = 1, normalized immanant chi(1)^(-1) * chi(e) * 1 = 1 -> exact tight gap = 0!
    eye8 = np.eye(8, dtype=np.complex128)
    for _lbl, deg, pairs in _nonabelian_subgroup_irreps(8):
        val = _normalized_subgroup_immanant(eye8, deg, pairs)
        assert abs(val - 1.0) < 1e-12

    # Rank-1 all-ones PSD matrix J_8: per(J_8) = 8!, normalized non-trivial immanant = 0 (since sum chi = 0).
    j8 = np.ones((8, 8), dtype=np.complex128)
    for _lbl, deg, pairs in _nonabelian_subgroup_irreps(8):
        val = _normalized_subgroup_immanant(j8, deg, pairs)
        assert abs(val) < 1e-11

    res_eye8 = spec.check_exact(ExactWitness(kind="matrix_psd", n=8, data=eye8))
    assert res_eye8.is_valid_in_X is True
    assert res_eye8.is_counterexample is False
    assert abs(res_eye8.margin_lo) < 1e-6 and abs(res_eye8.margin_hi) < 1e-6

    # Random PSD n=8 Hermitian Gram matrix -> valid, non-negative gap, subgroup tracked.
    rng = np.random.default_rng(31415)
    b = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    a8 = b @ b.conj().T
    res_a8 = spec.check_exact(ExactWitness(kind="matrix_psd", n=8, data=a8))
    assert res_a8.is_valid_in_X is True
    assert res_a8.is_counterexample is False
    assert isinstance(res_a8.exact_value, dict)
    assert "subgroup" in res_a8.exact_value and "degree" in res_a8.exact_value
