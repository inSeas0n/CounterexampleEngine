"""Tests for pure-Init Lean 4.36.0 SpectralCertLib, exact snappers, and all 10 Tier-0 disproofs."""

from __future__ import annotations

import math
import os
import subprocess
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ce_engine.certify.snap_and_certify import (
    ALLOWED_STANDARD_AXIOMS,
    DEFAULT_LEAN_EXE,
    DEFAULT_LEAN_LIB_DIR,
    FORBIDDEN_AXIOMS,
    arb_check_real_symmetric_bounds,
    certify_candidate,
    compile_spectral_cert_lib,
    generate_mathlib_bridge_wrapper,
    parse_lean_axioms,
    snap_cayley_unitary,
    snap_collatz_wielandt_cert,
    snap_gram_psd,
    snap_inertia_cert,
    snap_kyfan_orth_cert,
    snap_pslq_algebraic,
    snap_rational_ldlt_cert,
    snap_rayleigh_cert,
    snap_shifted_cholesky_cert,
)
from ce_engine.conjectures.registry import get_spec
from ce_engine.spec.spec import BaseConjectureSpec, ExactWitness

if TYPE_CHECKING:
    from pathlib import Path


def test_spectral_cert_lib_compiles_clean_and_neg_gate_rejects() -> None:
    """Compile pure-Init SpectralCertLib.lean (rc=0, clean axioms) and verify _Neg.lean fails `decide`."""
    t0 = time.perf_counter()
    olean = compile_spectral_cert_lib(force=True)
    lib_wall = time.perf_counter() - t0
    assert olean.is_file()
    assert lib_wall < 60.0

    # Re-run lean on SpectralCertLib.lean to inspect #print axioms output directly
    pos_proc = subprocess.run(
        [str(DEFAULT_LEAN_EXE), "-R", str(DEFAULT_LEAN_LIB_DIR), str(DEFAULT_LEAN_LIB_DIR / "SpectralCertLib.lean")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert pos_proc.returncode == 0, f"SpectralCertLib failed: {pos_proc.stderr or pos_proc.stdout}"
    axioms = parse_lean_axioms(f"{pos_proc.stdout}\n{pos_proc.stderr}")
    assert not any(ax in FORBIDDEN_AXIOMS for ax in axioms), f"Forbidden axioms detected: {axioms}"
    assert set(axioms).issubset(ALLOWED_STANDARD_AXIOMS), f"Non-standard axioms detected: {axioms}"

    # Verify companion SpectralCertLib_Neg.lean MUST fail with genuine decide rejection
    env = dict(os.environ)
    env["LEAN_PATH"] = str(DEFAULT_LEAN_LIB_DIR)
    neg_proc = subprocess.run(
        [str(DEFAULT_LEAN_EXE), "-R", str(DEFAULT_LEAN_LIB_DIR), str(DEFAULT_LEAN_LIB_DIR / "SpectralCertLib_Neg.lean")],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert neg_proc.returncode != 0, "Negative soundness gate unexpectedly passed!"
    combined = f"{neg_proc.stdout}\n{neg_proc.stderr}"
    assert "Tactic `decide` proved" in combined or "is false" in combined, f"Unexpected neg failure: {combined}"


def test_exact_snappers_and_mathlib_bridge() -> None:
    """Verify every exact snapper produces algebraically valid certificates."""
    # 1. `flint.arb` real symmetric bounds on K_4
    k4 = np.ones((4, 4), dtype=np.float64) - np.eye(4)
    (lmin_lo, lmin_hi), (lmax_lo, lmax_hi) = arb_check_real_symmetric_bounds(k4, dps=50)
    assert lmin_lo <= -1.0 <= lmin_hi
    assert lmax_lo <= 3.0 <= lmax_hi
    assert (lmax_hi - lmax_lo) < 1e-12

    # 2. Rayleigh lower bound cert on K_4 (lambda_max = 3 > 29/10)
    rc = snap_rayleigh_cert(k4, np.ones(4), 29, 10, sense="lower")
    v = np.array(rc.vector_num, dtype=np.int64)
    assert int(v @ k4.astype(np.int64) @ v) * 10 > 29 * int(v @ v)

    # 3. Collatz-Wielandt upper bound cert on K_4 (lambda_max = 3 < 31/10)
    cw = snap_collatz_wielandt_cert(k4, bound_num=31, bound_den=10)
    pv = np.array(cw.pos_vector, dtype=np.int64)
    assert np.all(pv > 0)
    assert np.all(10 * (k4.astype(np.int64) @ pv) < 31 * pv)

    # 4. Shifted Cholesky (dense & RCM) + exact flint.fmpq_mat rational LDL^T
    pd_mat = np.array([[6, 2, 1], [2, 5, 2], [1, 2, 4]], dtype=np.int64)
    ch = snap_shifted_cholesky_cert(pd_mat.astype(np.float64), scale=100, use_rcm=False)
    l_mat = np.array(ch.l_matrix_num, dtype=np.int64)
    err = (ch.scale * ch.scale) * pd_mat - l_mat @ l_mat.T
    for i in range(3):
        off = int(np.sum(np.abs(err[i])) - abs(int(err[i, i])))
        assert int(err[i, i]) > off

    ldlt = snap_rational_ldlt_cert(pd_mat)
    assert all(num > 0 and den > 0 for num, den in zip(ldlt.d_diag_num, ldlt.d_diag_den, strict=True))

    # 5. Rational Cayley unitary snap: exact U^H U = I!
    ang = 0.7
    u_target = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.complex128)
    u_rat, _kr, _ki = snap_cayley_unitary(u_target, scale=200)
    assert float(np.max(np.abs(u_rat.conj().T @ u_rat - np.eye(2)))) < 1e-12

    # 6. Gram PSD snap
    g_q, zr, zi = snap_gram_psd(pd_mat.astype(np.float64), scale=10)
    z_q = (np.array(zr, dtype=np.float64) + 1j * np.array(zi, dtype=np.float64)) / 10.0
    assert float(np.max(np.abs(g_q - z_q @ z_q.conj().T))) < 1e-12

    # 7. PSLQ quadratic-field recovery for sqrt(2) and golden ratio (1 + sqrt(5)) / 2
    a2, b2, c2, m2 = snap_pslq_algebraic(math.sqrt(2.0), radicands=(1, 2, 3, 5))
    assert m2 == 2 and abs((a2 + b2 * math.sqrt(m2)) / c2 - math.sqrt(2.0)) < 1e-12
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    a5, b5, c5, m5 = snap_pslq_algebraic(phi, radicands=(1, 2, 3, 5))
    assert m5 == 5 and abs((a5 + b5 * math.sqrt(m5)) / c5 - phi) < 1e-12

    # 8. Orthogonal Ky-Fan exact integer basis
    kf = snap_kyfan_orth_cert(pd_mat.astype(np.float64), k=2, bound_num=10, bound_den=1)
    assert len(kf.vectors_real_num) == 2
    v0 = np.array(kf.vectors_real_num[0], dtype=np.int64)
    v1 = np.array(kf.vectors_real_num[1], dtype=np.int64)
    assert int(np.dot(v0, v1)) == 0

    # 9. Sylvester inertia cert on K_4 (1 pos eig, 3 neg eigs)
    ic = snap_inertia_cert(k4.astype(np.int64))
    assert ic.k_pos_lower == 1 and ic.r_neg_upper == 3

    # 10. Layer-B Mathlib4 bridge wrapper syntax check
    wrapper = generate_mathlib_bridge_wrapper("T0-1", cw, "Disproof_T0_1")
    assert "noncomputable instance instLORReal : LOR" in wrapper
    assert "import SpectralCertLib" in wrapper


def test_certify_candidate_anti_phantom_rejections(tmp_path: Path) -> None:
    """Verify Stage-1 rejects invalid hypotheses AND non-counterexamples without running Lean."""
    # Disconnected graph rejected by T0-1
    t01 = get_spec("T0-1")
    bad_w = ExactWitness(kind="graph_adj", n=6, data=np.zeros((6, 6), dtype=np.uint8))
    res_bad = certify_candidate(t01, bad_w, tmp_path / "bad_t01", run_lean=False)
    assert not res_bad.passed
    assert res_bad.stage_reached == "stage1_failed_hypothesis"

    # Complete graph K_6 is valid for T0-1 but NOT a counterexample
    k6 = np.ones((6, 6), dtype=np.uint8) - np.eye(6, dtype=np.uint8)
    ok_w = ExactWitness(kind="graph_adj", n=6, data=k6)
    res_non = certify_candidate(t01, ok_w, tmp_path / "non_t01", run_lean=False)
    assert not res_non.passed
    assert res_non.stage_reached == "stage1_failed_non_negative_margin"


@pytest.mark.parametrize("cid", [f"T0-{i}" for i in range(1, 11)])
def test_tier0_reference_witness_full_lean4_dual_file_gate(cid: str, tmp_path: Path) -> None:
    """Certify EVERY Tier-0 benchmark (T0-1..T0-10) end-to-end via Lean 4.36.0 + negative gate."""
    spec = get_spec(cid)
    ref_fn = getattr(spec, "reference_known_witness", None)
    assert callable(ref_fn), f"{cid} missing reference_known_witness()"
    witness = ref_fn()
    res = certify_candidate(spec, witness, out_dir=tmp_path / cid, run_lean=True)

    assert res.passed is True, f"{cid} failed at {res.stage_reached}: {res.notes}"
    assert res.stage_reached == "stage4_lean_verified"
    assert res.exact_result.is_counterexample is True
    assert res.pos_lean_path is not None and res.pos_lean_path.is_file()
    assert res.neg_lean_path is not None and res.neg_lean_path.is_file()
    assert res.pos_lean_path.resolve() != res.neg_lean_path.resolve()
    assert not any(ax in FORBIDDEN_AXIOMS for ax in res.pos_axioms), f"{cid} forbidden axioms: {res.pos_axioms}"
    assert set(res.pos_axioms).issubset(ALLOWED_STANDARD_AXIOMS), f"{cid} unexpected axioms: {res.pos_axioms}"
    assert res.neg_rejected is True, f"{cid} negative soundness gate was not rejected!"


def test_t07_blind_clarabel_sdp_and_lean4_certification(tmp_path: Path) -> None:
    """Solve T0-7 blindly from build_exact_model(9) via cvxpy/CLARABEL and certify in Lean 4 (ZERO hardcoded state!)."""
    cp = pytest.importorskip("cvxpy")
    t07 = get_spec("T0-7")
    assert isinstance(t07, BaseConjectureSpec)
    model = t07.build_exact_model(9)
    assert model is not None
    assert model["kind"] == "ppt_bell_alternating_sdp"
    assert int(model["d"]) == 3 and int(model["n"]) == 9
    assert "R_int" not in model and "rho" not in model, "build_exact_model must NEVER leak a hardcoded state!"

    bell_op = np.asarray(model["bell_op"], dtype=np.float64)
    rho_var = cp.Variable((9, 9), symmetric=True)
    # Build symbolic partial transpose rho^{T_B} on 3 x 3 blocks
    pt_rows = [[rho_var[3 * a : 3 * a + 3, 3 * ap : 3 * ap + 3].T for ap in range(3)] for a in range(3)]
    rho_pt = cp.bmat(pt_rows)

    prob = cp.Problem(
        cp.Maximize(cp.trace(bell_op @ rho_var)),
        [rho_var >> 0, rho_pt >> 0, cp.trace(rho_var) == 1.0],
    )
    prob.solve(solver=cp.CLARABEL)
    assert prob.status in ("optimal", "optimal_inaccurate")
    assert rho_var.value is not None
    rho_raw = 0.5 * (np.asarray(rho_var.value, dtype=np.float64) + np.asarray(rho_var.value, dtype=np.float64).T)
    assert float(np.trace(bell_op @ rho_raw)) > 1e-4
    # Project boundary SDP solution strictly inside the PPT spectrahedron interior (depolarize by 1e-6)
    pt_raw = rho_raw.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)
    min_ev = min(float(np.linalg.eigvalsh(rho_raw)[0]), float(np.linalg.eigvalsh(pt_raw)[0]))
    eps = max(1e-6, -min_ev * 9.0 + 1e-6)
    rho_sdp = (1.0 - eps) * rho_raw + (eps / 9.0) * np.eye(9, dtype=np.float64)
    rho_sdp = 0.5 * (rho_sdp + rho_sdp.T) / float(np.trace(rho_sdp))

    # Pass ONLY the raw SDP matrix (ZERO metadata / ZERO R_int!) into full 4-stage Lean 4 certification
    w_blind = ExactWitness(kind="quantum_state", n=9, data=rho_sdp, metadata={})
    res = certify_candidate(t07, w_blind, out_dir=tmp_path / "T0-7-blind", run_lean=True)
    assert res.passed is True, f"Blind SDP T0-7 Lean cert failed at {res.stage_reached}: {res.notes}"
    assert res.stage_reached == "stage4_lean_verified"
    assert res.exact_result.is_counterexample is True
    assert not any(ax in FORBIDDEN_AXIOMS for ax in res.pos_axioms)
    assert set(res.pos_axioms).issubset(ALLOWED_STANDARD_AXIOMS)
    assert res.neg_rejected is True
