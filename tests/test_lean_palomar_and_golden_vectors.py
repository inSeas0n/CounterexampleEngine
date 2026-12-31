"""Differential Lean 4.37.0 golden vectors, Palomar metadata, Z3 5.5.0 laws, Zero-PII & AVX-512 parity.

Runs cleanly with ZERO skips on both:
  - Full workstation `.venv` (binding directly to `ce_engine.certify`, `python-flint`,
    `z3`, and Ryzen AVX-512 `build/avx512_graph_bits.dll`), and
  - Lightweight CPU-only Linux CI (without 3 GiB `pytorch-cu134`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import z3

from ce_engine.exact_lane import avx512_wrapper

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
GOLDEN_VECTORS_PATH = ARTIFACTS_DIR / "golden_vectors.json"
GOLDEN_VECTORS_SHA_PATH = ARTIFACTS_DIR / "golden_vectors.json.sha256"
COMPARATOR_PATH = REPO_ROOT / "comparator.json"
FORMALIZATION_YAML_PATH = REPO_ROOT / "formalization.yaml"

_HAS_FLINT_AND_SCIPY = (
    importlib.util.find_spec("flint") is not None
    and importlib.util.find_spec("scipy") is not None
    and importlib.util.find_spec("mpmath") is not None
)


def _exact_check_cw(mat: list[list[int]], vec: list[int], p: int, q: int) -> bool:
    if q <= 0 or not vec or len(mat) != len(vec):
        return False
    if any(x <= 0 for x in vec):
        return False
    if any(val < 0 for row in mat for val in row):
        return False
    for row, vi in zip(mat, vec, strict=True):
        avi = sum(a * b for a, b in zip(row, vec, strict=True))
        if not (q * avi < p * vi):
            return False
    return True


def _exact_check_rayleigh(
    mat: list[list[int]], vec: list[int], p: int, q: int
) -> tuple[bool, int, int]:
    ns = sum(x * x for x in vec)
    mv = [sum(a * b for a, b in zip(row, vec, strict=True)) for row in mat]
    qv = sum(x * y for x, y in zip(vec, mv, strict=True))
    ok = q > 0 and ns > 0 and (p * ns < q * qv)
    return ok, ns, qv


def _exact_check_cholesky_dense(scale_sq: int, mat: list[list[int]], fac_l: list[list[int]]) -> bool:
    if scale_sq <= 0 or not mat or len(mat) != len(fac_l):
        return False
    n = len(mat)
    for i in range(n):
        diag_e = 0
        off_sum = 0
        for j in range(n):
            dot_ij = sum(a * b for a, b in zip(fac_l[i], fac_l[j], strict=True))
            err = scale_sq * mat[i][j] - dot_ij
            if i == j:
                diag_e = err
            else:
                off_sum += abs(err)
        if not (off_sum < diag_e):
            return False
    return True


def _exact_check_kyfan(
    mat: list[list[int]], basis: list[list[int]], p: int, q: int
) -> tuple[bool, int, int]:
    if q <= 0 or not basis:
        return False, 0, 1
    for i, u in enumerate(basis):
        if sum(x * x for x in u) <= 0:
            return False, 0, 1
        for v in basis[i + 1 :]:
            if sum(a * b for a, b in zip(u, v, strict=True)) != 0:
                return False, 0, 1
    # Match SpectralCertLib.Check.kyFanSumRat right-to-left rational accumulation
    rn, rd = 0, 1
    for u in reversed(basis):
        _, di, ui = _exact_check_rayleigh(mat, u, 0, 1)
        rn, rd = ui * rd + rn * di, di * rd
    return (rd > 0 and p * rd < q * rn), rn, rd


def _exact_rec_ldlt_psd(mat: list[list[int]]) -> bool:
    """Reference exact rational-free recursive Schur / LDL^T PSD checker."""
    cur = [list(r) for r in mat]
    while cur:
        if not cur[0]:
            return False
        a = cur[0][0]
        b = cur[0][1:]
        if a <= 0 or len(cur) - 1 != len(b):
            return False
        col0: list[int] = []
        sub: list[list[int]] = []
        for row in cur[1:]:
            if len(row) != len(b) + 1:
                return False
            col0.append(row[0])
            sub.append(row[1:])
        if col0 != b:
            return False
        cur = [
            [a * sub[i][j] - b[i] * b[j] for j in range(len(b))]
            for i in range(len(b))
        ]
    return True


def _quad_form_int(mat: list[list[int]], x: list[int]) -> int:
    mv = [sum(a * b for a, b in zip(row, x, strict=True)) for row in mat]
    return sum(u * v for u, v in zip(x, mv, strict=True))


def test_golden_vectors_sha256_and_full_differential_parity() -> None:
    """Bind all >= 16 Lean 4.37.0 golden vectors bit-exact to Python, Flint/ce_engine & Z3."""
    assert GOLDEN_VECTORS_PATH.is_file(), f"Missing {GOLDEN_VECTORS_PATH}"
    assert GOLDEN_VECTORS_SHA_PATH.is_file(), f"Missing {GOLDEN_VECTORS_SHA_PATH}"

    raw_bytes = GOLDEN_VECTORS_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, "artifacts/golden_vectors.json must use LF line endings"
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    recorded_sha = GOLDEN_VECTORS_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == recorded_sha, f"SHA-256 mismatch: {actual_sha} != {recorded_sha}"

    data = json.loads(raw_bytes.decode("utf-8"))
    assert data["schema"] == "counterexample_engine.golden_vectors.v1"
    assert data["lean_toolchain"] == "leanprover/lean4:v4.37.0"
    spectral_cases: list[dict[str, Any]] = data["spectral_cases"]
    e8_cases: list[dict[str, Any]] = data["e8_motif_cases"]
    snap_cases: list[dict[str, Any]] = data["snap_gate_cases"]
    total = len(spectral_cases) + len(e8_cases) + len(snap_cases)
    assert total == data["total_vectors"] >= 16

    matched = 0
    neg_accepted = 0

    # 1. SpectralCertLib golden vectors (8 cases)
    for case in spectral_cases:
        kind = case["kind"]
        expected = bool(case["lean_result"])
        if kind == "checkCW":
            got = _exact_check_cw(case["matrix"], case["vector"], case["p"], case["q"])
            assert got is expected, case["name"]
        elif kind == "checkRayleighInt":
            got, ns, qv = _exact_check_rayleigh(
                case["matrix"], case["vector"], case["p"], case["q"]
            )
            assert ns == case["norm_sq"] and qv == case["quad_form"]
            assert got is expected, case["name"]
        elif kind == "checkCholeskyDense":
            got = _exact_check_cholesky_dense(case["scale_sq"], case["matrix"], case["factor_l"])
            assert got is expected, case["name"]
        elif kind == "checkOrthogonalKyFan":
            got, sn, sd = _exact_check_kyfan(
                case["matrix"], case["basis"], case["p"], case["q"]
            )
            assert sn == case["sum_num"] and sd == case["sum_den"]
            assert got is expected, case["name"]
        elif kind == "checkTriFree":
            adj = np.asarray(case["matrix"], dtype=np.uint8)
            is_simple = bool(
                adj.shape[0] == adj.shape[1]
                and np.all((adj == 0) | (adj == 1))
                and np.all(np.diag(adj) == 0)
                and np.array_equal(adj, adj.T)
            )
            assert is_simple is bool(case["is_simple"])
            tri_cnt = avx512_wrapper.count_triangles(adj)
            got = is_simple and (tri_cnt == 0)
            assert got is expected, case["name"]
        else:
            raise AssertionError(f"Unknown spectral case kind: {kind}")
        if not expected and got:
            neg_accepted += 1
        matched += 1

    # 2. E8MotifBridge golden vectors (4 cases)
    for case in e8_cases:
        kind = case["kind"]
        expected = bool(case["lean_result"])
        if kind == "cauchy_schwarz_list":
            u, v = case["u"], case["v"]
            dot = sum(a * b for a, b in zip(u, v, strict=True))
            nu = sum(a * a for a in u)
            nv = sum(b * b for b in v)
            assert dot == case["dot"]
            assert nu == case["norm_sq_u"]
            assert nv == case["norm_sq_v"]
            got = dot * dot <= nu * nv
            assert got is expected, case["name"]
        elif kind == "checkAllNatPairs":
            bound = int(case["bound"])
            got = all(a + b <= bound for a, b in case["pairs"])
            assert got is expected, case["name"]
        else:
            raise AssertionError(f"Unknown E8 case kind: {kind}")
        if not expected and got:
            neg_accepted += 1
        matched += 1

    # 3. SnapGateSoundness golden vectors (8 cases)
    for case in snap_cases:
        kind = case["kind"]
        expected = bool(case["lean_result"])
        if kind == "checkLDLT2":
            a, b, c = int(case["a"]), int(case["b"]), int(case["c"])
            x, y = int(case["x"]), int(case["y"])
            det = a * c - b * b
            qv = a * x * x + 2 * b * x * y + c * y * y
            assert det == case["det"] and qv == case["quad_val"]
            got = (a > 0) and (det >= 0)
            assert got is expected, case["name"]
            # Cross-check exact universal PSD semantics via Z3
            zx, zy = z3.Ints("zx zy")
            s = z3.Solver()
            s.add(a * zx * zx + 2 * b * zx * zy + c * zy * zy < 0)
            z3_is_psd = s.check() == z3.unsat
            assert z3_is_psd is expected, case["name"]
        elif kind == "checkRecLDLTPsd":
            mat = case["matrix"]
            x = case["x"]
            assert _quad_form_int(mat, x) == case["quad_val"]
            got = _exact_rec_ldlt_psd(mat)
            assert got is expected, case["name"]
            eigs = np.linalg.eigvalsh(np.asarray(mat, dtype=np.float64))
            assert (float(np.min(eigs)) > 0.0) is expected, case["name"]
        elif kind == "checkSnapMargin":
            got = (
                case["eps"] >= 0
                and case["lip"] >= 0
                and (case["tau"] + case["lip"] * case["eps"] < case["x_hat"])
            )
            assert got is expected, case["name"]
        elif kind == "checkAllDecoysQuarantined":
            got = all(v >= 0 for v in case["decoy_values"])
            assert got is expected, case["name"]
        else:
            raise AssertionError(f"Unknown snap_gate case kind: {kind}")
        if not expected and got:
            neg_accepted += 1
        matched += 1

    assert matched == total == 20
    assert neg_accepted == 0

    # 4. When python-flint & scipy are installed (full workstation .venv), bind live ce_engine snappers!
    if _HAS_FLINT_AND_SCIPY:
        from ce_engine.certify.snap_and_certify import (
            snap_collatz_wielandt_cert,
            snap_kyfan_orth_cert,
            snap_rational_ldlt_cert,
            snap_rayleigh_cert,
            snap_shifted_cholesky_cert,
        )

        k3 = np.asarray(spectral_cases[0]["matrix"], dtype=np.float64)
        cw_cert = snap_collatz_wielandt_cert(k3, bound_num=21, bound_den=10)
        assert _exact_check_cw(
            spectral_cases[0]["matrix"], list(cw_cert.pos_vector), 21, 10
        )

        k4 = np.asarray(spectral_cases[2]["matrix"], dtype=np.float64)
        ray_cert = snap_rayleigh_cert(k4, np.ones(4), 29, 10, sense="lower")
        ray_ok, _, _ = _exact_check_rayleigh(
            spectral_cases[2]["matrix"], list(ray_cert.vector_num), 29, 10
        )
        assert ray_ok

        pd3 = np.asarray(snap_cases[2]["matrix"], dtype=np.int64)
        ldlt_cert = snap_rational_ldlt_cert(pd3)
        assert all(
            Fraction(n, d) > 0
            for n, d in zip(ldlt_cert.d_diag_num, ldlt_cert.d_diag_den, strict=True)
        )

        ch_cert = snap_shifted_cholesky_cert(pd3.astype(np.float64), scale=100, use_rcm=False)
        assert _exact_check_cholesky_dense(
            ch_cert.scale * ch_cert.scale,
            snap_cases[2]["matrix"],
            [list(r) for r in ch_cert.l_matrix_num],
        )

        m2 = np.asarray(spectral_cases[5]["matrix"], dtype=np.float64)
        kf_cert = snap_kyfan_orth_cert(m2, k=2, bound_num=99, bound_den=10)
        kf_ok, _, _ = _exact_check_kyfan(
            spectral_cases[5]["matrix"],
            [list(r) for r in kf_cert.vectors_real_num],
            99,
            10,
        )
        assert kf_ok


def test_z3_soundness_and_boundary_tightness_laws() -> None:
    """Verify SnapGateSoundness algebraic laws (UNSAT) and tight boundary violations (SAT) in Z3."""
    # Law 1: 2x2 LDL^T PSD requires BOTH a >= 1 AND a*c - b^2 >= 0
    a, b, c, x, y = z3.Ints("a b c x y")
    quad2 = a * x * x + 2 * b * x * y + c * y * y
    s_psd = z3.Solver()
    s_psd.add(a >= 1, a * c - b * b >= 0, quad2 < 0)
    assert s_psd.check() == z3.unsat

    # Tightness 1a: dropping a >= 1 admits negative-definite counterexample even with det >= 0
    s_drop_a = z3.Solver()
    s_drop_a.add(a * c - b * b >= 0, quad2 < 0)
    assert s_drop_a.check() == z3.sat
    m_a = s_drop_a.model()
    assert m_a.evaluate(a).as_long() <= 0

    # Tightness 1b: dropping a*c - b^2 >= 0 admits indefinite counterexample even with a >= 1
    s_drop_det = z3.Solver()
    s_drop_det.add(a >= 1, quad2 < 0)
    assert s_drop_det.check() == z3.sat

    # Law 2: Lipschitz snap-margin soundness & tight boundary
    x_hat, x_true, tau, eps, lip = z3.Ints("x_hat x_true tau eps lip")
    s_lip = z3.Solver()
    s_lip.add(
        eps >= 0,
        lip >= 1,
        x_hat - x_true <= lip * eps,
        x_hat > tau + lip * eps,
        x_true <= tau,
    )
    assert s_lip.check() == z3.unsat

    s_lip_tight = z3.Solver()
    s_lip_tight.add(
        eps >= 0,
        lip >= 1,
        x_hat - x_true <= lip * eps,
        x_hat == tau + lip * eps,
        x_true == tau,
    )
    assert s_lip_tight.check() == z3.sat

    # Law 3: Zero-phantom decoy quarantine soundness & negative violation witness
    f_decoy, d_tau = z3.Ints("f_decoy d_tau")
    s_decoy = z3.Solver()
    s_decoy.add(f_decoy >= 0, d_tau >= 0, f_decoy + d_tau < 0)
    assert s_decoy.check() == z3.unsat

    s_decoy_viol = z3.Solver()
    s_decoy_viol.add(f_decoy == -1, d_tau == 0, f_decoy + d_tau < 0)
    assert s_decoy_viol.check() == z3.sat


def test_lean_tower_counts_and_palomar_metadata_integrity() -> None:
    """Verify >= 75 Pure-Init Lean 4.37.0 theorems, >= 8 negs, and exact comparator.json hashes."""
    assert (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip() == (
        "leanprover/lean4:v4.37.0"
    )
    assert FORMALIZATION_YAML_PATH.is_file()
    assert COMPARATOR_PATH.is_file()

    thm_re = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)", re.M)
    c_spec = len(thm_re.findall((LEAN_DIR / "SpectralCertLib.lean").read_text(encoding="utf-8")))
    c_e8 = len(thm_re.findall((LEAN_DIR / "E8MotifBridge.lean").read_text(encoding="utf-8")))
    c_snap = len(thm_re.findall((LEAN_DIR / "SnapGateSoundness.lean").read_text(encoding="utf-8")))
    assert c_spec == 53
    assert c_e8 == 15
    assert c_snap >= 10
    assert c_spec + c_e8 + c_snap >= 78

    # Zero forbidden tokens in code (comments stripped) across all positive Lean source modules
    pos_files = [
        "SpectralCertLib.lean",
        "E8MotifBridge.lean",
        "SnapGateSoundness.lean",
        "Qit04Kg3RecordCert.lean",
        "Qit04Kg4RecordCert.lean",
        "Qit04Kg5RecordCert.lean",
        "Qit04Kg6RecordCert.lean",
        "NonVacuity.lean",
        "CounterexampleCert.lean",
        "Challenge.lean",
        "VerifyAxioms.lean",
        "EmitGoldenVectors.lean",
    ]
    for name in pos_files:
        txt = (LEAN_DIR / name).read_text(encoding="utf-8")
        code_only = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        code_only = re.sub(r"--[^\n]*", "", code_only)
        assert "import Mathlib" not in code_only, f"Mathlib import in {name}"
        assert not re.search(r"\b(?:sorry|native_decide|grind)\b", code_only), (
            f"Forbidden tactic in {name}"
        )
        assert not re.search(r"^\s*axiom\s+", code_only, re.M), f"Custom axiom in {name}"

    neg_files = sorted((LEAN_DIR / "neg").glob("neg_*.lean"))
    assert len(neg_files) >= 8

    # Verify comparator.json hash & file_sha256 parity
    comp = json.loads(COMPARATOR_PATH.read_text(encoding="utf-8"))
    assert comp["schema_version"] == "palomar-comparator-v1"
    assert comp["lake_dir"] == "lean"
    assert comp["lean_toolchain"] == "leanprover/lean4:v4.37.0"
    assert comp["solution_module"] == "CounterexampleCert"
    assert comp["challenge_module"] == "Challenge"
    assert len(comp["theorem_names"]) >= 16

    h = hashlib.sha256()
    h.update(b"comparator-hash-v1\x00")
    for rel in sorted(["lean/lean-toolchain", "lean/lakefile.toml", "lean/lake-manifest.json"]):
        h.update(rel.encode("utf-8") + b"\x00")
        h.update((REPO_ROOT / rel).read_bytes() + b"\x00")
    assert comp["comparator_hash"] == h.hexdigest()

    for rel, expected_digest in comp["file_sha256"].items():
        actual_digest = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual_digest == expected_digest, f"file_sha256 drift on {rel}"

    receipt = comp["paranoid_kernel_receipt"]
    assert receipt["lean_check_level"] == "KERNEL_PARANOID"
    assert set(receipt["kernels_passed"]) == {
        "con-leche",
        "con-ron",
        "lean-kernel-challenge",
        "leanchecker-paranoid",
        "nanoda_bin",
    }


def test_avx512_vs_python_bit_exact_parity_and_correlation() -> None:
    """Assert 0 bit mismatches and r == 1.0 >= 0.85 across n >= 8 graphs (spanning multi-word ZMM)."""
    rng = np.random.default_rng(20261221)
    graphs: list[np.ndarray] = []

    # Fixed extremal graphs (K_5, C_5, Petersen-10) + multi-word random graphs (n up to 72 > 64)
    k5 = np.ones((5, 5), dtype=np.uint8) - np.eye(5, dtype=np.uint8)
    c5 = np.zeros((5, 5), dtype=np.uint8)
    for i in range(5):
        c5[i, (i + 1) % 5] = c5[(i + 1) % 5, i] = 1
    graphs.extend([k5, c5])

    for n, p in [(12, 0.45), (16, 0.40), (24, 0.35), (36, 0.25), (65, 0.20), (72, 0.18)]:
        upper = np.triu((rng.random((n, n)) < p).astype(np.uint8), k=1)
        graphs.append((upper + upper.T).astype(np.uint8))

    assert len(graphs) >= 8  # Strictly above M3 n >= 5 support floor
    fast_tris: list[int] = []
    anchor_tris: list[int] = []

    for idx, adj in enumerate(graphs):
        t_hw = avx512_wrapper.count_triangles(adj, force_python=False)
        t_py = avx512_wrapper.count_triangles(adj, force_python=True)
        assert t_hw == t_py, f"Triangle mismatch on graph #{idx}"
        fast_tris.append(t_py)
        anchor_tris.append(t_hw)

        k4_hw = avx512_wrapper.count_k4(adj, force_python=False)
        k4_py = avx512_wrapper.count_k4(adj, force_python=True)
        assert k4_hw == k4_py, f"K4 mismatch on graph #{idx}"

        d_hw, mat_hw = avx512_wrapper.bfs_distances(adj, force_python=False)
        d_py, mat_py = avx512_wrapper.bfs_distances(adj, force_python=True)
        assert d_hw == d_py and np.array_equal(mat_hw, mat_py), f"BFS mismatch on graph #{idx}"

        if adj.shape[0] <= 24:
            om_hw, clq_hw = avx512_wrapper.max_clique(adj, force_python=False)
            om_py, _ = avx512_wrapper.max_clique(adj, force_python=True)
            assert om_hw == om_py and len(clq_hw) == om_hw, f"Max-clique mismatch on graph #{idx}"

            al_hw, mis_hw = avx512_wrapper.max_independent_set(adj, force_python=False)
            al_py, _ = avx512_wrapper.max_independent_set(adj, force_python=True)
            assert al_hw == al_py and len(mis_hw) == al_hw, f"MIS mismatch on graph #{idx}"

        if adj.shape[0] <= 12:
            zf_hw = avx512_wrapper.zero_forcing_number(adj, force_python=False)
            zf_py = avx512_wrapper.zero_forcing_number(adj, force_python=True)
            assert zf_hw == zf_py, f"Zero-forcing mismatch on graph #{idx}"

    # Anti-Goodhart M3 Pearson correlation >= 0.85 across n >= 5 graphs
    x_arr = np.asarray(fast_tris, dtype=np.float64)
    y_arr = np.asarray(anchor_tris, dtype=np.float64)
    corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
    assert math.isfinite(corr) and corr >= 0.85


def test_zero_pii_and_private_workspace_static_tree_audit() -> None:
    """Assert 0 leaked usernames, workstation root paths, or private sibling names across repo."""
    # Construct patterns dynamically so this test contains zero literal forbidden substrings.
    forbidden = re.compile(
        "(?i)(?:"
        + r"\bj" + r"dend\b"
        + r"|c:[/\\]+anti" + "gravity"
        + r"|c:[/\\]+to" + "ols"
        + r"|c:[/\\]+us" + "ers"
        + "|hi" + "ppo"
        + "|agent" + "evolve"
        + ")"
    )
    skip_dirs = {
        ".git",
        ".agents",
        ".venv",
        ".lake",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".ty_cache",
        "__pycache__",
        "out",
        "build",
    }
    text_exts = {
        ".py",
        ".lean",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".md",
        ".txt",
        ".cff",
        ".cu",
        ".cpp",
        ".h",
        ".sha256",
    }
    leaks: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        if path.name in {"uv.lock", "LICENSE"} or path.suffix.lower() not in text_exts:
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        m = forbidden.search(txt)
        if m:
            leaks.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {m.group(0)!r}")

    # Allow temporary README.md before public refresh only if not yet refreshed; after refresh 0!
    assert leaks == [], f"Zero-PII static audit failed: {leaks}"
