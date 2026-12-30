"""Diffo C3/A differential parity & planted-mutant controls binding Lean 4.37.0 models to Python references.

Strictly CPU-only (`0 B` GPU), zero external network calls, zero private paths.
Verifies end-to-end accept cases, reject cases, and planted-mutant drift controls between:
  1. Pure-Init Lean 4.37.0 `SpectralCertLib.Check` golden vectors (`artifacts/golden_vectors.json`),
  2. Pure-Init Lean 4.37.0 `Qit04Kg{3,4,6}RecordCert.lean` formal witness constants, and
  3. Independent executable Python reference checkers & standalone outward-Decimal verifiers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
GOLDEN_VECTORS_PATH = REPO_ROOT / "artifacts" / "golden_vectors.json"


def _reference_dot(xs: list[int], ys: list[int]) -> int:
    return sum(a * b for a, b in zip(xs, ys, strict=False))


def _reference_norm_sq(xs: list[int]) -> int:
    return _reference_dot(xs, xs)


def _reference_mat_vec(mat: list[list[int]], vec: list[int]) -> list[int]:
    return [_reference_dot(row, vec) for row in mat]


def _reference_check_cw(mat: list[list[int]], vec: list[int], p: int, q: int) -> bool:
    if q <= 0 or not vec or len(mat) != len(vec):
        return False
    if any(x <= 0 for x in vec) or any(v < 0 for row in mat for v in row):
        return False
    av = _reference_mat_vec(mat, vec)
    return all(q * avi < p * vi for avi, vi in zip(av, vec, strict=True))


def _reference_check_rayleigh(
    mat: list[list[int]], vec: list[int], p: int, q: int
) -> tuple[bool, int, int]:
    ns = _reference_norm_sq(vec)
    qv = _reference_dot(vec, _reference_mat_vec(mat, vec))
    ok = q > 0 and ns > 0 and (p * ns < q * qv)
    return ok, ns, qv


def _reference_check_cholesky_dense(
    scale_sq: int, mat: list[list[int]], fac_l: list[list[int]]
) -> bool:
    if scale_sq <= 0 or not mat or len(mat) != len(fac_l):
        return False
    n = len(mat)
    for i in range(n):
        diag_e = 0
        off_sum = 0
        for j in range(n):
            err = scale_sq * mat[i][j] - _reference_dot(fac_l[i], fac_l[j])
            if i == j:
                diag_e = err
            else:
                off_sum += abs(err)
        if not (off_sum < diag_e):
            return False
    return True


def _load_golden_vectors() -> dict[str, Any]:
    assert GOLDEN_VECTORS_PATH.is_file(), "Missing artifacts/golden_vectors.json"
    return json.loads(GOLDEN_VECTORS_PATH.read_text(encoding="utf-8"))


def test_diffo_lean_spectral_golden_accept_and_reject_parity() -> None:
    """Accept & reject golden vectors emitted by Lean 4.37.0 MUST match Python reference checkers."""
    payload = _load_golden_vectors()
    spectral_cases = payload["spectral_cases"]
    accept_count = 0
    reject_count = 0

    for case in spectral_cases:
        kind = case["kind"]
        lean_out = bool(case["lean_result"])
        if kind == "checkCW":
            ref_out = _reference_check_cw(case["matrix"], case["vector"], case["p"], case["q"])
        elif kind == "checkRayleighInt":
            ref_out, ns, qv = _reference_check_rayleigh(
                case["matrix"], case["vector"], case["p"], case["q"]
            )
            assert ns == case["norm_sq"]
            assert qv == case["quad_form"]
        elif kind == "checkCholeskyDense":
            ref_out = _reference_check_cholesky_dense(
                case["scale_sq"], case["matrix"], case["factor_l"]
            )
        else:
            continue

        assert ref_out is lean_out, f"Parity mismatch on {case['name']}: ref={ref_out} lean={lean_out}"
        if lean_out:
            accept_count += 1
        else:
            reject_count += 1

    assert accept_count >= 3, "Expected at least 3 passing spectral accept vectors"
    assert reject_count >= 2, "Expected at least 2 failing spectral reject vectors"


def test_diffo_lean_qit04_formal_constants_match_artifacts() -> None:
    """Formal Lean 4.37.0 QIT-04 witness constants MUST match archived JSON witness artifacts."""
    specs = [
        ("Qit04Kg3RecordCert.lean", "artifacts/qit04_kg3_record/record_certificate.json", 283936),
        ("Qit04Kg4RecordCert.lean", "artifacts/qit04_kg4_record/record_certificate.json", 167916),
        ("Qit04Kg6RecordCert.lean", "artifacts/qit04_kg6_record/record_certificate.json", 68862),
    ]
    for lean_name, art_rel, expected_beta in specs:
        lean_text = (LEAN_DIR / lean_name).read_text(encoding="utf-8")
        m_beta = re.search(r"def\s+betaExact\s*:\s*(?:Nat|Int)\s*:=\s*(\d+)", lean_text)
        assert m_beta is not None, f"Missing betaExact in {lean_name}"
        lean_val = int(m_beta.group(1))

        art_path = REPO_ROOT / art_rel
        assert art_path.is_file(), f"Missing witness artifact {art_rel}"
        art = json.loads(art_path.read_text(encoding="utf-8"))
        ref_beta = int(art.get("beta_exact", art.get("beta_cl", -1)))

        assert lean_val == ref_beta == expected_beta, (
            f"QIT-04 parity mismatch in {lean_name}: lean={lean_val}, ref={ref_beta}"
        )


def test_diffo_planted_mutant_negative_control_must_fail() -> None:
    """Planted-mutant negative control: corrupting Perron/Rayleigh/Cholesky inputs MUST trigger drift_detected."""
    payload = _load_golden_vectors()
    cw_pass = next(c for c in payload["spectral_cases"] if c["name"] == "cw_k3_pass")
    ray_pass = next(c for c in payload["spectral_cases"] if c["name"] == "rayleigh_k4_pass")
    chol_pass = next(c for c in payload["spectral_cases"] if c["name"] == "cholesky_m2_pass")

    # Mutant 1: lower Perron bound numerator below spectral radius (21 -> 20) -> must_fail
    mutant_cw_ok = _reference_check_cw(cw_pass["matrix"], cw_pass["vector"], cw_pass["p"] - 1, cw_pass["q"])
    drift_detected_cw = mutant_cw_ok != bool(cw_pass["lean_result"])
    assert mutant_cw_ok is False and drift_detected_cw is True

    # Mutant 2: inflate Rayleigh threshold past exact quotient (29 -> 30) -> must_fail
    mutant_ray_ok, _, _ = _reference_check_rayleigh(
        ray_pass["matrix"], ray_pass["vector"], ray_pass["p"] + 1, ray_pass["q"]
    )
    drift_detected_ray = mutant_ray_ok != bool(ray_pass["lean_result"])
    assert mutant_ray_ok is False and drift_detected_ray is True

    # Mutant 3: perturb Cholesky diagonal entry so E loses diagonal dominance -> must_fail
    bad_l = [list(row) for row in chol_pass["factor_l"]]
    bad_l[0][0] += 10
    mutant_chol_ok = _reference_check_cholesky_dense(
        chol_pass["scale_sq"], chol_pass["matrix"], bad_l
    )
    drift_detected_chol = mutant_chol_ok != bool(chol_pass["lean_result"])
    assert mutant_chol_ok is False and drift_detected_chol is True
