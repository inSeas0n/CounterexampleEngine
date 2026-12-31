"""Standalone zero-trust & hard-negative verification tests for QIT-04 Part III K_G(5) world record."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts" / "qit04_kg5_record"
VERIFIER = REPO_ROOT / "scripts" / "qit04_kg5_record" / "verify_record_standalone.py"


def test_qit04_kg5_standalone_verifier_and_certificate_invariants() -> None:
    """Verify 65x641 B_5-invariant witness certifies exact K_G(5) >= 1.497696750267 > 1.49339."""
    assert VERIFIER.is_file(), f"Missing standalone verifier: {VERIFIER}"
    cert_path = ART_DIR / "record_certificate.json"
    assert cert_path.is_file(), f"Missing certificate: {cert_path}"

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    lb = Decimal(cert["exact_55digit_kg5_lb_12"])
    vw = Decimal(cert["werner_visibility_5d_ub"])
    assert lb >= Decimal("1.497696750267")
    assert lb > Decimal("1.49339")
    assert vw <= Decimal("0.667691908")
    assert cert["cert_mode"] == "exact_beta_certified"
    assert cert["beta_exact"] == cert["beta_primal_witness"] == cert["beta_certified_ub"] == 129704
    assert cert["primary_i16"]["certified_le_target"] is True
    assert cert["primary_i16"]["timed_out"] is False
    assert cert["primary_i16"]["best_orbit"] == -1
    assert cert["indep_i32"]["certified_le_target"] is True
    assert cert["indep_i32"]["timed_out"] is False
    assert cert["indep_i32"]["best_orbit"] == -1
    assert cert["live_inflated_target_neg_control"]["passed"] is True
    assert cert["live_inflated_target_neg_control"]["caught_val_i16"] == 129704
    assert cert["live_inflated_target_neg_control"]["caught_val_i32"] == 129704

    proc = subprocess.run(
        [sys.executable, "-B", str(VERIFIER)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Standalone verifier failed: {proc.stdout}\n{proc.stderr}"
    assert "ZERO-TRUST VERIFIER PASS" in proc.stdout
    assert "beta_primal=129704 <= beta_ub=129704" in proc.stdout
    assert "1.497696750267" in proc.stdout
    assert "0.667691908" in proc.stdout


def test_qit04_kg5_hard_negatives_reject_overclaim_and_corrupted_beta() -> None:
    """Hard negatives: overclaiming 1.49770 or shrinking beta_exact by 1 must fail exact check."""
    opt = json.loads((ART_DIR / "opt_x_y.json").read_text(encoding="utf-8"))
    m_int = json.loads((ART_DIR / "M_int.json").read_text(encoding="utf-8"))["M_int"]
    cert = json.loads((ART_DIR / "record_certificate.json").read_text(encoding="utf-8"))
    x_opt = opt["x_opt"]
    beta_exact = int(cert["beta_exact"])
    assert beta_exact == 129704

    col_sums = [sum(x_opt[i] * m_int[i][j] for i in range(len(x_opt))) for j in range(len(m_int[0]))]
    l1_witness = sum(abs(c) for c in col_sums)
    assert l1_witness == 129704
    assert not (l1_witness <= beta_exact - 1)

    d2 = int(cert["D"]) ** 2
    q_int = int(cert["Q_num_exact"])
    assert 1497696**2 * beta_exact**2 * d2 * d2 < q_int**2 * 1000000**2
    assert 149339**2 * beta_exact**2 * d2 * d2 < q_int**2 * 100000**2
    assert not (149770**2 * beta_exact**2 * d2 * d2 < q_int**2 * 100000**2)
