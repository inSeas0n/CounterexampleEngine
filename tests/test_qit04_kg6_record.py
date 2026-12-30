"""Standalone zero-trust & hard-negative verification tests for QIT-04 Part V K_G(6..9) > 3/2 world record."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts" / "qit04_kg6_record"
VERIFIER = REPO_ROOT / "scripts" / "qit04_kg6_record" / "verify_record_standalone.py"


def test_qit04_kg6_standalone_verifier_and_certificate_invariants() -> None:
    """Verify 63x468 Aut(E_6)/{+-I}-invariant witness certifies K_G(6..9) >= 1.501075710016 > 3/2 > 1.49339."""
    assert VERIFIER.is_file(), f"Missing standalone verifier: {VERIFIER}"
    cert_path = ART_DIR / "record_certificate.json"
    assert cert_path.is_file(), f"Missing certificate: {cert_path}"

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    lb = Decimal(cert["exact_55digit_kg6_lb_12"])
    vw = Decimal(cert["werner_visibility_6d_ub"])
    assert lb >= Decimal("1.501075710016")
    assert lb > Decimal("1.50000")
    assert lb > Decimal("1.49339")
    assert vw <= Decimal("0.666188916")
    assert vw < Decimal("0.666666667")
    assert cert["strictly_exceeds_3_2"] is True
    assert cert["primary_i16"]["exact_certified"] is True
    assert cert["indep_i32"]["exact_certified"] is True
    assert cert["primary_i16"]["beta_exact"] == cert["indep_i32"]["beta_exact"] == 68862
    assert cert["primary_i16"]["nodes"] == 357853307
    assert cert["indep_i32"]["nodes"] == 358664414
    assert cert["inflated_target_neg_control"]["bnb_caught_witness"] is True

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
    assert "beta_exact=68862" in proc.stdout
    assert "1.501075710016" in proc.stdout
    assert "0.666188916" in proc.stdout


def test_qit04_kg6_hard_negatives_reject_overclaim_and_corrupted_beta() -> None:
    """Hard negatives: overclaiming 1.50108 or shrinking beta_exact by 1 must fail exact check."""
    opt = json.loads((ART_DIR / "opt_x_y.json").read_text(encoding="utf-8"))
    m_int = json.loads((ART_DIR / "M_int.json").read_text(encoding="utf-8"))
    x_opt = opt["x_opt"]
    beta_exact = int(opt["beta_exact"])
    assert beta_exact == 68862

    col_sums = [sum(x_opt[i] * m_int[i][j] for i in range(len(x_opt))) for j in range(len(m_int[0]))]
    l1_witness = sum(abs(c) for c in col_sums)
    assert l1_witness == 68862
    assert not (l1_witness <= beta_exact - 1)

    u2_max = 100000010673027
    v2_max = 100000017741970
    n_int = 10336707613405818048
    assert 3**2 * beta_exact**2 * u2_max * v2_max < n_int**2 * 2**2
    assert 1501075**2 * beta_exact**2 * u2_max * v2_max < n_int**2 * 1000000**2
    assert not (150108**2 * beta_exact**2 * u2_max * v2_max < n_int**2 * 100000**2)
