"""Standalone zero-trust & hard-negative verification tests for QIT-04 K_G(3) world record."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts" / "qit04_kg3_record"
VERIFIER = REPO_ROOT / "scripts" / "qit04_kg3_record" / "verify_record_standalone.py"


def test_qit04_kg3_standalone_verifier_and_certificate_invariants() -> None:
    """Verify 76x241 I_h-invariant witness certifies K_G(3) >= 1.437226923371 > 1.43670."""
    assert VERIFIER.is_file(), f"Missing standalone verifier: {VERIFIER}"
    cert_path = ART_DIR / "record_certificate.json"
    assert cert_path.is_file(), f"Missing certificate: {cert_path}"

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    lb = Decimal(cert["exact_55digit_kg3_lb_12"])
    assert lb >= Decimal("1.437226923371")
    assert lb > Decimal("1.43670")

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
    assert "beta_exact=283936" in proc.stdout
    assert "1.437226923371" in proc.stdout


def test_qit04_kg3_hard_negatives_reject_overclaim_and_corrupted_beta() -> None:
    """Hard negatives: overclaiming 1.43723 or shrinking beta_exact by 1 must fail exact check."""
    opt = json.loads((ART_DIR / "opt_x_y.json").read_text(encoding="utf-8"))
    m_int = json.loads((ART_DIR / "M_int.json").read_text(encoding="utf-8"))
    x_opt = opt["x_opt"]
    beta_exact = int(opt["beta_exact"])
    assert beta_exact == 283936

    # Hard negative 1: corrupted beta_exact = 283935 is strictly violated by witness x_opt
    col_sums = [sum(x_opt[i] * m_int[i][j] for i in range(len(x_opt))) for j in range(len(m_int[0]))]
    l1_witness = sum(abs(c) for c in col_sums)
    assert l1_witness == 283936
    assert not (l1_witness <= beta_exact - 1)

    # Hard negative 2: overclaiming 1.43723 fails the float-free squared inequality
    u2_max = 100000010673027
    v2_max = 100000010673027
    n_int = 40808046112943759316
    assert 1437226**2 * beta_exact**2 * u2_max * v2_max < n_int**2 * 1000000**2
    assert not (143723**2 * beta_exact**2 * u2_max * v2_max < n_int**2 * 100000**2)
