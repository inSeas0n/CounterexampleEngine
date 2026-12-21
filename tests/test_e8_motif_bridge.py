"""Tests for the CounterexampleEngine E8 Proof-Canon Motif Bridge & Lean kernel gate."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ce_engine.certify.e8_motif_bridge import (
    BRIDGE_THEOREMS,
    default_ce_lean_dir,
    default_e8_catalog_path,
    load_e8_motif_catalog,
    lookup_reusable_motifs,
    verify_e8_motif_bridge_lean,
)


def test_e8_motif_bridge_lean_positive_and_negative_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """E8MotifBridge.lean passes strictly from any CWD (0 Classical.choice, 0 sorryAx) and Neg fails closed."""
    monkeypatch.chdir(tmp_path)
    res = verify_e8_motif_bridge_lean(default_ce_lean_dir())
    assert res.positive_passed is True, res
    assert res.negative_rejected is True, res
    assert res.passed is True
    assert res.forbidden_axioms_found == ()
    assert len(res.theorems_checked) == len(BRIDGE_THEOREMS)
    assert "E8MotifBridge.cauchy_schwarz_list" in res.observed_axioms


def test_spectral_cert_lib_untouched_and_negative_control_still_fails(tmp_path: Path) -> None:
    """SpectralCertLib.lean remains green and SpectralCertLib_Neg.lean still fails closed."""
    lean_exe = shutil.which("lean")
    assert lean_exe is not None
    ldir = default_ce_lean_dir()
    env = dict(os.environ)
    env["ELAN_NO_UPDATE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    olean = tmp_path / "SpectralCertLib.olean"

    pos = subprocess.run(
        [lean_exe, "-o", str(olean), str(ldir / "SpectralCertLib.lean")],
        capture_output=True,
        text=True,
        env=env,
        timeout=45.0,
    )
    assert pos.returncode == 0, pos.stderr

    env["LEAN_PATH"] = str(tmp_path)
    neg = subprocess.run(
        [lean_exe, str(ldir / "SpectralCertLib_Neg.lean")],
        capture_output=True,
        text=True,
        env=env,
        timeout=45.0,
    )
    assert neg.returncode != 0


def test_live_catalog_load_and_symbol_lookup(tmp_path: Path) -> None:
    """Sanitized e8_motif_catalog.json loads cleanly and resolves CE shared symbols."""
    cat_path = default_e8_catalog_path()
    if not cat_path.is_file():
        synthetic = {
            "schema_version": "e8_proof_canon_flywheel_v1",
            "proposal_only": True,
            "auto_mutated_files": 0,
            "gpu_vram_mib": 0,
            "clean_taint_leaks": 0,
            "taint_contained": True,
            "motifs_admitted": [
                {
                    "pre_stem": stem,
                    "critic_verdict": "PASS",
                    "critic_receipt_sha256": "b" * 64,
                    "clean_proof_support": 9,
                    "mdl_gain_chars": 512.0,
                    "repos": ["CounterexampleEngine"],
                }
                for stem in ("normsql", "qf", "diagprod", "int_sq_nonneg", "cauchy_schwarz_list")
            ],
        }
        cat_path = tmp_path / "e8_motif_catalog.json"
        cat_path.write_text(json.dumps(synthetic), encoding="utf-8")
    cat = load_e8_motif_catalog(cat_path)
    hits = lookup_reusable_motifs(
        ["normSqL", "qf", "diagProd", "int_sq_nonneg", "cauchy_schwarz_list"], cat
    )
    assert len(hits) == 5
    by_sym = {h["symbol"]: h for h in hits}
    assert by_sym["normSqL"]["bridge_theorem"] == "E8MotifBridge.normSqL_nonneg"
    assert by_sym["qf"]["in_live_catalog"] is True
    assert by_sym["diagProd"]["in_live_catalog"] is True
    assert by_sym["cauchy_schwarz_list"]["bridge_theorem"] == "E8MotifBridge.cauchy_schwarz_list"


def test_catalog_rejects_taint_critic_fail_and_path_leak(tmp_path: Path) -> None:
    """Synthetic tainted, non-PASS critic, or host-path-leaking catalogs fail closed."""
    valid_base = {
        "schema_version": "e8_proof_canon_flywheel_v1",
        "proposal_only": True,
        "auto_mutated_files": 0,
        "gpu_vram_mib": 0,
        "clean_taint_leaks": 0,
        "taint_contained": True,
        "motifs_admitted": [
            {
                "pre_stem": "normSqL",
                "critic_verdict": "PASS",
                "critic_receipt_sha256": "a" * 64,
                "clean_proof_support": 9,
                "mdl_gain_chars": 1070.0,
                "repos": ["Cone-RaBitQ", "grassmannian-records"],
            }
        ],
    }
    good = tmp_path / "good.json"
    good.write_text(json.dumps(valid_base), encoding="utf-8")
    assert load_e8_motif_catalog(good)["clean_taint_leaks"] == 0

    tainted = dict(valid_base, clean_taint_leaks=1, taint_contained=False)
    p_taint = tmp_path / "tainted.json"
    p_taint.write_text(json.dumps(tainted), encoding="utf-8")
    with pytest.raises(ValueError, match="taint"):
        load_e8_motif_catalog(p_taint)

    bad_critic = dict(
        valid_base,
        motifs_admitted=[
            {"pre_stem": "normSqL", "critic_verdict": "FAIL", "critic_receipt_sha256": "a" * 64}
        ],
    )
    p_critic = tmp_path / "bad_critic.json"
    p_critic.write_text(json.dumps(bad_critic), encoding="utf-8")
    with pytest.raises(ValueError, match="critic"):
        load_e8_motif_catalog(p_critic)

    leaked = dict(valid_base, note=r"D:\workspace\private\secret.py")
    p_leak = tmp_path / "leaked.json"
    p_leak.write_text(json.dumps(leaked), encoding="utf-8")
    with pytest.raises(ValueError, match="hygiene"):
        load_e8_motif_catalog(p_leak)
