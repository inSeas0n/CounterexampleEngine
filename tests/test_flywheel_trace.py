"""Tests for opt-in sanitized NDJSON failure-trace emission (Wave 10 Stage 2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ce_engine.certify import (
    FLYWHEEL_TRACE_SCHEMA,
    CertifyResult,
    certify_candidate,
    emit_flywheel_failure_record,
    has_unsanitized_leak,
    load_embargoed_repo_names,
    sanitize_trace_text,
)
from ce_engine.certify import mirage_gate as mg_mod
from ce_engine.certify import snap_and_certify as sc_mod
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    ConjectureMeta,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
    RayleighCert,
    RelaxedLossOut,
)


def _make_meta(conj_id: str = "DEMO_CONJ_01", domain: str = "spectral") -> ConjectureMeta:
    prov = ProvenanceCard(
        conjecture_id=conj_id,
        title="Synthetic Wave 10 Trace Test Conjecture",
        domain=domain,
        citation="Test Suite (2026)",
        verified_open_date="2026-12-20",
        prior_refutation_checks=("none",),
        exact_hypotheses_math="x >= 0",
        lean_statement_stub="True",
        polarity_slack="Universal-Strict",
        n_min_open=2,
        known_tight_families=("identity",),
    )
    return ConjectureMeta(
        provenance=prov,
        domain_type="matrix_psd",
        n_range=(2, 8),
        cert_family="rayleigh",
        max_lean_kernel_n=8,
        preferred_manifolds=("psd_ppt",),
        lane="exact_cpsat_sms_cpu",
    )


@dataclass
class _StubSpec:
    meta: ConjectureMeta
    exact_result: ExactCheckResult
    pos_src: str = "-- stub pos\n"
    neg_src: str = "-- stub neg\n"

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        _ = witness
        return self.exact_result

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        _ = (x_batch, aux_state)
        return RelaxedLossOut(loss=0.0)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        _ = witness
        return (0.0,)

    def emit_lean_disproof(
        self, witness: ExactWitness, cert: AlgebraicCertificate
    ) -> tuple[str, str]:
        _ = (witness, cert)
        return self.pos_src, self.neg_src


def _write_temp_ledger(path: Path, embargo_name: str) -> Path:
    payload = {
        "schema_version": "1.0.0",
        "repos": [
            {"name": "shipped-clean-repo", "status": "SHIPPED_ZENODO"},
            {"name": embargo_name, "status": "T2_EMBARGOED_COORDINATED_DISCLOSURE"},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_zero_write_default_opt_in_across_mirage_and_certify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When flywheel_trace_path=None (default), zero trace files are written anywhere."""
    spec = _StubSpec(
        meta=_make_meta("ZERO_WRITE_CONJ"),
        exact_result=ExactCheckResult(
            is_valid_in_X=False,
            margin_lo=0.0,
            margin_hi=0.0,
            reason="invalid domain",
        ),
    )
    wit = ExactWitness(kind="psd", n=2, data=np.eye(2))
    out_dir = tmp_path / "cert_out"

    # 1. Direct helper with None path -> 0 writes
    res = certify_candidate(spec, wit, out_dir, run_lean=False)
    assert not res.passed
    assert res.stage_reached == "stage1_failed_hypothesis"
    assert emit_flywheel_failure_record(None, spec=spec, witness=wit, result=res) is None
    assert not out_dir.exists()

    # 2. Mirage gate with None path -> 0 writes
    fake_mirage = SimpleNamespace(
        MirageConfig=lambda **kw: SimpleNamespace(**kw),
        run_mirage_probe=lambda **kw: SimpleNamespace(
            verdict="KILLED_MIRAGE",
            kill_codes=["FP32_QUANT_COLLAPSE"],
            elapsed_ms=12.5,
        ),
    )
    monkeypatch.setattr(mg_mod, "_import_mirage_module", lambda: fake_mirage)
    mres = mg_mod.screen_witness_mirage(spec, wit, emit_ledger=False)
    assert mres is not None
    assert mres.stage_reached == "mirage_needle_gate"
    assert list(tmp_path.iterdir()) == []


def test_opt_in_emits_all_seven_failure_stages_and_skips_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in flywheel_trace_path emits sanitized NDJSON on all 7 failure exits, 0 on pass."""
    trace_file = tmp_path / "traces" / "ce_failures.ndjson"
    ledger_file = _write_temp_ledger(tmp_path / "ledger.json", "synthetic-embargo-alpha")
    wit = ExactWitness(kind="psd", n=2, data=np.eye(2))

    # Stage 0: mirage_needle_gate
    fake_mirage = SimpleNamespace(
        MirageConfig=lambda **kw: SimpleNamespace(**kw),
        run_mirage_probe=lambda **kw: SimpleNamespace(
            verdict="KILLED_MIRAGE",
            kill_codes=["CORNER_COLLAPSE"],
            elapsed_ms=9.0,
        ),
    )
    monkeypatch.setattr(mg_mod, "_import_mirage_module", lambda: fake_mirage)
    spec0 = _StubSpec(
        meta=_make_meta("S0_MIRAGE"),
        exact_result=ExactCheckResult(is_valid_in_X=True, margin_lo=-0.1, margin_hi=-0.1),
    )
    mres = mg_mod.screen_witness_mirage(
        spec0,
        wit,
        emit_ledger=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert mres is not None and not mres.passed

    # Stage 1a: hypothesis failure
    spec1a = _StubSpec(
        meta=_make_meta("S1A_HYP"),
        exact_result=ExactCheckResult(
            is_valid_in_X=False,
            margin_lo=0.0,
            margin_hi=0.0,
            reason="failed hypothesis check",
        ),
    )
    r1a = certify_candidate(
        spec1a,
        wit,
        tmp_path / "o1a",
        run_lean=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r1a.stage_reached == "stage1_failed_hypothesis"

    # Stage 1b: non-negative margin failure
    spec1b = _StubSpec(
        meta=_make_meta("S1B_MARGIN"),
        exact_result=ExactCheckResult(is_valid_in_X=True, margin_lo=0.1, margin_hi=0.2),
    )
    r1b = certify_candidate(
        spec1b,
        wit,
        tmp_path / "o1b",
        run_lean=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r1b.stage_reached == "stage1_failed_non_negative_margin"

    # Stage 2: Arb failure
    spec_ok_s1 = _StubSpec(
        meta=_make_meta("S2_ARB"),
        exact_result=ExactCheckResult(is_valid_in_X=True, margin_lo=-0.5, margin_hi=-0.2),
    )
    monkeypatch.setattr(
        sc_mod, "_stage2_arb_verify", lambda *_a, **_kw: (False, "arb radius overlap")
    )
    r2 = certify_candidate(
        spec_ok_s1,
        wit,
        tmp_path / "o2",
        run_lean=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r2.stage_reached == "stage2_failed_arb"

    # Stage 3: snap failure
    monkeypatch.setattr(sc_mod, "_stage2_arb_verify", lambda *_a, **_kw: (True, "arb ok"))
    monkeypatch.setattr(
        sc_mod,
        "_auto_build_certificate",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("snap singular")),
    )
    r3 = certify_candidate(
        spec_ok_s1,
        wit,
        tmp_path / "o3",
        run_lean=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r3.stage_reached == "stage3_failed_snap"

    # Passing run (run_lean=False) must NOT write any record!
    dummy_cert = RayleighCert(
        matrix_tag="I2",
        vector_num=(1, 0),
        bound_num=0,
        bound_den=1,
        sense="lower",
        notes="dummy",
    )
    monkeypatch.setattr(sc_mod, "_auto_build_certificate", lambda *_a, **_kw: dummy_cert)
    lines_before_pass = len(trace_file.read_text(encoding="utf-8").splitlines())
    r_pass = certify_candidate(
        spec_ok_s1,
        wit,
        tmp_path / "o_pass",
        run_lean=False,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r_pass.passed
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == lines_before_pass

    # Stage 4a: positive Lean failure
    monkeypatch.setattr(sc_mod, "compile_spectral_cert_lib", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sc_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="lean type mismatch"),
    )
    r4a = certify_candidate(
        spec_ok_s1,
        wit,
        tmp_path / "o4a",
        run_lean=True,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r4a.stage_reached == "stage4_failed_lean_pos"

    # Stage 4b: negative gate did not reject cleanly
    calls = {"n": 0}

    def _fake_lean_stage4b(*_a: Any, **_kw: Any) -> SimpleNamespace:
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                returncode=0,
                stdout="'demo_thm' depends on axioms: [propext]\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sc_mod.subprocess, "run", _fake_lean_stage4b)
    r4b = certify_candidate(
        spec_ok_s1,
        wit,
        tmp_path / "o4b",
        run_lean=True,
        flywheel_trace_path=trace_file,
        freeze_ledger_path=ledger_file,
    )
    assert r4b.stage_reached == "stage4_failed_lean_neg_gate"

    records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    stages = [rec["stage_reached"] for rec in records]
    assert stages == [
        "mirage_needle_gate",
        "stage1_failed_hypothesis",
        "stage1_failed_non_negative_margin",
        "stage2_failed_arb",
        "stage3_failed_snap",
        "stage4_failed_lean_pos",
        "stage4_failed_lean_neg_gate",
    ]
    for rec in records:
        assert rec["schema_version"] == FLYWHEEL_TRACE_SCHEMA
        assert rec["passed"] is False
        assert len(rec["record_sha256"]) == 64


def test_redaction_paths_escaped_backslashes_secrets_and_dynamic_embargo(tmp_path: Path) -> None:
    """Scrubs host paths (including JSON-escaped), secrets, and dynamic ledger embargoes."""
    embargo_slug = "synthetic-embargo-repo-99"
    ledger_file = _write_temp_ledger(tmp_path / "ledger.json", embargo_slug)
    loaded = load_embargoed_repo_names(ledger_file)
    assert embargo_slug in loaded
    assert "synthetic_embargo_repo_99" in loaded

    trace_file = tmp_path / "sanitized.ndjson"
    dirty_reason = (
        r"Failed at D:\workspace\alice\file.py and D:\\workspace\\private\\x.lean "
        "plus /home/alice/token.txt with Bearer tok_1234567890 "
        "hf_abcdefghijklmno ghp_abcdefghijklmno AIzaSyA1234567890 "
        f"referencing {embargo_slug} and synthetic_embargo_repo_99"
    )
    spec = _StubSpec(
        meta=_make_meta("REDACT_TEST"),
        exact_result=ExactCheckResult(
            is_valid_in_X=False,
            margin_lo=0.0,
            margin_hi=0.0,
            reason=dirty_reason,
        ),
    )
    wit = ExactWitness(kind="psd", n=3, data=np.eye(3))
    res = CertifyResult(
        passed=False,
        stage_reached="stage1_failed_hypothesis",
        exact_result=spec.exact_result,
        notes=dirty_reason,
    )

    emitted = emit_flywheel_failure_record(
        trace_file,
        spec=spec,
        witness=wit,
        result=res,
        freeze_ledger_path=ledger_file,
    )
    assert emitted is not None
    raw_line = trace_file.read_text(encoding="utf-8").strip()
    assert has_unsanitized_leak(raw_line, loaded) == []
    for forbidden in (
        "D:\\workspace",
        "D:\\\\workspace",
        "private",
        "/home/alice",
        "Bearer tok_",
        "hf_abcdef",
        "ghp_abcdef",
        "AIzaSyA",
        embargo_slug,
        "synthetic_embargo_repo_99",
    ):
        assert forbidden.lower() not in raw_line.lower()
    assert "[REDACTED_PATH]" in raw_line
    assert "[REDACTED_SECRET]" in raw_line
    assert "[REDACTED_EMBARGO]" in raw_line


def test_fail_closed_on_missing_explicit_ledger_and_post_scrub_leak(tmp_path: Path) -> None:
    """Missing explicit freeze ledger raises FileNotFoundError; leak checker flags raw JSON."""
    with pytest.raises(FileNotFoundError):
        load_embargoed_repo_names(tmp_path / "nonexistent_ledger.json")

    raw_escaped = json.dumps({"note": r"D:\workspace\bob\leak.py", "tok": "hf_123456789012"})
    leaks = has_unsanitized_leak(raw_escaped, ("embargo-x",))
    assert "win_drive_path" in leaks
    assert any(item.startswith("secret_pattern_") for item in leaks)

    emb_leaks = has_unsanitized_leak(json.dumps({"note": "mentions embargo-x"}), ("embargo-x",))
    assert "embargoed_identifier" in emb_leaks
    assert sanitize_trace_text(r"D:\workspace\bob\x.py", ()) == "[REDACTED_PATH]"
