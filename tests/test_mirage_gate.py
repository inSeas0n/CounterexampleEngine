"""Tests for CounterexampleEngine W1.3 pre-certification Mirage Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ce_engine.certify.mirage_gate import screen_witness_mirage
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    BaseConjectureSpec,
    ConjectureMeta,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
)


class _DummyBirkhoffMirageSpec(BaseConjectureSpec):
    def __init__(self, conjecture_id: str = "MAT-02-TEST") -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id=conjecture_id,
                title="Synthetic MAT-02 Permutation Corner Mirage",
                domain="MAT",
                citation="Unit Test",
                verified_open_date="2026-12-10",
                prior_refutation_checks=("none",),
                exact_hypotheses_math="M doubly stochastic",
                lean_statement_stub="theorem mat02_stub : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=3,
                known_tight_families=("permutation_matrices",),
            ),
            domain_type="matrix_normal",
            n_range=(3, 8),
            cert_family="rayleigh",
            max_lean_kernel_n=16,
            preferred_manifolds=("birkhoff",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        m = np.asarray(witness.data, dtype=np.float64)
        n = m.shape[0]
        # CE convention: margin_hi < 0 is a counterexample, margin_hi >= 0 holds.
        # Violation fires ONLY near permutation corner, vanishes identically (0.0) at I_n!
        if float(np.linalg.norm(m - np.eye(n))) < 0.05 and float(np.sum(m * (1.0 - m))) > 0.0:
            return ExactCheckResult(is_valid_in_X=True, margin_lo=-1e-5, margin_hi=-1e-5, reason="corner_mirage")
        return ExactCheckResult(is_valid_in_X=True, margin_lo=0.1, margin_hi=0.1, reason="holds")

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> Any:
        raise NotImplementedError

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n),)

    def emit_lean_disproof(
        self, witness: ExactWitness, cert: AlgebraicCertificate
    ) -> tuple[str, str]:
        return ("", "")


def test_mirage_gate_kills_birkhoff_corner_and_emits_ledger(tmp_path: Path) -> None:
    spec = _DummyBirkhoffMirageSpec()
    n = 4
    w = (1.0 - 1e-4) * np.eye(n) + 1e-4 * np.full((n, n), 1.0 / n)
    wit = ExactWitness(kind="birkhoff", n=n, data=w)

    res = screen_witness_mirage(spec, wit, emit_ledger=True, state_dir=tmp_path)
    assert res is not None
    assert res.passed is False
    assert res.stage_reached == "mirage_needle_gate"
    assert "CORNER_COLLAPSE_MIRAGE" in res.notes
    assert (tmp_path / "ledger.sqlite").exists()


class _DummySphereSpec(_DummyBirkhoffMirageSpec):
    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        pts = np.asarray(witness.data, dtype=np.float64)
        # Clean sphere witness: conjecture holds (>= 0) on random interior, counterexample (< 0) on cross-polytope
        gram = pts @ pts.T
        np.fill_diagonal(gram, -2.0)
        max_dot = float(np.max(gram))
        # Conjecture: max_dot >= 0.1 -> cross-polytope has max_dot = 0.0 (< 0.1 -> margin_hi = -0.1 counterexample!)
        gap = max_dot - 0.1
        return ExactCheckResult(is_valid_in_X=True, margin_lo=gap, margin_hi=gap, reason="sphere_max_dot")


def test_mirage_gate_passes_clean_antipodal_sphere_witness(tmp_path: Path) -> None:
    spec = _DummySphereSpec()
    cross = np.vstack([np.eye(4), -np.eye(4)])
    wit = ExactWitness(kind="sphere", n=4, data=cross)
    # Clean antipodal cross-polytope -> returns None (proceed to certify_candidate)
    res = screen_witness_mirage(spec, wit, emit_ledger=True, state_dir=tmp_path)
    assert res is None


def test_bandit_scheduler_tms_queue_filter_blocks_settled_targets(tmp_path: Path) -> None:
    import importlib
    import json
    import sys

    from ce_engine.certify.mirage_gate import DEFAULT_RESEARCH_CONTROL_SRC
    from ce_engine.scheduler.bandit_scheduler import BanditScheduler, SchedulerConfig

    if str(DEFAULT_RESEARCH_CONTROL_SRC) not in sys.path:
        sys.path.insert(0, str(DEFAULT_RESEARCH_CONTROL_SRC))
    rc_ledger = importlib.import_module("research_control.ledger")
    rc_schema = importlib.import_module("research_control.schema")

    tms_dir = tmp_path / "connectome"
    ledger = rc_ledger.ResearchLedger(state_dir=tms_dir)
    ledger.emit_run(
        rc_schema.RunRecord(
            run_id="r_settled_upstream",
            repo="CounterexampleEngine",
            domain_family="conjecture",
            target_id="UPSTREAM-SETTLED",
            method_family="proof",
            manifold_sig="none",
            toolchain_pin="py-3.14",
            hypothesis="Upstream conjecture",
            falsification_gate="proof",
            git_sha="abc123",
            verdict="KILLED_SETTLED",
            kill_reason="Settled in literature",
        )
    )
    rel_file = tms_dir / "tms_relations.jsonl"
    rel_file.write_text(
        json.dumps(
            {
                "fact_id": "rel_mat02_red",
                "rel": "reduces_to",
                "a": "MAT-02-TEST",
                "b": "UPSTREAM-SETTLED",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    spec_settled = _DummyBirkhoffMirageSpec("MAT-02-TEST")
    spec_open = _DummySphereSpec("OPEN-SPHERE-TEST")

    sched = BanditScheduler(
        specs=[spec_settled, spec_open],
        state_dir=tmp_path / "sched",
        config=SchedulerConfig(
            enable_tms_filter=True,
            tms_state_dir=tms_dir,
            tms_relations_path=rel_file,
        ),
    )
    assert sched.targets["MAT-02-TEST"].status == "tms_settled"
    assert "MAT-02-TEST" in sched.tms_blocked
    assert sched.targets["OPEN-SPHERE-TEST"].status == "queued"
