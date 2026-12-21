"""Solver-law hardening tests for BanditScheduler (Wave 5.2).

Verifies:
  1. Anytime `stop_file` partial exit preserves prior slices and resumes cleanly.
  2. Semantic `spec_lineage_sha256` ignores prose edits (title/citation) while
     refusing stale-score resume on semantic drift unless `allow_spec_rebase=True`,
     and migrates legacy SQLite DBs missing `spec_lineage_sha256`.
  3. Opt-in Stage-0 verifier negative control quarantines specs whose exact
     verifier accepts a known-invalid degenerate witness (`status="verifier_control_failed"`).
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ce_engine.scheduler.bandit_scheduler import (
    BanditScheduler,
    SchedulerConfig,
    compute_spec_lineage_sha256,
)
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    BaseConjectureSpec,
    ConjectureMeta,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
    RelaxedLossOut,
)

if TYPE_CHECKING:
    from pathlib import Path


class _StubSpec(BaseConjectureSpec):
    def __init__(
        self,
        cid: str = "CE-SOLVER-LAW-1",
        *,
        title: str = "Original prose title",
        citation: str = "Original citation",
        n_range: tuple[int, int] = (4, 32),
        exact_math: str = "Simple graph n >= 4; f(G) = (n - 1) - 2m/n >= 0",
        accept_invalid_control: bool = False,
        provide_neg_hook: bool = False,
    ) -> None:
        self._accept_invalid_control = accept_invalid_control
        self._provide_neg_hook = provide_neg_hook
        prov = ProvenanceCard(
            conjecture_id=cid,
            title=title,
            domain="SGT",
            citation=citation,
            verified_open_date="2026-12-09",
            prior_refutation_checks=("unit",),
            exact_hypotheses_math=exact_math,
            lean_statement_stub="theorem stub : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=4,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=n_range,
            cert_family="rayleigh",
            max_lean_kernel_n=32,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def negative_control_witness(self) -> ExactWitness | None:
        if not self._provide_neg_hook:
            return None
        return ExactWitness(kind="__invalid_degenerate__", n=1, data="not_an_adjacency_matrix")

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        if self._accept_invalid_control and witness.kind.startswith("__invalid"):
            # Broken verifier erroneously accepts degenerate invalid witness!
            return ExactCheckResult(True, -1.0, -1.0, exact_value=-1.0, reason="broken_verifier")
        if witness.kind != "graph_adj" or not isinstance(witness.data, np.ndarray):
            return ExactCheckResult(False, math.inf, math.inf, reason="not_a_graph")
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        if n < 4:
            return ExactCheckResult(False, math.inf, math.inf, reason="n < 4")
        val = float(n - 1) - float(adj.sum()) / float(n)
        return ExactCheckResult(True, val, val, exact_value=val)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n),)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


@dataclass
class _FakeSolveOut:
    best_witness: ExactWitness | None = None
    best_exact: ExactCheckResult | None = None
    best_relaxed_loss: float = 0.5
    integrality_gap: float = 0.0
    per_n_margins: dict[int, float] | None = None


def _flat_solver(_spec: Any, _budget_s: float, _seeds: Any) -> _FakeSolveOut:
    # Flat positive margin above zoo best_exact_margin -> zero velocity -> clean Stage-1 demotion
    return _FakeSolveOut(
        best_exact=ExactCheckResult(True, 50.0, 50.0),
        best_relaxed_loss=50.0,
        per_n_margins={12: 50.0, 16: 50.0, 20: 50.0, 24: 50.0, 32: 50.0},
    )


def _noop_evolve(_spec: Any, _seed: int) -> Any:
    return type("Ev", (), {"found_counterexample": False, "best_candidate": None})()


def test_anytime_stop_file_partial_exit_and_clean_resume(tmp_path: Path) -> None:
    s1 = _StubSpec("T-STOP-1")
    s2 = _StubSpec("T-STOP-2")
    stop_file = tmp_path / "STOP_HUNT"
    state_dir = tmp_path / "state_stop"

    # Pre-create stop file: scheduler must exit immediately with 0 slices and stopped_reason="stop_file"
    stop_file.write_text("halt\n", encoding="utf-8")
    cfg = SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False, stop_file=stop_file)
    sched0 = BanditScheduler(
        [s1, s2],
        state_dir=state_dir,
        config=cfg,
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    sum0 = sched0.run()
    assert sum0.stopped_reason == "stop_file"
    assert sum0.slices_executed_this_run == 0

    # Remove stop file, trigger stop_file inside Stage 1 of first target -> partial exit
    stop_file.unlink()

    def _stopping_solver(spec: Any, budget_s: float, seeds: Any) -> _FakeSolveOut:
        stop_file.write_text("halt after stage1 first target\n", encoding="utf-8")
        return _flat_solver(spec, budget_s, seeds)

    sched1 = BanditScheduler(
        [s1, s2],
        state_dir=state_dir,
        config=cfg,
        solver_fn=_stopping_solver,
        evolve_fn=_noop_evolve,
    )
    sum1 = sched1.run()
    assert sum1.stopped_reason == "stop_file"
    # Stage 0 ran both targets (2 slices) + Stage 1 ran 1st target (1 slice) = 3 slices!
    assert sum1.slices_executed_this_run == 3
    assert sum1.targets["T-STOP-1"]["stage"] == 2
    assert sum1.targets["T-STOP-2"]["stage"] == 1

    # Remove stop file and resume: finishes T-STOP-2 cleanly without re-running completed slices
    stop_file.unlink()
    sched2 = BanditScheduler(
        [s1, s2],
        state_dir=state_dir,
        config=cfg,
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    sum2 = sched2.run()
    assert sum2.stopped_reason == "completed"
    assert sum2.slices_executed_this_run == 1
    assert sum2.targets["T-STOP-2"]["stage"] == 2


def test_semantic_spec_lineage_interlock_rebase_and_sqlite_migration(tmp_path: Path) -> None:
    base = _StubSpec("T-LIN", title="Title A", citation="Cite A", n_range=(4, 32))
    prose_only = _StubSpec("T-LIN", title="Title B (comment edit)", citation="Cite B", n_range=(4, 32))
    sem_changed = _StubSpec("T-LIN", title="Title A", citation="Cite A", n_range=(4, 64))

    # Prose-only changes preserve semantic lineage hash; domain changes alter it
    assert compute_spec_lineage_sha256(base) == compute_spec_lineage_sha256(prose_only)
    assert compute_spec_lineage_sha256(base) != compute_spec_lineage_sha256(sem_changed)

    state_dir = tmp_path / "state_lineage"
    sched1 = BanditScheduler(
        [base],
        state_dir=state_dir,
        config=SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False),
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    sched1.run()
    assert sched1.targets["T-LIN"].slices_run >= 2

    # Resuming with prose-only change succeeds and preserves prior progress
    sched_prose = BanditScheduler(
        [prose_only],
        state_dir=state_dir,
        config=SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False),
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    assert sched_prose.targets["T-LIN"].slices_run == sched1.targets["T-LIN"].slices_run

    # Resuming with semantic change MUST refuse without allow_spec_rebase=True
    with pytest.raises(ValueError, match="Spec lineage mismatch"):
        BanditScheduler(
            [sem_changed],
            state_dir=state_dir,
            config=SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False),
            solver_fn=_flat_solver,
            evolve_fn=_noop_evolve,
        )

    # With allow_spec_rebase=True, stale scores are reset cleanly and new lineage is recorded
    sched_rebase = BanditScheduler(
        [sem_changed],
        state_dir=state_dir,
        config=SchedulerConfig(
            total_budget_min=10.0, run_lean_on_hit=False, allow_spec_rebase=True
        ),
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    assert sched_rebase.targets["T-LIN"].stage == 0
    assert sched_rebase.targets["T-LIN"].slices_run == 0
    assert sched_rebase.targets["T-LIN"].spec_lineage_sha256 == compute_spec_lineage_sha256(sem_changed)

    # Verify safe ALTER TABLE migration on legacy SQLite DB missing spec_lineage_sha256
    legacy_dir = tmp_path / "legacy_db"
    legacy_dir.mkdir()
    db_file = legacy_dir / "scheduler_state.sqlite"
    with sqlite3.connect(str(db_file)) as con:
        con.execute(
            """
            CREATE TABLE targets (
                conjecture_id TEXT PRIMARY KEY,
                stage INTEGER NOT NULL,
                status TEXT NOT NULL,
                spent_min REAL NOT NULL,
                slices_run INTEGER NOT NULL,
                best_exact_margin REAL NOT NULL,
                best_relaxed_loss REAL NOT NULL,
                integrality_gap REAL NOT NULL,
                prev_integrality_gap REAL NOT NULL,
                bic_slope REAL NOT NULL,
                p_breach_512 REAL NOT NULL,
                n_breach_hat REAL,
                progress_velocity REAL NOT NULL,
                tight_hits INTEGER NOT NULL,
                lean_disproved INTEGER NOT NULL,
                last_updated TEXT NOT NULL,
                extra_json TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            INSERT INTO targets VALUES (
                'T-LIN', 1, 'active', 0.2, 1, 0.5, 0.5, 0.0, 0.0, 0.0, 0.1, NULL, 0.0, 0, 0,
                '2026-12-08T00:00:00+00:00', '{}'
            )
            """
        )
    sched_legacy = BanditScheduler(
        [base],
        state_dir=legacy_dir,
        config=SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False),
        solver_fn=_flat_solver,
        evolve_fn=_noop_evolve,
    )
    assert sched_legacy.targets["T-LIN"].stage == 1
    assert sched_legacy.targets["T-LIN"].spec_lineage_sha256 == compute_spec_lineage_sha256(base)


def test_stage0_verifier_negative_control_quarantines_broken_spec(tmp_path: Path) -> None:
    healthy = _StubSpec("T-GOOD", accept_invalid_control=False, provide_neg_hook=True)
    broken = _StubSpec("T-BROKEN", accept_invalid_control=True, provide_neg_hook=True)

    solver_calls: list[str] = []

    def _tracking_solver(spec: Any, budget_s: float, seeds: Any) -> _FakeSolveOut:
        solver_calls.append(spec.meta.conjecture_id)
        return _flat_solver(spec, budget_s, seeds)

    sched = BanditScheduler(
        [broken, healthy],
        state_dir=tmp_path / "neg_ctrl",
        config=SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False),
        solver_fn=_tracking_solver,
        evolve_fn=_noop_evolve,
    )
    summary = sched.run()

    # Broken spec is quarantined at Stage 0 and NEVER receives Stage 1+ compute slices
    assert summary.targets["T-BROKEN"]["status"] == "verifier_control_failed"
    assert "T-BROKEN" in summary.quarantined_ids
    assert "T-BROKEN" not in solver_calls
    # Healthy spec rejects the negative control and advances normally through Stage 1
    assert "T-GOOD" in solver_calls
    assert summary.targets["T-GOOD"]["status"] != "verifier_control_failed"

    # Also verify global opt-in enable_verifier_controls=True catches broken specs without hook
    broken_no_hook = _StubSpec("T-BROKEN-GLOBAL", accept_invalid_control=True, provide_neg_hook=False)
    sched_global = BanditScheduler(
        [broken_no_hook],
        state_dir=tmp_path / "neg_ctrl_global",
        config=SchedulerConfig(
            total_budget_min=10.0, run_lean_on_hit=False, enable_verifier_controls=True
        ),
        solver_fn=_tracking_solver,
        evolve_fn=_noop_evolve,
    )
    sum_global = sched_global.run()
    assert sum_global.targets["T-BROKEN-GLOBAL"]["status"] == "verifier_control_failed"
    assert "T-BROKEN-GLOBAL" in sum_global.quarantined_ids
