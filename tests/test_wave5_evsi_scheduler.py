"""Wave 5C tests: opt-in EVSI-VoI + EFE allocator wiring in BanditScheduler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ce_engine.scheduler import bandit_scheduler as bs_mod
from ce_engine.scheduler.bandit_scheduler import BanditScheduler, SchedulerConfig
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

    import pytest


class _MiniSpec(BaseConjectureSpec):
    def __init__(self, cid: str) -> None:
        prov = ProvenanceCard(
            conjecture_id=cid,
            title=f"Stub {cid}",
            domain="SGT",
            citation="Unit test",
            verified_open_date="2026-12-14",
            prior_refutation_checks=("unit",),
            exact_hypotheses_math="Simple graph n >= 4; f(G) >= 0",
            lean_statement_stub="theorem stub : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=4,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=(4, 24),
            cert_family="rayleigh",
            max_lean_kernel_n=24,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        if witness.kind != "graph_adj" or not isinstance(witness.data, np.ndarray):
            return ExactCheckResult(False, math.inf, math.inf, reason="not_a_graph")
        return ExactCheckResult(True, 5.0, 5.0, exact_value=5.0)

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
    best_relaxed_loss: float = -0.2
    integrality_gap: float = 0.02
    per_n_margins: dict[int, float] | None = None


@dataclass
class _FakeTelemetry:
    bic_slope: float
    p_breach_512: float
    n_breach_hat: float | None = 64.0


@dataclass
class _FakeCand:
    telemetry: _FakeTelemetry
    best_exact: ExactCheckResult | None = None


@dataclass
class _FakeEvolveOut:
    found_counterexample: bool = False
    best_candidate: _FakeCand | None = None


def _make_stub_fns(
    breach_by_id: dict[str, float],
    selected_log: list[tuple[int, str]],
) -> tuple[Any, Any]:
    def _solver(spec: Any, _budget_s: float, _seeds: Any) -> _FakeSolveOut:
        cid = spec.meta.conjecture_id
        p = breach_by_id[cid]
        # Strictly distinct per-n scaling slopes so tie-breaking never depends on wall-clock microseconds.
        if p >= 0.6:
            per_n = {4: 2.0, 6: 1.4, 8: 0.9, 12: 0.4, 16: 0.12}
        elif p >= 0.2:
            per_n = {4: 2.0, 6: 1.7, 8: 1.45, 12: 1.2, 16: 1.0}
        else:
            per_n = {4: 2.0, 6: 1.92, 8: 1.88, 12: 1.85, 16: 1.83}
        return _FakeSolveOut(
            best_exact=ExactCheckResult(True, 1.5, 1.5),
            best_relaxed_loss=-0.3,
            integrality_gap=0.01,
            per_n_margins=per_n,
        )

    def _evolve(spec: Any, _seed: int) -> _FakeEvolveOut:
        cid = spec.meta.conjecture_id
        selected_log.append((len(selected_log), cid))
        p = breach_by_id[cid]
        return _FakeEvolveOut(
            found_counterexample=False,
            best_candidate=_FakeCand(
                telemetry=_FakeTelemetry(bic_slope=-0.05 if p >= 0.5 else -0.005, p_breach_512=p),
                best_exact=ExactCheckResult(True, 1.0 if p >= 0.5 else 1.4, 1.0 if p >= 0.5 else 1.4),
            ),
        )

    return _solver, _evolve


def test_wave5c_bandit_scheduler_default_off_zero_drift(tmp_path: Path) -> None:
    """Negative control: use_evsi_allocator=False reproduces 0.0 drift vs baseline."""
    specs = [_MiniSpec("C_ALPHA"), _MiniSpec("C_BETA"), _MiniSpec("C_GAMMA")]
    breach_map = {"C_ALPHA": 0.72, "C_BETA": 0.25, "C_GAMMA": 0.10}

    log_a: list[tuple[int, str]] = []
    solver_a, evolve_a = _make_stub_fns(breach_map, log_a)
    sched_a = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_a",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=3,
            seed=2026,
            use_thompson_jitter=False,
            use_evsi_allocator=False,
        ),
        solver_fn=solver_a,
        evolve_fn=evolve_a,
    )
    sum_a = sched_a.run(max_slices=12)

    log_b: list[tuple[int, str]] = []
    solver_b, evolve_b = _make_stub_fns(breach_map, log_b)
    sched_b = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_b",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=3,
            seed=2026,
            use_thompson_jitter=False,
        ),
        solver_fn=solver_b,
        evolve_fn=evolve_b,
    )
    sum_b = sched_b.run(max_slices=12)

    assert log_a == log_b
    assert sched_a.evsi_allocations == []
    assert sched_a.evsi_fallback_count == 0
    for cid in breach_map:
        assert sum_a.targets[cid]["slices_run"] == sum_b.targets[cid]["slices_run"]
        assert sum_a.targets[cid]["p_breach_512"] == sum_b.targets[cid]["p_breach_512"]
        assert sum_a.targets[cid]["status"] == sum_b.targets[cid]["status"]


def test_wave5c_bandit_scheduler_opt_in_evsi_allocator_and_graceful_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in use_evsi_allocator=True calls research_control.ev_engine.allocate_conjecture_budget,
    prioritizes highest EVSI/EFE open conjecture, and gracefully falls back if unavailable."""
    specs = [_MiniSpec("C_LOW"), _MiniSpec("C_STRONG")]
    breach_map = {"C_LOW": 0.08, "C_STRONG": 0.85}

    # 1. Opt-in EVSI allocator live path (isolated state dir).
    log_evsi: list[tuple[int, str]] = []
    solver_e, evolve_e = _make_stub_fns(breach_map, log_evsi)
    sched_evsi = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_evsi",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=2,
            seed=42,
            use_thompson_jitter=False,
            use_evsi_allocator=True,
            evsi_state_dir=tmp_path / "evsi_cal_isolated",
        ),
        solver_fn=solver_e,
        evolve_fn=evolve_e,
    )
    # Seed stage 2 directly to test EVSI ranking cleanly across both Stage 2 and Stage 3.
    for cid, p in breach_map.items():
        st = sched_evsi.targets[cid]
        st.stage = 2
        st.status = "active"
        st.p_breach_512 = p
        st.slices_run = 2
        st.progress_velocity = 0.6 if cid == "C_STRONG" else 0.05
        sched_evsi._save_target(st)

    summary = sched_evsi.run(max_slices=4)
    assert summary.slices_executed_this_run == 4
    assert sched_evsi.evsi_fallback_count == 0
    assert len(sched_evsi.evsi_allocations) >= 2
    assert sched_evsi.evsi_allocations[0]["chosen_id"] == "C_STRONG"
    assert "last_evsi_allocation" in sched_evsi.targets["C_STRONG"].extra
    assert log_evsi[0][1] == "C_STRONG"

    # 2. Graceful fallback to Stage-3 UCB when research_control.ev_engine is unavailable.
    monkeypatch.setattr(bs_mod, "_import_ev_engine_module", lambda: None)
    log_fb: list[tuple[int, str]] = []
    solver_fb, evolve_fb = _make_stub_fns(breach_map, log_fb)
    sched_fb = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_fb",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=2,
            seed=42,
            use_thompson_jitter=False,
            use_evsi_allocator=True,
        ),
        solver_fn=solver_fb,
        evolve_fn=evolve_fb,
    )
    for cid, p in breach_map.items():
        st = sched_fb.targets[cid]
        st.stage = 3
        st.status = "active"
        st.p_breach_512 = p
        st.slices_run = 2
        sched_fb._save_target(st)

    sum_fb = sched_fb.run(max_slices=2)
    assert sum_fb.slices_executed_this_run == 2
    assert sched_fb.evsi_fallback_count >= 2
    assert len(log_fb) == 2


def test_decision_spine_v2_kgc_acquisition_and_evsi_v2_metadata(tmp_path: Path) -> None:
    """Decision Spine v2: enable_ev_mode=True uses exact Beta-Bernoulli KG/c; evsi forwards v2 fields."""
    specs = [_MiniSpec("C_WEAK"), _MiniSpec("C_STRONG")]
    breach_map = {"C_WEAK": 0.08, "C_STRONG": 0.80}

    log_kg: list[tuple[int, str]] = []
    solver_k, evolve_k = _make_stub_fns(breach_map, log_kg)
    sched_kg = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_kg",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=2,
            seed=42,
            use_thompson_jitter=False,
            enable_ev_mode=True,
            use_evsi_allocator=False,
        ),
        solver_fn=solver_k,
        evolve_fn=evolve_k,
    )
    for cid, p in breach_map.items():
        st = sched_kg.targets[cid]
        st.stage = 3
        st.status = "active"
        st.p_breach_512 = p
        st.slices_run = 2
        sched_kg._save_target(st)

    s_strong = sched_kg.targets["C_STRONG"]
    s_weak = sched_kg.targets["C_WEAK"]
    sc_strong = s_strong.acquisition_score(40.0, sched_kg.config, rng=None, competitor_ev=0.0)
    sc_weak = s_weak.acquisition_score(40.0, sched_kg.config, rng=None, competitor_ev=20.0)
    assert sc_strong > sc_weak

    summary = sched_kg.run(max_slices=2)
    assert summary.slices_executed_this_run == 2
    assert log_kg[0][1] == "C_STRONG"

    # Also confirm use_evsi_allocator=True forwards v2 kg_value / weitzman_index / cvar_05 metadata.
    log_v2: list[tuple[int, str]] = []
    solver_v2, evolve_v2 = _make_stub_fns(breach_map, log_v2)
    sched_v2 = BanditScheduler(
        specs,
        state_dir=tmp_path / "run_v2_meta",
        config=SchedulerConfig(
            total_budget_min=200.0,
            stage2_top_k=2,
            seed=42,
            use_thompson_jitter=False,
            use_evsi_allocator=True,
            evsi_state_dir=tmp_path / "evsi_v2_cal",
        ),
        solver_fn=solver_v2,
        evolve_fn=evolve_v2,
    )
    for cid, p in breach_map.items():
        st = sched_v2.targets[cid]
        st.stage = 3
        st.status = "active"
        st.p_breach_512 = p
        st.slices_run = 2
        sched_v2._save_target(st)

    sched_v2.run(max_slices=1)
    alloc_meta = sched_v2.targets["C_STRONG"].extra["last_evsi_allocation"]
    assert "kg_value" in alloc_meta and alloc_meta["kg_value"] is not None
    assert "weitzman_index" in alloc_meta and alloc_meta["weitzman_index"] is not None
    assert "cvar_05" in alloc_meta and alloc_meta["cvar_05"] is not None
