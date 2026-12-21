"""Milestone 2 unit & integration tests: AST sandbox, telemetry, archive, duality seeder, evolution, scheduler, CLI."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ce_engine.cli import main as cli_main
from ce_engine.evolve.archive import (
    CVTArchiveEntry,
    CVTMapElitesArchive,
    OperatorBandit,
    TightBasinQuarantine,
)
from ce_engine.evolve.ast_sandbox import (
    compute_canonical_ast_hash,
    load_generator_callable,
    validate_generator_source,
)
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.evolve.duality_seeder import DEFAULT_PILLAR2_JSON, Pillar2DualitySeeder
from ce_engine.evolve.telemetry import (
    build_telemetry_packet,
    distill_inverse_blueprint,
    fit_bic_scaling_laws,
)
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


# ---------------------------------------------------------------------------
# Synthetic Mock ConjectureSpecs (No dependency on M1 conjectures/gpu/certify)
# ---------------------------------------------------------------------------


class _SyntheticScalingLeapSpec(BaseConjectureSpec):
    """Synthetic N=203 crossing spec: positive for N <= 100, crosses < 0 around N >= 190 on comets."""

    def __init__(self, cid: str = "SYNTH-LEAP-203") -> None:
        prov = ProvenanceCard(
            conjecture_id=cid,
            title="Synthetic N=203 scaling-leap conjecture",
            domain="SGT",
            citation="Unit test synthetic",
            verified_open_date="2026-12-08",
            prior_refutation_checks=("synthetic",),
            exact_hypotheses_math="Connected graph on n >= 6; f(G) = 5.2 - ln(n) + 2*(density_penalty) >= 0",
            lean_statement_stub="theorem synth_leap : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=6,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=(12, 256),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        if witness.kind != "graph_adj" or not isinstance(witness.data, np.ndarray):
            return ExactCheckResult(False, math.inf, math.inf, reason="not a graph")
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        if n < 6:
            return ExactCheckResult(False, math.inf, math.inf, reason="n < 6")
        edges = int(adj.sum()) // 2
        # Tree-like sparse graphs (edges == n - 1) follow exact curve 5.25 - ln(n), crossing 0 at N = 191!
        tree_pen = abs(edges - (n - 1)) / max(1.0, float(n))
        val = 5.25 - math.log(float(n)) + 2.5 * tree_pen
        return ExactCheckResult(True, val - 1e-9, val + 1e-9, exact_value=val)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        adj = np.asarray(witness.data, dtype=np.float64)
        n = max(1, adj.shape[0])
        degs = adj.sum(axis=1)
        return (float(degs.mean()) / n, float(degs.std()) / n, float(n) / 100.0, float(degs.max()) / n)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("theorem pos : True := trivial", "theorem neg : False := by decide")


class _SyntheticTightDecoySpec(BaseConjectureSpec):
    """Exact-tight true decoy: f(G) = (n-1) - avg_deg(G) >= 0, hitting 0 on complete graphs K_n."""

    def __init__(self, cid: str = "SYNTH-DECOY-KN") -> None:
        prov = ProvenanceCard(
            conjecture_id=cid,
            title="Synthetic true tight decoy (K_n equality)",
            domain="SGT",
            citation="Unit test decoy",
            verified_open_date="2026-12-08",
            prior_refutation_checks=("synthetic",),
            exact_hypotheses_math="Simple graph on n >= 3; f(G) = (n - 1) - 2m/n >= 0",
            lean_statement_stub="theorem synth_decoy : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=3,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=(4, 32),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        if witness.kind != "graph_adj" or not isinstance(witness.data, np.ndarray):
            return ExactCheckResult(False, math.inf, math.inf)
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        if n < 3:
            return ExactCheckResult(False, math.inf, math.inf)
        np.fill_diagonal(adj, 0)
        val = float(n - 1) - float(adj.sum()) / float(n)
        return ExactCheckResult(True, val, val, exact_value=val)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        adj = np.asarray(witness.data, dtype=np.float64)
        return (float(adj.mean()), float(witness.n) / 50.0, 0.0, 0.0)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


class _SyntheticNearTightEscapeSpec(BaseConjectureSpec):
    """Hits exact 0 on K_n, but deleting 1 edge gives -0.25 (tests 1-shot escape anti-suppression!)."""

    def __init__(self) -> None:
        prov = ProvenanceCard(
            conjecture_id="SYNTH-NEAR-TIGHT",
            title="Synthetic near-tight counterexample 1 flip from K_n",
            domain="SGT",
            citation="Unit test escape",
            verified_open_date="2026-12-08",
            prior_refutation_checks=("synthetic",),
            exact_hypotheses_math="Simple graph; K_n hits 0, K_n - e hits -0.25",
            lean_statement_stub="theorem synth_escape : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=5,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=(5, 20),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        edges = int(adj.sum()) // 2
        max_edges = n * (n - 1) // 2
        missing = max_edges - edges
        if missing == 0:
            val = 0.0
        elif missing == 1:
            val = -0.25
        else:
            val = float(missing) * 0.5
        return ExactCheckResult(True, val, val, exact_value=val)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n),)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


# ---------------------------------------------------------------------------
# 1. AST Sandbox & Anti-Lookup-Table Tests
# ---------------------------------------------------------------------------


def test_ast_sandbox_allows_clean_math_and_blocks_cheats() -> None:
    clean_src = """
import math
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    step = max(1, int(round(theta[0] * math.sqrt(n))))
    for i in range(n):
        j = (i + step) % n
        if j != i:
            adj[i, j] = adj[j, i] = 1
    return adj
"""
    rep = validate_generator_source(clean_src)
    assert rep.ok is True
    assert rep.size_branch_count == 0
    fn, _ = load_generator_callable(clean_src)
    out = fn(10, (0.5,))
    assert out.shape == (10, 10)

    # Structural AST hash ignores comments and whitespace
    h1 = compute_canonical_ast_hash(clean_src)
    h2 = compute_canonical_ast_hash("# extra comment\n\n" + clean_src)
    assert h1 == h2

    # Block forbidden OS / builtin / dunder escapes
    for bad_src in (
        "import os\ndef generate(n, t): return os.getcwd()\n",
        "def generate(n, t): return eval('1+1')\n",
        "def generate(n, t): return ().__class__.__subclasses__()\n",
    ):
        assert validate_generator_source(bad_src).ok is False

    # Block > 2 size-constant branches (small-N overfitting / lookup cheat)
    size_cheat = """
def generate(n, theta):
    if n == 14:
        return 1
    if n == 19:
        return 2
    if n == 26:
        return 3
    return 0
"""
    rep_sz = validate_generator_source(size_cheat)
    assert rep_sz.ok is False
    assert rep_sz.size_branch_count == 3
    assert any("Size-constant branch count" in v for v in rep_sz.violations)

    # Block > 32 hardcoded numeric elements (lookup-table cheat)
    lut_cheat = "TABLE = [" + ", ".join(str(i) for i in range(40)) + "]\ndef generate(n, t): return TABLE\n"
    rep_lut = validate_generator_source(lut_cheat)
    assert rep_lut.ok is False
    assert rep_lut.max_literal_numeric_len == 40
    assert any("Hardcoded numeric literal" in v for v in rep_lut.violations)


# ---------------------------------------------------------------------------
# 2. >=5-Size BIC Scaling Fit & 3-Tier Inverse Pattern Distiller Tests
# ---------------------------------------------------------------------------


def test_bic_scaling_fit_and_3tier_inverse_distiller() -> None:
    # Exact log-decay curve crossing 0 at N = exp(5.25) ~ 190.6
    ns = [16, 24, 36, 54, 80]
    margins = [5.25 - math.log(float(n)) for n in ns]
    fit = fit_bic_scaling_laws(ns, margins, max_horizon=512, seed=7)
    assert fit.underdetermined is False
    assert fit.dof == 3
    assert fit.model_weights["log_n"] > 0.9
    assert fit.bic_slope < -0.9
    assert fit.p_breach_512 >= 0.9
    assert fit.n_breach_hat is not None and 175.0 <= fit.n_breach_hat <= 215.0

    # Held-out N_val overfitting detection
    ladder = [(n, m, m, 0.0) for n, m in zip(ns, margins, strict=True)]
    pkt = build_telemetry_packet(
        generator_id="gen_overfit",
        ladder_results=ladder,
        n_val_result=(110, 4.5),  # huge regression on held-out size!
        eigen_gap=1e-5,
    )
    assert "heldout_n_val_overfit" in pkt.pathology_flags
    assert "eigenvalue_coalescence" in pkt.pathology_flags
    assert "Generator gen_overfit" in pkt.to_prompt_summary()

    # 3-Tier Inverse Distiller: circulant graph -> exact shift_invariance_score == 1.0
    n = 14
    circ = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for j in (1, 4):
            circ[i, (i + j) % n] = circ[(i + j) % n, i] = 1
    bp_circ = distill_inverse_blueprint(ExactWitness(kind="graph_adj", n=n, data=circ))
    assert bp_circ["pattern_class"] == "circulant_or_cayley"
    assert bp_circ["dft_circulant"]["shift_invariance_score"] == pytest.approx(1.0)
    assert 1 in bp_circ["dft_circulant"]["dominant_jumps"]
    assert 4 in bp_circ["dft_circulant"]["dominant_jumps"]

    # 3-Tier Inverse Distiller: unbalanced bipartite K_{4, 12} -> 2-color equitable quotient
    bip = np.zeros((16, 16), dtype=np.uint8)
    bip[:4, 4:] = 1
    bip[4:, :4] = 1
    bp_bip = distill_inverse_blueprint(ExactWitness(kind="graph_adj", n=16, data=bip))
    assert bp_bip["wl1_quotient"]["num_colors"] == 2
    assert bp_bip["wl1_quotient"]["is_equitable_exact"] is True
    assert bp_bip["pattern_class"] == "equitable_quotient_blowup"


# ---------------------------------------------------------------------------
# 3. Surgical Tight-Basin Quarantine, Adversarial Escape & Archive Tests
# ---------------------------------------------------------------------------


def test_surgical_quarantine_vs_near_tight_escape_and_archive() -> None:
    # Case A: True tight decoy K_n -> escape fails -> quarantined!
    decoy = _SyntheticTightDecoySpec()
    q_decoy = TightBasinQuarantine(known_tight_families=frozenset({"complete"}))
    k8 = np.ones((8, 8), dtype=np.uint8)
    np.fill_diagonal(k8, 0)
    w_k8 = ExactWitness(kind="graph_adj", n=8, data=k8, metadata={"family_id": "complete_K8"})
    res_k8 = decoy.check_exact(w_k8)
    assert res_k8.is_exact_tight is True
    is_q, esc = q_decoy.evaluate_and_maybe_quarantine(decoy, w_k8, res_k8, lineage_id="complete_K8")
    assert is_q is True
    assert esc is not None and esc.escaped is False
    assert q_decoy.is_quarantined("complete_K8") is True

    # Case B: Near-tight counterexample 1 edge flip from K_8 -> MUST escape & NOT quarantine!
    near = _SyntheticNearTightEscapeSpec()
    q_near = TightBasinQuarantine(known_tight_families=frozenset({"complete"}))
    res_near = near.check_exact(w_k8)
    assert res_near.is_exact_tight is True
    is_q2, esc2 = q_near.evaluate_and_maybe_quarantine(near, w_k8, res_near, lineage_id="complete_K8")
    assert is_q2 is False
    assert esc2 is not None and esc2.escaped is True
    assert esc2.best_exact is not None and esc2.best_exact.is_counterexample is True
    assert q_near.is_quarantined("complete_K8") is False

    # CVT-MAP-Elites + OperatorBandit serialization round-trip
    arch = CVTMapElitesArchive(n_cells=16, bd_dim=4, seed=42)
    e1 = CVTArchiveEntry("c1", "hash1", 1.2, (0.1, 0.2, 0.3, 0.4), "def generate(n, t): pass")
    e2 = CVTArchiveEntry("c2", "hash2", 2.5, (2.0, -1.0, 0.5, 0.1), "def generate(n, t): pass")
    ok1, _ = arch.add(e1)
    ok_dup, _ = arch.add(CVTArchiveEntry("c1_dup", "hash1", 9.9, (0.1, 0.2, 0.3, 0.4)))
    ok2, _ = arch.add(e2)
    assert ok1 is True and ok_dup is False and ok2 is True
    restored = CVTMapElitesArchive.from_dict(arch.to_dict())
    assert len(restored.cells) == len(arch.cells)
    parent = restored.sample_parent(seed=1)
    assert parent is not None

    bandit = OperatorBandit()
    arm = bandit.select_arm()
    rew = bandit.update(arm, score=1.5, baseline_score=1.0)
    assert rew > 0.0
    assert OperatorBandit.from_dict(bandit.to_dict()).pulls[arm] == 1


# ---------------------------------------------------------------------------
# 4. Pillar 2 Duality Seeder (<50 ms cache load)
# ---------------------------------------------------------------------------


def test_pillar2_duality_seeder_fast_load_and_ranking() -> None:
    t0 = time.perf_counter()
    seeder = Pillar2DualitySeeder()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0
    assert len(seeder.motifs) >= 12
    if DEFAULT_PILLAR2_JSON.is_file():
        assert seeder.loaded_from_cache is True
        assert seeder.n_fields_scanned >= 49
        assert elapsed_ms < 50.0

    seeds_s0 = seeder.suggest_explorer_seeds(
        domain="SGT", pathology_flags=["persistent_integrality_gap"], stagnation_rounds=0, limit=3
    )
    seeds_s2 = seeder.suggest_explorer_seeds(
        domain="SGT", pathology_flags=["persistent_integrality_gap"], stagnation_rounds=2, limit=3
    )
    assert len(seeds_s0) == 3
    assert len({m.construction_family for m in seeds_s0}) == 3
    assert [m.motif_id for m in seeds_s0] != [m.motif_id for m in seeds_s2]


# ---------------------------------------------------------------------------
# 5. Bi-Level Offline Synthesis + Synthetic N=203 Extrapolative Leap Test
# ---------------------------------------------------------------------------


def test_bilevel_offline_synthesis_extrapolative_leap_n203() -> None:
    spec = _SyntheticScalingLeapSpec()
    cfg = BiLevelConfig(
        n_train=(12, 18, 26, 38, 54),
        n_val=72,
        leap_sizes=(96, 128, 160, 203, 256),
        generations=2,
        population_per_gen=2,
        inner_theta_steps=12,
        time_budget_s=10.0,
        use_local_llm=False,
        seed=42,
    )
    res = BiLevelSynthesizer(spec, config=cfg).run()
    assert res.found_counterexample is True
    assert res.leaps_triggered >= 1
    assert res.counterexample_witness is not None
    assert res.counterexample_witness.n >= 190
    assert res.counterexample_exact is not None and res.counterexample_exact.is_counterexample is True
    assert res.llm_calls_used == 0


def test_bilevel_time_budget_and_unclamped_templates() -> None:
    from ce_engine.evolve.bilevel_evolve import _SEED_GRAPH_GENERATORS

    # Every built-in parametric template must pass AST sandbox & produce valid symmetric graphs
    for name, src, init_th in _SEED_GRAPH_GENERATORS:
        rep = validate_generator_source(src, require_evolve_block=True)
        assert rep.ok is True, f"Seed {name} failed AST sandbox: {rep.violations}"
        fn, _ = load_generator_callable(src)
        adj = fn(24, init_th)
        assert adj.shape == (24, 24)
        assert np.array_equal(adj, adj.T)
        assert int(np.trace(adj)) == 0
        if name in ("subcubic_chain", "cubic_truncated_polyhedron"):
            assert int(adj.sum(axis=1).max()) <= 3

    # Verify all general templates (incl. constant_path_hub_star) are present and structurally sound
    by_name = {n: (s, th) for n, s, th in _SEED_GRAPH_GENERATORS}
    for required_tmpl in (
        "constant_path_hub_star",
        "broom_kite_star",
        "star_of_stars",
        "clique_blowup",
        "cubic_truncated_polyhedron",
    ):
        assert required_tmpl in by_name

    # Verify constant_path_hub_star keeps path length L constant in N (independent of N!)
    cph_fn, _ = load_generator_callable(by_name["constant_path_hub_star"][0])
    adj_cph60 = cph_fn(60, (0.625, 0.5, 0.0))
    adj_cph203 = cph_fn(203, (0.625, 0.5, 0.0))
    assert adj_cph60.shape == (60, 60) and int(adj_cph60.sum()) // 2 == 59
    assert adj_cph203.shape == (203, 203) and int(adj_cph203.sum()) // 2 == 202
    # Constant L=12 means hub gets N-13 leaves (+2 path neighbors = N-11): grows linearly with N!
    assert int(adj_cph60.sum(axis=1).max()) == 60 - 11
    assert int(adj_cph203.sum(axis=1).max()) == 203 - 11

    # Verify 1/N asymptotic forecast ranks descending c_inf + a/N curves and ignores flat/increasing ones
    desc_ladder = [(n, -0.18 + 30.0 / n, -0.18 + 30.0 / n, 0.0) for n in (20, 26, 35, 46, 60)]
    inv_fit = BiLevelSynthesizer._asymptotic_inv_n_forecast(desc_ladder, max_open_n=256)
    assert inv_fit is not None
    assert inv_fit[0] == pytest.approx(-0.18 + 30.0 / 256.0, abs=1e-6)
    assert inv_fit[1] > 0.999
    flat_ladder = [(n, 0.0, 0.0, 0.0) for n in (20, 26, 35, 46, 60)]
    assert BiLevelSynthesizer._asymptotic_inv_n_forecast(flat_ladder, max_open_n=256) is None

    # Verify blind BiLevelSynthesizer discovers T0-2 counterexample via Extrapolative Leap from neutral seed
    from ce_engine.conjectures import get_spec

    t02_res = BiLevelSynthesizer(
        get_spec("T0-2"),
        config=BiLevelConfig(generations=2, population_per_gen=2, inner_theta_steps=20, time_budget_s=8.0, seed=42),
    ).run()
    assert t02_res.found_counterexample is True
    assert t02_res.leaps_triggered >= 1
    assert t02_res.counterexample_witness is not None and t02_res.counterexample_witness.n >= 160
    assert t02_res.counterexample_exact is not None and t02_res.counterexample_exact.is_counterexample is True

    # Verify broom_kite_star allows pure 1-sided broom (b_frac=0.0, a_frac=0.90) at N=203
    broom_fn, _ = load_generator_callable(by_name["broom_kite_star"][0])
    adj_broom = broom_fn(203, (0.90, 0.0, 0.0))
    assert adj_broom.shape == (203, 203)
    assert int(adj_broom.sum()) // 2 == 202
    assert int(adj_broom.sum(axis=1).max()) >= 175

    # Verify cubic_truncated_polyhedron produces exact 3-regular graph at N=24
    trunc_fn, _ = load_generator_callable(by_name["cubic_truncated_polyhedron"][0])
    adj_c24 = trunc_fn(24, (0.0, 0.2, 0.0))
    assert adj_c24.shape == (24, 24)
    assert np.all(adj_c24.sum(axis=1) == 3)

    # Verify star_of_stars produces valid depth-2 tree at N=26
    sos_fn, _ = load_generator_callable(by_name["star_of_stars"][0])
    adj_sos = sos_fn(26, (0.25, 0.85, 0.0))
    assert adj_sos.shape == (26, 26)
    assert int(adj_sos.sum()) // 2 == 25

    # Verify general_double_star_comet allows short bridge down to 2 at N=203 (unclamped!)
    comet_fn, _ = load_generator_callable(by_name["general_double_star_comet"][0])
    adj203 = comet_fn(203, (0.2, 0.5, 0.0))
    assert adj203.shape == (203, 203)
    assert int(adj203.sum()) // 2 == 202  # exact tree on 203 vertices!
    assert int(adj203.sum(axis=1).max()) >= 90  # heavy star tails, NOT clamped to 0.45!

    # Verify BaseConjectureSpec.fast_eval default & BiLevelConfig.time_budget_s deadline enforcement
    decoy = _SyntheticTightDecoySpec()
    k6 = np.ones((6, 6), dtype=np.uint8)
    np.fill_diagonal(k6, 0)
    assert decoy.fast_eval(ExactWitness(kind="graph_adj", n=6, data=k6)) == pytest.approx(0.0)

    t0 = time.perf_counter()
    res = BiLevelSynthesizer(
        decoy,
        config=BiLevelConfig(generations=20, population_per_gen=10, time_budget_s=0.4),
    ).run()
    assert time.perf_counter() - t0 < 3.0
    assert res.found_counterexample is False


# ---------------------------------------------------------------------------
# 6. BanditScheduler 4-Stage + SQLite Kill/Resume Integration Test
# ---------------------------------------------------------------------------


@dataclass
class _MockSolveResult:
    best_witness: ExactWitness | None
    best_exact: ExactCheckResult | None
    best_relaxed_loss: float
    integrality_gap: float
    per_n_margins: dict[int, float]


@dataclass
class _MockCertResult:
    passed: bool
    stage_reached: str = "lean_verified_mock"
    pos_lean_path: Path | None = None


def test_bandit_scheduler_kill_resume_and_demotion(tmp_path: Path) -> None:
    leap_spec = _SyntheticScalingLeapSpec("T-LEAP")
    decoy_spec = _SyntheticTightDecoySpec("T-DECOY")
    escape_spec = _SyntheticNearTightEscapeSpec()

    def _mock_solver(spec: Any, budget_s: float, seeds: Any) -> _MockSolveResult:
        _ = (budget_s, seeds)
        cid = spec.meta.conjecture_id
        if cid == "T-LEAP":
            per_n = {n: 5.25 - math.log(float(n)) for n in (16, 24, 36, 54, 80)}
            return _MockSolveResult(None, ExactCheckResult(True, 0.86, 0.86), 0.80, 0.06, per_n)
        # Tight decoy stays flat at 0.0
        per_n_flat = dict.fromkeys((16, 24, 36, 54, 80), 0.0)
        return _MockSolveResult(None, ExactCheckResult(True, 0.0, 0.0), 0.0, 0.0, per_n_flat)

    def _mock_certify(spec: Any, witness: ExactWitness, out_dir: Path, run_lean: bool) -> _MockCertResult:
        _ = (spec, witness, run_lean)
        p = out_dir / "mock_disproof.lean"
        p.write_text("-- mock verified\n", encoding="utf-8")
        return _MockCertResult(passed=True, pos_lean_path=p)

    def _mock_evolve(spec: Any, seed: int) -> Any:
        cfg = BiLevelConfig(
            n_train=(12, 18, 26, 38, 54),
            n_val=72,
            leap_sizes=(128, 203),
            generations=1,
            population_per_gen=2,
            inner_theta_steps=2,
            seed=seed,
        )
        return BiLevelSynthesizer(spec, config=cfg).run()

    state_dir = tmp_path / "hunt_state"
    cfg = SchedulerConfig(total_budget_min=10.0, run_lean_on_hit=False, seed=42)

    # First run: simulate abrupt kill after only 2 slices!
    sched1 = BanditScheduler(
        [escape_spec, decoy_spec, leap_spec],
        state_dir=state_dir,
        config=cfg,
        solver_fn=_mock_solver,
        certify_fn=_mock_certify,
        evolve_fn=_mock_evolve,
    )
    sum1 = sched1.run(max_slices=2)
    assert sum1.slices_executed_this_run == 2
    # Near-tight escape_spec should already be disproved in Stage 0 via 1-shot escape!
    assert "SYNTH-NEAR-TIGHT" in sum1.disproved_ids

    # Second run: fresh BanditScheduler instance resumes cleanly from SQLite
    sched2 = BanditScheduler(
        [escape_spec, decoy_spec, leap_spec],
        state_dir=state_dir,
        config=cfg,
        solver_fn=_mock_solver,
        certify_fn=_mock_certify,
        evolve_fn=_mock_evolve,
    )
    sum2 = sched2.run(max_slices=10)
    assert "SYNTH-NEAR-TIGHT" in sum2.disproved_ids
    assert "T-LEAP" in sum2.disproved_ids
    assert "T-DECOY" in (set(sum2.quarantined_ids) | set(sum2.demoted_ids))

    # Verify JSONL audit trail exists and parses cleanly
    lines = (state_dir / "slices.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == sum1.slices_executed_this_run + sum2.slices_executed_this_run
    assert all(isinstance(json.loads(ln), dict) for ln in lines)


# ---------------------------------------------------------------------------
# 7. CLI Smoke Tests (status & manifest)
# ---------------------------------------------------------------------------


def test_cli_status_and_manifest_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_manifest = tmp_path / "manifest_test.json"
    rc_m = cli_main(["manifest", "--out", str(out_manifest)])
    assert rc_m == 0
    assert out_manifest.is_file()
    out_text = capsys.readouterr().out
    parsed_m = json.loads(out_text)
    assert parsed_m["counts"]["vanguard_12"] == 12
    assert parsed_m["counts"]["queue_50"] == 50

    rc_s = cli_main(["status", "--manifest", str(out_manifest)])
    assert rc_s == 0
    parsed_s = json.loads(capsys.readouterr().out)
    assert "gpu_arbiter" in parsed_s
    assert parsed_s["manifest"]["present"] is True
