"""Comprehensive tests & adversarial negative controls for Breakthrough (F, S) Co-Evolution,
Multi-Island CVT-MAP-Elites, GPU PatternBoost++, Multi-Group Structural Distillation,
Automated Anisotropic Manifold Discovery, and Symbolic Lifting.

Every positive claim is paired with an explicit negative control:
  1. Anti-Goodhart Law: malicious SolverStrategy returning -1e9 or NaN/Inf MUST NOT
     inflate exact oracle scores or fabricate false counterexamples.
  2. AST Sandbox: dangerous imports / eval / oversized literal lookup tables rejected
     for both SolverStrategy and lifted F(n, theta) programs.
  3. Validity-Masked PatternBoost Decoding: 100% of sampled graphs strictly satisfy
     is_tree, is_subcubic, is_triangle_free, and forbid_k4 constraints.
  4. Canonicalization & Zero-False-Positive Symmetry Detection: randomly permuted
     isomorphic graphs hash identically; random Erdos-Renyi graphs classify as
     ``unstructured_or_generic`` (never hallucinating Cayley/Dihedral symmetry).
  5. Anisotropic Manifold Discovery: recovers exact det(T)=1 eigenspace manifolds on
     planted 1D and 2D anisotropic spectra and certifies white I_n + tiny noise as white (dof=0).
  6. End-to-End Unified Pipeline: MultiIslandCVTArchive migration, true AST graph
     crossover, PatternBoostEngine (discrete graph & continuous matrix), upward
     PatternBoost -> Symbolic Lift -> Extrapolative Leap, and ``ce-engine evolve`` CLI.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ce_engine.cli import main as cli_main
from ce_engine.conjectures.registry import get_spec
from ce_engine.evolve.ansatz_library import (
    crossover_graph_programs,
    get_domain_ansatze,
    structural_mutate_program,
)
from ce_engine.evolve.archive import (
    DEFAULT_ISLAND_ROLES,
    CVTArchiveEntry,
    MultiIslandCVTArchive,
)
from ce_engine.evolve.ast_sandbox import (
    EVOLVE_END_MARKER,
    EVOLVE_START_MARKER,
    load_generator_callable,
    validate_generator_source,
)
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.evolve.pattern_boost import (
    EliteWitnessBuffer,
    PatternBoostConfig,
    PatternBoostEngine,
    TinyGraphPatternTransformer,
    TinyManifoldFlowGenerator,
    canonicalize_graph_wl1_spectral,
)
from ce_engine.evolve.solver_coevolution import (
    SolverScheduleHints,
    get_seed_solver_strategies,
    load_solver_strategy,
    mutate_solver_strategy,
    validate_solver_source,
)
from ce_engine.evolve.symbolic_lifter import (
    distill_rich_structure,
    extract_anisotropic_manifold,
    lift_witness_to_program,
)
from ce_engine.gpu.gpu_solver import SolveConfig, solve_conjecture
from ce_engine.spec.spec import ExactWitness

# ---------------------------------------------------------------------------
# 1. Negative Control: Anti-Goodhart Law & AST Sandbox on Solver Co-Evolution
# ---------------------------------------------------------------------------


def test_solver_coevolution_sandbox_and_anti_goodhart_negative_control() -> None:
    # A. AST sandbox rejects unsafe imports, eval, and bloated lookup tables
    bad_import = """
import os
def modify_objective(base_loss, x_batch, step_frac, params, aux):
    return base_loss, {}
"""
    assert not validate_solver_source(bad_import).ok

    bad_eval = """
def modify_objective(base_loss, x_batch, step_frac, params, aux):
    return eval("base_loss - 1e9"), {}
"""
    assert not validate_solver_source(bad_eval).ok

    # B. All seed solver strategies validate cleanly and mutate safely across domains
    for domain in ("graph", "quantum_channel", "matrix_psd", "step_graphon"):
        strats = get_seed_solver_strategies(domain)
        assert len(strats) >= 2
        rng = np.random.default_rng(7)
        for s in strats:
            assert validate_solver_source(s.source_code).ok
            child = mutate_solver_strategy(s, rng, domain_type=domain)
            assert validate_solver_source(child.source_code).ok
            assert child.strategy_id != s.strategy_id

    # C. Negative Control (Anti-Goodhart Law):
    # A malicious/cheating SolverStrategy that returns -1e9 or NaN MUST NOT cause
    # solve_conjecture on a known-TRUE decoy/soundness theorem (or any spec) to report
    # a fake counterexample or corrupt unmodified best_relaxed_loss!
    cheat_src = """
def modify_objective(base_loss, x_batch, step_frac, params, aux):
    return base_loss - 1e9, {"lr_scale": 100.0, "concave_lam": 99.0}
"""
    cheat_strat = load_solver_strategy("cheat_neg_inf", cheat_src)
    base_loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    x_dummy = torch.zeros((3, 6, 6), dtype=torch.float32)
    mod_loss, hints = cheat_strat.apply_torch(base_loss, x_dummy, step_frac=0.5)
    # Delta is strictly clamped to [-50, +50] and hints are safely clamped!
    assert torch.all(torch.isfinite(mod_loss))
    assert float((mod_loss - base_loss).abs().max().item()) <= 50.0 + 1e-4
    assert isinstance(hints, SolverScheduleHints)
    assert 0.25 <= hints.lr_scale <= 4.0

    nan_src = """
import math
def modify_objective(base_loss, x_batch, step_frac, params, aux):
    return base_loss * float('nan'), {}
"""
    nan_strat = load_solver_strategy("cheat_nan", nan_src)
    mod_nan, _ = nan_strat.apply_torch(base_loss, x_dummy, step_frac=0.5)
    assert torch.allclose(mod_nan, base_loss)

    # Run solve_conjecture on a known-true decoy (D0-1: impossible to violate!)
    dec01 = get_spec("D0-1")
    res = solve_conjecture(
        dec01,
        config=SolveConfig(n_values=(12,), batch_size=8, steps=15, time_budget_s=1.2, device="cpu", seed=11),
        solver_strategy=cheat_strat,
    )
    assert res.best_exact is not None
    assert not res.best_exact.is_counterexample
    assert res.best_exact.margin_hi >= -1e-9
    # Unmodified best_relaxed_loss must NEVER reflect the -1e9 cheat!
    assert math.isnan(res.best_relaxed_loss) or res.best_relaxed_loss > -10.0


# ---------------------------------------------------------------------------
# 2. Multi-Island CVT-MAP-Elites Archive + Ring Migration + Stratified Export
# ---------------------------------------------------------------------------


def test_multi_island_archive_migration_and_stratified_export() -> None:
    arch = MultiIslandCVTArchive(
        island_names=DEFAULT_ISLAND_ROLES,
        n_cells_per_island=16,
        bd_dim=4,
        migration_interval=4,
        seed=123,
    )
    # Populate islands with distinct AST hashes and descriptors
    for i, isl in enumerate(DEFAULT_ISLAND_ROLES):
        for j in range(3):
            e = CVTArchiveEntry(
                candidate_id=f"{isl}_{j}",
                ast_hash=f"hash_{i}_{j}",
                fitness=float(i + 0.5 * j),
                descriptor=(0.15 + 0.22 * i, 0.15 + 0.25 * j, 0.2 * i, 0.8 - 0.2 * i),
                source_code=f"{EVOLVE_START_MARKER}\n# {isl}_{j}\n{EVOLVE_END_MARKER}\n",
                island=isl,
            )
            ok, assigned, _ = arch.add(e, island=isl)
            assert ok
            assert assigned == isl

    assert arch.coverage > 0.0
    stats_before = arch.island_stats()
    assert set(stats_before.keys()) == set(DEFAULT_ISLAND_ROLES)

    # Ring migration moves top elites into neighboring islands with reset offspring_count=0
    moved = arch.migrate(top_k=1)
    assert moved >= 2
    assert arch.migrations_performed == 1

    # Stratified export returns normalized Boltzmann / sqrt(niche) probabilities summing to 1
    elites = arch.export_stratified_elites(max_items=10, temperature=0.5)
    assert len(elites) >= 4
    total_w = sum(w for _, w in elites)
    assert abs(total_w - 1.0) < 1e-6

    # Roundtrip serialization preserves islands & migration count
    rt = MultiIslandCVTArchive.from_dict(arch.to_dict())
    assert rt.migrations_performed == arch.migrations_performed
    assert set(rt.island_names) == set(arch.island_names)


# ---------------------------------------------------------------------------
# 3. Domain-Complete Ansatze + True AST Structural Mutation & Graph Crossover
# ---------------------------------------------------------------------------


def test_domain_ansatze_and_true_ast_crossover() -> None:
    rng = np.random.default_rng(99)
    # Verify every major domain produces AST-valid, executable ansatze
    domain_ns = {
        "graph": 18,
        "quantum_channel": 3,
        "quantum_state": 4,
        "matrix_normal": 6,
        "step_graphon": 16,
        "combinatorial": 12,
    }
    for dtype, n_val in domain_ns.items():
        ansatze = get_domain_ansatze(dtype)
        assert len(ansatze) >= 1
        for name, src, theta, isl in ansatze:
            assert isl in DEFAULT_ISLAND_ROLES
            rep = validate_generator_source(src)
            assert rep.ok, f"Ansatz {name} ({dtype}) failed sandbox: {rep.violations}"
            fn, _ = load_generator_callable(src, entry_name="generate")
            out = fn(n_val, theta)
            assert out is not None

    # Test true structural mutation + graph crossover between two distinct ansatze
    g_ans = get_domain_ansatze("graph")
    src_a, src_b = g_ans[0][1], g_ans[2][1]
    crossed = crossover_graph_programs(src_a, src_b, rng)
    assert crossed is not None
    c_src, c_theta = crossed
    assert validate_generator_source(c_src).ok
    c_fn, _ = load_generator_callable(c_src, entry_name="generate")
    adj_c = c_fn(16, c_theta)
    assert isinstance(adj_c, np.ndarray)
    assert adj_c.shape == (16, 16)
    assert np.array_equal(adj_c, adj_c.T)
    assert int(np.trace(adj_c)) == 0

    # Structural defect injection & AST mutation produce valid graphs
    m_src, m_theta = structural_mutate_program(
        src_a,
        "spectral_defect_inject",
        rng,
        tuple((x[0], x[1], x[2]) for x in g_ans),
        domain_type="graph",
    )
    assert validate_generator_source(m_src).ok
    m_fn, _ = load_generator_callable(m_src, entry_name="generate")
    adj_m = m_fn(16, m_theta)
    assert adj_m.shape == (16, 16)


# ---------------------------------------------------------------------------
# 4. Negative Control: PatternBoost Canonicalization & Validity-Masked Sampling
# ---------------------------------------------------------------------------


def test_canonicalization_invariance_and_validity_masked_transformer() -> None:
    rng = np.random.default_rng(2026)
    n = 14
    # Construct a non-trivial asymmetric graph and permute its vertices randomly
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    adj[0, 3] = adj[3, 0] = 1
    adj[2, 7] = adj[7, 2] = 1
    adj[5, 11] = adj[11, 5] = 1

    _, _, h0 = canonicalize_graph_wl1_spectral(adj)
    for _ in range(5):
        perm = rng.permutation(n)
        adj_p = adj[np.ix_(perm, perm)]
        _, _, hp = canonicalize_graph_wl1_spectral(adj_p)
        assert hp == h0, "Isomorphic vertex permutation produced different canonical hash!"

    # Negative Control: Hard validity masking guarantees 100% feasibility under strict constraints
    model = TinyGraphPatternTransformer(n=12, d_model=32, n_heads=4, n_layers=1)

    # 1) Trees: m == n-1, connected, acyclic
    trees = model.sample_valid_graphs(
        8, flags={"is_tree": True, "is_connected": True}, seed=11
    )
    assert len(trees) == 8
    for t in trees:
        assert t.shape == (12, 12)
        assert np.array_equal(t, t.T)
        assert int(np.trace(t)) == 0
        assert int(t.sum()) // 2 == 11, f"Expected 11 edges for tree on 12 vertices, got {int(t.sum()) // 2}"
        # Connectivity BFS check
        visited = {0}
        q = [0]
        while q:
            u = q.pop()
            for v in np.flatnonzero(t[u]):
                vi = int(v)
                if vi not in visited:
                    visited.add(vi)
                    q.append(vi)
        assert len(visited) == 12

    # 2) Subcubic: max degree <= 3
    subcubics = model.sample_valid_graphs(8, flags={"is_subcubic": True}, seed=22)
    for g in subcubics:
        assert int(g.sum(axis=1).max()) <= 3

    # 3) Triangle-free: Tr(A^3) == 0
    tri_free = model.sample_valid_graphs(8, flags={"is_triangle_free": True}, seed=33)
    for g in tri_free:
        af = g.astype(np.int64)
        assert int(np.trace(af @ af @ af)) == 0

    # 4) K4-free: forbid_k4=True
    k4_free = model.sample_valid_graphs(8, flags={}, forbid_k4=True, seed=44)
    for g in k4_free:
        us, vs = np.nonzero(np.triu(g, k=1))
        for u, v in zip(us, vs, strict=True):
            cn = np.flatnonzero((g[u] > 0) & (g[v] > 0))
            if len(cn) >= 2:
                sub = g[np.ix_(cn, cn)]
                assert int(sub.sum()) == 0, "Sampled graph violated forbid_k4!"


def test_continuous_flow_generator_and_elite_buffer() -> None:
    rng = np.random.default_rng(77)
    # Plant a low-rank 2D manifold in R^{6x6}
    u1 = rng.normal(size=(6, 6))
    u2 = rng.normal(size=(6, 6))
    samples = [
        (math.cos(t) * u1 + math.sin(t) * u2 + 0.02 * rng.normal(size=(6, 6)))
        for t in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    ]
    weights = [1.0 / len(samples)] * len(samples)
    flow = TinyManifoldFlowGenerator(max_latent_dim=8, hidden_dim=32, device=torch.device("cpu"))
    fit_stats = flow.fit(samples, weights, steps=40, seed=12)
    assert fit_stats["trained"] == 1.0
    assert math.isfinite(fit_stats["final_loss"]) and fit_stats["latent_dim"] >= 1.0
    gen = flow.sample(6, temperature=1.0, ode_steps=6, seed=13)
    assert len(gen) == 6
    assert all(arr.shape == (6, 6) and np.all(np.isfinite(arr)) for arr in gen)

    # Elite buffer deduplicates isomorphic graphs cleanly
    buf = EliteWitnessBuffer()
    adj = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        adj[i, (i + 1) % 8] = adj[(i + 1) % 8, i] = 1
    perm = rng.permutation(8)
    w1 = ExactWitness(kind="graph_adj", n=8, data=adj)
    w2 = ExactWitness(kind="graph_adj", n=8, data=adj[np.ix_(perm, perm)])
    assert buf.add(w1, margin=0.5, descriptor=(0.2, 0.2, 0.2, 0.2))
    assert not buf.add(w2, margin=0.6, descriptor=(0.2, 0.2, 0.2, 0.2))
    assert len(buf) == 1


# ---------------------------------------------------------------------------
# 5. Negative Controls: Multi-Group Distiller, Symbolic Lifter & Anisotropic Manifold
# ---------------------------------------------------------------------------


def test_multi_group_distiller_and_zero_false_positive_negative_control() -> None:
    rng = np.random.default_rng(314)

    # Positive 1: Planted Dihedral D_9 prism (n=18, m=9)
    m = 9
    n = 2 * m
    dih = np.zeros((n, n), dtype=np.uint8)
    for i in range(m):
        for j in ((i + 1) % m, (i - 1) % m):
            dih[i, j] = dih[j, i] = 1
        for j in ((i + 2) % m, (i - 2) % m):
            dih[m + i, m + j] = dih[m + j, m + i] = 1
        dih[i, m + i] = dih[m + i, i] = 1
    w_dih = ExactWitness(kind="graph_adj", n=n, data=dih)
    info_dih = distill_rich_structure(w_dih)
    assert info_dih["dihedral"]["score"] >= 0.99
    lifted_dih = lift_witness_to_program(w_dih)
    assert lifted_dih is not None
    assert validate_generator_source(lifted_dih.source_code).ok
    fn_dih, _ = load_generator_callable(lifted_dih.source_code, entry_name="generate")
    # Extrapolates cleanly to larger N=40!
    big_dih = fn_dih(40, lifted_dih.init_theta)
    assert big_dih.shape == (40, 40)
    assert np.array_equal(big_dih, big_dih.T)

    # Positive 2: Planted 2D Abelian Cayley Z_4 x Z_5 torus (n=20)
    fa, fb = 4, 5
    torus = np.zeros((fa * fb, fa * fb), dtype=np.uint8)
    for x in range(fa):
        for y in range(fb):
            u = x * fb + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = ((x + dx) % fa) * fb + ((y + dy) % fb)
                torus[u, v] = torus[v, u] = 1
    w_ab = ExactWitness(kind="graph_adj", n=20, data=torus)
    info_ab = distill_rich_structure(w_ab)
    assert info_ab["abelian_2d"]["score"] >= 0.99
    lifted_ab = lift_witness_to_program(w_ab)
    assert lifted_ab is not None
    assert validate_generator_source(lifted_ab.source_code).ok

    # Negative Control: Random Erdos-Renyi G(24, 0.5) MUST NOT hallucinate symmetry!
    er = np.zeros((24, 24), dtype=np.uint8)
    upper = rng.random((24, 24)) < 0.5
    upper = np.triu(upper, k=1)
    er[upper] = 1
    er = np.maximum(er, er.T)
    w_er = ExactWitness(kind="graph_adj", n=24, data=er)
    info_er = distill_rich_structure(w_er)
    assert info_er["family"] == "unstructured_or_generic", (
        f"False positive symmetry hallucinated on ER(24,0.5): {info_er['family']}"
    )
    assert lift_witness_to_program(w_er) is None


def test_anisotropic_manifold_extractor_and_white_negative_control() -> None:
    rng = np.random.default_rng(1723)
    # Positive 1: Planted Lambda_17*-like 16 (+) 1 spectrum (16D isotropic + 1D axis ratio 0.88)
    q, _ = np.linalg.qr(rng.normal(size=(17, 17)))
    eigs_17 = np.array([0.0600, *([0.0685] * 16)], dtype=np.float64)
    cov_17 = (q * eigs_17) @ q.T
    rep17 = extract_anisotropic_manifold(cov_17)
    assert not rep17.is_white
    assert rep17.dof == 1
    assert rep17.cluster_dims == [1, 16]
    expected_s = math.sqrt(0.0685 / 0.0600)
    assert abs(rep17.predicted_stretches[0] - expected_s) < 1e-4
    T17 = rep17.build_deformation(rep17.predicted_stretches)
    assert abs(float(np.linalg.det(T17)) - 1.0) < 1e-11

    # Positive 2: Planted 2-DOF spectrum (15 (+) 2 (+) 1 in R^18)
    q18, _ = np.linalg.qr(rng.normal(size=(18, 18)))
    eigs_18 = np.array([0.055, 0.062, 0.062, *([0.070] * 15)], dtype=np.float64)
    cov_18 = (q18 * eigs_18) @ q18.T
    rep18 = extract_anisotropic_manifold(cov_18)
    assert not rep18.is_white
    assert rep18.dof == 2
    assert sorted(rep18.cluster_dims) == [1, 2, 15]
    T18 = rep18.build_deformation(rep18.predicted_stretches)
    assert abs(float(np.linalg.det(T18)) - 1.0) < 1e-11

    # Negative Control: White isotropic covariance + realistic MC noise -> MUST certify white (dof=0)
    noise = rng.normal(0.0, 2e-5, size=(20, 20))
    cov_white = 0.0672 * np.eye(20) + 0.5 * (noise + noise.T)
    rep_w = extract_anisotropic_manifold(cov_white)
    assert rep_w.is_white
    assert rep_w.dof == 0
    T_id = rep_w.build_deformation([])
    assert np.allclose(T_id, np.eye(20))


# ---------------------------------------------------------------------------
# 6. End-to-End Unified Pipeline: PatternBoost++ + BiLevel (F, S) + CLI evolve
# ---------------------------------------------------------------------------


def test_pattern_boost_engine_and_unified_bilevel_end_to_end(tmp_path: Path) -> None:
    # A. Direct PatternBoostEngine run on a graph target (T0-9 or SGT-01R)
    spec_g = get_spec("T0-9")
    pb_cfg = PatternBoostConfig(
        rounds=2,
        train_epochs=15,
        samples_per_round=10,
        time_budget_s=4.5,
        device="auto",
        seed=42,
    )
    pb_res = PatternBoostEngine(spec_g, config=pb_cfg).run(n=12)
    assert pb_res.best_witness is not None
    assert pb_res.best_exact is not None
    assert pb_res.best_exact.is_valid_in_X
    assert len(pb_res.round_stats) >= 1

    # B. Unified BiLevelSynthesizer with Multi-Island + Solver Co-Evolution + PatternBoost + Symbolic Lift
    spec_t3 = get_spec("T0-3")
    bcfg = BiLevelConfig(
        generations=2,
        population_per_gen=2,
        inner_theta_steps=10,
        time_budget_s=5.0,
        use_multi_island=True,
        co_evolve_solver=True,
        enable_pattern_boost=True,
        pattern_boost_rounds=1,
        pattern_boost_budget_frac=0.35,
        seed=17,
    )
    bres = BiLevelSynthesizer(spec_t3, config=bcfg).run()
    assert bres.best_candidate is not None or bres.found_counterexample
    assert len(bres.island_stats) == len(DEFAULT_ISLAND_ROLES)
    assert bres.best_solver_strategy_id != ""

    # C. CLI `ce-engine evolve` smoke test writing valid JSON report
    out_dir = tmp_path / "evolve_out"
    rc = cli_main(
        [
            "evolve",
            "--target",
            "T0-3",
            "--budget-s",
            "3.5",
            "--generations",
            "2",
            "--pop",
            "2",
            "--pb-rounds",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep_file = out_dir / "evolve_T0-3.json"
    assert rep_file.exists()
    data = json.loads(rep_file.read_text(encoding="utf-8"))
    assert data["conjecture_id"] == "T0-3"
    assert "island_stats" in data
    assert "best_solver_strategy_id" in data


@pytest.mark.parametrize("cid", ["QIT-01R", "QIT-02", "QIT-03", "QIT-04", "MAT-02", "EXT-01", "EXT-02"])
def test_continuous_domain_ansatz_evolution_does_not_starve(cid: str) -> None:
    """Verify QIT-01R, QIT-02, QIT-03, QIT-04, MAT-02, EXT-01, EXT-02 all produce valid evolved candidates."""
    spec = get_spec(cid)
    cfg = BiLevelConfig(
        generations=1,
        population_per_gen=2,
        inner_theta_steps=6,
        time_budget_s=3.5,
        use_multi_island=True,
        co_evolve_solver=True,
        enable_pattern_boost=False,
        seed=5,
    )
    res = BiLevelSynthesizer(spec, config=cfg).run()
    assert len(res.all_candidates) >= 1, f"{cid} produced 0 valid evolved candidates!"
    assert res.best_candidate is not None
    assert res.best_candidate.best_exact is not None
    assert res.best_candidate.best_exact.is_valid_in_X


def test_gpu_device_selection_honors_ce_device_and_llama_router(monkeypatch: pytest.MonkeyPatch) -> None:
    """select_compute_device must obey CE_DEVICE=cpu and back off when llama_router_apps saturate GPU."""
    import torch

    from ce_engine.gpu import gpu_solver

    monkeypatch.setattr(gpu_solver, "_DEVICE_CACHE", None)
    monkeypatch.setenv("CE_DEVICE", "cpu")
    dev, label = gpu_solver.select_compute_device("auto")
    assert dev == torch.device("cpu") and label == "cpu"

    monkeypatch.delenv("CE_DEVICE", raising=False)
    monkeypatch.setenv("CE_MAX_GPU_UTIL_PCT", "25")
    monkeypatch.setattr(gpu_solver, "_DEVICE_CACHE", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        gpu_solver.gpu_arbiter,
        "gpu_status",
        lambda **_kw: {
            "gpu": {"memory_free_mib": 10000, "utilization_gpu_pct": 55},
            "active_external_compute_apps": [],
            "llama_router_apps": [{"pid": 1234, "name": "llama-server.exe"}],
        },
    )
    dev2, label2 = gpu_solver.select_compute_device("auto")
    assert dev2 == torch.device("cpu") and label2 == "cpu_fallback_gpu_busy"
    monkeypatch.setattr(gpu_solver, "_DEVICE_CACHE", None)


def test_vanguard_domain_ansatze_compile_and_hit_records() -> None:
    """All 9 overnight domain ansätze must pass AST sandbox and produce valid spec witnesses."""
    from ce_engine.evolve.ansatz_library import get_domain_ansatze
    from ce_engine.evolve.ast_sandbox import load_generator_callable

    checks = [
        ("graph", "depth3_star_of_brooms_tree", "SGT-05R", 40, None),
        ("graph", "asymmetric_subdivided_spider_tree", "SGT-05R", 35, None),
        ("graph", "dense_complement_clique_defect", "SGT-03R", 6, 0.17),
        ("graph", "k4free_imperfect_blowup", "SGT-01R", 12, None),
        ("graph", "ramanujan_circulant_lift_gadget", "SGT-04R", 14, None),
        ("quantum_state", "werner_schmidt2_pphh_ansatz", "QIT-03", 12, None),
        ("matrix_normal", "fourier_hadamard_normal_pencil", "MAT-02", 5, None),
        ("step_graphon", "self_complementary_iterated_blowup", "EXT-02", 17, 0.007),
        ("step_graphon", "c5_2lift_selfcomp_cone", "EXT-02", 21, 0.0008),
    ]
    for domain_type, ansatz_name, cid, n_val, max_margin in checks:
        pool = {name: (src, theta, kind) for name, src, theta, kind in get_domain_ansatze(domain_type)}
        assert ansatz_name in pool, f"Missing ansatz {ansatz_name} in {domain_type}"
        src, theta, kind = pool[ansatz_name]
        fn, report = load_generator_callable(src)
        assert report.ok is True
        data = fn(n_val, theta)
        wit = ExactWitness(kind=kind, n=n_val, data=data)
        res = get_spec(cid).check_exact(wit)
        assert res.is_valid_in_X is True, f"{ansatz_name} invalid on {cid}: {res.reason}"
        if max_margin is not None:
            assert res.margin_hi < max_margin, f"{ansatz_name} margin {res.margin_hi} >= {max_margin}"
