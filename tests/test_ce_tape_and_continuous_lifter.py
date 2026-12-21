"""Tests for CE-TAPE continuous/combinatorial symbolic lifters, mechanism fusion, and Teacher-Aware evolution."""

from __future__ import annotations

import numpy as np
import pytest

from ce_engine.conjectures.registry import get_spec
from ce_engine.evolve.ansatz_library import (
    crossover_domain_programs,
    get_domain_ansatze,
    structural_mutate_program,
)
from ce_engine.evolve.archive import CVTArchiveEntry, MultiIslandCVTArchive
from ce_engine.evolve.ast_sandbox import load_generator_callable, validate_generator_source
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.evolve.symbolic_lifter import distill_rich_structure, lift_witness_to_program
from ce_engine.evolve.tape import (
    PopulationAnalyzer,
    TapePopulationRecord,
    TeacherReferenceBank,
    compute_teacher_alignment,
    pareto_nondominated_sort,
    select_pareto_indices,
)
from ce_engine.spec.spec import ExactWitness


def _make_ansatz_witness(domain_type: str, ansatz_name: str, n: int) -> tuple[str, ExactWitness]:
    by_name = {name: (src, th) for name, src, th, _isl in get_domain_ansatze(domain_type)}
    src, th = by_name[ansatz_name]
    fn, _ = load_generator_callable(src, entry_name="generate")
    return src, ExactWitness(kind=domain_type, n=n, data=fn(n, th), metadata={"seed": ansatz_name})


def test_qit04_symbolic_lift_and_scale_extrapolation() -> None:
    """QIT-04 spherical elite lifts to compact <=32-literal program scaling cleanly from m=10 to m=64."""
    spec = get_spec("QIT-04")
    _, wit = _make_ansatz_witness("combinatorial", "fibonacci_polyhedron_grothendieck", 10)
    info = distill_rich_structure(wit)
    assert info["family"] == "grothendieck_spherical_frame"
    assert info["corr_align"] >= 0.4
    assert "thresh" in info["invariants"]

    lifted = lift_witness_to_program(wit, spec)
    assert lifted is not None
    assert lifted.family == "grothendieck_spherical_frame"

    rep = validate_generator_source(lifted.source_code)
    assert rep.ok, rep.violations
    assert rep.max_literal_numeric_len <= 32
    assert rep.size_branch_count <= 2

    gen_fn, _ = load_generator_callable(lifted.source_code, entry_name="generate")
    for m in (10, 18, 24):
        out = gen_fn(m, lifted.init_theta)
        ex = spec.check_exact(ExactWitness(kind="combinatorial", n=m, data=out))
        assert ex.is_valid_in_X, f"Lifted QIT-04 invalid at m={m}: {ex.reason}"

    # Verify clean extrapolation at m=64 (shapes and unit sphere rows)
    out64 = gen_fn(64, lifted.init_theta)
    assert np.asarray(out64["M"]).shape == (64, 64)
    assert int(np.abs(out64["M"]).sum()) > 0
    u_norms = np.linalg.norm(np.asarray(out64["U"]), axis=1)
    assert np.allclose(u_norms, 1.0, atol=1e-6)


def test_mat01_anisotropic_fullrank_psd_symbolic_lift() -> None:
    """Full-rank anisotropic MAT-01 Hermitian PSD elite (eff_rank > n/2) lifts cleanly and validates."""
    spec = get_spec("MAT-01")
    _, wit = _make_ansatz_witness("matrix_psd", "nonabelian_subgroup_gram_psd", 8)
    arr = np.asarray(wit.data, dtype=np.complex128)
    # Add small non-degenerate full-rank ridge so eff_rank == 8 (> n // 2) while preserving anisotropy
    arr = arr + 0.04 * np.eye(8, dtype=np.complex128)
    arr = arr * (8.0 / float(np.real(np.trace(arr))))
    wit_full = ExactWitness(kind="matrix_psd", n=8, data=arr)

    info = distill_rich_structure(wit_full)
    assert info["family"] == "anisotropic_hermitian_psd"
    assert info["effective_rank"] > 4
    assert info["anisotropy_ratio"] > 2.0

    lifted = lift_witness_to_program(wit_full, spec)
    assert lifted is not None
    assert lifted.family == "anisotropic_hermitian_psd"
    rep = validate_generator_source(lifted.source_code)
    assert rep.ok, rep.violations
    assert rep.max_literal_numeric_len <= 32

    gen_fn, _ = load_generator_callable(lifted.source_code, entry_name="generate")
    for n in (6, 8):
        mat = gen_fn(n, lifted.init_theta)
        ex = spec.check_exact(ExactWitness(kind="matrix_psd", n=n, data=mat))
        assert ex.is_valid_in_X, f"Lifted MAT-01 invalid at n={n}: {ex.reason}"


def test_qit01r_stiefel_kraus_symbolic_lift() -> None:
    """QIT-01R rank-3 qutrit Kraus pair lifts to exact CPTP Stiefel generator passing dual SDP verifier."""
    spec = get_spec("QIT-01R")
    _, wit = _make_ansatz_witness("quantum_channel", "holevo_werner_qutrit_kraus_pair", 3)
    info = distill_rich_structure(wit)
    assert info["family"] == "stiefel_kraus_channel_pair"
    assert info["r_phi"] == 3
    assert info["r_psi"] == 3

    lifted = lift_witness_to_program(wit, spec)
    assert lifted is not None
    assert lifted.family == "stiefel_kraus_channel_pair"
    rep = validate_generator_source(lifted.source_code)
    assert rep.ok, rep.violations
    assert rep.max_literal_numeric_len <= 32

    gen_fn, _ = load_generator_callable(lifted.source_code, entry_name="generate")
    out = gen_fn(3, lifted.init_theta)
    cptp_phi = sum((k.conj().T @ k for k in out["K_phi"]), np.zeros((3, 3), dtype=np.complex128))
    assert np.allclose(cptp_phi, np.eye(3), atol=1e-10)
    assert abs(float(np.linalg.norm(out["psi_state"])) - 1.0) < 1e-10
    ex = spec.check_exact(ExactWitness(kind="quantum_channel", n=3, data=out))
    assert ex.is_valid_in_X, f"Lifted QIT-01R invalid: {ex.reason}"


def test_mat02_geodesic_unitary_symbolic_lift() -> None:
    """MAT-02 Fourier-Hadamard normal pencil lifts to exact unitary + non-collinear spectra across n=4..7."""
    spec = get_spec("MAT-02")
    _, wit = _make_ansatz_witness("matrix_normal", "fourier_hadamard_normal_pencil", 5)
    info = distill_rich_structure(wit)
    assert info["family"] == "geodesic_unitary_normal_pencil"
    assert info["perm_dist"] > 0.05

    lifted = lift_witness_to_program(wit, spec)
    assert lifted is not None
    assert lifted.family == "geodesic_unitary_normal_pencil"
    rep = validate_generator_source(lifted.source_code)
    assert rep.ok, rep.violations
    assert rep.max_literal_numeric_len <= 32

    gen_fn, _ = load_generator_callable(lifted.source_code, entry_name="generate")
    for n in (4, 5, 6):
        out = gen_fn(n, lifted.init_theta)
        u = np.asarray(out["U"], dtype=np.complex128)
        assert np.allclose(u.conj().T @ u, np.eye(n), atol=1e-10)
        ex = spec.check_exact(ExactWitness(kind="matrix_normal", n=n, data=out))
        assert ex.is_valid_in_X, f"Lifted MAT-02 invalid at n={n}: {ex.reason}"


def test_continuous_lifter_hard_negatives() -> None:
    """Isotropic/white, uncorrelated random, trivial unital, permutation, and NaN inputs MUST NOT lift."""
    rng = np.random.default_rng(12345)

    # 1. Isotropic/white identity MAT-01 matrix
    iso = np.eye(8, dtype=np.complex128) + 1e-4 * rng.normal(size=(8, 8))
    iso = 0.5 * (iso + iso.conj().T)
    assert lift_witness_to_program(ExactWitness(kind="matrix_psd", n=8, data=iso)) is None

    # 2. Uncorrelated random QIT-04 M vs independent U, V
    u_rand = rng.normal(size=(12, 3))
    u_rand /= np.linalg.norm(u_rand, axis=1, keepdims=True)
    v_rand = rng.normal(size=(12, 3))
    v_rand /= np.linalg.norm(v_rand, axis=1, keepdims=True)
    m_rand = rng.integers(-2, 3, size=(12, 12))
    assert (
        lift_witness_to_program(ExactWitness(kind="combinatorial", n=12, data={"M": m_rand, "U": u_rand, "V": v_rand}))
        is None
    )

    # 3. Trivial identity QIT-01R channel + product state
    psi_prod = np.zeros(9, dtype=np.complex128)
    psi_prod[0] = 1.0
    triv_q = {
        "K_phi": [np.eye(3, dtype=np.complex128)],
        "K_psi": [np.eye(3, dtype=np.complex128)],
        "psi_state": psi_prod,
    }
    assert lift_witness_to_program(ExactWitness(kind="quantum_channel", n=3, data=triv_q)) is None

    # 4. Permutation matrix + collinear spectra on MAT-02 (tight trivial locus)
    p_mat = np.roll(np.eye(5, dtype=np.complex128), 1, axis=0)
    col_a = np.linspace(1.0, 5.0, 5).astype(np.complex128)
    col_b = np.linspace(-2.0, 2.0, 5).astype(np.complex128)
    assert (
        lift_witness_to_program(
            ExactWitness(kind="matrix_normal", n=5, data={"U": p_mat, "alpha": col_a, "beta": col_b})
        )
        is None
    )

    # 5. NaN corrupted matrix / dict inputs
    nan_mat = np.full((6, 6), np.nan, dtype=np.complex128)
    assert lift_witness_to_program(ExactWitness(kind="matrix_psd", n=6, data=nan_mat)) is None
    assert (
        lift_witness_to_program(
            ExactWitness(kind="combinatorial", n=6, data={"M": np.full((6, 6), np.nan), "U": u_rand[:6], "V": v_rand[:6]})
        )
        is None
    )


@pytest.mark.parametrize(
    ("cid", "domain_type", "pair_names", "n"),
    [
        ("QIT-04", "combinatorial", ("cyclotomic_grothendieck_matrix", "fibonacci_polyhedron_grothendieck"), 10),
        ("MAT-01", "matrix_psd", ("nonabelian_subgroup_gram_psd", ""), 6),
        ("QIT-01R", "quantum_channel", ("stiefel_nonunital_kraus_pair", "holevo_werner_qutrit_kraus_pair"), 3),
        ("MAT-02", "matrix_normal", ("normal_interlaced_unitary_pencil", "fourier_hadamard_normal_pencil"), 4),
    ],
)
def test_continuous_domain_mechanism_fusion_valid_and_bounded(
    cid: str,
    domain_type: str,
    pair_names: tuple[str, str],
    n: int,
) -> None:
    """crossover_domain_programs fuses continuous parents into valid in-X programs and blocks double nesting."""
    spec = get_spec(cid)
    by_name = {name: src for name, src, _th, _isl in get_domain_ansatze(domain_type)}
    src_a = by_name[pair_names[0]]
    if pair_names[1]:
        src_b = by_name[pair_names[1]]
    else:
        # Pair single domain seed with its own symbolically lifted sibling
        _, wit_a = _make_ansatz_witness(domain_type, pair_names[0], n)
        lifted = lift_witness_to_program(wit_a, spec)
        assert lifted is not None
        src_b = lifted.source_code

    rng = np.random.default_rng(77)
    fused = crossover_domain_programs(src_a, src_b, domain_type, rng, fusion_hint="obj+align")
    assert fused is not None
    fused_src, fused_th = fused
    rep = validate_generator_source(fused_src)
    assert rep.ok, rep.violations
    assert rep.max_literal_numeric_len <= 32

    gen_fn, _ = load_generator_callable(fused_src, entry_name="generate")
    out = gen_fn(n, fused_th)
    ex = spec.check_exact(ExactWitness(kind=domain_type, n=n, data=out))
    assert ex.is_valid_in_X, f"Fused {cid} generator invalid: {ex.reason}"

    # Double-nesting guard prevents unbounded AST growth
    assert crossover_domain_programs(fused_src, src_a, domain_type, rng) is None


def test_tape_pareto_retention_dual_pool_and_adaptive_trust_damping() -> None:
    """Verify TAPE Pareto sort (-F, -Align, R), dual-pool alignment sampling, and negative-corr trust damping."""
    fronts = pareto_nondominated_sort(
        [
            (-2.0, -0.9, 0.2),  # front 0 (high F, high A)
            (-1.8, -0.95, 0.1),  # front 0 (highest A, fastest)
            (-1.5, -0.4, 0.5),  # dominated by idx 0 and idx 1
        ]
    )
    assert set(fronts[0]) == {0, 1}
    assert fronts[1] == [2]

    kept = select_pareto_indices(
        fitnesses=[2.0, 1.9, 1.85, 0.1],
        alignments=[0.3, 0.95, 0.6, 0.99],
        runtimes=[0.3, 0.2, 0.1, 0.05],
        max_keep=2,
        objective_slack=0.15,
    )
    assert len(kept) == 2
    assert 3 not in kept  # low-fitness alignment-only clone excluded by objective slack!

    arch = MultiIslandCVTArchive(n_cells_per_island=16, seed=7)
    arch.add(
        CVTArchiveEntry("c_obj", "h1", fitness=2.5, descriptor=(0.1, 0.2, 0.3, 0.4), source_code="a", teacher_alignment=0.2, eval_runtime_s=0.1),
        island="algebraic_quotient",
    )
    arch.add(
        CVTArchiveEntry("c_aln", "h2", fitness=1.9, descriptor=(0.8, 0.7, 0.6, 0.5), source_code="b", teacher_alignment=0.95, eval_runtime_s=0.15),
        island="patternboost_hybrid",
    )
    # Alignment-ranked sampling should heavily prefer c_aln while excluding c_obj
    p_aln = arch.sample_alignment_parent(seed=11, exclude_ast_hash="h1")
    assert p_aln is not None
    assert p_aln.candidate_id == "c_aln"
    assert len(arch.pareto_frontier(max_keep=4)) == 2

    # Negative correlation between fitness and alignment + population beating teacher -> damp trust
    bank = TeacherReferenceBank()
    _, wit = _make_ansatz_witness("matrix_psd", "nonabelian_subgroup_gram_psd", 6)
    bank.add(wit, margin=5.0, descriptor=(0.2, 0.2, 0.2, 0.2), source_tag="stale_teacher")
    analyzer = PopulationAnalyzer()
    brief = analyzer.analyze(
        [
            TapePopulationRecord("p1", fitness=3.0, margin=0.2, teacher_alignment=0.1, eval_runtime_s=0.1, candidate_family="low_rank_hermitian"),
            TapePopulationRecord("p2", fitness=2.0, margin=0.8, teacher_alignment=0.5, eval_runtime_s=0.1, candidate_family="low_rank_hermitian"),
            TapePopulationRecord("p3", fitness=1.0, margin=1.5, teacher_alignment=0.95, eval_runtime_s=0.1, candidate_family="anisotropic_hermitian_psd"),
        ],
        bank,
        generation=2,
    )
    assert brief.objective_alignment_corr < -0.9
    assert brief.teacher_trust_weight <= 0.25
    assert "depart_from_teacher" in brief.structural_rewrite_directive


def test_adversarial_teacher_cannot_hijack_exact_objective() -> None:
    """Anti-Goodhart wall: a deliberately bad/adversarial teacher bank MUST NOT hijack best_candidate."""
    spec = get_spec("MAT-01")
    # Build a terrible, almost-isotropic PSD witness with huge margin (far from counterexample)
    bad_mat = np.eye(6, dtype=np.complex128)
    bad_wit = ExactWitness(kind="matrix_psd", n=6, data=bad_mat)
    bad_ex = spec.check_exact(bad_wit)
    assert bad_ex.is_valid_in_X

    adv_bank = TeacherReferenceBank()
    adv_bank.add(bad_wit, margin=50.0, descriptor=spec.behavioral_descriptor(bad_wit), source_tag="adversarial")

    # Sanity check: alignment to the bad teacher is ~1.0 for bad_wit itself
    diag_bad = compute_teacher_alignment(bad_wit, spec.behavioral_descriptor(bad_wit), 50.0, adv_bank)
    assert diag_bad.align_score > 0.85

    cfg = BiLevelConfig(
        n_train=(6,),
        n_val=6,
        generations=2,
        population_per_gen=2,
        inner_theta_steps=6,
        time_budget_s=2.5,
        enable_pattern_boost=False,
        enable_tape=True,
        seed=19,
    )
    synth = BiLevelSynthesizer(spec, config=cfg, teacher_bank=adv_bank)
    res = synth.run()
    assert res.best_candidate is not None
    assert res.best_candidate.best_exact is not None
    assert res.best_candidate.best_exact.is_valid_in_X
    # Best candidate strictly maximizes exact objective fitness (zero alignment inflation!)
    max_exact_fit = max(c.fitness for c in res.all_candidates)
    assert res.best_candidate.fitness >= max_exact_fit - 1e-6
    assert res.tape_summary.get("enabled") is True


def test_tape_llm_prompt_injection_and_calibration_mutator() -> None:
    """TAPE injects population brief into LLM prompts and steers offline parameter calibration safely."""
    spec = get_spec("QIT-04")
    captured_prompts: list[str] = []

    def _mock_llm(prompt: str, _model: str) -> str | None:
        captured_prompts.append(prompt)
        return None  # fall through cleanly to offline TAPE operators

    cfg = BiLevelConfig(
        n_train=(6, 8),
        n_val=10,
        generations=2,
        population_per_gen=2,
        inner_theta_steps=5,
        time_budget_s=3.0,
        enable_pattern_boost=False,
        enable_tape=True,
        seed=23,
    )
    synth = BiLevelSynthesizer(spec, config=cfg, llm_mutate_fn=_mock_llm)
    res = synth.run()
    assert captured_prompts, "Expected mock LLM callback to receive TAPE prompts"
    assert any("TAPE Gen" in p for p in captured_prompts)
    assert res.tape_summary.get("enabled") is True
    assert int(res.tape_summary.get("teacher_bank_size", 0)) >= 1
    assert int(res.tape_summary.get("pareto_frontier_size", 0)) >= 1

    # Verify offline calibration-biased structural mutation produces valid AST
    src_seed = get_domain_ansatze("combinatorial")[0][1]
    mut_src, mut_th = structural_mutate_program(
        src_seed,
        "param_scale_shift",
        np.random.default_rng(99),
        tuple((n, s, t) for n, s, t, _ in get_domain_ansatze("combinatorial")),
        domain_type="combinatorial",
        calibration_deltas={"thresh": -0.35, "gain_norm": 0.25},
    )
    assert validate_generator_source(mut_src).ok
    assert len(mut_th) == 3
