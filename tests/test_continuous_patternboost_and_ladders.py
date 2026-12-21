"""Tests for continuous-manifold PatternBoost++ packing/projections, QIT-04 m<=128 ladders, and manifest sync."""

from __future__ import annotations

import numpy as np
import pytest

from ce_engine.conjectures.registry import get_spec
from ce_engine.evolve.ansatz_library import get_domain_ansatze
from ce_engine.evolve.ast_sandbox import load_generator_callable, validate_generator_source
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.evolve.pattern_boost import (
    EliteWitnessBuffer,
    PatternBoostConfig,
    PatternBoostEngine,
    _decode_continuous_sample,
)
from ce_engine.evolve.solver_coevolution import SolverStrategy
from ce_engine.manifest.freshness_manifest import CORE_OPEN_30
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness


def _gen_seeds(domain_type: str, ansatz_name: str, n: int, *, kind: str) -> list[ExactWitness]:
    by_name = {name: (src, th) for name, src, th, _isl in get_domain_ansatze(domain_type)}
    src, base_th = by_name[ansatz_name]
    rep = validate_generator_source(src)
    assert rep.ok, rep.violations
    fn, _ = load_generator_callable(src, entry_name="generate")
    seeds: list[ExactWitness] = []
    for k in range(6):
        th = tuple(float(v) + 0.05 * (k - 2) for v in base_th)
        seeds.append(ExactWitness(kind=kind, n=n, data=fn(n, th), metadata={"seed": k}))
    return seeds


def test_elite_buffer_packs_all_continuous_domains_and_preserves_complex_phase_hash() -> None:
    """EliteWitnessBuffer packs non-None canon_array on QIT-01R/QIT-04/MAT-01/MAT-02 and hashes imag parts."""
    for cid, domain_type, ansatz_name, n in (
        ("QIT-01R", "quantum_channel", "holevo_werner_qutrit_kraus_pair", 3),
        ("QIT-04", "combinatorial", "fibonacci_polyhedron_grothendieck", 20),
        ("MAT-01", "matrix_psd", "nonabelian_subgroup_gram_psd", 8),
        ("MAT-02", "matrix_normal", "fourier_hadamard_normal_pencil", 4),
    ):
        spec = get_spec(cid)
        seeds = _gen_seeds(domain_type, ansatz_name, n, kind=domain_type)
        buf = EliteWitnessBuffer()
        ex = spec.check_exact(seeds[0])
        assert ex.is_valid_in_X, f"{cid} seed invalid: {ex.reason}"
        added = buf.add(seeds[0], float(ex.margin_hi), spec.behavioral_descriptor(seeds[0]))
        assert added is True
        best = buf.best()
        assert best is not None
        assert best.canon_array is not None, f"{cid} canon_array stayed None!"

    # Complex phase hash separation: identical real part, opposite imaginary part must NOT collide.
    a1 = np.array([[2.0, 0.5 + 0.4j, 0.0], [0.5 - 0.4j, 2.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.complex128)
    a2 = a1.conj()
    buf_c = EliteWitnessBuffer()
    assert buf_c.add(ExactWitness(kind="matrix_psd", n=3, data=a1), 1.0, (0.1,)) is True
    assert buf_c.add(ExactWitness(kind="matrix_psd", n=3, data=a2), 1.0, (0.1,)) is True
    assert len(buf_c) == 2


@pytest.mark.parametrize(
    ("cid", "domain_type", "ansatz_name", "n"),
    [
        ("QIT-01R", "quantum_channel", "holevo_werner_qutrit_kraus_pair", 3),
        ("QIT-04", "combinatorial", "fibonacci_polyhedron_grothendieck", 20),
        ("MAT-01", "matrix_psd", "nonabelian_subgroup_gram_psd", 6),
        ("MAT-02", "matrix_normal", "fourier_hadamard_normal_pencil", 4),
    ],
)
def test_continuous_patternboost_flow_generates_valid_samples_across_all_4_domains(
    cid: str,
    domain_type: str,
    ansatz_name: str,
    n: int,
) -> None:
    """TinyManifoldFlowGenerator trains and emits valid manifold-projected samples on QIT-01R/QIT-04/MAT-01/MAT-02."""
    spec = get_spec(cid)
    seeds = _gen_seeds(domain_type, ansatz_name, n, kind=domain_type)

    # Lightweight local search returning the initial seeds keeps this CPU test fast and deterministic.
    def _noop_ls(
        _spec: ConjectureSpec,
        _n: int,
        in_seeds: list[ExactWitness],
        _budget: float,
        _strat: SolverStrategy | None,
    ) -> list[tuple[ExactWitness, ExactCheckResult]]:
        return [(w, spec.check_exact(w)) for w in in_seeds[:2]]

    cfg = PatternBoostConfig(
        rounds=1,
        train_epochs=15,
        samples_per_round=6,
        temperatures=(0.7, 1.0),
        time_budget_s=15.0,
        device="cpu",
        seed=17,
    )
    engine = PatternBoostEngine(spec, config=cfg, local_search_fn=_noop_ls)
    res = engine.run(n=n, initial_seeds=seeds)
    assert res.round_stats, f"{cid} produced zero PatternBoost rounds"
    st = res.round_stats[0]
    assert st.train_samples >= 4, f"{cid} flow model did not train: {st}"
    assert st.generated_count >= 4
    assert st.valid_generated_count >= 4, f"{cid} manifold projection failed: {st}"


def test_qit04_ladder_and_ansatze_unlock_m_up_to_128() -> None:
    """BiLevelSynthesizer and QIT-04 ansatze scale cleanly past m=18 into the Designolle m=20..97 frontier."""
    spec = get_spec("QIT-04")
    n_train, n_val, leaps = BiLevelSynthesizer._adapt_sizes_to_spec(
        BiLevelConfig(), spec.meta.n_range, spec.meta.domain_type
    )
    assert max(n_train) == 18
    assert n_val == 24
    assert 48 in leaps
    assert 97 in leaps

    for ansatz_name in ("cyclotomic_grothendieck_matrix", "fibonacci_polyhedron_grothendieck"):
        for m in (20, 48):
            wit = _gen_seeds("combinatorial", ansatz_name, m, kind="combinatorial")[0]
            assert isinstance(wit.data, dict)
            assert np.asarray(wit.data["M"]).shape == (m, m)
            if m == 20:
                ex = spec.check_exact(wit)
                assert ex.is_valid_in_X, f"{ansatz_name} invalid at m=20: {ex.reason}"

    # MAT-01 matrix_psd ladder hits n=6 (PGL(2,5)) and n=8 (AGL(1,8), PSL(2,7)).
    mat01 = get_spec("MAT-01")
    m_train, _m_val, _m_leaps = BiLevelSynthesizer._adapt_sizes_to_spec(
        BiLevelConfig(), mat01.meta.n_range, mat01.meta.domain_type
    )
    assert 6 in m_train
    assert 8 in m_train


def test_decode_continuous_sample_handles_degenerate_nan_inputs_safely() -> None:
    """Hard-negative: all-zero and NaN flow outputs still project onto exact feasible manifolds."""
    for cid, domain_type, n, arr in (
        ("QIT-01R", "quantum_channel", 3, np.full((7, 3, 3), np.nan, dtype=np.complex128)),
        ("QIT-04", "combinatorial", 8, np.zeros((8, 14), dtype=np.float64)),
        ("MAT-01", "matrix_psd", 6, np.full((6, 6), np.nan, dtype=np.complex128)),
        ("MAT-02", "matrix_normal", 4, np.zeros((3, 4, 4), dtype=np.complex128)),
    ):
        spec = get_spec(cid)
        decoded = _decode_continuous_sample(arr, domain_type, n)
        ex = spec.check_exact(ExactWitness(kind=domain_type, n=n, data=decoded))
        assert ex.is_valid_in_X, f"{cid} degenerate projection failed: {ex.reason}"


def test_freshness_manifest_matches_sound_spec_n_min_open() -> None:
    """freshness_manifest.py stays synchronized with King-Koldan d=3 (QIT-01R) and Lean-4 n>=8 (MAT-01)."""
    by_id = {entry["conjecture_id"]: entry for entry in CORE_OPEN_30}
    assert by_id["QIT-01R"]["n_min_open"] == 3
    assert by_id["QIT-01R"]["n_range"] == [3, 3]
    assert get_spec("QIT-01R").meta.provenance.n_min_open == 3
    assert by_id["MAT-01"]["n_min_open"] == 8
    assert by_id["MAT-01"]["n_range"][0] == 8
    assert get_spec("MAT-01").meta.provenance.n_min_open == 8
