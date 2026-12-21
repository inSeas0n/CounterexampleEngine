"""Unit tests for AVX-512 bitset DLL parity/speedup and 9800X3D exact solvers."""

from __future__ import annotations

import time
from typing import Any

import networkx as nx
import numpy as np
import z3

from ce_engine.exact_lane.avx512_wrapper import (
    bfs_distances,
    count_k4,
    count_triangles,
    dll_loaded,
    max_clique,
    max_independent_set,
    zero_forcing_number,
)
from ce_engine.exact_lane.exact_solvers import (
    _get_cached_ppt_sdp,
    _solve_ppt_linear_sdp_matrix,
    project_to_exact_d_regular_milp,
    run_exact_lane,
    solve_alternating_ppt_bell_sdp,
    solve_cvxpy_sdp,
    solve_graph_cpsat_lns,
    solve_graph_pysat,
    solve_milp_highs,
    solve_small_algebraic_z3,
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


def _nx_to_adj(g: nx.Graph) -> np.ndarray:
    n = g.number_of_nodes()
    adj = np.zeros((n, n), dtype=np.uint8)
    for u, v in g.edges():
        adj[u, v] = 1
        adj[v, u] = 1
    return adj


def test_avx512_dll_loaded_and_bit_exact_parity() -> None:
    assert dll_loaded(), "Expected compiled build/avx512_graph_bits.dll to load cleanly"

    rng = np.random.default_rng(2026)
    test_graphs: list[tuple[str, nx.Graph]] = [
        ("petersen", nx.petersen_graph()),
        ("k33", nx.complete_bipartite_graph(3, 3)),
        ("wheel10", nx.wheel_graph(10)),
        ("er_n18_p04", nx.gnp_random_graph(18, 0.4, seed=7)),
        ("er_n28_p035", nx.gnp_random_graph(28, 0.35, seed=11)),
        ("disconnected", nx.disjoint_union(nx.cycle_graph(6), nx.complete_graph(5))),
    ]
    # Include a medium graph (N=72) exercising 2 ZMM uint64 words
    er72 = nx.gnp_random_graph(72, 0.25, seed=19)
    test_graphs.append(("er_n72_p025", er72))

    for name, g in test_graphs:
        adj = _nx_to_adj(g)
        # 1. Triangles parity: AVX-512 vs Python bitmask vs NetworkX
        tri_dll = count_triangles(adj, force_python=False)
        tri_py = count_triangles(adj, force_python=True)
        tri_nx = sum(nx.triangles(g).values()) // 3
        assert tri_dll == tri_py == tri_nx, f"{name}: triangles mismatch"

        # 2. K4 count parity: AVX-512 vs Python bitmask
        k4_dll = count_k4(adj, force_python=False)
        k4_py = count_k4(adj, force_python=True)
        assert k4_dll == k4_py, f"{name}: k4 mismatch"
        if g.number_of_nodes() <= 30:
            k4_nx = sum(1 for c in nx.enumerate_all_cliques(g) if len(c) == 4)
            assert k4_dll == k4_nx, f"{name}: k4 vs nx mismatch"

        # 3. Max clique & Max independent set
        w_dll, clq_dll = max_clique(adj, force_python=False)
        w_py, _ = max_clique(adj, force_python=True)
        assert w_dll == w_py, f"{name}: max_clique mismatch"
        # Verify returned vertices form an actual clique
        for i, u in enumerate(clq_dll):
            for v in clq_dll[i + 1 :]:
                assert adj[u, v] == 1

        if g.number_of_nodes() <= 30:
            a_dll, iset_dll = max_independent_set(adj, force_python=False)
            a_py, _ = max_independent_set(adj, force_python=True)
            assert a_dll == a_py, f"{name}: max_iset mismatch"
            for i, u in enumerate(iset_dll):
                for v in iset_dll[i + 1 :]:
                    assert adj[u, v] == 0

        # 4. All-pairs BFS distances & diameter
        d_dll, dist_dll = bfs_distances(adj, force_python=False)
        d_py, dist_py = bfs_distances(adj, force_python=True)
        assert d_dll == d_py
        assert np.array_equal(dist_dll, dist_py)
        if nx.is_connected(g):
            assert d_dll == nx.diameter(g)
        else:
            assert d_dll == -1

    # 5. Zero-forcing exact known ground truths (DLL == Python == theorem!)
    zf_cases: list[tuple[str, nx.Graph, int]] = [
        ("P_8", nx.path_graph(8), 1),
        ("C_9", nx.cycle_graph(9), 2),
        ("K_6", nx.complete_graph(6), 5),
        ("K_1_7", nx.star_graph(7), 6),
        ("K_3_3", nx.complete_bipartite_graph(3, 3), 4),
        ("Petersen", nx.petersen_graph(), 5),
        ("P4_union_C5", nx.disjoint_union(nx.path_graph(4), nx.cycle_graph(5)), 3),
    ]
    for name, g, expected_z in zf_cases:
        adj = _nx_to_adj(g)
        z_dll = zero_forcing_number(adj, force_python=False)
        z_py = zero_forcing_number(adj, force_python=True)
        assert z_dll == expected_z, f"{name}: DLL Z={z_dll}, expected {expected_z}"
        assert z_py == expected_z, f"{name}: Python Z={z_py}, expected {expected_z}"

    _ = rng


def test_avx512_speedup_benchmark() -> None:
    """Measure AVX-512 ZMM speedup over Python/NetworkX on N=128 graph."""
    g = nx.gnp_random_graph(128, 0.35, seed=42)
    adj = _nx_to_adj(g)

    # Warmup
    assert count_triangles(adj) == count_triangles(adj, force_python=True)

    t0 = time.perf_counter()
    for _ in range(25):
        _ = count_triangles(adj, force_python=False)
    dll_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    t1 = time.perf_counter()
    for _ in range(5):
        _ = count_triangles(adj, force_python=True)
    py_ms = (time.perf_counter() - t1) * 1000.0 / 5.0

    # DLL must be materially faster than pure-Python bitmask loop
    assert dll_ms < py_ms
    speedup = py_ms / max(dll_ms, 1e-6)
    assert speedup >= 3.0, f"Expected >= 3x AVX-512 speedup, got {speedup:.2f}x (dll={dll_ms:.3f}ms, py={py_ms:.3f}ms)"


def test_d_regular_milp_projection_escapes_half_integral_trap() -> None:
    # Construct fractional 3-regular matrix containing half-integral K_3 odd-cycle trap on vertices 0..2
    n = 6
    a_frac = np.full((n, n), 0.5, dtype=np.float64)
    np.fill_diagonal(a_frac, 0.0)
    a_frac[0, 1] = a_frac[1, 0] = 0.5
    a_frac[1, 2] = a_frac[2, 1] = 0.5
    a_frac[0, 2] = a_frac[2, 0] = 0.5
    # Bias toward bipartite K_{3,3}
    for i in range(3):
        for j in range(3, 6):
            a_frac[i, j] = a_frac[j, i] = 0.85

    snapped = project_to_exact_d_regular_milp(a_frac, degrees=3, forbid_triangles=True)
    assert snapped is not None
    assert np.array_equal(snapped, snapped.T)
    assert np.all(snapped.sum(axis=1) == 3)
    assert count_triangles(snapped) == 0

    # Direct HiGHS MILP helper
    ok, x_sol, f_val = solve_milp_highs(
        c=np.array([-2.0, -3.0]),
        a_ub=np.array([[1.0, 1.0]]),
        b_ub=np.array([1.0]),
    )
    assert ok and x_sol is not None
    assert abs(f_val - (-3.0)) < 1e-9


class _SyntheticTriFreeDenseSpec(BaseConjectureSpec):
    """Synthetic false conjecture: every triangle-free graph has ``<= floor(n^2/4) - 1`` edges."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="TEST-EXACT-TRIFREE",
                title="Synthetic false Mantel-1 bound",
                domain="extremal_comb",
                citation="unit-test",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(),
                exact_hypotheses_math="triangle-free simple graph",
                lean_statement_stub="True",
                polarity_slack="Universal-Strict",
                n_min_open=6,
                known_tight_families=(),
            ),
            domain_type="graph",
            n_range=(6, 16),
            cert_family="comb_dual",
            max_lean_kernel_n=16,
            preferred_manifolds=("hypercube",),
            lane="exact_cpsat_sms_cpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        if count_triangles(adj) > 0:
            return ExactCheckResult(is_valid_in_X=False, margin_lo=1.0, margin_hi=1.0, reason="has_triangle")
        edges = int(adj.sum()) // 2
        limit = (n * n) // 4 - 1
        margin = float(limit - edges)
        return ExactCheckResult(is_valid_in_X=True, margin_lo=margin, margin_hi=margin)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch.sum() * 0.0, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(np.asarray(witness.data).mean()),)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


def test_cpsat_lns_pysat_and_z3_exact_solvers() -> None:
    spec = _SyntheticTriFreeDenseSpec()
    # Provide GPU-Guided LNS hints locking part of K_{3,3} (<0.05 and >0.95) with fractional core (0.5)
    hints = np.full((6, 6), 0.5, dtype=np.float64)
    np.fill_diagonal(hints, 0.0)
    # Lock intra-part edges to 0 (<0.05) and most cross edges to 1 (>0.95), leave 2 edges fractional
    for i in range(3):
        for j in range(i + 1, 3):
            hints[i, j] = hints[j, i] = 0.01
            hints[i + 3, j + 3] = hints[j + 3, i + 3] = 0.01
    for i in range(3):
        for j in range(3, 6):
            hints[i, j] = hints[j, i] = 0.99
    hints[0, 3] = hints[3, 0] = 0.5
    hints[2, 5] = hints[5, 2] = 0.5

    lns_res = solve_graph_cpsat_lns(spec, n=6, time_budget_s=3.0, gpu_hints=hints)
    assert lns_res.found and lns_res.witness is not None and lns_res.exact_result is not None
    assert lns_res.exact_result.is_counterexample
    assert lns_res.solver_used == "cpsat_lns"

    # PySAT CaDiCaL195 test
    sat_res = solve_graph_pysat(spec, n=6, time_budget_s=3.0, gpu_hints=hints)
    assert sat_res.found and sat_res.exact_result is not None and sat_res.exact_result.is_counterexample

    # Unified run_exact_lane entrypoint
    lane_res = run_exact_lane(spec, n=6, time_budget_s=3.0, gpu_hints=hints)
    assert lane_res.found and lane_res.exact_result is not None and lane_res.exact_result.is_counterexample

    # Z3 SMT algebraic feasibility check
    def _build_sat(s: z3.Solver) -> None:
        a, b = z3.Ints("a b")
        s.add(a > 0, b > 0, a * a + b * b == 25, a < b)

    is_sat, model = solve_small_algebraic_z3(_build_sat)
    assert is_sat and model is not None

    def _build_unsat(s: z3.Solver) -> None:
        x = z3.Int("x")
        s.add(x > 5, x < 3)

    is_sat2, model2 = solve_small_algebraic_z3(_build_unsat)
    assert not is_sat2 and model2 is None


class _SyntheticPptBellSpec(BaseConjectureSpec):
    """Synthetic 2-qutrit PPT SDP spec: minimize ``Tr(C rho)`` over 9x9 PPT states (breach ``< 0``)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="TEST-PPT-SDP",
                title="Synthetic 9x9 PPT SDP test",
                domain="QIT",
                citation="test",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(),
                exact_hypotheses_math="9x9 PPT density state",
                lean_statement_stub="True",
                polarity_slack="Universal-Strict",
                n_min_open=9,
                known_tight_families=(),
            ),
            domain_type="quantum_state",
            n_range=(9, 9),
            cert_family="cholesky_gershgorin",
            max_lean_kernel_n=9,
            preferred_manifolds=("density_ppt",),
            lane="continuous_gpu",
        )
        # Cost matrix with negative expectation on |00><00| (a strictly valid PPT state!)
        c = np.zeros((9, 9), dtype=np.float64)
        c[0, 0] = -0.25
        c[1, 1] = 0.5
        self._cost = c

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        rho = np.asarray(witness.data, dtype=np.float64)
        if rho.shape != (9, 9):
            return ExactCheckResult(False, 1.0, 1.0, reason="bad_shape")
        sym = 0.5 * (rho + rho.T)
        tr = float(np.trace(sym))
        if tr <= 1e-12:
            return ExactCheckResult(False, 1.0, 1.0, reason="bad_trace")
        sym = sym / tr
        pt = sym.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)
        if float(np.linalg.eigvalsh(sym).min()) < -1e-7 or float(np.linalg.eigvalsh(pt).min()) < -1e-7:
            return ExactCheckResult(False, 1.0, 1.0, reason="not_ppt")
        val = float(np.trace(self._cost @ sym))
        return ExactCheckResult(True, val - 1e-9, val + 1e-9)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        import torch

        c_t = torch.as_tensor(self._cost, device=x_batch.device, dtype=x_batch.dtype)
        loss = (x_batch * c_t).sum(dim=(-1, -2))
        return RelaxedLossOut(loss=loss, aux_state=aux_state)

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        _ = witness
        return (0.0,)

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return ("", "")


def test_cvxpy_clarabel_ppt_sdp_and_alternating_bell_and_subcubic_cpsat() -> None:
    ppt_spec = _SyntheticPptBellSpec()
    # 1. Auto-probed Clarabel PPT SDP via run_exact_lane (zero custom build_exact_model!)
    sdp_res = run_exact_lane(ppt_spec, n=9, time_budget_s=3.0)
    assert sdp_res.found and sdp_res.exact_result is not None
    assert sdp_res.exact_result.is_counterexample
    assert sdp_res.exact_result.margin_hi < -0.2

    # 2. Explicit bell_operator dict descriptor
    explicit_res = solve_cvxpy_sdp(
        ppt_spec,
        n=9,
        model_desc={"kind": "ppt_linear_sdp", "d_a": 3, "d_b": 3, "bell_operator": -ppt_spec._cost},
    )
    assert explicit_res.found and explicit_res.exact_result is not None
    assert explicit_res.exact_result.is_counterexample

    # 3. Alternating PPT-Bell SDP dispatcher smoke check
    alt_res = solve_alternating_ppt_bell_sdp(
        ppt_spec,
        n=9,
        model_desc={"kind": "ppt_bell_alternating_sdp", "d_a": 3, "d_b": 3},
        time_budget_s=2.0,
    )
    assert alt_res.found and alt_res.exact_result is not None

    # 4. Subcubic CP-SAT must enforce Delta <= 3 without locking 3-regular (odd n=7 has NO 3-regular graph!)
    sub_spec = _SyntheticTriFreeDenseSpec()
    sub_spec.meta = ConjectureMeta(
        provenance=ProvenanceCard(
            conjecture_id="TEST-SUBCUBIC-CPSAT",
            title="Subcubic odd-order CP-SAT test",
            domain="SGT",
            citation="test",
            verified_open_date="2026-12-08",
            prior_refutation_checks=(),
            exact_hypotheses_math="Connected subcubic simple graph (Delta(G) <= 3)",
            lean_statement_stub="True",
            polarity_slack="Universal-Strict",
            n_min_open=7,
            known_tight_families=(),
        ),
        domain_type="graph",
        n_range=(7, 7),
        cert_family="comb_dual",
        max_lean_kernel_n=7,
        preferred_manifolds=("hypercube",),
        lane="exact_cpsat_sms_cpu",
    )
    cp_sub = solve_graph_cpsat_lns(sub_spec, n=7, time_budget_s=2.0, max_solutions=4)
    # Odd order n=7 is impossible for 3-regular (3*7=21 odd), so finding ANY valid witness proves subcubic != cubic!
    assert cp_sub.witness is not None
    assert int(np.asarray(cp_sub.witness.data).sum(axis=1).max()) <= 3


def test_dpp_cached_ppt_sdp_parity_and_logic_z3_determinism() -> None:
    """Wave S4: verify CVXPY DPP parametric reuse (real+Hermitian) and deterministic QF_LIA Z3."""
    import cvxpy as cp

    rng = np.random.default_rng(1337)
    for hermitian in (False, True):
        _, _, prob_a = _get_cached_ppt_sdp(3, 3, hermitian)
        _, _, prob_b = _get_cached_ppt_sdp(3, 3, hermitian)
        assert prob_a is prob_b
        assert prob_a.is_dpp()

        raw = rng.normal(size=(9, 9)) + (1j * rng.normal(size=(9, 9)) if hermitian else 0.0)
        c_sym = 0.5 * (raw + raw.conj().T)
        ok_dpp, rho_dpp, val_dpp = _solve_ppt_linear_sdp_matrix(c_sym, 3, 3, hermitian=hermitian)
        assert ok_dpp and rho_dpp is not None

        # Reference uncached CVXPY+Clarabel solve must match exact optimal value
        rho_ref = cp.Variable((9, 9), hermitian=True) if hermitian else cp.Variable((9, 9), symmetric=True)
        pt_ref = cp.partial_transpose(rho_ref, (3, 3), axis=1)
        obj_ref = (
            cp.Minimize(cp.real(cp.trace(c_sym @ rho_ref)))
            if hermitian
            else cp.Minimize(cp.trace(c_sym @ rho_ref))
        )
        cons_ref = [
            rho_ref >> 0,
            pt_ref >> 0,
            (cp.real(cp.trace(rho_ref)) == 1) if hermitian else (cp.trace(rho_ref) == 1),
        ]
        pr_ref = cp.Problem(obj_ref, cons_ref)
        pr_ref.solve(solver=cp.CLARABEL, verbose=False)
        assert abs(val_dpp - float(pr_ref.value)) <= 1e-8

    def _build_qf_lia(s: z3.Solver) -> None:
        x, y = z3.Ints("x y")
        s.add(x + y == 17, 2 * x - y == 7, x >= 0, y >= 0)

    sat1, m1 = solve_small_algebraic_z3(_build_qf_lia, logic="QF_LIA", seed=42)
    sat2, m2 = solve_small_algebraic_z3(_build_qf_lia, logic="QF_LIA", seed=42)
    assert sat1 and sat2 and m1 is not None and m2 is not None
    x_sym, y_sym = z3.Ints("x y")
    assert m1[x_sym].as_long() == m2[x_sym].as_long() == 8
    assert m1[y_sym].as_long() == m2[y_sym].as_long() == 9
