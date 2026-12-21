"""Tier-1 Verified-Open Dec-2026 Vanguard Specifications (12 Vanguard + SGT-05R + GEO-02).

All 12 manifest vanguard targets strictly avoid the 37-entry Dec-2026 graveyard denylist
and enforce every mathematical red-team guard:
  - ``SGT-02R``: strictly NON-REGULAR triangle-free graphs ONLY (regular case settled <= 15/94)
  - ``EXT-02``: recursive parts ``r in R`` MUST have binary external links ``W[r, j] in {0, 1}``
  - ``EXT-01``: full 4-multiset K_4^(3)-free axiom validator on weighted iterated palettes
  - ``SGT-04R``: spanning-tree gauge-fixed signing switching-class sweep on non-bipartite Ramanujan graphs
  - ``QIT-01R``: non-unital CPTP guard for d=2 (unital qubit proved by King 2002)
"""

from __future__ import annotations

import functools
import importlib
import itertools
import math
from fractions import Fraction
from typing import Any, ClassVar

import numpy as np
import torch

from ce_engine.certify.lean_spherical_sharded import (
    ShardedLeanCertResult,
    adaptive_snap_spherical_code,
    compute_hypostatic_diagnostics,
    emit_sharded_spherical_lean_project,
    emit_standalone_spherical_lean_pair,
    verify_sharded_spherical_lean_project,
)
from ce_engine.certify.snap_and_certify import (
    _safe_module_name,
    arb_check_real_symmetric_bounds,
)
from ce_engine.conjectures._common import (
    arb_all_symmetric_eigs,
    arb_exact_int_det,
    as_batched_tensor,
    compute_clique_and_indep,
    emit_generic_threshold_disproof_pair,
    graph_descriptor,
    is_bipartite_graph,
    is_connected_graph,
    is_planar_graph,
    is_regular_graph,
    is_tree_graph,
    is_triangle_free_graph,
    random_connected_graph,
    random_tree_adj,
    random_triangle_free_graph,
    soft_triangle_penalty,
    sym_zero_diag_batch,
    validate_simple_graph,
)
from ce_engine.conjectures.tier0_calibration.specs import (
    _ryser_permanent_complex,
    _tree_indep_poly_from_adj,
)
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    BaseConjectureSpec,
    ConjectureMeta,
    ConjectureSpec,
    ExactCheckResult,
    ExactWitness,
    GeomIntCert,
    ProvenanceCard,
    RelaxedLossOut,
)

# ---------------------------------------------------------------------------
# 1. SGT-01R: Elphick-Linz-Wocjan Conjecture 2 (Clique-Bounded Positive Square Energy)
# ---------------------------------------------------------------------------


class Tier1SGT01RElphickLinzWocjan2(BaseConjectureSpec):
    """SGT-01R: ``2m(omega - 1)/omega - sum_{i=1}^{min(omega, n^+)} lambda_i^2 >= 0``."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="SGT-01R",
                title="Elphick-Linz-Wocjan Conjecture 2 (Clique-Bounded Positive Square Energy)",
                domain="SGT",
                citation="Elphick-Linz-Wocjan (arXiv:2101.05229, LAA 2024; Liu-Ning #2)",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(
                    "Verified OPEN Dec 2026 (distinct from settled ELW Conj 1 & EFGW 2607.18031)",
                ),
                exact_hypotheses_math="Simple graph G with clique number omega(G) >= 2; f(G) = 2m(omega-1)/omega - sum_{i=1}^{min(omega, n^+)} lambda_i(G)^2 >= 0",
                lean_statement_stub="theorem sgt_01r : forall G, sum_top_omega_pos_sq G <= 2 * m * (omega - 1) / omega",
                polarity_slack="Universal-Strict",
                n_min_open=15,
                known_tight_families=("complete", "turan", "weakly_perfect"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(5, 200),
            cert_family="square_energy",
            max_lean_kernel_n=60,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=3)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        m = int(adj.sum()) // 2
        if m == 0:
            return ExactCheckResult(False, math.nan, math.nan, reason="Empty graph (m=0)")
        omega, _ = compute_clique_and_indep(adj)
        if omega < 2:
            return ExactCheckResult(False, math.nan, math.nan, reason="omega < 2")
        intervals = arb_all_symmetric_eigs(adj.astype(np.float64), dps=40)
        # Positive eigenvalues sorted descending
        desc = list(reversed(intervals))
        top_k = desc[:omega]
        sum_lo = 0.0
        sum_hi = 0.0
        for lo, hi in top_k:
            if hi <= 0.0:
                continue
            p_lo = max(0.0, lo)
            p_hi = max(0.0, hi)
            sum_lo += p_lo * p_lo
            sum_hi += p_hi * p_hi
        rhs = 2.0 * float(m) * float(omega - 1) / float(omega)
        margin_lo = rhs - sum_hi
        margin_hi = rhs - sum_lo
        if abs(margin_lo) <= 1e-10 and abs(margin_hi) <= 1e-10:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="tight_turan_or_complete")
        return ExactCheckResult(
            True,
            margin_lo,
            margin_hi,
            exact_value={"omega": omega, "m": m, "rhs": rhs, "sum_sq": 0.5 * (sum_lo + sum_hi)},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=3)
        if adj is None:
            return math.inf
        m = int(adj.sum()) // 2
        if m == 0:
            return math.inf
        omega, _ = compute_clique_and_indep(adj)
        if omega < 2:
            return math.inf
        evals = np.linalg.eigvalsh(adj.astype(np.float64))
        top_pos = np.maximum(evals[-omega:], 0.0)
        rhs = 2.0 * float(m) * float(omega - 1) / float(omega)
        return float(rhs - float(np.sum(top_pos * top_pos)))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        n = int(a.shape[-1])
        evals = torch.linalg.eigvalsh(a)
        pos_sq = torch.relu(evals).pow(2)
        # Focus on top-3 positive eigenvalues (target regime omega=3, chi >= 4)
        k = min(3, n)
        top_sq = pos_sq[..., -k:].sum(dim=-1)
        m = 0.5 * a.sum(dim=(-1, -2))
        rhs = (4.0 / 3.0) * m
        # Turan K_4-free density & spectral-radius regularizer (prevents K_n omega>3 blowup)
        dens = a.mean(dim=(-1, -2))
        turan_pen = 2.0 * torch.relu(dens - (2.0 / 3.0)) * float(n * n)
        spec_pen = 0.25 * torch.relu(evals[..., -1] - (2.0 / 3.0) * float(n)).pow(2)
        loss = (rhs - top_sq) + turan_pen + spec_pen
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_connected_graph(max(5, int(n)), rng, p=0.35)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        omega = int(ev.get("omega", 3))
        m = int(ev.get("m", 1))
        sum_sq = float(ev.get("sum_sq", 0.0))
        frac_sum = Fraction(sum_sq).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=2 * m * (omega - 1),
            den=omega,
            threshold_num=frac_sum.numerator,
            threshold_den=frac_sum.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 2. SGT-02R: Brandt Triangle-Free Eigenvalue-Sum (NON-REGULAR GUARD!)
# ---------------------------------------------------------------------------


class Tier1SGT02RBrandtNonRegular(BaseConjectureSpec):
    """SGT-02R: Brandt ``(4/25) n - (lambda_1 + lambda_n) >= 0`` STRICTLY for non-regular triangle-free G."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="SGT-02R",
                title="Brandt Triangle-Free Eigenvalue-Sum Conjecture (Non-Regular Regime)",
                domain="SGT",
                citation="Brandt (1998); Csikvari (2022); Liu-Ning #18; restricted to non-regular per Balogh et al.",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(
                    "Regular case settled via q_n/n <= 15/94 < 0.16; non-regular strictly OPEN Dec 2026",
                ),
                exact_hypotheses_math="Non-regular triangle-free simple graph G on n >= 3 vertices; f(G) = (4/25)n - (lambda_1(G) + lambda_n(G)) >= 0",
                lean_statement_stub="theorem sgt_02r : forall G, tri_free G ∧ non_regular G -> lambda_1 G + lambda_n G <= 4 * n / 25",
                polarity_slack="Universal-Strict",
                n_min_open=20,
                known_tight_families=("c5_blowup", "complete_bipartite"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(5, 250),
            cert_family="rayleigh",
            max_lean_kernel_n=80,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=3)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        if not is_triangle_free_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Graph contains a triangle")
        # MANDATORY RED-TEAM GUARD: strictly reject regular graphs!
        if is_regular_graph(adj):
            return ExactCheckResult(
                False,
                math.nan,
                math.nan,
                reason="Red-team guard: regular triangle-free graphs excluded (settled via q_n/n <= 15/94)",
            )
        n = int(adj.shape[0])
        (lmin_lo, lmin_hi), (lmax_lo, lmax_hi) = arb_check_real_symmetric_bounds(adj.astype(np.float64), dps=50)
        bound = 4.0 * float(n) / 25.0
        margin_lo = bound - (lmax_hi + lmin_hi)
        margin_hi = bound - (lmax_lo + lmin_lo)
        return ExactCheckResult(
            True,
            margin_lo,
            margin_hi,
            exact_value={"n": n, "lambda_1": 0.5 * (lmax_lo + lmax_hi), "lambda_n": 0.5 * (lmin_lo + lmin_hi)},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=3)
        if adj is None or not is_triangle_free_graph(adj) or is_regular_graph(adj):
            return math.inf
        evals = np.linalg.eigvalsh(adj.astype(np.float64))
        return float(4.0 * float(adj.shape[0]) / 25.0 - (float(evals[-1]) + float(evals[0])))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        n = a.shape[-1]
        evals = torch.linalg.eigvalsh(a)
        l1_plus_ln = evals[..., -1] + evals[..., 0]
        tri_pen = 10.0 * soft_triangle_penalty(a)
        deg = a.sum(dim=-1)
        # Encourage non-regularity gently
        reg_pen = torch.relu(0.05 - deg.var(dim=-1))
        loss = (0.16 * float(n) - l1_plus_ln) + tri_pen + reg_pen
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float((0.16 * float(n) - l1_plus_ln).detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_triangle_free_graph(max(5, int(n)), rng, force_non_regular=True)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        n = int(ev.get("n", witness.n))
        val = float(ev.get("lambda_1", 0.0)) + float(ev.get("lambda_n", 0.0))
        frac = Fraction(val).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=4 * n,
            den=25,
            threshold_num=frac.numerator,
            threshold_den=frac.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 3. SGT-03R: Akbari-Hosseinzadeh Strengthened Non-Singular Graph Energy
# ---------------------------------------------------------------------------


class Tier1SGT03RAkbariEnergy(BaseConjectureSpec):
    """SGT-03R: Irregular non-bipartite non-planar non-singular ``E(G) >= n - 1 + 2m/n``."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="SGT-03R",
                title="Akbari-Hosseinzadeh Strengthened Non-Singular Graph Energy Conjecture",
                domain="SGT",
                citation="Akbari-Hosseinzadeh (2020)",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Verified OPEN Dec 2026 for irregular non-bipartite non-planar nonsingular graphs",),
                exact_hypotheses_math="Irregular, non-bipartite, non-planar, non-singular (det(A) != 0) simple graph G (n >= 5); f(G) = E(G) - (n - 1 + 2m/n) >= 0",
                lean_statement_stub="theorem sgt_03r : forall G, nonsingular G -> energy G >= n - 1 + 2*m/n",
                polarity_slack="Universal-Strict",
                n_min_open=15,
                known_tight_families=("complete", "regular_nonsingular"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(5, 150),
            cert_family="trace_norm",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=5)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        if is_regular_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Regular graph excluded")
        if is_bipartite_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Bipartite graph excluded")
        if is_planar_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Planar graph excluded")
        if arb_exact_int_det(adj) == 0:
            return ExactCheckResult(False, math.nan, math.nan, reason="Singular adjacency matrix (det(A) = 0)")
        n = int(adj.shape[0])
        m = int(adj.sum()) // 2
        intervals = arb_all_symmetric_eigs(adj.astype(np.float64), dps=40)
        e_lo = 0.0
        e_hi = 0.0
        for lo, hi in intervals:
            if lo >= 0.0:
                e_lo += lo
                e_hi += hi
            elif hi <= 0.0:
                e_lo += -hi
                e_hi += -lo
            else:
                e_hi += max(-lo, hi)
        rhs = float(n - 1) + 2.0 * float(m) / float(n)
        return ExactCheckResult(
            True,
            e_lo - rhs,
            e_hi - rhs,
            exact_value={"E": 0.5 * (e_lo + e_hi), "rhs": rhs},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=5)
        if adj is None:
            return math.inf
        if is_regular_graph(adj) or is_bipartite_graph(adj) or is_planar_graph(adj):
            return math.inf
        evals = np.linalg.eigvalsh(adj.astype(np.float64))
        if float(np.min(np.abs(evals))) < 1e-7 or abs(float(np.prod(evals))) < 0.5:
            return math.inf
        n = int(adj.shape[0])
        m = int(adj.sum()) // 2
        return float(np.sum(np.abs(evals)) - (float(n - 1) + 2.0 * float(m) / float(n)))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        n = a.shape[-1]
        evals = torch.linalg.eigvalsh(a)
        energy = torch.sqrt(evals * evals + 1e-6).sum(dim=-1)
        m = 0.5 * a.sum(dim=(-1, -2))
        rhs = float(n - 1) + 2.0 * m / float(n)
        # Keep non-singular via log-abs-det barrier
        min_abs = evals.abs().min(dim=-1).values
        sing_pen = torch.relu(0.05 - min_abs) * 10.0
        loss = (energy - rhs) + sing_pen
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float((energy - rhs).detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        nv = max(7, int(n))
        for _ in range(40):
            adj = random_connected_graph(nv, rng, p=0.55)
            # Ensure non-planar (K_5 subgraph), non-bipartite, non-regular, det != 0
            for i in range(5):
                for j in range(i + 1, 5):
                    adj[i, j] = adj[j, i] = 1
            if not is_regular_graph(adj) and not is_bipartite_graph(adj) and arb_exact_int_det(adj) != 0:
                return ExactWitness(kind="graph_adj", n=nv, data=adj, metadata={"domain_type": "graph"})
        return ExactWitness(kind="graph_adj", n=nv, data=random_connected_graph(nv, rng, p=0.5), metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        e_val = Fraction(float(ev.get("E", 0.0))).limit_denominator(10_000)
        rhs_val = Fraction(float(ev.get("rhs", 1.0))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=e_val.numerator,
            den=e_val.denominator,
            threshold_num=rhs_val.numerator,
            threshold_den=rhs_val.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 4. SGT-04R: Bilu-Linial Signing Restricted to Non-Bipartite Ramanujan Graphs
# ---------------------------------------------------------------------------


class Tier1SGT04RBiluLinialRamanujan(BaseConjectureSpec):
    """SGT-04R: Existence of Ramanujan signing ``rho(A_sigma) <= 2*sqrt(d-1)`` on non-bipartite Ramanujan G."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="SGT-04R",
                title="Bilu-Linial Signing Conjecture Restricted to Non-Bipartite Ramanujan Graphs",
                domain="SGT",
                citation="Bilu-Linial (2006); explicitly left open by Z. Xu (Sept 2026)",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(
                    "General regular case disproved Sept 2026 by Z. Xu; Ramanujan case explicitly OPEN",
                ),
                exact_hypotheses_math="d-regular (d >= 3) connected non-bipartite Ramanujan graph G; f(G) = 2*sqrt(d-1) - min_sigma rho(A_sigma) >= 0",
                lean_statement_stub="theorem sgt_04r : forall G, ramanujan G -> exists sigma, rho(A_sigma) <= 2*sqrt(d-1)",
                polarity_slack="Existence-ZeroSlack",
                n_min_open=14,
                known_tight_families=("bipartite_ramanujan",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(6, 30),
            cert_family="rayleigh",
            max_lean_kernel_n=24,
            preferred_manifolds=("hypercube_concave",),
            lane="symmetry_quotient_gpu",
        )

    @staticmethod
    def _min_signed_spectral_radius(adj: np.ndarray, *, max_exact_bits: int = 12) -> tuple[float, bool]:
        """Fix a spanning tree to +1 (gauge-fixing switching classes) and sweep co-tree signings."""
        edges = [(int(u), int(v)) for u, v in np.argwhere(np.triu(adj, 1) > 0)]
        # BFS spanning tree
        visited = {0}
        queue = [0]
        tree_edges: set[tuple[int, int]] = set()
        while queue:
            u = queue.pop(0)
            for v in np.nonzero(adj[u])[0].tolist():
                if v not in visited:
                    visited.add(v)
                    tree_edges.add((min(u, v), max(u, v)))
                    queue.append(v)
        cotree = [e for e in edges if e not in tree_edges]
        c_dim = len(cotree)

        base = adj.astype(np.float64).copy()
        best_rho = math.inf
        if c_dim <= max_exact_bits:
            # Exact exhaustive sweep over ALL 2^{m - n + 1} switching equivalence classes!
            for mask in range(1 << c_dim):
                mat = base.copy()
                for bit_i, (u, v) in enumerate(cotree):
                    if (mask >> bit_i) & 1:
                        mat[u, v] = -1.0
                        mat[v, u] = -1.0
                ev = np.linalg.eigvalsh(mat)
                rho = max(abs(float(ev[0])), abs(float(ev[-1])))
                if rho < best_rho:
                    best_rho = rho
            return best_rho, True

        # Randomized + greedy 1-flip switching search for larger cycle space (proves existence fast)
        rng = np.random.default_rng(2026)
        for _ in range(64):
            signs = rng.choice([-1.0, 1.0], size=c_dim)
            mat = base.copy()
            for s, (u, v) in zip(signs, cotree, strict=True):
                mat[u, v] = mat[v, u] = float(s)
            ev = np.linalg.eigvalsh(mat)
            rho = max(abs(float(ev[0])), abs(float(ev[-1])))
            if rho < best_rho:
                best_rho = rho
            # Fast greedy descent
            for _step in range(12):
                improved = False
                for bit_i in rng.permutation(c_dim)[: min(12, c_dim)]:
                    u, v = cotree[int(bit_i)]
                    mat[u, v] = mat[v, u] = -mat[u, v]
                    ev2 = np.linalg.eigvalsh(mat)
                    rho2 = max(abs(float(ev2[0])), abs(float(ev2[-1])))
                    if rho2 < rho - 1e-9:
                        rho = rho2
                        improved = True
                        if rho < best_rho:
                            best_rho = rho
                    else:
                        mat[u, v] = mat[v, u] = -mat[u, v]
                if not improved:
                    break
        return best_rho, False

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=6)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        if not is_connected_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Graph is disconnected")
        if not is_regular_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Graph is not d-regular")
        d = int(adj[0].sum())
        if d < 3:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Degree d={d} < 3")
        if is_bipartite_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Bipartite graph excluded (Marcus-Spielman-Srivastava)")
        # Verify Ramanujan hypothesis: max(lambda_2, |lambda_n|) <= 2*sqrt(d-1)
        evals = np.linalg.eigvalsh(adj.astype(np.float64))
        ram_bound = 2.0 * math.sqrt(float(d - 1))
        nontriv = max(abs(float(evals[0])), abs(float(evals[-2])))
        if nontriv > ram_bound + 1e-9:
            return ExactCheckResult(
                False,
                math.nan,
                math.nan,
                reason=f"Not Ramanujan: max(|lam_n|, lam_2)={nontriv:.4f} > 2*sqrt(d-1)={ram_bound:.4f}",
            )
        min_rho, is_exhaustive = self._min_signed_spectral_radius(adj)
        gap = ram_bound - min_rho
        # For non-exhaustive search (c_dim > max_exact_bits), min_rho is only an UPPER bound
        # on min_sigma rho(A_sigma), so gap = ram_bound - min_rho is a SOUND LOWER bound
        # (margin_lo) on the true gap, NEVER a valid upper bound (margin_hi).
        if not is_exhaustive:
            pad = 1e-9
            return ExactCheckResult(
                True,
                float(gap - pad),
                float(ram_bound),
                exact_value={
                    "d": d,
                    "min_rho_sampled": min_rho,
                    "ram_bound": ram_bound,
                    "exhaustive": False,
                },
                reason="Non-exhaustive signing sweep certifies lower bound only (c_dim > max_exact_bits)",
            )
        pad = 1e-9
        return ExactCheckResult(
            True,
            gap - pad,
            gap + pad,
            exact_value={"d": d, "min_rho": min_rho, "ram_bound": ram_bound, "exhaustive": is_exhaustive},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=6)
        if adj is None or not is_connected_graph(adj) or not is_regular_graph(adj):
            return math.inf
        d = int(adj[0].sum())
        if d < 3 or is_bipartite_graph(adj):
            return math.inf
        evals = np.linalg.eigvalsh(adj.astype(np.float64))
        ram_bound = 2.0 * math.sqrt(float(d - 1))
        if max(abs(float(evals[0])), abs(float(evals[-2]))) > ram_bound + 1e-9:
            return math.inf
        min_rho, is_exhaustive = self._min_signed_spectral_radius(adj, max_exact_bits=10)
        if not is_exhaustive:
            return float(ram_bound)
        return float(ram_bound - min_rho)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        deg = a.sum(dim=-1)
        reg_pen = (deg - 3.0).pow(2).sum(dim=-1)
        evals = torch.linalg.eigvalsh(a)
        ram_pen = torch.relu(evals[..., -2] - 2.0 * math.sqrt(2.0))
        loss = ram_pen + reg_pen - 0.1 * evals[..., 0]
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_loss": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        # Return Petersen (10-vertex 3-regular non-bipartite Ramanujan) or random cubic circulant
        if n <= 10:
            # Petersen graph
            adj = np.zeros((10, 10), dtype=np.uint8)
            for i in range(5):
                for u, v in [(i, (i + 1) % 5), (i, 5 + i), (5 + i, 5 + (i + 2) % 5)]:
                    adj[u, v] = adj[v, u] = 1
            return ExactWitness(kind="graph_adj", n=10, data=adj, metadata={"domain_type": "graph"})
        # Generalized Petersen GP(m, k)
        m = max(5, int(n) // 2)
        nv = 2 * m
        k = int(rng.integers(2, max(3, m // 2)))
        adj = np.zeros((nv, nv), dtype=np.uint8)
        for i in range(m):
            for u, v in [(i, (i + 1) % m), (i, m + i), (m + i, m + (i + k) % m)]:
                adj[u, v] = adj[v, u] = 1
        return ExactWitness(kind="graph_adj", n=nv, data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        ram = Fraction(float(ev.get("ram_bound", 2.0))).limit_denominator(10_000)
        mr = Fraction(float(ev.get("min_rho", 0.0))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=ram.numerator,
            den=ram.denominator,
            threshold_num=mr.numerator,
            threshold_den=mr.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 5. QIT-01R: Non-Unital Qubit/Qutrit p=2 Output Purity Multiplicativity
# ---------------------------------------------------------------------------


def _apply_kraus(kraus: list[np.ndarray], rho: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rho, dtype=np.complex128)
    for k in kraus:
        out += k @ rho @ k.conj().T
    return out


@functools.lru_cache(maxsize=4)
def _sym_subspace_basis(d: int) -> np.ndarray:
    """Orthonormal basis ``V`` of ``Sym^2(C^d)`` inside ``C^{d^2}`` (``V^H V = I``)."""
    cols: list[np.ndarray] = []
    for i in range(d):
        v = np.zeros(d * d, dtype=np.complex128)
        v[i * d + i] = 1.0
        cols.append(v)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in range(d):
        for j in range(i + 1, d):
            v = np.zeros(d * d, dtype=np.complex128)
            v[i * d + j] = inv_sqrt2
            v[j * d + i] = inv_sqrt2
            cols.append(v)
    return np.column_stack(cols)


def _partial_transpose_b(mat: np.ndarray, d: int) -> np.ndarray:
    """Partial transpose over the second subsystem ``B`` of ``C^d x C^d``."""
    return mat.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d * d, d * d)


def _build_purity_swap_operator(kraus: list[np.ndarray], d: int) -> np.ndarray:
    """Construct ``W_Phi = (Phi^* x Phi^*)(F)`` so ``Tr(Phi(rho)^2) == Tr(W_Phi (rho x rho))``."""
    swap = np.zeros((d * d, d * d), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            swap[i * d + j, j * d + i] = 1.0
    w_op = np.zeros((d * d, d * d), dtype=np.complex128)
    for ka in kraus:
        for kb in kraus:
            ab = np.kron(ka, kb)
            w_op += ab.conj().T @ swap @ ab
    return 0.5 * (w_op + w_op.conj().T)


def _herm_to_real_block(mat: np.ndarray) -> np.ndarray:
    return np.block([[mat.real, -mat.imag], [mat.imag, mat.real]])


def _mat_to_svec(mat: np.ndarray) -> np.ndarray:
    m = int(mat.shape[0])
    out = np.empty(m * (m + 1) // 2, dtype=np.float64)
    k = 0
    s2 = math.sqrt(2.0)
    for j in range(m):
        for i in range(j + 1):
            out[k] = float(mat[i, j]) if i == j else s2 * float(mat[i, j])
            k += 1
    return out


@functools.lru_cache(maxsize=4)
def _clarabel_nu2_template(d: int) -> tuple[Any, Any, list[np.ndarray], int, int]:
    """Precompute static real-block SDP constraint matrix for direct Clarabel PPT upper bound."""
    sp: Any = importlib.import_module("scipy.sparse")
    v_sym = _sym_subspace_basis(d)
    dsym = int(v_sym.shape[1])
    n = d * d
    nvars = 1 + n * n
    m1 = (2 * n) * (2 * n + 1) // 2
    m2 = (2 * dsym) * (2 * dsym + 1) // 2
    a_mat = np.zeros((m1 + m2, nvars), dtype=np.float64)
    a_mat[m1:, 0] = -_mat_to_svec(np.eye(2 * dsym, dtype=np.float64))

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    basis_mats: list[np.ndarray] = []
    for i in range(n):
        for j in range(i, n):
            e_re = np.zeros((n, n), dtype=np.complex128)
            if i == j:
                e_re[i, i] = 1.0
                basis_mats.append(e_re)
            else:
                e_re[i, j] = inv_sqrt2
                e_re[j, i] = inv_sqrt2
                basis_mats.append(e_re)
                e_im = np.zeros((n, n), dtype=np.complex128)
                e_im[i, j] = 1j * inv_sqrt2
                e_im[j, i] = -1j * inv_sqrt2
                basis_mats.append(e_im)

    for idx, e_mat in enumerate(basis_mats):
        a_mat[:m1, idx + 1] = -_mat_to_svec(_herm_to_real_block(e_mat))
        h_e = v_sym.conj().T @ _partial_transpose_b(e_mat, d) @ v_sym
        a_mat[m1:, idx + 1] = _mat_to_svec(_herm_to_real_block(h_e))

    p_csc = sp.csc_matrix((nvars, nvars))
    a_csc = sp.csc_matrix(a_mat)
    return p_csc, a_csc, basis_mats, m1, m2


def _max_output_purity_certified_upper(kraus: list[np.ndarray], d: int) -> float:
    """Dual-certified PPT SDP upper bound on ``nu_2(Phi) = max_rho Tr(Phi(rho)^2)``.

    For any PSD matrix ``Z >= 0`` and pure product state ``X = rho x rho``,
    ``Tr(Z^{T_B} X) = Tr(Z X^{T_B}) >= 0`` and ``V V^H X V V^H = X``, hence
    ``Tr(W_Phi X) <= lam_max(V^H (W_Phi + Z^{T_B}) V)`` unconditionally.
    Post-solve PSD projection ``Z_+ >= 0`` makes the bound 100% solver-independent.
    """
    w_op = _build_purity_swap_operator(kraus, d)
    v_sym = _sym_subspace_basis(d)
    h0 = v_sym.conj().T @ w_op @ v_sym
    h0 = 0.5 * (h0 + h0.conj().T)
    ub_sym = min(1.0, float(np.linalg.eigvalsh(h0)[-1]) + 1e-9)

    try:
        clarabel: Any = importlib.import_module("clarabel")
        p_csc, a_csc, basis_mats, m1, m2 = _clarabel_nu2_template(d)
        n = d * d
        dsym = int(v_sym.shape[1])
        b_vec = np.zeros(m1 + m2, dtype=np.float64)
        b_vec[m1:] = -_mat_to_svec(_herm_to_real_block(h0))
        q_vec = np.zeros(1 + n * n, dtype=np.float64)
        q_vec[0] = 1.0
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = 1e-10
        settings.tol_gap_rel = 1e-10
        cones = [
            clarabel.PSDTriangleConeT(2 * n),
            clarabel.PSDTriangleConeT(2 * dsym),
        ]
        sol = clarabel.DefaultSolver(p_csc, q_vec, a_csc, b_vec, cones, settings).solve()
        if sol.x is not None and np.all(np.isfinite(sol.x)):
            z_mat = np.zeros((n, n), dtype=np.complex128)
            for idx, e_mat in enumerate(basis_mats):
                z_mat += float(sol.x[idx + 1]) * e_mat
            z_mat = 0.5 * (z_mat + z_mat.conj().T)
            evals, evecs = np.linalg.eigh(z_mat)
            z_pos = (evecs * np.maximum(evals, 0.0)) @ evecs.conj().T
            h_cert = v_sym.conj().T @ (w_op + _partial_transpose_b(z_pos, d)) @ v_sym
            h_cert = 0.5 * (h_cert + h_cert.conj().T)
            ub_ppt = min(1.0, float(np.linalg.eigvalsh(h_cert)[-1]) + 1e-9)
            return min(ub_sym, ub_ppt)
    except Exception:
        pass
    return ub_sym


def _max_output_purity_single(kraus: list[np.ndarray], d: int) -> float:
    """Lower-bound estimate of ``nu_2(Phi) = max_{|phi>=1} Tr(Phi(|phi><phi|)^2)`` via projected ascent."""
    best = 0.0
    rng = np.random.default_rng(101)
    # Include computational basis, Fourier basis, and dense random starts + projected ascent
    starts: list[np.ndarray] = [np.eye(d, dtype=np.complex128)[i] for i in range(d)]
    for _ in range(32):
        v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        v /= float(np.linalg.norm(v))
        starts.append(v)
    for v in starts:
        cur = v.copy()
        for _ in range(25):
            rho = np.outer(cur, cur.conj())
            out = _apply_kraus(kraus, rho)
            pur = float(np.real(np.trace(out @ out)))
            if pur > best:
                best = pur
            # Gradient step on S^{2d-1}: grad_v = 2 * Phi^*(out) v
            adj_out = sum((k.conj().T @ out @ k for k in kraus), np.zeros((d, d), dtype=np.complex128))
            nxt = cur + 0.4 * (adj_out @ cur)
            nrm = float(np.linalg.norm(nxt))
            if nrm > 1e-12:
                cur = nxt / nrm
    return best


class Tier1QIT01RPurityMultiplicativity(BaseConjectureSpec):
    """QIT-01R: Non-unital qutrit ``nu_2(Phi x Psi) <= nu_2(Phi) nu_2(Psi)`` with certified SDP upper bounds."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="QIT-01R",
                title="Low-Dim Maximum Output p=2 Purity Multiplicativity (Qutrit d = 3, Dual-Certified SDP)",
                domain="QIT",
                citation="QIQCOP Zoo; King (2002) proved unital d=2; King & Koldan (quant-ph/0512185v2, JMP 2006) proved ALL d=2 qubit channels; d=3 qutrits remain open",
                verified_open_date="2026-12-16",
                prior_refutation_checks=(
                    "King & Koldan (quant-ph/0512185v2, JMP 2006) settled all d=2 qubit channels; d=3 qutrit frontier verified OPEN Dec 2026",
                ),
                exact_hypotheses_math="CPTP channels Phi, Psi on C^3; f = nu_2(Phi)*nu_2(Psi) - Tr((Phi x Psi)(|psi><psi|)^2) >= 0 (certified via PPT dual SDP upper bound on nu_2)",
                lean_statement_stub="theorem qit_01r : forall Phi Psi psi, Tr((Phi x Psi)(|psi><psi|)^2) <= nu_2 Phi * nu_2 Psi",
                polarity_slack="Universal-Strict",
                n_min_open=3,
                known_tight_families=("unital_qubit_channels",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="quantum_channel",
            n_range=(3, 3),
            cert_family="cholesky_gershgorin",
            max_lean_kernel_n=9,
            preferred_manifolds=("density_ppt", "unitary"),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        d = int(witness.n)
        if d not in (2, 3):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Dimension d={d} not in {{2, 3}}")
        data = witness.data
        if not isinstance(data, dict) or "K_phi" not in data or "K_psi" not in data:
            return ExactCheckResult(False, math.nan, math.nan, reason="Expected dict with K_phi, K_psi, psi_state")
        k_phi = [np.asarray(k, dtype=np.complex128) for k in data["K_phi"]]
        k_psi = [np.asarray(k, dtype=np.complex128) for k in data["K_psi"]]
        psi = np.asarray(data["psi_state"], dtype=np.complex128).ravel()
        if psi.size != d * d or float(np.linalg.norm(psi)) < 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid bipartite pure state psi_state")
        psi = psi / float(np.linalg.norm(psi))
        eye_d = np.eye(d, dtype=np.complex128)
        for tag, ks in (("Phi", k_phi), ("Psi", k_psi)):
            if not ks or any(k.shape != (d, d) or not np.all(np.isfinite(k)) for k in ks):
                return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid Kraus list for {tag}")
            tp = sum((k.conj().T @ k for k in ks), np.zeros((d, d), dtype=np.complex128))
            if float(np.max(np.abs(tp - eye_d))) > 1e-7:
                return ExactCheckResult(False, math.nan, math.nan, reason=f"{tag} is not trace-preserving")
        if d == 2:
            # King (2002) proved unital d=2; King & Koldan (quant-ph/0512185v2, JMP 2006) proved ALL d=2!
            u1 = float(np.max(np.abs(_apply_kraus(k_phi, eye_d) - eye_d)))
            u2 = float(np.max(np.abs(_apply_kraus(k_psi, eye_d) - eye_d)))
            if u1 < 1e-6 and u2 < 1e-6:
                return ExactCheckResult(False, math.nan, math.nan, reason="Unital qubit channels proved multiplicative (King 2002)")
            return ExactCheckResult(
                False,
                math.nan,
                math.nan,
                reason="All d=2 qubit channels proved p=2 multiplicative (King & Koldan, quant-ph/0512185v2, JMP 2006); only d=3 qutrits remain open",
            )
        nu1_lo = _max_output_purity_single(k_phi, d)
        nu2_lo = _max_output_purity_single(k_psi, d)
        nu1_hi = max(nu1_lo, _max_output_purity_certified_upper(k_phi, d))
        nu2_hi = max(nu2_lo, _max_output_purity_certified_upper(k_psi, d))
        rho_in = np.outer(psi, psi.conj())
        out = np.zeros((d * d, d * d), dtype=np.complex128)
        for a_k in k_phi:
            for b_k in k_psi:
                ab = np.kron(a_k, b_k)
                out += ab @ rho_in @ ab.conj().T
        joint_pur = float(np.real(np.trace(out @ out)))
        gap_lo = nu1_lo * nu2_lo - joint_pur
        gap_hi = nu1_hi * nu2_hi - joint_pur
        pad = 1e-6
        return ExactCheckResult(
            True,
            gap_lo - pad,
            gap_hi + pad,
            exact_value={
                "nu1": nu1_hi,
                "nu2": nu2_hi,
                "nu1_lo": nu1_lo,
                "nu2_lo": nu2_lo,
                "nu1_hi": nu1_hi,
                "nu2_hi": nu2_hi,
                "joint": joint_pur,
            },
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X or not isinstance(res.exact_value, dict):
            return math.inf
        return float(res.exact_value["nu1_hi"] * res.exact_value["nu2_hi"] - res.exact_value["joint"])

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        # Surrogate purity maximization proxy on batched density-like matrices
        sym = 0.5 * (x + x.transpose(-1, -2))
        tr = torch.diagonal(sym, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
        rho = sym / tr.unsqueeze(-1).unsqueeze(-1)
        pur = (rho * rho).sum(dim=(-1, -2))
        loss = 1.0 - pur
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"max_pur": float(pur.detach().max().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n), 0.5, 0.5, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        d = 3
        # Random non-unital qutrit CPTP channel via QR of (r*d, d) Stiefel isometry!
        def _rand_cptp() -> list[np.ndarray]:
            r = 3
            m = rng.standard_normal((r * d, d)) + 1j * rng.standard_normal((r * d, d))
            q, _ = np.linalg.qr(m)
            return [q[i * d : (i + 1) * d, :] for i in range(r)]

        psi = rng.standard_normal(d * d) + 1j * rng.standard_normal(d * d)
        psi /= float(np.linalg.norm(psi))
        return ExactWitness(
            kind="quantum_channel",
            n=d,
            data={"K_phi": _rand_cptp(), "K_psi": _rand_cptp(), "psi_state": psi},
            metadata={"domain_type": "quantum_channel"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        lhs = Fraction(float(ev.get("nu1", 1.0)) * float(ev.get("nu2", 1.0))).limit_denominator(10_000)
        rhs = Fraction(float(ev.get("joint", 0.0))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=lhs.numerator,
            den=lhs.denominator,
            threshold_num=rhs.numerator,
            threshold_den=rhs.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 6. QIT-02: Minimal-Dimension PPT^2 Conjecture (4 <= d <= 20)
# ---------------------------------------------------------------------------


def _compose_choi(j1: np.ndarray, j2: np.ndarray, d: int) -> np.ndarray:
    """Choi matrix of Phi_2 o Phi_1 where J_k = sum_{i,j} |i><j| x Phi_k(|i><j|) in C^{d^2 x d^2}."""
    # J1[a,b, a',b'] = (Phi_1(|a><a'|))_{b, b'}; J2[b,c, b',c'] = (Phi_2(|b><b'|))_{c, c'}
    # J12[a,c, a',c'] = sum_{b, b'} J1[a,b, a',b'] * J2[b,c, b',c']
    t1 = j1.reshape(d, d, d, d)
    t2 = j2.reshape(d, d, d, d)
    t12 = np.einsum("abxy,bcyz->acxz", t1, t2)
    return t12.reshape(d * d, d * d)


def _ccnr_realignment_norm(choi: np.ndarray, d: int) -> float:
    """Computes ``||R(J / d)||_1`` where ``R(J)_{(a,a'),(b,b')} = J_{(a,b),(a',b')}``."""
    t = choi.reshape(d, d, d, d)
    realigned = t.transpose(0, 2, 1, 3).reshape(d * d, d * d) / float(d)
    svals = np.linalg.svd(realigned, compute_uv=False)
    return float(np.sum(svals))


class Tier1QIT02PPT2MinimalDim(BaseConjectureSpec):
    """QIT-02: Minimal-dimension PPT^2 conjecture (4 <= d <= 20) via CCNR realignment witness."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="QIT-02",
                title="Minimal-Dimension PPT^2 Conjecture (4 <= d <= 20)",
                domain="QIT",
                citation="Christandl-Muller-Hermes-Wolf (2019) d=3; OpenAI (Oct 2026) d=21; d in [4, 20] OPEN",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Settled at d=21 Oct 2026; d in [4, 20] verified OPEN Dec 2026",),
                exact_hypotheses_math="Pair of CPTP PPT channels on C^d (4 <= d <= 20); f = 1 - ||R(J_{Phi_2 o Phi_1}/d)||_1 >= 0",
                lean_statement_stub="theorem qit_02 : forall J1 J2, PPT_CPTP J1 ∧ PPT_CPTP J2 -> ||R(J12/d)||_1 <= 1",
                polarity_slack="Universal-Strict",
                n_min_open=4,
                known_tight_families=("entanglement_breaking_channels",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="quantum_channel",
            n_range=(4, 20),
            cert_family="realignment",
            max_lean_kernel_n=16,
            preferred_manifolds=("density_ppt",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        d = int(witness.n)
        if not (4 <= d <= 20):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"d={d} outside [4, 20]")
        data = witness.data
        if not isinstance(data, dict) or "J1" not in data or "J2" not in data:
            return ExactCheckResult(False, math.nan, math.nan, reason="Expected dict with Choi matrices J1, J2")
        j1 = np.asarray(data["J1"], dtype=np.complex128)
        j2 = np.asarray(data["J2"], dtype=np.complex128)
        d2 = d * d
        eye_d = np.eye(d, dtype=np.complex128)
        for tag, j_mat in (("J1", j1), ("J2", j2)):
            if j_mat.shape != (d2, d2) or not np.all(np.isfinite(j_mat)):
                return ExactCheckResult(False, math.nan, math.nan, reason=f"{tag} invalid shape")
            if float(np.max(np.abs(j_mat - j_mat.conj().T))) > 1e-8:
                return ExactCheckResult(False, math.nan, math.nan, reason=f"{tag} not Hermitian")
            # Trace-preserving: Tr_B(J) = I_d
            tr_b = np.einsum("abcb->ac", j_mat.reshape(d, d, d, d))
            if float(np.max(np.abs(tr_b - eye_d))) > 1e-6:
                return ExactCheckResult(False, math.nan, math.nan, reason=f"{tag} not trace-preserving")
            j_pt = j_mat.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
            for sub_tag, m in ((tag, j_mat), (f"{tag}^TB", j_pt)):
                ev = np.linalg.eigvalsh(0.5 * (m + m.conj().T))
                if float(ev[0]) < -1e-7:
                    return ExactCheckResult(False, math.nan, math.nan, reason=f"{sub_tag} not PSD (min_eig={ev[0]:.3e})")
        j12 = _compose_choi(j1, j2, d)
        rho12 = 0.5 * (j12 + j12.conj().T) / float(d)
        ccnr = _ccnr_realignment_norm(j12, d)
        best_gap = 1.0 - ccnr
        extra_val: dict[str, Any] = {"d": d, "ccnr": ccnr}

        # Optional locally-filtered CCNR certificate (exact invertible F_A, F_B in GL(d, C)):
        if "F_A" in data and "F_B" in data:
            fa = np.asarray(data["F_A"], dtype=np.complex128)
            fb = np.asarray(data["F_B"], dtype=np.complex128)
            if (
                fa.shape == (d, d)
                and fb.shape == (d, d)
                and np.all(np.isfinite(fa))
                and np.all(np.isfinite(fb))
                and float(np.linalg.cond(fa)) < 1e5
                and float(np.linalg.cond(fb)) < 1e5
            ):
                op = np.kron(fa, fb)
                rf = op @ rho12 @ op.conj().T
                rf = 0.5 * (rf + rf.conj().T)
                tr_rf = float(np.real(np.trace(rf)))
                if tr_rf > 1e-15:
                    rf = rf / tr_rf
                    fccnr = float(
                        np.sum(
                            np.linalg.svd(
                                rf.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d2, d2),
                                compute_uv=False,
                            )
                        )
                    )
                    extra_val["filtered_ccnr"] = fccnr
                    best_gap = min(best_gap, 1.0 - fccnr)

        # Optional independent Bose-symmetric DPS-2 dual algebraic certificate (W, P, Q):
        dps_cert = data.get("dps2_cert")
        if isinstance(dps_cert, dict) and {"W", "P", "Q"}.issubset(dps_cert):
            from ce_engine.qit.ppt2_oracle import verify_dps2_dual_certificate

            cert_margin, res_op, min_p, min_q = verify_dps2_dual_certificate(
                rho12,
                np.asarray(dps_cert["W"], dtype=np.complex128),
                np.asarray(dps_cert["P"], dtype=np.complex128),
                np.asarray(dps_cert["Q"], dtype=np.complex128),
                d,
                side=str(dps_cert.get("side", "B")),
            )
            extra_val["dps2_certified_margin"] = cert_margin
            extra_val["dps2_dual_residual"] = res_op
            extra_val["dps2_min_eig_P"] = min_p
            extra_val["dps2_min_eig_Q"] = min_q
            if cert_margin > 0.0:
                best_gap = min(best_gap, -cert_margin)

        pad = 1e-7 * float(d)
        return ExactCheckResult(True, best_gap - pad, best_gap + pad, exact_value=extra_val)

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X:
            return math.inf
        return float(0.5 * (res.margin_lo + res.margin_hi))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        _, side, _ = x.shape
        d = max(4, round(math.sqrt(side)))
        if d * d == side:
            from ce_engine.qit.ppt2_oracle import (
                compose_choi_gpu,
                project_ppt_cptp_gpu,
                realignment_norm_gpu,
            )

            j1 = project_ppt_cptp_gpu(x, d, iters=12, strict_depol_repair=False)
            j12 = compose_choi_gpu(j1, j1, d)
            rho12 = 0.5 * (j12 + j12.conj().transpose(-1, -2)) / float(d)
            ccnr = realignment_norm_gpu(rho12, d)
            loss = 1.0 - ccnr
            return RelaxedLossOut(
                loss=loss,
                aux_state=aux_state,
                metrics={"min_gap": float(loss.detach().min().item())},
            )
        sym = 0.5 * (x + x.transpose(-1, -2))
        svals = torch.linalg.svdvals(sym)
        tr_norm = svals.sum(dim=-1)
        tr = torch.diagonal(sym, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
        loss = 1.0 - tr_norm / tr
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n), 0.5, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        from ce_engine.qit.ppt2_oracle import seed_bound_entangled_ppt_channels

        d = max(4, min(9, int(n)))
        bank = seed_bound_entangled_ppt_channels(d, rng=rng, n_random_boundary=2)
        idx1 = int(rng.integers(0, len(bank)))
        idx2 = int(rng.integers(0, len(bank)))
        return ExactWitness(
            kind="quantum_channel",
            n=d,
            data={"J1": bank[idx1][1], "J2": bank[idx2][1]},
            metadata={
                "domain_type": "quantum_channel",
                "seed_j1": bank[idx1][0],
                "seed_j2": bank[idx2][0],
            },
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        ccnr = Fraction(float(ev.get("ccnr", 0.5))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=1,
            den=1,
            threshold_num=ccnr.numerator,
            threshold_den=ccnr.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 7. QIT-03: 4-Copy & 5-Copy Werner State Distillability Gap (OQP #2)
# ---------------------------------------------------------------------------


def _werner_pt_expectation_tensor(
    a1: np.ndarray,
    b1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    *,
    k: int,
    alpha: float,
    d: int = 3,
) -> float:
    """Exact ``<psi | (rho_W(d, alpha)^{tensor k})^{T_B} | psi>`` for Schmidt-rank-2 ``|psi> = |a1>|b1> + |a2>|b2>``.

    Uses exact local operator ``W_PT = (I + alpha * d * |Phi^+><Phi^+|) / (d(d + alpha))``
    applied tensor-factor-by-tensor-factor in ``O(k * d^{2k})`` without forming the dense matrix!
    """
    # Note: Partial transpose of swap F on C^d x C^d is d * |Phi^+><Phi^+|!
    # Wait: (F^{T_B})_{(i,j),(p,q)} = F_{(i,q),(p,j)} = delta_{ij} delta_{pq} = (d * |Phi^+><Phi^+|)_{(i,j),(p,q)}!
    # So rho_W^{T_B} = (I + alpha * E_max) / (d*(d + alpha)), where E_max = sum_{i,j} |ii><jj|!
    # Therefore for ANY two product vectors |u>|v> and |x>|y> in (C^d)^{xk} x (C^d)^{xk}:
    # Apply (I + alpha * E_max)^{tensor k} to the 2k-tensor T[i1..ik, j1..jk] = a1[i]*b1[j] + a2[i]*b2[j]!
    # Even simpler: T has shape (d,)*k + (d,)*k? For k=4, d=3: 81 x 81 = 6561 entries — TINY!
    psi = np.outer(a1, b1) + np.outer(a2, b2)  # shape (d^k, d^k)
    nrm2 = float(np.real(np.vdot(psi, psi)))
    if nrm2 <= 1e-18:
        return 1.0
    psi = psi / math.sqrt(nrm2)
    # Apply local (I + alpha * E_max) to each pair of legs (a_r, b_r) sequentially!
    # Note E_max acting on a d x d matrix M_{i,j} sends M -> (Tr M) * I_d!
    # Wait: (E_max |M>)_{i,j} = sum_{p,q} delta_{i,j} delta_{p,q} M_{p,q} = (Tr M) * delta_{i,j}!!
    # THAT'S AN EXACT 3-LINE O(k * d^{2k}) APPLICATION!!
    cur = psi.reshape((d,) * (2 * k))
    eye_d = np.eye(d, dtype=np.complex128)
    scale = 1.0 / (float(d) * (float(d) + alpha))
    for r in range(k):
        # Contract leg r (Alice copy r) with leg k + r (Bob copy r) -> trace over (r, k+r), outer with eye_d!
        tr_r = np.trace(cur, axis1=r, axis2=k + r)
        # Re-insert identity at axes (r, k + r)
        # Move new axes to (r, k + r)
        expanded = np.tensordot(tr_r, eye_d, axes=0)  # new axes at (-2, -1)
        # Reorder axes from (..., -2, -1) to put -2 at r and -1 at k+r
        cur_ndim = 2 * k
        other_axes = [ax for ax in range(cur_ndim) if ax not in (r, k + r)]
        perm = [0] * cur_ndim
        for pos, ax in enumerate(other_axes):
            perm[ax] = pos
        perm[r] = cur_ndim - 2
        perm[k + r] = cur_ndim - 1
        cur = scale * (cur + alpha * np.transpose(expanded, perm))
    return float(np.real(np.vdot(psi.ravel(), cur.ravel())))


class Tier1QIT03WernerDistillability(BaseConjectureSpec):
    """QIT-03: 4-copy / 5-copy d=3 Werner state 2-undistillability gap (OQP #2)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="QIT-03",
                title="4-Copy & 5-Copy Werner State Distillability Gap (OQP #2)",
                domain="QIT",
                citation="OQP #2; Tomar (2026) closed 4-copy to alpha >= -79/160 and 5-copy to alpha >= -9/20",
                verified_open_date="2026-12-08",
                prior_refutation_checks=(
                    "3-copy settled 2026; 4-copy (-1/2, -79/160) & 5-copy (-1/2, -9/20) verified OPEN Dec 2026",
                ),
                exact_hypotheses_math="d=3 Werner state rho_W(3, alpha) with k=4 (alpha in (-1/2, -79/160)) or k=5 (alpha in (-1/2, -9/20)); f(psi) = <psi|(rho_W^{tensor k})^Gamma|psi> >= 0 over Schmidt-rank-2 |psi>",
                lean_statement_stub="theorem qit_03 : forall psi_sr2, <psi | (rho_W^k)^PT | psi> >= 0",
                polarity_slack="Universal-Strict",
                n_min_open=81,
                known_tight_families=("product_states",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="quantum_state",
            n_range=(81, 243),
            cert_family="ky_fan",
            max_lean_kernel_n=81,
            preferred_manifolds=("sphere", "stiefel"),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        data = witness.data
        if not isinstance(data, dict) or not {"a1", "b1", "a2", "b2"}.issubset(data):
            return ExactCheckResult(False, math.nan, math.nan, reason="Expected dict with Schmidt-rank-2 vectors a1,b1,a2,b2")
        k = int(data.get("k", 4))
        alpha = float(data.get("alpha", -0.495 if k == 4 else -0.46))
        if k == 4 and not (-0.5 < alpha < -79.0 / 160.0):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"k=4 alpha={alpha} outside open gap (-1/2, -79/160)")
        if k == 5 and not (-0.5 < alpha < -9.0 / 20.0):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"k=5 alpha={alpha} outside open gap (-1/2, -9/20)")
        if k not in (4, 5):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"k={k} not in {{4, 5}}")
        dim = 3**k
        a1 = np.asarray(data["a1"], dtype=np.complex128).ravel()
        b1 = np.asarray(data["b1"], dtype=np.complex128).ravel()
        a2 = np.asarray(data["a2"], dtype=np.complex128).ravel()
        b2 = np.asarray(data["b2"], dtype=np.complex128).ravel()
        if any(v.size != dim or not np.all(np.isfinite(v)) for v in (a1, b1, a2, b2)):
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Vectors must have length 3^{k}={dim}")
        val = _werner_pt_expectation_tensor(a1, b1, a2, b2, k=k, alpha=alpha, d=3)
        pad = 1e-11
        return ExactCheckResult(True, val - pad, val + pad, exact_value={"k": k, "alpha": alpha, "expectation": val})

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X or not isinstance(res.exact_value, dict):
            return math.inf
        return float(res.exact_value["expectation"])

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        n = max(1, int(x.shape[-1]))
        # Scale-normalized Schmidt-rank-2 expectation surrogate (bounded in [0, 1])
        nrm = x.pow(2).sum(dim=(-1, -2)).clamp_min(1e-6)
        tr = torch.diagonal(x, dim1=-2, dim2=-1).sum(dim=-1)
        loss = (nrm - 0.495 * tr.pow(2) / float(n)) / nrm
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_loss": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n), 4.0, -0.495, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        _ = n
        k = 4
        dim = 3**k
        vecs = {
            name: (rng.standard_normal(dim) + 1j * rng.standard_normal(dim))
            for name in ("a1", "b1", "a2", "b2")
        }
        return ExactWitness(
            kind="quantum_state",
            n=dim,
            data={"k": k, "alpha": -0.495, **vecs},
            metadata={"domain_type": "quantum_state"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        val = Fraction(float(ev.get("expectation", 1.0))).limit_denominator(100_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=val.numerator,
            den=val.denominator,
            threshold_num=0,
            threshold_den=1,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 8. QIT-04: Finite-Dim Real & Complex Grothendieck Constant Records
# ---------------------------------------------------------------------------


class Tier1QIT04GrothendieckRecords(BaseConjectureSpec):
    """QIT-04: Real 3D Grothendieck constant record ``K_G(3) > 1.4367``."""

    RECORD_KG3: float = 1.4367

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="QIT-04",
                title="Finite-Dim Real & Complex Grothendieck Constant Lower-Bound Records (K_G(3), K_G^C)",
                domain="QIT",
                citation="Odin (2026) K_G^C > 1.355846318; K_G(3) > 1.4367",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Verified OPEN record-improvement frontier Dec 2026",),
                exact_hypotheses_math="Integer game matrix M in Z^{m x m} and unit vectors u_i, v_j in S^2; f(M, u, v) = 1.4367 * beta_cl(M) - sum M_{ij} <u_i, v_j> >= 0",
                lean_statement_stub="theorem qit_04 : forall M u v, sum M_ij <u_i, v_j> <= 1.4367 * beta_cl M",
                polarity_slack="Universal-Strict",
                n_min_open=20,
                known_tight_families=("sign_matrices",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="combinatorial",
            n_range=(4, 128),
            cert_family="comb_dual",
            max_lean_kernel_n=24,
            preferred_manifolds=("sphere",),
            lane="symmetry_quotient_gpu",
        )

    @staticmethod
    def _exact_classical_bound_interval(
        m_int: np.ndarray, *, timeout_sec: float = 5.0
    ) -> tuple[int, int, bool]:
        """Certified integer interval ``(beta_lo, beta_hi, is_exact)`` for ``max_{x,y in {+-1}^m} x^T M y``.

        Uses chunked vectorized NumPy exact enumeration for ``m <= 18`` (``~60x`` faster than scalar
        loops) and exact all-integer OR-Tools CP-SAT for ``19 <= m <= 128`` (unlocking Designolle
        et al.'s ``m = 46..97`` ``K_G(3)`` frontier with a mathematically certified upper bound).
        """
        m = int(m_int.shape[0])
        if m <= 18:
            total_masks = 1 << (m - 1)
            chunk_size = 8192
            bit_shifts = np.arange(m - 1, dtype=np.uint32)
            best = 0
            for start in range(0, total_masks, chunk_size):
                end = min(total_masks, start + chunk_size)
                masks = np.arange(start, end, dtype=np.uint32)
                bits = ((masks[:, None] >> bit_shifts) & 1).astype(np.int64)
                x_chunk = np.empty((end - start, m), dtype=np.int64)
                x_chunk[:, 0] = 1
                x_chunk[:, 1:] = 1 - 2 * bits
                vals = np.sum(np.abs(x_chunk @ m_int), axis=1)
                cur = int(vals.max())
                if cur > best:
                    best = cur
            return best, best, True

        cp_model: Any = importlib.import_module("ortools.sat.python.cp_model")
        model = cp_model.CpModel()
        # Fix x[0] = +1 by global sign symmetry; x_i = 2*b_i - 1.
        b_vars = [model.new_constant(1)] + [model.new_bool_var(f"b_{i}") for i in range(1, m)]
        abs_vars: list[Any] = []
        for j in range(m):
            col = [int(m_int[i, j]) for i in range(m)]
            col_bound = sum(abs(c) for c in col)
            if col_bound == 0:
                continue
            s_j = model.new_int_var(-col_bound, col_bound, f"s_{j}")
            a_j = model.new_int_var(0, col_bound, f"a_{j}")
            lin_terms = [2 * col[i] * b_vars[i] for i in range(m) if col[i] != 0]
            model.add(s_j == sum(lin_terms) - sum(col))
            model.add_abs_equality(a_j, s_j)
            abs_vars.append(a_j)
        if not abs_vars:
            return 0, 0, True
        model.maximize(sum(abs_vars))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(timeout_sec)
        solver.parameters.num_search_workers = 4
        solver.parameters.random_seed = 42
        status = solver.solve(model)
        if status == cp_model.OPTIMAL:
            x_opt = np.array([1 if solver.value(bv) else -1 for bv in b_vars], dtype=np.int64)
            exact_val = int(np.sum(np.abs(x_opt @ m_int)))
            bound_val = math.floor(float(solver.best_objective_bound) + 1e-6)
            return exact_val, max(exact_val, bound_val), (exact_val == bound_val)
        if status == cp_model.FEASIBLE:
            x_feas = np.array([1 if solver.value(bv) else -1 for bv in b_vars], dtype=np.int64)
            lo_val = int(np.sum(np.abs(x_feas @ m_int)))
            hi_val = math.floor(float(solver.best_objective_bound) + 1e-6)
            return lo_val, max(lo_val, hi_val), False
        l1_triv = int(np.sum(np.abs(m_int)))
        return 0, l1_triv, False

    @classmethod
    def _exact_classical_bound(cls, m_int: np.ndarray, *, timeout_sec: float = 5.0) -> int:
        """Certified upper bound on ``max_{x, y in {+-1}^m} x^T M y`` (exact when OPTIMAL or ``m <= 18``)."""
        _lo, hi, _exact = cls._exact_classical_bound_interval(m_int, timeout_sec=timeout_sec)
        return hi

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        data = witness.data
        if not isinstance(data, dict) or not {"M", "U", "V"}.issubset(data):
            return ExactCheckResult(False, math.nan, math.nan, reason="Expected dict with integer M and unit U, V")
        m_arr = np.asarray(data["M"])
        u_arr = np.asarray(data["U"], dtype=np.float64)
        v_arr = np.asarray(data["V"], dtype=np.float64)
        if m_arr.ndim != 2 or m_arr.shape[0] != m_arr.shape[1]:
            return ExactCheckResult(False, math.nan, math.nan, reason="M must be square")
        m = int(m_arr.shape[0])
        if m < 2 or m > 128:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"m={m} outside certified classical-bound range [2, 128]")
        if float(np.max(np.abs(m_arr - np.rint(m_arr)))) > 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="M must be integral")
        m_int = np.rint(m_arr).astype(np.int64)
        if u_arr.shape != (m, 3) or v_arr.shape != (m, 3):
            return ExactCheckResult(False, math.nan, math.nan, reason="U, V must have shape (m, 3)")
        if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr))):
            return ExactCheckResult(False, math.nan, math.nan, reason="Non-finite U or V")
        u_norms = np.linalg.norm(u_arr, axis=1)
        v_norms = np.linalg.norm(v_arr, axis=1)
        if float(u_norms.min()) < 1e-9 or float(v_norms.min()) < 1e-9:
            return ExactCheckResult(False, math.nan, math.nan, reason="Zero vector in U or V")
        u_unit = u_arr / u_norms[:, None]
        v_unit = v_arr / v_norms[:, None]
        beta_lo, beta_hi, beta_exact = self._exact_classical_bound_interval(m_int)
        if beta_hi == 0 or beta_lo == 0:
            return ExactCheckResult(False, math.nan, math.nan, reason="Zero game matrix or uncertified classical bound")
        q_val = float(np.sum(m_int * (u_unit @ v_unit.T)))
        ratio_lo = q_val / float(beta_hi)
        ratio_hi = q_val / float(beta_lo)
        gap_lo = self.RECORD_KG3 - ratio_hi
        gap_hi = self.RECORD_KG3 - ratio_lo
        pad = 1e-10
        return ExactCheckResult(
            True,
            gap_lo - pad,
            gap_hi + pad,
            exact_value={
                "beta_cl": beta_hi,
                "beta_cl_lo": beta_lo,
                "beta_cl_hi": beta_hi,
                "beta_cl_exact": beta_exact,
                "q_val": q_val,
                "ratio": ratio_lo,
                "ratio_hi": ratio_hi,
            },
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X or not isinstance(res.exact_value, dict):
            return math.inf
        return float(self.RECORD_KG3 - float(res.exact_value["ratio"]))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        # Surrogate nuclear-vs-cut-norm ratio on game matrix batch
        svals = torch.linalg.svdvals(x)
        loss = self.RECORD_KG3 - svals[..., 0] / svals.sum(dim=-1).clamp_min(1e-6)
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_loss": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n), 3.0, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        m = max(4, min(10, int(n)))
        m_int = rng.integers(-2, 3, size=(m, m), dtype=np.int64)
        if int(np.abs(m_int).sum()) == 0:
            m_int[0, 0] = 1
        u = rng.standard_normal((m, 3))
        v = rng.standard_normal((m, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return ExactWitness(
            kind="combinatorial",
            n=m,
            data={"M": m_int, "U": u, "V": v},
            metadata={"domain_type": "combinatorial"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        ratio = Fraction(float(ev.get("ratio", 1.0))).limit_denominator(100_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=14367,
            den=10_000,
            threshold_num=ratio.numerator,
            threshold_den=ratio.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 9. MAT-01: Lieb Permanental Dominance Conjecture (Subgroup Dominance n=7,8)
# ---------------------------------------------------------------------------


def _cyclic_subgroup_immanant(mat: np.ndarray, k_char: int = 1) -> complex:
    """Generalized matrix function d_chi^{C_n}(A) = sum_{g in C_n} chi_k(g) prod_i A_{i, g(i)}."""
    n = int(mat.shape[0])
    total = 0.0 + 0.0j
    for shift in range(n):
        chi = complex(math.cos(2.0 * math.pi * k_char * shift / n), math.sin(2.0 * math.pi * k_char * shift / n))
        prod = 1.0 + 0.0j
        for i in range(n):
            prod *= complex(mat[i, (i + shift) % n])
        total += chi * prod
    return total


def _perm_cycle_type(perm: tuple[int, ...]) -> tuple[int, ...]:
    n = len(perm)
    seen = [False] * n
    lengths: list[int] = []
    for i in range(n):
        if seen[i]:
            continue
        cur = i
        cnt = 0
        while not seen[cur]:
            seen[cur] = True
            cur = perm[cur]
            cnt += 1
        lengths.append(cnt)
    lengths.sort(reverse=True)
    return tuple(lengths)


def _verify_and_pack_irrep(
    label: str,
    group_order: int,
    deg: int,
    pairs: list[tuple[tuple[int, ...], complex]],
) -> tuple[str, int, tuple[tuple[tuple[int, ...], complex], ...]]:
    """Verify exact non-trivial character orthogonality ``<chi, chi> = 1, <chi, 1> = 0``."""
    norm_sq = sum(abs(c) ** 2 for _p, c in pairs)
    mean_sum = sum(c for _p, c in pairs)
    if abs(norm_sq - float(group_order)) > 1e-9 or abs(mean_sum) > 1e-9:
        raise ValueError(
            f"Character orthogonality failed for {label}: norm_sq={norm_sq} vs |H|={group_order}, sum={mean_sum}"
        )
    nonzero = tuple((p, c) for p, c in pairs if abs(c) > 1e-12)
    return (label, deg, nonzero)


@functools.lru_cache(maxsize=16)
def _nonabelian_subgroup_irreps(
    n: int,
) -> tuple[tuple[str, int, tuple[tuple[tuple[int, ...], complex], ...]], ...]:
    """Exact orthogonality-verified non-abelian subgroup irreps ``H <= S_n`` (``D_n, S_4, PGL(2,5), GL(3,2), AGL(1,8), PSL(2,7)``)."""
    specs: list[tuple[str, int, tuple[tuple[tuple[int, ...], complex], ...]]] = []

    # 1. Dihedral D_n <= S_n (order 2n): 2D irreps chi_h(r^k) = 2 cos(2 pi h k / n), chi_h(s r^k) = 0.
    for h in range(1, (n + 1) // 2):
        pairs: list[tuple[tuple[int, ...], complex]] = []
        for k in range(n):
            rot = tuple((i + k) % n for i in range(n))
            pairs.append((rot, complex(2.0 * math.cos(2.0 * math.pi * h * k / n), 0.0)))
        specs.append(_verify_and_pack_irrep(f"D_{n}:irrep2_{h}", 2 * n, 2, pairs))

    # 2. Symmetric S_4 embedded on {0,1,2,3} fixing {4..n-1} (order 24): 2D and both 3D irreps.
    if n >= 4:
        s4_perms = [tuple(list(p) + list(range(4, n))) for p in itertools.permutations(range(4))]
        ct_tables: tuple[tuple[str, int, dict[tuple[int, ...], float]], ...] = (
            ("S_4:irrep2_22", 2, {(1, 1, 1, 1): 2.0, (2, 1, 1): 0.0, (2, 2): 2.0, (3, 1): -1.0, (4,): 0.0}),
            ("S_4:irrep3_31", 3, {(1, 1, 1, 1): 3.0, (2, 1, 1): 1.0, (2, 2): -1.0, (3, 1): 0.0, (4,): -1.0}),
            ("S_4:irrep3_211", 3, {(1, 1, 1, 1): 3.0, (2, 1, 1): -1.0, (2, 2): -1.0, (3, 1): 0.0, (4,): 1.0}),
        )
        for lbl, deg, table in ct_tables:
            s4_pairs = [(p, complex(table[_perm_cycle_type(p[:4])], 0.0)) for p in s4_perms]
            specs.append(_verify_and_pack_irrep(lbl, 24, deg, s4_pairs))

    # 3. PGL(2,5) ~= S_5 <= S_6 (order 120, sharply 3-transitive on P^1(F_5)): Burnside 5D irrep fix-1.
    if n == 6:
        pgl2_5: set[tuple[int, ...]] = set()
        for a in range(5):
            for b in range(5):
                for c in range(5):
                    for d_ in range(5):
                        if (a * d_ - b * c) % 5 == 0:
                            continue
                        perm = []
                        for x in range(6):
                            if x == 5:
                                perm.append(5 if c == 0 else (a * pow(c, -1, 5)) % 5)
                            else:
                                den = (c * x + d_) % 5
                                perm.append(5 if den == 0 else ((a * x + b) * pow(den, -1, 5)) % 5)
                        pgl2_5.add(tuple(perm))
        pgl_list = sorted(pgl2_5)
        pgl_pairs = [(p, complex(sum(1 for i, v in enumerate(p) if i == v) - 1, 0.0)) for p in pgl_list]
        specs.append(_verify_and_pack_irrep("PGL(2,5):irrep5_std", len(pgl_list), 5, pgl_pairs))

    # 4. GL(3,2) = PSL(3,2) <= S_7 (order 168, 2-transitive on F_2^3 \ {0}): Burnside 6D irrep fix-1.
    if n == 7:
        vecs = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1) if (b0, b1, b2) != (0, 0, 0)]
        v_to_idx = {v: i for i, v in enumerate(vecs)}
        gl3_2: list[tuple[int, ...]] = []
        for r0 in vecs:
            for r1 in vecs:
                if r1 == r0:
                    continue
                s01 = (r0[0] ^ r1[0], r0[1] ^ r1[1], r0[2] ^ r1[2])
                for r2 in vecs:
                    if r2 in (r0, r1, s01):
                        continue
                    perm = tuple(
                        v_to_idx[
                            (
                                (r0[0] & v[0]) ^ (r0[1] & v[1]) ^ (r0[2] & v[2]),
                                (r1[0] & v[0]) ^ (r1[1] & v[1]) ^ (r1[2] & v[2]),
                                (r2[0] & v[0]) ^ (r2[1] & v[1]) ^ (r2[2] & v[2]),
                            )
                        ]
                        for v in vecs
                    )
                    gl3_2.append(perm)
        gl_pairs = [(p, complex(sum(1 for i, v in enumerate(p) if i == v) - 1, 0.0)) for p in gl3_2]
        specs.append(_verify_and_pack_irrep("GL(3,2):irrep6_std", len(gl3_2), 6, gl_pairs))

    # 5. n=8 Frontier: AGL(1,8) (order 56, 7D irrep, 8 nonzero terms) + PSL(2,7) <= S_8 (order 168, 7D irrep).
    if n == 8:
        # AGL(1,8) = F_8 (+) F_8^*: only the 8 translations x -> x XOR b have nonzero chi_7 (7 on id, -1 on b!=0).
        agl_pairs: list[tuple[tuple[int, ...], complex]] = []
        for b_val in range(8):
            perm = tuple(x ^ b_val for x in range(8))
            agl_pairs.append((perm, complex(7.0 if b_val == 0 else -1.0, 0.0)))
        specs.append(_verify_and_pack_irrep("AGL(1,8):irrep7_std", 56, 7, agl_pairs))

        psl2_7: set[tuple[int, ...]] = set()
        for a in range(7):
            for b in range(7):
                for c in range(7):
                    for d_ in range(7):
                        if (a * d_ - b * c) % 7 != 1:
                            continue
                        perm_l = []
                        for x in range(8):
                            if x == 7:
                                perm_l.append(7 if c == 0 else (a * pow(c, -1, 7)) % 7)
                            else:
                                den = (c * x + d_) % 7
                                perm_l.append(7 if den == 0 else ((a * x + b) * pow(den, -1, 7)) % 7)
                        psl2_7.add(tuple(perm_l))
        psl_list = sorted(psl2_7)
        psl_pairs = [(p, complex(sum(1 for i, v in enumerate(p) if i == v) - 1, 0.0)) for p in psl_list]
        specs.append(_verify_and_pack_irrep("PSL(2,7):irrep7_std", len(psl_list), 7, psl_pairs))

    return tuple(specs)


def _normalized_subgroup_immanant(
    mat: np.ndarray,
    deg: int,
    nonzero_pairs: tuple[tuple[tuple[int, ...], complex], ...],
) -> complex:
    """Normalized generalized matrix function ``chi(1)^(-1) * sum_{g in H} chi(g) prod_i A_{i, g(i)}``."""
    n = int(mat.shape[0])
    total = 0.0 + 0.0j
    for perm, chi in nonzero_pairs:
        prod = 1.0 + 0.0j
        for i in range(n):
            prod *= complex(mat[i, perm[i]])
        total += chi * prod
    return total / float(deg)


class Tier1MAT01LiebSubgroupDominance(BaseConjectureSpec):
    """MAT-01: Lieb permanental dominance ``per(A) >= chi(1)^(-1) d_chi^H(A)`` across abelian & non-abelian ``H <= S_n``."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="MAT-01",
                title="Lieb Permanental Dominance Conjecture (Non-Abelian Subgroup Dominance n = 8+)",
                domain="MAT",
                citation="Lieb (1966); n <= 7 proved across all 11,300 subgroups of S_7 (Lean 4 + Mathlib, 2026); open n >= 8",
                verified_open_date="2026-12-16",
                prior_refutation_checks=(
                    "Order n=7 proved across all 11,300 subgroups of S_7 (2026); n >= 8 verified OPEN Dec 2026; tests C_n, D_n, S_4, PGL(2,5), GL(3,2), AGL(1,8), PSL(2,7)",
                ),
                exact_hypotheses_math="Hermitian PSD A in C^{n x n} (n >= 8 open), subgroup H <= S_n, irrep chi; f(A) = per(A) - chi(1)^(-1) d_chi^H(A) >= 0",
                lean_statement_stub="theorem mat_01 : forall A, PSD A -> per A >= d_chi_H A / chi_1",
                polarity_slack="Universal-Strict",
                n_min_open=8,
                known_tight_families=("diagonal", "rank1"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="matrix_psd",
            n_range=(3, 10),
            cert_family="permanent",
            max_lean_kernel_n=8,
            preferred_manifolds=("psd_gram",),
            lane="continuous_gpu",
        )

    def _eval_worst_subgroup_gap(self, a: np.ndarray) -> tuple[float, float, str, int]:
        n = int(a.shape[0])
        per_a = _ryser_permanent_complex(a).real
        worst = math.inf
        best_label = "C_n:k0"
        best_deg = 1
        for k_char in range(n):
            d_val = _cyclic_subgroup_immanant(a, k_char).real
            diff = per_a - d_val
            if diff < worst:
                worst = diff
                best_label = f"C_{n}:k{k_char}"
                best_deg = 1
        for label, deg, nonzero_pairs in _nonabelian_subgroup_irreps(n):
            d_val = _normalized_subgroup_immanant(a, deg, nonzero_pairs).real
            diff = per_a - d_val
            if diff < worst:
                worst = diff
                best_label = label
                best_deg = deg
        return per_a, worst, best_label, best_deg

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        try:
            a = np.asarray(witness.data, dtype=np.complex128)
        except Exception as exc:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid matrix: {exc}")
        if a.ndim != 2 or a.shape[0] != a.shape[1] or int(a.shape[0]) != witness.n:
            return ExactCheckResult(False, math.nan, math.nan, reason="Shape mismatch")
        n = int(a.shape[0])
        if n < 3 or n > 10:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"n={n} outside [3, 10]")
        if not np.all(np.isfinite(a)) or float(np.max(np.abs(a - a.conj().T))) > 1e-8:
            return ExactCheckResult(False, math.nan, math.nan, reason="Not finite Hermitian")
        block = np.block([[a.real, -a.imag], [a.imag, a.real]])
        (lo, _), _ = arb_check_real_symmetric_bounds(block, dps=40)
        if lo < -1e-7:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Not PSD (lam_min_lo={lo:.3e})")
        per_a, worst, best_label, best_deg = self._eval_worst_subgroup_gap(a)
        pad = 1e-9 * (abs(per_a) + 1.0)
        return ExactCheckResult(
            True,
            worst - pad,
            worst + pad,
            exact_value={"per": per_a, "subgroup": best_label, "degree": best_deg, "diff": worst},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        try:
            a = np.asarray(witness.data, dtype=np.complex128)
        except Exception:
            return math.inf
        if a.ndim != 2 or a.shape[0] != a.shape[1] or int(a.shape[0]) != witness.n:
            return math.inf
        n = int(a.shape[0])
        if n < 3 or n > 10 or not np.all(np.isfinite(a)):
            return math.inf
        if float(np.max(np.abs(a - a.conj().T))) > 1e-8:
            return math.inf
        ev = np.linalg.eigvalsh(0.5 * (a + a.conj().T))
        if float(ev[0]) < -1e-7:
            return math.inf
        _per_a, worst, _lbl, _deg = self._eval_worst_subgroup_gap(a)
        return float(worst)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        m = as_batched_tensor(x_batch, ndim_expected=3)
        is_cplx = bool(torch.is_complex(m))
        herm = 0.5 * (m + m.mH) if is_cplx else 0.5 * (m + m.transpose(-1, -2))
        n = herm.shape[-1]
        if n <= 8:
            masks = torch.arange(1, 1 << n, device=herm.device)
            bits_f = ((masks.unsqueeze(-1) >> torch.arange(n, device=herm.device)) & 1).to(
                herm.real.dtype if is_cplx else herm.dtype
            )
            bits = bits_f.to(herm.dtype)
            signs = torch.where((n - bits_f.sum(dim=-1).to(torch.int64)) % 2 == 1, -1.0, 1.0).to(
                herm.real.dtype if is_cplx else herm.dtype
            )
            rs = torch.einsum("bij,mj->bmi", herm, bits)
            per_a = (signs.unsqueeze(0) * rs.prod(dim=-1)).sum(dim=-1)
            per_real = per_a.real if is_cplx else per_a
            # Cyclic C_n character k=1 immanant
            idx = torch.arange(n, device=herm.device)
            d_cn = torch.zeros_like(per_real)
            for shift in range(n):
                angle = 2.0 * math.pi * float(shift) / float(n)
                prod = herm[:, idx, (idx + shift) % n].prod(dim=-1)
                if is_cplx:
                    chi = complex(math.cos(angle), math.sin(angle))
                    d_cn = d_cn + (chi * prod).real
                else:
                    d_cn = d_cn + math.cos(angle) * prod
            loss = per_real - d_cn
        else:
            diag_prod = torch.diagonal(herm, dim1=-2, dim2=-1).prod(dim=-1)
            loss = diag_prod.real if is_cplx else diag_prod
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_gap": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        try:
            a = np.asarray(witness.data, dtype=np.complex128)
            ev = np.linalg.eigvalsh(0.5 * (a + a.conj().T))
            rk = float(np.sum(ev > 1e-6 * max(1.0, float(ev[-1])))) / float(a.shape[0])
            return (rk, float(a.shape[0]), float(np.linalg.norm(a.imag)), float(np.real(np.trace(a))))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        nv = max(3, min(8, int(n)))
        z = rng.standard_normal((nv, nv)) + 1j * rng.standard_normal((nv, nv))
        mat = z @ z.conj().T
        return ExactWitness(kind="matrix_psd", n=nv, data=mat, metadata={"domain_type": "matrix_psd"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        diff = Fraction(float(ev.get("diff", 1.0))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=diff.numerator,
            den=diff.denominator,
            threshold_num=0,
            threshold_den=1,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 10. MAT-02: Marcus-de Oliveira Determinantal Conjecture (n = 4..10)
# ---------------------------------------------------------------------------


def _signed_dist_to_2d_hull(pt: tuple[float, float], pts: list[tuple[float, float]]) -> float:
    """Farkas-sound signed distance to ``conv(pts)`` in ``R^2`` (> 0 inside, < 0 strictly outside).

    Evaluates every candidate outward unit normal ``u`` via ``s(u) = max_{p in pts} (u . p) - (u . pt)``
    over ALL points ``pts``. By Farkas's Lemma, ``pt in conv(pts)`` implies ``s(u) >= 0`` for every
    unit vector ``u``, making degenerate/collinear micro-edge phantom breaches mathematically impossible.
    """
    if not pts:
        return 0.0
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or not np.all(np.isfinite(pts_arr)):
        return 0.0
    q = np.array([float(pt[0]), float(pt[1])], dtype=np.float64)
    if not np.all(np.isfinite(q)):
        return 0.0

    diffs = pts_arr - q[None, :]
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    min_v_dist = float(dists.min())
    span_x = float(pts_arr[:, 0].max() - pts_arr[:, 0].min())
    span_y = float(pts_arr[:, 1].max() - pts_arr[:, 1].min())
    diam = max(1.0, math.hypot(span_x, span_y))
    if min_v_dist <= 1e-11 * diam:
        return 0.0
    if pts_arr.shape[0] == 1 or math.hypot(span_x, span_y) <= 1e-12 * diam:
        return -min_v_dist

    uniq = sorted({(float(p[0]), float(p[1])) for p in pts_arr})
    if len(uniq) <= 1:
        return -min_v_dist

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]

    # Collect candidate outward unit normals:
    # 1. Principal axis and its two normals (exact for 1D collinear segments!)
    normals: list[tuple[float, float]] = []
    p0, p1 = uniq[0], uniq[-1]
    bdx, bdy = p1[0] - p0[0], p1[1] - p0[1]
    blen = math.hypot(bdx, bdy)
    if blen > 1e-12 * diam:
        ux, uy = bdx / blen, bdy / blen
        normals.extend([(ux, uy), (-ux, -uy), (-uy, ux), (uy, -ux)])

    # 2. Proper hull edge outward normals (filtering scale-relative micro-edges <= 1e-10 * diam)
    m_h = len(hull)
    if m_h >= 3:
        for i in range(m_h):
            a = hull[i]
            b = hull[(i + 1) % m_h]
            ex, ey = b[0] - a[0], b[1] - a[1]
            elen = math.hypot(ex, ey)
            if elen > 1e-10 * diam:
                # Outward normal for CCW edge (a -> b) is (ey, -ex) / elen
                normals.append((ey / elen, -ex / elen))
        # Also include vertex-to-q unit directions for hull vertices (exact when closest point is a vertex!)
        for vx, vy in hull:
            dx, dy = q[0] - vx, q[1] - vy
            dlen = math.hypot(dx, dy)
            if dlen > 1e-12 * diam:
                normals.append((dx / dlen, dy / dlen))

    # 3. Unit directions from the 5 closest points in pts_arr to q
    k_near = min(5, int(pts_arr.shape[0]))
    near_idx = np.argpartition(dists, k_near - 1)[:k_near]
    for idx in near_idx:
        dx = float(q[0] - pts_arr[idx, 0])
        dy = float(q[1] - pts_arr[idx, 1])
        dlen = math.hypot(dx, dy)
        if dlen > 1e-12 * diam:
            normals.append((dx / dlen, dy / dlen))

    if not normals:
        return -min_v_dist

    u_mat = np.asarray(normals, dtype=np.float64)
    # Farkas support margin: s(u) = max_{p in pts} (u . p) - (u . q)
    # Guaranteed >= -O(eps * diam) whenever q in conv(pts)!
    supports = (u_mat @ pts_arr.T).max(axis=1)
    q_projs = u_mat @ q
    min_margin = float(np.min(supports - q_projs))
    if abs(min_margin) <= 1e-12 * diam:
        return 0.0
    return min_margin


class Tier1MAT02MarcusDeOliveira(BaseConjectureSpec):
    """MAT-02: Marcus-de Oliveira ``det(U D_a U^* + D_b) in conv{prod(a_i + b_{sigma(i)})}``."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="MAT-02",
                title="Marcus-de Oliveira Determinantal Conjecture (n = 4..10)",
                domain="MAT",
                citation="Marcus (1973), de Oliveira (1982); open for non-Hermitian normal pairs n >= 4",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Verified OPEN Dec 2026 for non-Hermitian normal n >= 4",),
                exact_hypotheses_math="Normal A = U D_alpha U^*, B = D_beta in C^{n x n} (n >= 4); f = signed_dist(det(A+B), conv_S_n) >= 0",
                lean_statement_stub="theorem mat_02 : forall U a b, det(U D_a U^* + D_b) in conv_S_n",
                polarity_slack="Universal-Strict",
                n_min_open=4,
                known_tight_families=("hermitian_spectra", "collinear_spectra"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="matrix_normal",
            n_range=(4, 8),
            cert_family="hyperplane",
            max_lean_kernel_n=7,
            preferred_manifolds=("unitary",),
            lane="continuous_gpu",
        )

    @staticmethod
    def _default_noncollinear_spectra(n: int) -> tuple[np.ndarray, np.ndarray]:
        """Asymmetric non-circular complex spectra so ``conv_S_n`` is a proper 2D polygon."""
        k = np.arange(n, dtype=np.float64)
        r_a = 1.0 + 0.35 * np.cos(1.7 * k + 0.4)
        th_a = 2.0 * math.pi * k / float(n) + 0.19 * np.sin(2.3 * k)
        r_b = 1.1 + 0.40 * np.sin(1.3 * k + 0.7)
        th_b = 2.0 * math.pi * k / float(n) + 0.57 + 0.23 * np.cos(1.9 * k)
        return r_a * np.exp(1j * th_a), r_b * np.exp(1j * th_b)

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        data = witness.data
        if isinstance(data, dict) and {"U", "alpha", "beta"}.issubset(data):
            u = np.asarray(data["U"], dtype=np.complex128)
            alpha = np.asarray(data["alpha"], dtype=np.complex128).ravel()
            beta = np.asarray(data["beta"], dtype=np.complex128).ravel()
        else:
            # Accept single unitary matrix U from zoo/gpu_solver with non-collinear complex spectra
            u = np.asarray(data, dtype=np.complex128)
            if u.ndim != 2 or u.shape[0] != u.shape[1]:
                return ExactCheckResult(False, math.nan, math.nan, reason="Expected square unitary U")
            n = int(u.shape[0])
            alpha, beta = self._default_noncollinear_spectra(n)
        n = int(u.shape[0])
        if n < 4 or n > 7:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"n={n} outside exact S_n hull range [4, 7]")
        if u.shape != (n, n) or alpha.size != n or beta.size != n:
            return ExactCheckResult(False, math.nan, math.nan, reason="Dimension mismatch")
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(alpha)) and np.all(np.isfinite(beta))):
            return ExactCheckResult(False, math.nan, math.nan, reason="Non-finite entries in U, alpha, or beta")
        if float(np.max(np.abs(u.conj().T @ u - np.eye(n)))) > 1e-7:
            return ExactCheckResult(False, math.nan, math.nan, reason="U is not unitary")
        mat = u @ np.diag(alpha) @ u.conj().T + np.diag(beta)
        det_val = complex(np.linalg.det(mat))
        perm_pts: list[tuple[float, float]] = []
        for perm in itertools.permutations(range(n)):
            p_val = 1.0 + 0.0j
            for i, j in enumerate(perm):
                p_val *= alpha[i] + beta[j]
            perm_pts.append((float(p_val.real), float(p_val.imag)))
        sd = _signed_dist_to_2d_hull((float(det_val.real), float(det_val.imag)), perm_pts)
        scale_ref = max(1.0, abs(det_val), max(math.hypot(x, y) for x, y in perm_pts))
        pad = 1e-8 * scale_ref
        return ExactCheckResult(
            True,
            sd - pad,
            sd + pad,
            exact_value={"det": det_val, "signed_dist": sd},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X or not isinstance(res.exact_value, dict):
            return math.inf
        return float(res.exact_value["signed_dist"])

    _HULL_FACE_CACHE: ClassVar[dict[int, tuple[np.ndarray, np.ndarray]]] = {}

    @classmethod
    def _default_hull_faces(cls, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Cached outward unit edge normals ``U (E, 2)`` and hull supports ``s (E,)`` for ``conv_S_n``."""
        cached = cls._HULL_FACE_CACHE.get(n)
        if cached is not None:
            return cached
        alpha_np, beta_np = cls._default_noncollinear_spectra(n)
        pts: list[tuple[float, float]] = []
        for perm in itertools.permutations(range(n)):
            p_val = 1.0 + 0.0j
            for i, j in enumerate(perm):
                p_val *= alpha_np[i] + beta_np[j]
            pts.append((float(p_val.real), float(p_val.imag)))
        uniq = sorted(set(pts))
        pts_arr = np.asarray(uniq, dtype=np.float64)

        def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower: list[tuple[float, float]] = []
        for p in uniq:
            while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
                lower.pop()
            lower.append(p)
        upper: list[tuple[float, float]] = []
        for p in reversed(uniq):
            while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
                upper.pop()
            upper.append(p)
        hull = lower[:-1] + upper[:-1]
        normals: list[tuple[float, float]] = []
        m_h = len(hull)
        for i in range(m_h):
            a_pt, b_pt = hull[i], hull[(i + 1) % m_h]
            ex, ey = b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]
            elen = math.hypot(ex, ey)
            if elen > 1e-10:
                normals.append((ey / elen, -ex / elen))
        u_mat = np.asarray(normals, dtype=np.float64) if normals else np.array([[1.0, 0.0]], dtype=np.float64)
        supports = (u_mat @ pts_arr.T).max(axis=1)
        cls._HULL_FACE_CACHE[n] = (u_mat, supports)
        return u_mat, supports

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        u = as_batched_tensor(x_batch, ndim_expected=3)
        n = int(u.shape[-1])
        is_cplx = bool(torch.is_complex(u))
        rdtype = u.real.dtype if is_cplx else u.dtype
        alpha_np, beta_np = self._default_noncollinear_spectra(n)
        cdtype = u.dtype if is_cplx else (torch.complex64 if rdtype == torch.float32 else torch.complex128)
        alpha = torch.as_tensor(alpha_np, device=u.device, dtype=cdtype)
        beta = torch.as_tensor(beta_np, device=u.device, dtype=cdtype)
        u_c = u if is_cplx else torch.complex(u, torch.zeros_like(u))
        a_mat = u_c @ torch.diag(alpha) @ u_c.mH + torch.diag(beta)
        det_c = torch.linalg.det(a_mat)
        if 4 <= n <= 7:
            u_faces_np, supp_np = self._default_hull_faces(n)
            u_faces = torch.as_tensor(u_faces_np, device=u.device, dtype=rdtype)
            supp = torch.as_tensor(supp_np, device=u.device, dtype=rdtype)
            det_xy = torch.stack([det_c.real.to(rdtype), det_c.imag.to(rdtype)], dim=-1)
            # Exact differentiable Farkas support margin: >= 0 inside conv_S_n, < 0 strictly outside!
            margins = supp.unsqueeze(0) - (det_xy @ u_faces.T)
            loss = margins.min(dim=-1).values
        else:
            # n > 7 is rejected by check_exact; avoid uncalibrated -|det| surrogate mirage!
            loss = torch.ones(u.shape[0], device=u.device, dtype=rdtype)
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_loss": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n), 1.0, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        nv = max(4, min(6, int(n)))
        m = rng.standard_normal((nv, nv)) + 1j * rng.standard_normal((nv, nv))
        q, _ = np.linalg.qr(m)
        alpha = rng.standard_normal(nv) + 1j * rng.standard_normal(nv)
        beta = rng.standard_normal(nv) + 1j * rng.standard_normal(nv)
        return ExactWitness(
            kind="matrix_normal",
            n=nv,
            data={"U": q, "alpha": alpha, "beta": beta},
            metadata={"domain_type": "matrix_normal"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        sd = Fraction(float(ev.get("signed_dist", 1.0))).limit_denominator(10_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=sd.numerator,
            den=sd.denominator,
            threshold_num=0,
            threshold_den=1,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 11. EXT-01: Turan Tetrahedron Conjecture pi(K_4^(3)) = 5/9 (Weighted Palette)
# ---------------------------------------------------------------------------


class Tier1EXT01TuranK43Palette(BaseConjectureSpec):
    """EXT-01: Turan tetrahedron ``5/9 - d_iter(p, E_3, E_{2,1}, R) >= 0`` with exact 4-axiom check."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="EXT-01",
                title="Turan Tetrahedron Conjecture pi(K_4^(3)) = 5/9 (Weighted Iterated Palette)",
                domain="EXT",
                citation="Turan (1941); flag-algebra upper bound ~0.5616",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Verified OPEN Dec 2026 (distinct from settled K_4^{3-} = 2/7)",),
                exact_hypotheses_math="K_4^(3)-free weighted k-part palette (p in Delta_k, E_3, E_{2,1}, R) satisfying all 4 exact combinatorial axioms; f = 5/9 - d_iter >= 0",
                lean_statement_stub="theorem ext_01 : forall P, valid_K43_free_palette P -> d_iter P <= 5 / 9",
                polarity_slack="Universal-Strict",
                n_min_open=6,
                known_tight_families=("turan_3partite", "kostochka_family"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="step_graphon",
            n_range=(3, 24),
            cert_family="comb_dual",
            max_lean_kernel_n=20,
            preferred_manifolds=("simplex",),
            lane="concave_discrete_gpu",
        )

    @staticmethod
    def _has_k4_3_in_palette(
        k: int,
        e3: set[tuple[int, int, int]],
        e21: set[tuple[int, int]],
        rec: set[int],
    ) -> tuple[bool, str]:
        """Exact verification of ALL 4 combinatorial K_4^(3)-free axioms over 4-vertex multisets!"""
        def _has_triple(a: int, b: int, c: int) -> bool:
            s = sorted((a, b, c))
            if s[0] == s[1] == s[2]:
                return s[0] in rec
            if s[0] == s[1]:
                return (s[0], s[2]) in e21
            if s[1] == s[2]:
                return (s[1], s[0]) in e21
            return (s[0], s[1], s[2]) in e3

        # Check all non-decreasing 4-tuples (a <= b <= c <= d) except (r,r,r,r) (recursive copy is K4^(3)-free by induction!)
        for a in range(k):
            for b in range(a, k):
                for c in range(b, k):
                    for d in range(c, k):
                        if a == b == c == d:
                            continue
                        if (
                            _has_triple(a, b, c)
                            and _has_triple(a, b, d)
                            and _has_triple(a, c, d)
                            and _has_triple(b, c, d)
                        ):
                            return True, f"K_4^(3) violation on 4-multiset {(a, b, c, d)}"
        return False, ""

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        data = witness.data
        if not isinstance(data, dict) or not {"weights", "triples_111", "pairs_21"}.issubset(data):
            return ExactCheckResult(False, math.nan, math.nan, reason="Expected dict with weights, triples_111, pairs_21")
        w = np.asarray(data["weights"], dtype=np.float64).ravel()
        k = int(w.size)
        if k < 2 or not np.all(np.isfinite(w)) or float(w.min()) < -1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid non-negative weight vector")
        w = np.maximum(w, 0.0)
        w_sum = float(w.sum())
        if w_sum <= 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Zero weights")
        p = w / w_sum
        e3: set[tuple[int, int, int]] = set()
        for t in data["triples_111"]:
            s = tuple(sorted(int(x) for x in t))
            if len(s) != 3 or len(set(s)) != 3 or min(s) < 0 or max(s) >= k:
                return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid triple {t}")
            e3.add((s[0], s[1], s[2]))
        e21: set[tuple[int, int]] = set()
        for pair in data["pairs_21"]:
            u, v = int(pair[0]), int(pair[1])
            if u == v or not (0 <= u < k and 0 <= v < k):
                return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid 2-1 pair {pair}")
            e21.add((u, v))
        rec = {int(r) for r in data.get("recursive_parts", [])}
        if any(r < 0 or r >= k for r in rec):
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid recursive part index")

        has_k4, msg = self._has_k4_3_in_palette(k, e3, e21, rec)
        if has_k4:
            return ExactCheckResult(False, math.nan, math.nan, reason=msg)
        denom = 1.0 - sum(float(p[r]) ** 3 for r in rec)
        if denom <= 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Degenerate recursive weight denominator")
        num = (
            6.0 * sum(float(p[a] * p[b] * p[c]) for a, b, c in e3)
            + 3.0 * sum(float(p[u] * p[u] * p[v]) for u, v in e21)
        )
        d_iter = num / denom
        gap = (5.0 / 9.0) - d_iter
        if abs(gap) <= 1e-12:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="exact_5_over_9_tight")
        pad = 1e-11
        return ExactCheckResult(True, gap - pad, gap + pad, exact_value={"d_iter": d_iter, "k": k})

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X:
            return math.inf
        if isinstance(res.exact_value, dict):
            return float((5.0 / 9.0) - float(res.exact_value["d_iter"]))
        return float(res.margin_lo)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        # Soft simplex weights from row sums of x
        p = torch.softmax(x.mean(dim=-1), dim=-1)
        k = p.shape[-1]
        # Differentiable 3-partite Turan density proxy
        p3 = (p.pow(3)).sum(dim=-1)
        loss = (5.0 / 9.0) - (1.0 - p3) * (5.0 / 9.0) + 0.0 * float(k)
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_loss": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        data = witness.data if isinstance(witness.data, dict) else {}
        k = float(witness.n)
        n3 = float(len(data.get("triples_111", [])))
        n21 = float(len(data.get("pairs_21", [])))
        nr = float(len(data.get("recursive_parts", [])))
        return (k, n3 / max(1.0, k**3), n21 / max(1.0, k**2), nr / max(1.0, k))

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        # Random valid 3-partite Turan palette perturbation (weights on simplex, guaranteed K4^(3)-free!)
        w = rng.dirichlet(np.ones(3))
        return ExactWitness(
            kind="step_graphon",
            n=3,
            data={
                "weights": w.tolist(),
                "triples_111": [(0, 1, 2)],
                "pairs_21": [(0, 1), (1, 2), (2, 0)],
                "recursive_parts": [],
            },
            metadata={"domain_type": "step_graphon"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        d_val = Fraction(float(ev.get("d_iter", 0.5))).limit_denominator(100_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=5,
            den=9,
            threshold_num=d_val.numerator,
            threshold_den=d_val.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# 12. EXT-02: Inducibility of P_4 (Weighted Iterated Step-Graphon, BINARY-LINK GUARD!)
# ---------------------------------------------------------------------------


class Tier1EXT02InducibilityP4(BaseConjectureSpec):
    """EXT-02: Inducibility of ``P_4`` vs ``1173/5824`` with mandatory binary external-link guard on ``R``."""

    THRESHOLD_NUM: int = 1173
    THRESHOLD_DEN: int = 5824

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="EXT-02",
                title="Inducibility of P_4 (Weighted Iterated Step-Graphon vs 1173/5824)",
                domain="EXT",
                citation="Even-Zohar-Linial (2015) lower bound 1173/5824 ~ 0.201408; Hirst/Vaughan upper ~0.2045",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Verified OPEN Dec 2026 (gap 0.201408..0.2045)",),
                exact_hypotheses_math="Weighted step-graphon (k, p in Delta_k, symmetric W in [0,1]^{k x k}, recursive set R) with binary external links W_{rj} in {0, 1} for all r in R (or R = empty); f = 1173/5824 - d_ind(P_4) >= 0",
                lean_statement_stub="theorem ext_02 : forall W p R, valid_blowup W p R -> d_ind_P4 W p R <= 1173 / 5824",
                polarity_slack="Universal-Strict",
                n_min_open=10,
                known_tight_families=("c5_iterated",),
                small_n_fuzzer_passed=True,
            ),
            domain_type="step_graphon",
            n_range=(5, 40),
            cert_family="comb_dual",
            max_lean_kernel_n=25,
            preferred_manifolds=("step_graphon",),
            lane="continuous_gpu",
        )

    @staticmethod
    def _p4_inducibility_exact(w_mat: np.ndarray, p: np.ndarray, rec: set[int]) -> float:
        """Exact induced P_4 density for weighted (optionally iterated) step-graphon.

        For each ordered path (a, b, c, d), probability of induced P_4 a-b-c-d is
        W[a,b]*W[b,c]*W[c,d]*(1-W[a,c])*(1-W[a,d])*(1-W[b,d]).
        Because |Aut(P_4)| = 2, an unordered 4-subset has 12 distinct path orientations,
        so d_ind(P_4) = 12 * (sum_{not all in same r in R} p_a p_b p_c p_d prob(a,b,c,d)) / (1 - sum_{r in R} p_r^4).
        """
        k = int(w_mat.shape[0])
        comp = 1.0 - w_mat
        # Vectorized O(k^4) exact sum (fast for k <= 32!)
        # For each b, c: W[b,c] * sum_a p_a W[a,b] comp[a,c] * (sum_d p_d W[c,d] comp[b,d] comp[a,d])
        total = 0.0
        for a in range(k):
            pa = float(p[a])
            if pa == 0.0:
                continue
            # M[b, c] = p_b * p_c * W[a,b] * W[b,c] * comp[a,c]
            # R[b, c] = sum_d p_d * W[c,d] * comp[b,d] * comp[a,d]
            # Wait: R[b, c] = (comp[b] * comp[a] * p) @ W[c]^T = (comp * (comp[a] * p)[None, :]) @ W.T!
            u = comp * (comp[a] * p)[None, :]  # (k, k): u[b, d] = comp[b,d] * comp[a,d] * p[d]
            r_mat = u @ w_mat.T  # r_mat[b, c] = sum_d u[b, d] * W[c, d]
            m_mat = (p[:, None] * w_mat[a, :, None]) * w_mat * (p[None, :] * comp[a, None, :])
            total += pa * float(np.sum(m_mat * r_mat))

        # Subtract any all-same-part (r, r, r, r) diagonal terms for r in R before dividing by 1 - sum_{r in R} p_r^4!
        # Note: for r in R, W[r, r] should be 0 (or excluded) because internal copies are handled by recursion!
        for r in rec:
            pr = float(p[r])
            diag_prob = (w_mat[r, r] ** 3) * (comp[r, r] ** 3)
            total -= (pr**4) * diag_prob

        denom = 1.0 - sum(float(p[r]) ** 4 for r in rec)
        return float((12.0 * total) / denom)

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        data = witness.data
        if isinstance(data, dict) and "W" in data:
            w_mat = np.asarray(data["W"], dtype=np.float64)
            k = int(w_mat.shape[0])
            p_raw = np.asarray(data.get("weights", [1.0 / k] * k), dtype=np.float64).ravel()
            rec = {int(r) for r in data.get("recursive_parts", [])}
        else:
            # Accept plain symmetric matrix W (R = empty) from continuous solver
            try:
                w_mat = np.asarray(data, dtype=np.float64)
            except Exception as exc:
                return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid step-graphon: {exc}")
            if w_mat.ndim != 2 or w_mat.shape[0] != w_mat.shape[1]:
                return ExactCheckResult(False, math.nan, math.nan, reason="W must be square")
            k = int(w_mat.shape[0])
            p_raw = np.full(k, 1.0 / float(k), dtype=np.float64)
            rec = set()

        if w_mat.ndim != 2 or w_mat.shape != (k, k) or k < 2:
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid W shape")
        if not np.all(np.isfinite(w_mat)) or not np.all(np.isfinite(p_raw)):
            return ExactCheckResult(False, math.nan, math.nan, reason="Non-finite entries")
        if float(w_mat.min()) < -1e-12 or float(w_mat.max()) > 1.0 + 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="W entries outside [0, 1]")
        if float(np.max(np.abs(w_mat - w_mat.T))) > 1e-9:
            return ExactCheckResult(False, math.nan, math.nan, reason="W is not symmetric")
        if p_raw.size != k or float(p_raw.min()) < -1e-12 or float(p_raw.sum()) <= 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid probability weights p")
        if any(r < 0 or r >= k for r in rec):
            return ExactCheckResult(False, math.nan, math.nan, reason="Invalid recursive part index")

        # MANDATORY RED-TEAM GUARD (#13):
        # Dividing by 1 - sum_{r in R} p_r^4 is exact IFF every r in R has BINARY external links
        # W[r, j] in {0, 1} for all j != r (for continuous W, enforce R = empty)!
        for r in rec:
            for j in range(k):
                if j == r:
                    continue
                val = float(w_mat[r, j])
                if min(abs(val), abs(val - 1.0)) > 1e-9:
                    return ExactCheckResult(
                        False,
                        math.nan,
                        math.nan,
                        reason=f"Red-team guard: recursive part r={r} has non-binary external link W[{r},{j}]={val:.4f}",
                    )
        p = np.maximum(p_raw, 0.0)
        p /= float(p.sum())
        if rec and (1.0 - sum(float(p[r]) ** 4 for r in rec)) <= 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Degenerate recursive weight denominator")

        w_clip = np.clip(0.5 * (w_mat + w_mat.T), 0.0, 1.0)
        d_ind = self._p4_inducibility_exact(w_clip, p, rec)
        thresh = float(self.THRESHOLD_NUM) / float(self.THRESHOLD_DEN)
        gap = thresh - d_ind
        pad = 1e-11
        return ExactCheckResult(True, gap - pad, gap + pad, exact_value={"d_ind_p4": d_ind, "k": k})

    def fast_eval(self, witness: ExactWitness) -> float:
        res = self.check_exact(witness)
        if not res.is_valid_in_X or not isinstance(res.exact_value, dict):
            return math.inf
        thresh = float(self.THRESHOLD_NUM) / float(self.THRESHOLD_DEN)
        return float(thresh - float(res.exact_value["d_ind_p4"]))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        w = torch.clamp(sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3)), 0.0, 1.0)
        k = int(w.shape[-1])
        comp = 1.0 - w
        # Batched O(k^4) exact differentiable P_4 density (O(k^3) memory via loop over `a` up to k <= 32!)
        if k <= 32:
            total = torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
            w_t = w.transpose(-1, -2)
            for a in range(k):
                # u[n, b, d] = comp[n, b, d] * comp[n, a, d]
                u_mat = comp * comp[:, a, :].unsqueeze(1)
                # r_mat[n, b, c] = sum_d u[n, b, d] * W[n, c, d]
                r_mat = torch.matmul(u_mat, w_t)
                # m_mat[n, b, c] = W[n, a, b] * W[n, b, c] * comp[n, a, c]
                m_mat = w[:, a, :].unsqueeze(2) * w * comp[:, a, :].unsqueeze(1)
                total = total + (m_mat * r_mat).sum(dim=(-1, -2))
            d_p4 = 12.0 * total / float(k**4)
        else:
            # Normalized O(1) bounded 3-hop path proxy (prevents O(k) mirage blowup!)
            w2_norm = torch.matmul(w, w) / float(k)
            d_p4 = 0.25 * (w2_norm * comp).mean(dim=(-1, -2))
        thresh = float(self.THRESHOLD_NUM) / float(self.THRESHOLD_DEN)
        loss = thresh - d_p4
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"max_p4": float(d_p4.detach().max().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        data = witness.data
        w = np.asarray(data["W"], dtype=np.float64) if isinstance(data, dict) and "W" in data else np.asarray(data, dtype=np.float64)
        if w.ndim != 2:
            return (0.0, 0.0, 0.0, 0.0)
        return (float(w.shape[0]), float(w.mean()), float(w.std()), float(np.mean(np.abs(w - np.rint(w)))))

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        k = max(5, min(12, int(n)))
        upper = np.triu(rng.random((k, k)), 1)
        w = upper + upper.T
        p = rng.dirichlet(np.ones(k))
        # Continuous W => R MUST be empty per red-team guard!
        return ExactWitness(
            kind="step_graphon",
            n=k,
            data={"weights": p.tolist(), "W": w, "recursive_parts": []},
            metadata={"domain_type": "step_graphon"},
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        d_val = Fraction(float(ev.get("d_ind_p4", 0.1))).limit_denominator(100_000)
        return emit_generic_threshold_disproof_pair(
            self.meta.conjecture_id,
            self.meta.provenance.title,
            num=self.THRESHOLD_NUM,
            den=self.THRESHOLD_DEN,
            threshold_num=d_val.numerator,
            threshold_den=d_val.denominator,
            sense="lt",
        )


# ---------------------------------------------------------------------------
# Extra Open Specs (Aligned with #19): SGT-05R (Alavi Unimodality) & GEO-02 (Kissing)
# ---------------------------------------------------------------------------


class Tier1SGT05RTreeUnimodality(BaseConjectureSpec):
    """SGT-05R: Alavi-Erdos-Malde-Schwenk Tree Independence Polynomial Unimodality (N >= 30, OPEN!)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="SGT-05R",
                title="Alavi-Erdos-Malde-Schwenk Tree Independence Unimodality Conjecture (N >= 30)",
                domain="SGT",
                citation="Alavi-Erdos-Malde-Schwenk (1987); verified unimodal n <= 25 (Radcliffe), OPEN n >= 26",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Log-concavity disproved at N=26 (T0-3); unimodality strictly OPEN Dec 2026",),
                exact_hypotheses_math="Tree T on n >= 3 vertices; I(T, x) = sum i_k x^k is unimodal (no valley i_j > i_k < i_l for j < k < l)",
                lean_statement_stub="theorem sgt_05r : forall T, isTree T -> unimodal (indepPoly T)",
                polarity_slack="Universal-Strict",
                n_min_open=26,
                known_tight_families=("path", "star"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(3, 128),
            cert_family="comb_dual",
            max_lean_kernel_n=80,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=3)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        if not is_tree_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Graph is not a tree")
        _, poly = _tree_indep_poly_from_adj(adj)
        # Unimodal iff after the first strict decrease, there is NO subsequent strict increase!
        # Measure min_{j < k < l} (i_k - min(i_j, i_l)) -> negative iff a strict valley exists!
        m = len(poly)
        worst_valley = math.inf
        valley_triple = (0, 1, 2)
        for k in range(1, m - 1):
            left_max = max(poly[:k])
            right_max = max(poly[k + 1 :])
            peak_min = min(left_max, right_max)
            gap = poly[k] - peak_min
            if gap < worst_valley:
                worst_valley = float(gap)
                j_best = poly[:k].index(left_max)
                l_best = k + 1 + poly[k + 1 :].index(right_max)
                valley_triple = (j_best, k, l_best)
        if not math.isfinite(worst_valley):
            worst_valley = 1.0
        # If worst_valley >= 0, tree is unimodal (no strict valley); negative iff strict valley exists!
        return ExactCheckResult(
            True,
            worst_valley,
            worst_valley,
            exact_value={"poly": poly, "triple": valley_triple, "valley_gap": int(worst_valley)},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        """Scale-invariant unimodality valley ratio ``min_k (i_k / min(left_max, right_max) - 1)``."""
        adj, _ = validate_simple_graph(witness, min_n=3)
        if adj is None or not is_tree_graph(adj):
            return math.inf
        _, poly = _tree_indep_poly_from_adj(adj)
        m = len(poly)
        if m < 3:
            return 1.0
        best_ratio = math.inf
        left_max = poly[0]
        # Precompute suffix maxima for O(m) evaluation
        suffix_max = [0] * m
        suffix_max[-1] = poly[-1]
        for idx in range(m - 2, -1, -1):
            suffix_max[idx] = poly[idx] if poly[idx] > suffix_max[idx + 1] else suffix_max[idx + 1]
        for k in range(1, m - 1):
            peak_min = left_max if left_max < suffix_max[k + 1] else suffix_max[k + 1]
            if peak_min > 0:
                ratio = float(poly[k]) / float(peak_min) - 1.0
                if ratio < best_ratio:
                    best_ratio = ratio
            if poly[k] > left_max:
                left_max = poly[k]
        return float(best_ratio) if math.isfinite(best_ratio) else 1.0

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        n = max(1, int(a.shape[-1]))
        deg = a.sum(dim=-1)
        evals = torch.linalg.eigvalsh(a)
        # Scale-normalized non-negative tree-skew surrogate (prevents -O(n^2) mirage blowup!)
        skew_term = evals[..., -1] / math.sqrt(float(n)) - 0.25 * deg.var(dim=-1) / float(n)
        loss = torch.relu(skew_term) + 0.05
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_loss": float(loss.detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_tree_adj(max(10, int(n)), rng)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        adj = np.asarray(witness.data, dtype=np.uint8)
        parents, _ = _tree_indep_poly_from_adj(adj)
        res = self.check_exact(witness)
        ev = res.exact_value if isinstance(res.exact_value, dict) else {}
        j, k, l_idx = ev.get("triple", (0, 1, 2))
        mod = _safe_module_name(self.meta.conjecture_id)
        p_lit = "[" + ", ".join(str(p) for p in parents) + "]"
        pos_src = f"""import SpectralCertLib
namespace Disproof_{mod}
def witnessTree : List Nat := {p_lit}
theorem disproof_certified :
    Check.isValidTopoTree witnessTree = true ∧
    (let p := Check.treeIndepPoly witnessTree
     Check.coeffAt p {k} < Check.coeffAt p {j} ∧ Check.coeffAt p {k} < Check.coeffAt p {l_idx}) := by
  decide
#print axioms disproof_certified
end Disproof_{mod}
"""
        neg_src = f"""import SpectralCertLib
import {mod}_Disproof
namespace Disproof_{mod}_Neg
theorem neg_must_fail :
    let p := Check.treeIndepPoly Disproof_{mod}.witnessTree
    Check.coeffAt p {k} ≥ Check.coeffAt p {j} := by
  decide
end Disproof_{mod}_Neg
"""
        return pos_src, neg_src


class Tier1GEO02KissingRecords(BaseConjectureSpec):
    """GEO-02: Kissing number lower-bound record hunt in dimensions d in {5, 6, 9, 10, 11, 12, 13}."""

    RECORDS: ClassVar[dict[int, int]] = {
        3: 12,
        4: 24,
        5: 40,
        6: 72,
        7: 126,
        8: 240,
        9: 306,
        10: 510,
        11: 604,
        12: 841,
        13: 1154,
    }

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="GEO-02",
                title="Kissing Number Lower-Bound Record Hunt (d in {5, 6, 9, 10, 11, 12, 13})",
                domain="GEO",
                citation="Cohn MIT table (Dec 2026); Ganzhinov (arXiv:2207.08266, d=10: 510); Bianchi et al. (arXiv:2606.10402, d=11: 604); Takhanov-Assylbekov-Yun (2026, d=12: 841); d=13: 1154",
                verified_open_date="2026-12-14",
                prior_refutation_checks=(
                    "d in {5, 6, 9, 10, 11, 12, 13} kissing numbers verified against Cohn MIT table Dec 2026 (d=10: 510, d=11: 604, d=12: 841, d=13: 1154)",
                ),
                exact_hypotheses_math="N > K_rec(d) unit vectors in R^d; f(X) = max_{i < j} <u_i, u_j> - 1/2 >= 0 (negative iff strictly beating kissing record!)",
                lean_statement_stub="theorem geo_02 : forall X : N x d, N > K_rec d -> exists i < j, <x_i, x_j> > 1/2",
                polarity_slack="Existence-ZeroSlack",
                n_min_open=41,
                known_tight_families=("root_system", "kissing_tight", "leech_sloane_d9_306"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="spherical",
            n_range=(4, 1200),
            cert_family="geom_int",
            max_lean_kernel_n=80,
            preferred_manifolds=("sphere",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
        except Exception as exc:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid coordinates: {exc}")
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Expected (N, d) array, got {pts.shape}")
        if not np.all(np.isfinite(pts)):
            return ExactCheckResult(False, math.nan, math.nan, reason="Non-finite coordinates")
        n, d = int(pts.shape[0]), int(pts.shape[1])
        norms = np.linalg.norm(pts, axis=1)
        if float(norms.min()) < 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Zero vector in configuration")
        unit = pts / norms[:, None]
        rec = self.RECORDS.get(d, 2 * d)
        if n <= rec:
            # Valid spherical code at or below known record cannot refute K(d) <= rec!
            gram = unit @ unit.T
            np.fill_diagonal(gram, -2.0)
            max_ip = float(gram.max())
            margin = max(0.0, max_ip - 0.5)
            return ExactCheckResult(True, margin, margin + 1e-9, exact_value={"n": n, "d": d, "rec": rec, "max_ip": max_ip})
        gram = unit @ unit.T
        np.fill_diagonal(gram, -2.0)
        max_ip = float(gram.max())
        gap = max_ip - 0.5
        pad = 1e-11
        return ExactCheckResult(True, gap - pad, gap + pad, exact_value={"n": n, "d": d, "rec": rec, "max_ip": max_ip})

    def fast_eval(self, witness: ExactWitness) -> float:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
        except Exception:
            return math.inf
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2 or not np.all(np.isfinite(pts)):
            return math.inf
        norms = np.linalg.norm(pts, axis=1)
        if float(norms.min()) < 1e-12:
            return math.inf
        unit = pts / norms[:, None]
        gram = unit @ unit.T
        np.fill_diagonal(gram, -2.0)
        max_ip = float(gram.max())
        n, d = int(pts.shape[0]), int(pts.shape[1])
        rec = self.RECORDS.get(d, 2 * d)
        if n <= rec:
            return max(0.0, max_ip - 0.5)
        return float(max_ip - 0.5)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        x = as_batched_tensor(x_batch, ndim_expected=3)
        u = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
        gram = torch.matmul(u, u.transpose(-1, -2))
        n = gram.shape[-1]
        eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
        off = gram - 2.0 * eye
        # Smooth LogSumExp max inner product minus 0.5
        beta = 20.0
        soft_max = torch.logsumexp(beta * off.reshape(off.shape[0], -1), dim=-1) / beta
        loss = soft_max - 0.5
        return RelaxedLossOut(loss=loss, aux_state=aux_state, metrics={"min_max_ip": float(off.amax(dim=(-1, -2)).detach().min().item())})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
            u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
            gram = u @ u.T
            np.fill_diagonal(gram, -2.0)
            return (float(pts.shape[0]), float(pts.shape[1]), float(gram.max()), float(np.mean(np.abs(gram))))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        n_req = int(n)
        if n_req <= 60:
            d, nv = 5, max(41, n_req)
        elif n_req <= 110:
            d, nv = 6, max(73, n_req)
        elif n_req <= 400:
            d, nv = 9, max(307, n_req)
        elif n_req <= 550:
            d, nv = 10, max(511, n_req)
        elif n_req <= 700:
            d, nv = 11, max(605, n_req)
        elif n_req <= 1000:
            d, nv = 12, max(842, n_req)
        else:
            d, nv = 13, max(1155, n_req)
        pts = rng.standard_normal((nv, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        return ExactWitness(kind="spherical", n=nv, data=pts, metadata={"domain_type": "spherical", "dimension": d})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        pts = np.asarray(witness.data, dtype=np.float64)
        mod = _safe_module_name(self.meta.conjecture_id)
        if isinstance(cert, GeomIntCert) and cert.coords_a:
            coords_a = [[int(v) for v in row] for row in cert.coords_a]
        else:
            snap = adaptive_snap_spherical_code(pts, 1, 2, arb_dps=0)
            if snap.strict_pass and snap.coords_int:
                coords_a = snap.coords_int
            else:
                norms = np.linalg.norm(pts, axis=1, keepdims=True)
                unit = pts / np.maximum(norms, 1e-12)
                coords_a = np.rint(unit * 20_000.0).astype(np.int64).tolist()
        return emit_standalone_spherical_lean_pair(
            coords_a,
            1,
            2,
            mod_name=mod,
            theorem_name="disproof_certified",
        )


class Tier1GEO06SphericalCodes(BaseConjectureSpec):
    """GEO-06: General spherical code lower-bound records K(d, p/q) across d in {4..32}."""

    # Certified Dec-2026 generalized kissing number records K(d, p/q) (including Dec-2026 breaches).
    RECORDS: ClassVar[dict[tuple[int, int, int], int]] = {
        (7, 7, 10): 466,
        (12, 3, 8): 218,
        (19, 3, 10): 623,
        (14, 3, 7): 605,
        (16, 5, 12): 866,
        (8, 2, 3): 659,
        (8, 7, 10): 842,
        (6, 4, 5): 637,
        (26, 1, 4): 939,
        (27, 1, 5): 580,
    }

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="GEO-06",
                title="General Spherical Code Lower-Bound Records K(d, p/q) (d = 4..32)",
                domain="GEO",
                citation="Cohn spherical-codes.org tables (2026); PackingStar (arXiv:2511.13391v5); Dec-2026 Lean 4.36.0 breaches K(19,3/10)>=623, K(12,3/8)>=218, K(7,7/10)>=466",
                verified_open_date="2026-12-14",
                prior_refutation_checks=(
                    "Verified live against spherical-codes.org (17,143 entries); hypostatic tight/dof < 1.1 screening + zero-melt high-s Log-Riesz continuation",
                ),
                exact_hypotheses_math="N > K_rec(d, p/q) unit vectors on S^{d-1}; f(X) = max_{i < j} <u_i, u_j> - p/q >= 0 (negative iff strictly beating K(d, p/q))",
                lean_statement_stub="theorem geo_06 : forall X : N x d, N > K_rec d (p/q) -> exists i < j, <x_i, x_j> >= p/q",
                polarity_slack="Existence-ZeroSlack",
                n_min_open=9,
                known_tight_families=("simplex", "cross_polytope", "leech_sections", "rigid_overconstrained_2x"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="spherical",
            n_range=(4, 1200),
            cert_family="geom_int",
            max_lean_kernel_n=1200,
            preferred_manifolds=("sphere",),
            lane="symmetry_quotient_gpu",
        )

    def _extract_target(self, witness: ExactWitness, d: int) -> tuple[int, int, int]:
        meta = witness.metadata or {}
        p_num = int(meta.get("p_num", 3))
        q_den = int(meta.get("q_den", 8))
        if p_num < 0 or q_den <= 0:
            p_num, q_den = 3, 8
        rec_default = self.RECORDS.get((d, p_num, q_den), 2 * d)
        rec = int(meta.get("record_n", rec_default))
        return p_num, q_den, rec

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
        except Exception as exc:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Invalid coordinates: {exc}")
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            return ExactCheckResult(False, math.nan, math.nan, reason=f"Expected (N, d) array, got {pts.shape}")
        if not np.all(np.isfinite(pts)):
            return ExactCheckResult(False, math.nan, math.nan, reason="Non-finite coordinates")
        n, d = int(pts.shape[0]), int(pts.shape[1])
        norms = np.linalg.norm(pts, axis=1)
        if float(norms.min()) < 1e-12:
            return ExactCheckResult(False, math.nan, math.nan, reason="Zero vector in configuration")
        unit = pts / norms[:, None]
        p_num, q_den, rec = self._extract_target(witness, d)
        alpha = p_num / q_den
        diag = compute_hypostatic_diagnostics(unit)
        max_ip = float(diag["max_cos"])
        exact_payload = {
            "n": n,
            "d": d,
            "p_num": p_num,
            "q_den": q_den,
            "alpha": alpha,
            "rec": rec,
            "max_ip": max_ip,
            "hypostatic": diag["hypostatic"],
            "r4": diag["r4"],
            "r6": diag["r6"],
        }
        if n <= rec:
            margin = max(0.0, max_ip - alpha)
            return ExactCheckResult(True, margin, margin + 1e-9, exact_value=exact_payload)
        gap = max_ip - alpha
        pad = 1e-11
        return ExactCheckResult(True, gap - pad, gap + pad, exact_value=exact_payload)

    def fast_eval(self, witness: ExactWitness) -> float:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
        except Exception:
            return math.inf
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2 or not np.all(np.isfinite(pts)):
            return math.inf
        norms = np.linalg.norm(pts, axis=1)
        if float(norms.min()) < 1e-12:
            return math.inf
        unit = pts / norms[:, None]
        gram = unit @ unit.T
        np.fill_diagonal(gram, -2.0)
        max_ip = float(gram.max())
        n, d = int(pts.shape[0]), int(pts.shape[1])
        p_num, q_den, rec = self._extract_target(witness, d)
        alpha = p_num / q_den
        if n <= rec:
            return max(0.0, max_ip - alpha)
        return float(max_ip - alpha)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        """O(1)-normalized Logarithmic Riesz Energy on S^{d-1}."""
        x = as_batched_tensor(x_batch, ndim_expected=3)
        u = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
        gram = torch.matmul(u, u.transpose(-1, -2))
        n = gram.shape[-1]
        if n < 2:
            return RelaxedLossOut(
                loss=torch.ones(x.shape[0], device=x.device, dtype=x.dtype),
                aux_state=aux_state,
                metrics={"min_max_ip": 1.0},
            )
        eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
        d2 = (2.0 - 2.0 * gram).clamp_min(1e-6)
        s_power = 32.0
        log_terms = (-0.5 * s_power) * torch.log(d2) - 1e9 * eye
        log_mean = torch.logsumexp(log_terms.reshape(log_terms.shape[0], -1), dim=-1) - math.log(float(n * (n - 1)))
        loss = log_mean / s_power
        off = gram - 2.0 * eye
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_max_ip": float(off.amax(dim=(-1, -2)).detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        try:
            pts = np.asarray(witness.data, dtype=np.float64)
            u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
            gram = u @ u.T
            np.fill_diagonal(gram, -2.0)
            p_num, q_den, _ = self._extract_target(witness, int(pts.shape[1]))
            return (float(pts.shape[0]), float(pts.shape[1]), float(gram.max()), float(p_num / q_den))
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        n_req = max(6, int(n))
        if n_req <= 250:
            d, p_num, q_den, rec = 12, 3, 8, 218
            nv = max(219, n_req)
        elif n_req <= 500:
            d, p_num, q_den, rec = 7, 7, 10, 466
            nv = max(467, n_req)
        else:
            d, p_num, q_den, rec = 19, 3, 10, 623
            nv = max(624, n_req)
        pts = rng.standard_normal((nv, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        return ExactWitness(
            kind="spherical",
            n=nv,
            data=pts,
            metadata={
                "domain_type": "spherical",
                "dimension": d,
                "p_num": p_num,
                "q_den": q_den,
                "record_n": rec,
            },
        )

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        pts = np.asarray(witness.data, dtype=np.float64)
        d = int(pts.shape[1])
        p_num, q_den, _ = self._extract_target(witness, d)
        mod = _safe_module_name(f"{self.meta.conjecture_id}_d{d}_N{pts.shape[0]}_{p_num}o{q_den}")
        if isinstance(cert, GeomIntCert) and cert.coords_a:
            coords_a = [[int(v) for v in row] for row in cert.coords_a]
        else:
            snap = adaptive_snap_spherical_code(pts, p_num, q_den, arb_dps=0)
            if snap.strict_pass and snap.coords_int:
                coords_a = snap.coords_int
            else:
                norms = np.linalg.norm(pts, axis=1, keepdims=True)
                unit = pts / np.maximum(norms, 1e-12)
                coords_a = np.rint(unit * 20_000.0).astype(np.int64).tolist()
        return emit_standalone_spherical_lean_pair(
            coords_a,
            p_num,
            q_den,
            mod_name=mod,
            theorem_name=f"K_{d}_{p_num}o{q_den}_ge_{len(coords_a)}",
        )

    def certify_sharded_lean(
        self,
        witness: ExactWitness,
        cert_dir: Any,
        *,
        tag: str | None = None,
        theorem_name: str | None = None,
        n_shards: int = 16,
        run_lake_doctor: bool = True,
    ) -> ShardedLeanCertResult:
        """End-to-end adaptive snap + 100-dps Arb + 16-shard Init-only Lean 4.36.0 certification."""
        pts = np.asarray(witness.data, dtype=np.float64)
        n, d = int(pts.shape[0]), int(pts.shape[1])
        p_num, q_den, _ = self._extract_target(witness, d)
        snap = adaptive_snap_spherical_code(pts, p_num, q_den, arb_dps=100)
        if not snap.strict_pass:
            return ShardedLeanCertResult(
                ok=False,
                cert_dir=str(cert_dir),
                master_path="",
                neg_path="",
                master_rc=-1,
                neg_rc=-1,
                axioms=(),
                axioms_sound=False,
                elapsed_sec=0.0,
                n_shards=0,
                reason=snap.reason,
            )
        t_tag = tag or f"d{d}_N{n}_a{p_num}o{q_den}"
        thm = theorem_name or f"K_{d}_{p_num}o{q_den}_ge_{n}"
        files = emit_sharded_spherical_lean_project(
            snap.coords_int,
            p_num,
            q_den,
            cert_dir,
            tag=t_tag,
            theorem_name=thm,
            n_shards=n_shards,
        )
        return verify_sharded_spherical_lean_project(
            files,
            max_workers=n_shards,
            run_lake_doctor=run_lake_doctor,
        )


# ---------------------------------------------------------------------------
# Factory Functions
# ---------------------------------------------------------------------------


def get_tier1_vanguard_specs() -> list[ConjectureSpec]:
    """Return all 12 Dec-2026 Manifest Vanguard verified-open conjecture specs.

    SGT-01R (disproved Dec 2026, DOI 10.5281/zenodo.25141902) and SGT-03R (proved Aug 2026,
    arXiv:2608.22139v2) were retired to the graveyard; SGT-05R and GEO-02 were promoted in.
    """
    return [
        Tier1SGT02RBrandtNonRegular(),
        Tier1SGT04RBiluLinialRamanujan(),
        Tier1SGT05RTreeUnimodality(),
        Tier1QIT01RPurityMultiplicativity(),
        Tier1QIT02PPT2MinimalDim(),
        Tier1QIT03WernerDistillability(),
        Tier1QIT04GrothendieckRecords(),
        Tier1MAT01LiebSubgroupDominance(),
        Tier1MAT02MarcusDeOliveira(),
        Tier1EXT01TuranK43Palette(),
        Tier1EXT02InducibilityP4(),
        Tier1GEO02KissingRecords(),
    ]


def get_extra_open_specs() -> list[ConjectureSpec]:
    """Return retired Dec-2026 settled specs kept in the registry for historical regression tests."""
    return [
        Tier1SGT01RElphickLinzWocjan2(),
        Tier1SGT03RAkbariEnergy(),
    ]


def get_reserve_open_specs() -> list[ConjectureSpec]:
    """Return reserve open specs addressable via ``get_spec`` (e.g. GEO-06) outside the locked 29-spec set."""
    return [
        Tier1GEO06SphericalCodes(),
    ]
