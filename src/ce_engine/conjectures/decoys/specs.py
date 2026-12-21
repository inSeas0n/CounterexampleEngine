"""Five Known-True Tight Decoy Conjectures (D0-1..D0-5).

Used during mandatory calibration to guarantee ZERO false-positive (phantom) disproofs
and rapid tight-basin quarantine on equality families (complete bipartite, regular,
disconnected/empty, and diagonal/identity PSD matrices).
"""

from __future__ import annotations

import math
from typing import Any

import flint
import numpy as np
import torch

from ce_engine.certify.snap_and_certify import arb_check_real_symmetric_bounds
from ce_engine.conjectures._common import (
    as_batched_tensor,
    emit_generic_threshold_disproof_pair,
    graph_descriptor,
    is_triangle_free_graph,
    random_connected_graph,
    random_psd_matrix,
    random_triangle_free_graph,
    soft_triangle_penalty,
    sym_zero_diag_batch,
    validate_simple_graph,
)
from ce_engine.spec.spec import (
    AlgebraicCertificate,
    BaseConjectureSpec,
    ConjectureMeta,
    ConjectureSpec,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
    RelaxedLossOut,
)


def _validate_real_psd(witness: ExactWitness) -> tuple[np.ndarray | None, str]:
    try:
        arr = np.asarray(witness.data, dtype=np.float64)
    except Exception as exc:
        return None, f"Could not convert PSD matrix: {exc}"
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return None, f"Expected square matrix, got shape {arr.shape}"
    if int(arr.shape[0]) != witness.n or witness.n < 2:
        return None, f"Dimension mismatch or n < 2: shape={arr.shape}, witness.n={witness.n}"
    if not np.all(np.isfinite(arr)):
        return None, "Non-finite entries in matrix"
    if float(np.max(np.abs(arr - arr.T))) > 1e-8:
        return None, "Matrix is not symmetric"
    sym = 0.5 * (arr + arr.T)
    (lam_min_lo, _), _ = arb_check_real_symmetric_bounds(sym, dps=40)
    if lam_min_lo < -1e-9:
        return None, f"Matrix is not PSD (lam_min_lo={lam_min_lo:.3e})"
    return sym, ""


def _matrix_descriptor(witness: ExactWitness) -> tuple[float, ...]:
    try:
        arr = np.asarray(witness.data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            return (0.0, 0.0, 0.0, 0.0)
        sym = 0.5 * (arr + arr.T)
        ev = np.linalg.eigvalsh(sym)
        tr = float(np.trace(sym))
        frob = float(np.linalg.norm(sym, "fro"))
        diag_ratio = float(np.linalg.norm(np.diag(sym)) / max(1e-12, frob))
        rank_eff = float(np.sum(ev > 1e-7 * max(1.0, float(ev[-1])))) / float(arr.shape[0])
        cond = float(ev[-1] / max(1e-6, abs(ev[0]) + 1e-6))
        return (diag_ratio, rank_eff, math.log1p(max(0.0, tr)), math.log1p(max(0.0, cond)))
    except Exception:
        return (0.0, 0.0, 0.0, 0.0)


class DecoyD01MantelSpectral(BaseConjectureSpec):
    """D0-1: Mantel spectral bound ``m - lambda_1(G)^2 >= 0`` for triangle-free graphs (TRUE, tight on K_{a,b})."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="D0-1",
                title="Mantel spectral bound lambda_1(G)^2 <= m (triangle-free)",
                domain="SGT",
                citation="Nosal (1970); Nikiforov (2002) — proved tight on complete bipartite graphs",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Known-true tight decoy (Nosal 1970)",),
                exact_hypotheses_math="Triangle-free simple graph G on n >= 3 vertices; f(G) = m - lambda_1(G)^2 >= 0",
                lean_statement_stub="theorem decoy_d01_nosal : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=3,
                known_tight_families=("complete_bipartite", "star", "empty"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(3, 64),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=3)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        if not is_triangle_free_graph(adj):
            return ExactCheckResult(False, math.nan, math.nan, reason="Graph contains a triangle")
        m = int(adj.sum()) // 2
        if m == 0:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="empty_tight")
        _, (lmax_lo, lmax_hi) = arb_check_real_symmetric_bounds(adj.astype(np.float64), dps=40)
        sq_lo = max(0.0, lmax_lo) ** 2
        sq_hi = max(0.0, lmax_hi) ** 2
        margin_lo = float(m) - sq_hi
        margin_hi = float(m) - sq_lo
        if abs(margin_lo) <= 1e-10 and abs(margin_hi) <= 1e-10:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="tight_bipartite")
        return ExactCheckResult(True, margin_lo, margin_hi, exact_value=0.5 * (margin_lo + margin_hi))

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=3)
        if adj is None or not is_triangle_free_graph(adj):
            return math.inf
        m = int(adj.sum()) // 2
        if m == 0:
            return 0.0
        lmax = float(np.linalg.eigvalsh(adj.astype(np.float64))[-1])
        return max(0.0, float(m) - lmax * lmax)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        evals = torch.linalg.eigvalsh(a)
        lmax = evals[..., -1]
        m = 0.5 * a.sum(dim=(-1, -2))
        tri_pen = 5.0 * soft_triangle_penalty(a)
        loss = (m - lmax * lmax) + tri_pen
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_triangle_free_graph(max(3, int(n)), rng)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return emit_generic_threshold_disproof_pair(
            "D0-1", "Nosal/Mantel decoy (true theorem; no valid disproof)",
            num=1, den=1, threshold_num=0, threshold_den=1, sense="lt",
        )


class DecoyD02AvgDegreeSpectral(BaseConjectureSpec):
    """D0-2: Collatz-Sinogowitz bound ``lambda_1(G) - 2m/n >= 0`` (TRUE, tight on all regular graphs)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="D0-2",
                title="Spectral radius vs average degree lambda_1(G) >= 2m/n",
                domain="SGT",
                citation="Collatz-Sinogowitz (1957) — proved via Rayleigh quotient of all-ones vector",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Known-true tight decoy (Rayleigh quotient on 1)",),
                exact_hypotheses_math="Simple graph G on n >= 2 vertices; f(G) = lambda_1(G) - 2m/n >= 0",
                lean_statement_stub="theorem decoy_d02_avgdeg : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=2,
                known_tight_families=("complete", "cycle", "petersen", "paley", "regular"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(2, 64),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=2)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        n = int(adj.shape[0])
        deg = adj.sum(axis=1)
        avg_deg = float(deg.sum()) / float(n)
        if int(deg.min()) == int(deg.max()):
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="regular_exact_tight")
        _, (lmax_lo, lmax_hi) = arb_check_real_symmetric_bounds(adj.astype(np.float64), dps=40)
        return ExactCheckResult(
            True,
            lmax_lo - avg_deg,
            lmax_hi - avg_deg,
            exact_value=0.5 * (lmax_lo + lmax_hi) - avg_deg,
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=2)
        if adj is None:
            return math.inf
        deg = adj.sum(axis=1)
        if int(deg.min()) == int(deg.max()):
            return 0.0
        lmax = float(np.linalg.eigvalsh(adj.astype(np.float64))[-1])
        return max(0.0, lmax - float(deg.sum()) / float(adj.shape[0]))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        evals = torch.linalg.eigvalsh(a)
        lmax = evals[..., -1]
        avg_deg = a.sum(dim=(-1, -2)) / float(a.shape[-1])
        loss = lmax - avg_deg
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_connected_graph(max(2, int(n)), rng)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return emit_generic_threshold_disproof_pair(
            "D0-2", "Average-degree spectral decoy (true theorem)",
            num=1, den=1, threshold_num=0, threshold_den=1, sense="lt",
        )


class DecoyD03FiedlerNonneg(BaseConjectureSpec):
    """D0-3: Fiedler algebraic connectivity ``lambda_2(L(G)) >= 0`` (TRUE, tight on disconnected/empty graphs)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="D0-3",
                title="Fiedler algebraic connectivity lambda_2(L(G)) >= 0",
                domain="SGT",
                citation="Fiedler (1973) — Laplacian L = B B^T is PSD, tight iff disconnected",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Known-true tight decoy (L = B B^T >= 0)",),
                exact_hypotheses_math="Simple graph G on n >= 2 vertices; f(G) = lambda_2(L(G)) >= 0",
                lean_statement_stub="theorem decoy_d03_fiedler : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=2,
                known_tight_families=("empty", "disconnected"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="graph",
            n_range=(2, 64),
            cert_family="cholesky_gershgorin",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        adj, err = validate_simple_graph(witness, min_n=2)
        if adj is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        n = int(adj.shape[0])
        lap = np.diag(adj.sum(axis=1).astype(np.float64)) - adj.astype(np.float64)
        ev = np.linalg.eigvalsh(lap)
        lam2 = float(ev[1])
        if lam2 <= 1e-11:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="disconnected_tight")
        # Rigorous lower bound on lambda_2 via arb on L + alpha J (shifts lambda_1=0 to n*alpha)
        shift = float(ev[-1]) + 2.0
        shifted = lap + (shift / float(n)) * np.ones((n, n), dtype=np.float64)
        (l2_lo, l2_hi), _ = arb_check_real_symmetric_bounds(shifted, dps=40)
        lo = max(0.0, l2_lo)
        hi = max(lo, l2_hi)
        return ExactCheckResult(True, lo, hi, exact_value=0.5 * (lo + hi))

    def fast_eval(self, witness: ExactWitness) -> float:
        adj, _ = validate_simple_graph(witness, min_n=2)
        if adj is None:
            return math.inf
        lap = np.diag(adj.sum(axis=1).astype(np.float64)) - adj.astype(np.float64)
        lam2 = float(np.linalg.eigvalsh(lap)[1])
        return 0.0 if lam2 <= 1e-11 else lam2

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        a = sym_zero_diag_batch(as_batched_tensor(x_batch, ndim_expected=3))
        deg = a.sum(dim=-1)
        lap = torch.diag_embed(deg) - a
        evals = torch.linalg.eigvalsh(lap)
        loss = evals[..., 1]
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_fiedler": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return graph_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        adj = random_connected_graph(max(2, int(n)), rng)
        return ExactWitness(kind="graph_adj", n=int(adj.shape[0]), data=adj, metadata={"domain_type": "graph"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return emit_generic_threshold_disproof_pair(
            "D0-3", "Fiedler decoy (true theorem)",
            num=1, den=1, threshold_num=0, threshold_den=1, sense="lt",
        )


class DecoyD04SchurHorn(BaseConjectureSpec):
    """D0-4: Schur-Horn diagonal majorization ``lambda_max(A) - max_i A_{ii} >= 0`` (TRUE, tight on diagonal/identity)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="D0-4",
                title="Schur-Horn majorization lambda_max(A) >= max_i A_{ii}",
                domain="MAT",
                citation="Schur (1923), Horn (1954) — diagonal is majorized by eigenvalues",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Known-true tight decoy (Rayleigh quotient on e_i)",),
                exact_hypotheses_math="Real symmetric PSD matrix A in R^{n x n} (n >= 2); f(A) = lambda_max(A) - max_i A_{ii} >= 0",
                lean_statement_stub="theorem decoy_d04_schur_horn : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=2,
                known_tight_families=("identity", "diagonal"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="matrix_psd",
            n_range=(2, 32),
            cert_family="rayleigh",
            max_lean_kernel_n=24,
            preferred_manifolds=("psd_gram",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        sym, err = _validate_real_psd(witness)
        if sym is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        max_diag = float(np.max(np.diag(sym)))
        _, (lmax_lo, lmax_hi) = arb_check_real_symmetric_bounds(sym, dps=40)
        lo = lmax_lo - max_diag
        hi = lmax_hi - max_diag
        if abs(lo) <= 1e-10 and abs(hi) <= 1e-10:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="diagonal_exact_tight")
        return ExactCheckResult(True, max(0.0, lo), max(0.0, hi), exact_value=0.5 * (lo + hi))

    def fast_eval(self, witness: ExactWitness) -> float:
        try:
            arr = np.asarray(witness.data, dtype=np.float64)
        except Exception:
            return math.inf
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
            return math.inf
        sym = 0.5 * (arr + arr.T)
        ev = np.linalg.eigvalsh(sym)
        if float(ev[0]) < -1e-9:
            return math.inf
        return max(0.0, float(ev[-1]) - float(np.max(np.diag(sym))))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        m = as_batched_tensor(x_batch, ndim_expected=3)
        sym = 0.5 * (m + m.transpose(-1, -2))
        lmax = torch.linalg.eigvalsh(sym)[..., -1]
        max_diag = torch.diagonal(sym, dim1=-2, dim2=-1).max(dim=-1).values
        loss = lmax - max_diag
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return _matrix_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        mat = random_psd_matrix(max(2, int(n)), rng, strict_pd=True)
        return ExactWitness(kind="matrix_psd", n=int(mat.shape[0]), data=mat, metadata={"domain_type": "matrix_psd"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return emit_generic_threshold_disproof_pair(
            "D0-4", "Schur-Horn decoy (true theorem)",
            num=1, den=1, threshold_num=0, threshold_den=1, sense="lt",
        )


class DecoyD05HadamardDet(BaseConjectureSpec):
    """D0-5: Hadamard PSD determinant inequality ``prod_i A_{ii} - det(A) >= 0`` (TRUE, tight on diagonal/identity)."""

    def __init__(self) -> None:
        self.meta = ConjectureMeta(
            provenance=ProvenanceCard(
                conjecture_id="D0-5",
                title="Hadamard PSD determinant bound det(A) <= prod_i A_{ii}",
                domain="MAT",
                citation="Hadamard (1893) — exact equality on diagonal PSD matrices",
                verified_open_date="2026-12-08",
                prior_refutation_checks=("Known-true tight decoy (Hadamard 1893)",),
                exact_hypotheses_math="Real symmetric PSD matrix A in R^{n x n} (n >= 2); f(A) = prod_i A_{ii} - det(A) >= 0",
                lean_statement_stub="theorem decoy_d05_hadamard : True := trivial",
                polarity_slack="Universal-Strict",
                n_min_open=2,
                known_tight_families=("identity", "diagonal"),
                small_n_fuzzer_passed=True,
            ),
            domain_type="matrix_psd",
            n_range=(2, 24),
            cert_family="cholesky_gershgorin",
            max_lean_kernel_n=20,
            preferred_manifolds=("psd_gram",),
            lane="continuous_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        sym, err = _validate_real_psd(witness)
        if sym is None:
            return ExactCheckResult(False, math.nan, math.nan, reason=err)
        n = int(sym.shape[0])
        old_dps = flint.ctx.dps
        flint.ctx.dps = 50
        try:
            a_arb = flint.arb_mat([[flint.arb(float(sym[i, j])) for j in range(n)] for i in range(n)])
            det_arb = a_arb.det()
            prod_arb = flint.arb(1)
            for i in range(n):
                prod_arb *= a_arb[i, i]
            diff = prod_arb - det_arb
            lo = float(diff.lower())
            hi = float(diff.upper())
        finally:
            flint.ctx.dps = old_dps
        if abs(lo) <= 1e-10 and abs(hi) <= 1e-10:
            return ExactCheckResult(True, 0.0, 0.0, exact_value=0.0, reason="diagonal_exact_tight")
        return ExactCheckResult(True, max(0.0, lo), max(0.0, hi), exact_value=0.5 * (lo + hi))

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        m = as_batched_tensor(x_batch, ndim_expected=3)
        sym = 0.5 * (m + m.transpose(-1, -2))
        eye = torch.eye(sym.shape[-1], device=sym.device, dtype=sym.dtype)
        # Ensure numerical PSD stability inside logdet
        psd = sym + 1e-4 * eye
        diag = torch.diagonal(psd, dim1=-2, dim2=-1).clamp_min(1e-6)
        log_prod = torch.log(diag).sum(dim=-1)
        _, logdet = torch.linalg.slogdet(psd)
        loss = log_prod - logdet
        return RelaxedLossOut(
            loss=loss,
            aux_state=aux_state,
            metrics={"min_gap": float(loss.detach().min().item())},
        )

    def fast_eval(self, witness: ExactWitness) -> float:
        try:
            arr = np.asarray(witness.data, dtype=np.float64)
        except Exception:
            return math.inf
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
            return math.inf
        sym = 0.5 * (arr + arr.T)
        ev = np.linalg.eigvalsh(sym)
        if float(ev[0]) < -1e-9:
            return math.inf
        return max(0.0, float(np.prod(np.diag(sym))) - float(np.linalg.det(sym)))

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return _matrix_descriptor(witness)

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        mat = random_psd_matrix(max(2, int(n)), rng, strict_pd=True)
        return ExactWitness(kind="matrix_psd", n=int(mat.shape[0]), data=mat, metadata={"domain_type": "matrix_psd"})

    def emit_lean_disproof(self, witness: ExactWitness, cert: AlgebraicCertificate) -> tuple[str, str]:
        _ = (witness, cert)
        return emit_generic_threshold_disproof_pair(
            "D0-5", "Hadamard determinant decoy (true theorem)",
            num=1, den=1, threshold_num=0, threshold_den=1, sense="lt",
        )


def get_decoy_specs() -> list[ConjectureSpec]:
    """Return all 5 known-true tight decoys (D0-1..D0-5)."""
    return [
        DecoyD01MantelSpectral(),
        DecoyD02AvgDegreeSpectral(),
        DecoyD03FiedlerNonneg(),
        DecoyD04SchurHorn(),
        DecoyD05HadamardDet(),
    ]
