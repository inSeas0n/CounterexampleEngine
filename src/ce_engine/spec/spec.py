"""Locked Conjecture-DSL dataclass contracts and runtime-checkable protocols.

All conjecture implementations, GPU relaxations, exact solvers, and Lean 4
certificate emitters across ``CounterexampleEngine`` build against these types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

PolaritySlack = Literal["Universal-Strict", "Existence-ZeroSlack"]

DomainType = Literal[
    "graph",
    "digraph",
    "hypergraph",
    "matrix_psd",
    "matrix_normal",
    "matrix_cp",
    "quantum_channel",
    "quantum_state",
    "spherical",
    "polytope",
    "step_graphon",
    "combinatorial",
]

ExecutionLane = Literal[
    "continuous_gpu",
    "concave_discrete_gpu",
    "symmetry_quotient_gpu",
    "exact_cpsat_sms_cpu",
]


@dataclass(frozen=True, slots=True)
class ProvenanceCard:
    """Mandatory anti-stale literature & hypothesis lock required before queue entry."""

    conjecture_id: str
    title: str
    domain: str
    citation: str
    verified_open_date: str
    prior_refutation_checks: tuple[str, ...]
    exact_hypotheses_math: str
    lean_statement_stub: str
    polarity_slack: PolaritySlack
    n_min_open: int
    known_tight_families: tuple[str, ...]
    small_n_fuzzer_passed: bool = False

    def __post_init__(self) -> None:
        if not self.conjecture_id.strip():
            raise ValueError("ProvenanceCard.conjecture_id must be non-empty")
        if not self.title.strip():
            raise ValueError("ProvenanceCard.title must be non-empty")
        if not self.exact_hypotheses_math.strip():
            raise ValueError("ProvenanceCard.exact_hypotheses_math must be non-empty")
        if self.n_min_open < 1:
            msg = f"ProvenanceCard.n_min_open must be >= 1, got {self.n_min_open}"
            raise ValueError(msg)
        if self.polarity_slack not in ("Universal-Strict", "Existence-ZeroSlack"):
            msg = f"Invalid polarity_slack: {self.polarity_slack!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ConjectureMeta:
    """Static metadata governing relaxation manifold selection, routing, and Lean scale cap."""

    provenance: ProvenanceCard
    domain_type: DomainType
    n_range: tuple[int, int]
    cert_family: str
    max_lean_kernel_n: int
    preferred_manifolds: tuple[str, ...]
    lane: ExecutionLane

    def __post_init__(self) -> None:
        lo, hi = self.n_range
        if lo < 1 or hi < lo:
            msg = f"ConjectureMeta.n_range must satisfy 1 <= lo <= hi, got {self.n_range!r}"
            raise ValueError(msg)
        if self.max_lean_kernel_n < 1:
            msg = f"ConjectureMeta.max_lean_kernel_n must be >= 1, got {self.max_lean_kernel_n}"
            raise ValueError(msg)
        if not self.cert_family.strip():
            raise ValueError("ConjectureMeta.cert_family must be non-empty")
        if not self.preferred_manifolds:
            raise ValueError("ConjectureMeta.preferred_manifolds must be non-empty")

    @property
    def conjecture_id(self) -> str:
        return self.provenance.conjecture_id


@dataclass(slots=True)
class ExactWitness:
    """Exact discrete, rational, or algebraic candidate object in domain ``X``."""

    kind: str
    n: int
    data: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("ExactWitness.kind must be non-empty")
        if self.n < 1:
            msg = f"ExactWitness.n must be >= 1, got {self.n}"
            raise ValueError(msg)


@dataclass(slots=True)
class ExactCheckResult:
    """Rigorous interval-certified check of ``x in X`` and ``f(x) >= 0``."""

    is_valid_in_X: bool
    margin_lo: float
    margin_hi: float
    exact_value: Any = None
    reason: str = ""

    def __post_init__(self) -> None:
        if (
            math.isfinite(self.margin_lo)
            and math.isfinite(self.margin_hi)
            and self.margin_lo > self.margin_hi + 1e-15
        ):
            msg = f"ExactCheckResult requires margin_lo <= margin_hi, got ({self.margin_lo}, {self.margin_hi})"
            raise ValueError(msg)

    @property
    def is_counterexample(self) -> bool:
        """True iff witness satisfies all domain hypotheses AND certified upper bound < 0."""
        return bool(
            self.is_valid_in_X
            and math.isfinite(self.margin_hi)
            and self.margin_hi < 0.0
        )

    @property
    def is_exact_tight(self) -> bool:
        """True iff certified interval brackets exact zero within ``1e-9``."""
        return bool(
            self.is_valid_in_X
            and math.isfinite(self.margin_lo)
            and math.isfinite(self.margin_hi)
            and abs(self.margin_lo) <= 1e-9
            and abs(self.margin_hi) <= 1e-9
        )


@dataclass(slots=True)
class RelaxedLossOut:
    """Batched GPU differentiable relaxation output + auxiliary variational state."""

    loss: Any
    aux_state: Any = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiscreteDeltaSpec:
    """Optional specification for NVRTC sm_89 bit-packed / rank-1 discrete local search."""

    kernel_kind: str
    move_kind: str
    max_k: int = 8
    smem_limit_bytes: int = 52_224
    params: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tagged Union of Algebraic Certificates (Zero Float Eigenvalues in Lean 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AlgebraicCertificate:
    """Base class for exact integer/rational algebraic disproof certificates."""

    cert_kind: str
    layer: Literal["A_init_only", "B_mathlib_bridge"] = "A_init_only"
    scale: int = 1
    notes: str = ""


@dataclass(frozen=True, slots=True)
class RayleighCert(AlgebraicCertificate):
    """Exact integer Rayleigh quotient certificate (``v^T A v > (p/q) v^T v``)."""

    cert_kind: str = field(default="rayleigh", init=False)
    vector_num: tuple[int, ...] = ()
    bound_num: int = 0
    bound_den: int = 1
    sense: Literal["lower", "upper"] = "lower"
    matrix_tag: str = "A"


@dataclass(frozen=True, slots=True)
class CollatzWielandtCert(AlgebraicCertificate):
    """Positive Perron-Frobenius vector ``x > 0`` certifying ``(Ax)_i <= (p/q) x_i``."""

    cert_kind: str = field(default="collatz_wielandt", init=False)
    pos_vector: tuple[int, ...] = ()
    bound_num: int = 0
    bound_den: int = 1
    sense: Literal["upper", "lower"] = "upper"


@dataclass(frozen=True, slots=True)
class CholeskyGershgorinCert(AlgebraicCertificate):
    """Rational ``LDL^T`` Cholesky or scaled Gershgorin certificate for ``M > 0`` / ``M >= 0``."""

    cert_kind: str = field(default="cholesky_gershgorin", init=False)
    mode: Literal["ldlt", "gershgorin", "quotient_ldlt"] = "ldlt"
    shift_num: int = 0
    shift_den: int = 1
    l_matrix_num: tuple[tuple[int, ...], ...] = ()
    d_diag_num: tuple[int, ...] = ()
    d_diag_den: tuple[int, ...] = ()
    gershgorin_weights: tuple[int, ...] = ()
    is_complex_real_block: bool = False


@dataclass(frozen=True, slots=True)
class InertiaCert(AlgebraicCertificate):
    """Dual-subspace Sylvester ``LDL^T`` inertia certificate (``n^+ >= k`` and/or ``n^- <= r``)."""

    cert_kind: str = field(default="inertia", init=False)
    pos_basis_num: tuple[tuple[int, ...], ...] = ()
    nonneg_basis_num: tuple[tuple[int, ...], ...] = ()
    pos_ldlt: CholeskyGershgorinCert | None = None
    nonneg_ldlt: CholeskyGershgorinCert | None = None
    gram_ldlt: CholeskyGershgorinCert | None = None
    k_pos_lower: int = 0
    r_neg_upper: int = 0


@dataclass(frozen=True, slots=True)
class KyFanCert(AlgebraicCertificate):
    """Exact orthogonal ``k``-vector variational certificate for top-``k`` spectral sum."""

    cert_kind: str = field(default="ky_fan", init=False)
    vectors_real_num: tuple[tuple[int, ...], ...] = ()
    vectors_imag_num: tuple[tuple[int, ...], ...] = ()
    bound_num: int = 0
    bound_den: int = 1
    is_singular_sq: bool = False


@dataclass(frozen=True, slots=True)
class SquareEnergyCert(AlgebraicCertificate):
    """Cauchy-interlacing ``P A P`` certificate bounding ``s^+(A)`` / ``s^-(A)``."""

    cert_kind: str = field(default="square_energy", init=False)
    orth_basis_num: tuple[tuple[int, ...], ...] = ()
    proj_ldlt: CholeskyGershgorinCert | None = None
    target_sign: Literal["pos", "neg"] = "pos"
    bound_num: int = 0
    bound_den: int = 1


@dataclass(frozen=True, slots=True)
class TraceNormCert(AlgebraicCertificate):
    """Dual SDP trace-norm certificate (lower via ``W``, or upper via ``X - Y = M``)."""

    cert_kind: str = field(default="trace_norm", init=False)
    sense: Literal["lower", "upper"] = "upper"
    x_pos_num: tuple[tuple[int, ...], ...] = ()
    y_pos_num: tuple[tuple[int, ...], ...] = ()
    w_dual_num: tuple[tuple[int, ...], ...] = ()
    psd_certs: tuple[CholeskyGershgorinCert, ...] = ()
    bound_num: int = 0
    bound_den: int = 1


@dataclass(frozen=True, slots=True)
class HyperplaneCert(AlgebraicCertificate):
    """Separating-hyperplane certificate (e.g. Marcus-de Oliveira Cayley unitary witness)."""

    cert_kind: str = field(default="hyperplane", init=False)
    direction_real: int = 1
    direction_imag: int = 0
    cayley_skew_real_num: tuple[tuple[int, ...], ...] = ()
    cayley_skew_imag_num: tuple[tuple[int, ...], ...] = ()
    witness_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RealignmentCert(AlgebraicCertificate):
    """PPT channel Choi ``LDL^T`` + CCNR realignment trace-norm entanglement witness."""

    cert_kind: str = field(default="realignment", init=False)
    dimension: int = 4
    choi1_ldlt: CholeskyGershgorinCert | None = None
    choi1_pt_ldlt: CholeskyGershgorinCert | None = None
    choi2_ldlt: CholeskyGershgorinCert | None = None
    choi2_pt_ldlt: CholeskyGershgorinCert | None = None
    realignment_trace_cert: TraceNormCert | None = None


@dataclass(frozen=True, slots=True)
class PermanentCert(AlgebraicCertificate):
    """Exact Gaussian-integer Gram factor ``A = Z Z^*`` + exact Ryser/immanant check."""

    cert_kind: str = field(default="permanent", init=False)
    gram_real_num: tuple[tuple[int, ...], ...] = ()
    gram_imag_num: tuple[tuple[int, ...], ...] = ()
    subgroup_id: str = ""
    character_id: str = ""
    lhs_num: int = 0
    rhs_num: int = 0


@dataclass(frozen=True, slots=True)
class GeomIntCert(AlgebraicCertificate):
    """Squared-distance integer or ``Q(sqrt(m))`` coordinate certificate."""

    cert_kind: str = field(default="geom_int", init=False)
    dimension: int = 3
    coords_a: tuple[tuple[int, ...], ...] = ()
    coords_b: tuple[tuple[int, ...], ...] = ()
    radicand_m: int = 1
    bound_num: int = 0
    bound_den: int = 1


@dataclass(frozen=True, slots=True)
class CombDualCert(AlgebraicCertificate):
    """Combinatorial count / blow-up density + optional DRAT/LRAT or LP dual certificate."""

    cert_kind: str = field(default="comb_dual", init=False)
    density_num: int = 0
    density_den: int = 1
    threshold_num: int = 0
    threshold_den: int = 1
    dual_proof_kind: Literal["direct_decide", "drat", "lrat", "lp_dual", "cpsat_unsat"] = (
        "direct_decide"
    )
    dual_payload: dict[str, Any] = field(default_factory=dict)


AlgebraicCertificateUnion = (
    RayleighCert
    | CollatzWielandtCert
    | CholeskyGershgorinCert
    | InertiaCert
    | KyFanCert
    | SquareEnergyCert
    | TraceNormCert
    | HyperplaneCert
    | RealignmentCert
    | PermanentCert
    | GeomIntCert
    | CombDualCert
)

CERTIFICATE_REGISTRY: dict[str, type[AlgebraicCertificate]] = {
    "rayleigh": RayleighCert,
    "collatz_wielandt": CollatzWielandtCert,
    "cholesky_gershgorin": CholeskyGershgorinCert,
    "inertia": InertiaCert,
    "ky_fan": KyFanCert,
    "square_energy": SquareEnergyCert,
    "trace_norm": TraceNormCert,
    "hyperplane": HyperplaneCert,
    "realignment": RealignmentCert,
    "permanent": PermanentCert,
    "geom_int": GeomIntCert,
    "comb_dual": CombDualCert,
}


@runtime_checkable
class ConjectureSpec(Protocol):
    """Minimal contract every conjecture module must satisfy."""

    meta: ConjectureMeta

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        """Validate ``witness in X`` and compute rigorous interval ``[margin_lo, margin_hi]``."""
        ...

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        """Compute batched differentiable relaxation loss on GPU/CPU tensor."""
        ...

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        """Return fixed-dimension structural descriptor for CVT-MAP-Elites."""
        ...

    def emit_lean_disproof(
        self,
        witness: ExactWitness,
        cert: AlgebraicCertificate,
    ) -> tuple[str, str]:
        """Emit ``(pos_lean_src, neg_lean_src)`` pair for dual-file Lean 4 kernel gate."""
        ...


class BaseConjectureSpec:
    """Optional base mixin supplying safe defaults for optional solver/sampler hooks."""

    meta: ConjectureMeta

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        """Validate ``witness in X`` and compute rigorous interval ``[margin_lo, margin_hi]``."""
        msg = f"{type(self).__name__} must implement check_exact(witness)"
        raise NotImplementedError(msg)

    def fast_eval(self, witness: ExactWitness) -> float:
        """Fast FP64/DP/AVX-512 margin surrogate (< 0 iff violation); defaults to ``check_exact``."""
        res = self.check_exact(witness)
        return float(res.margin_hi) if res.is_valid_in_X else math.inf

    def discrete_delta_spec(self) -> DiscreteDeltaSpec | None:
        """Return optional NVRTC sm_89 incremental move spec, or None."""
        return None

    def build_exact_model(self, n: int, hints: Any = None) -> Any | None:
        """Return optional SMS/CP-SAT/Z3 exact model for size ``n``, or None."""
        _ = (n, hints)
        return None

    def sample_random_valid(self, n: int, rng: Any) -> ExactWitness:
        """Sample a random valid witness in ``X`` of size ``n`` for small-N fuzzing."""
        msg = f"{type(self).__name__} does not implement sample_random_valid(n={n})"
        raise NotImplementedError(msg)
