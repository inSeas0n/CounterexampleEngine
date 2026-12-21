"""Teacher-Aware Program Evolution (TAPE, arXiv:2605.10634) primitives for CounterexampleEngine.

Adapts behavioral-teacher evolutionary synthesis to mathematical counterexample search:
  1. ``TeacherReferenceBank`` maintains verified near-miss elites harvested from early
     PatternBoost++ / local-search probes (or Phase 1-2 exact elites on short budgets),
     alongside their compact structural blueprints from ``distill_rich_structure``.
  2. ``compute_teacher_alignment`` computes deterministic, domain-agnostic on-policy
     alignment ``Align(h) in [0, 1]`` plus concrete disagreement diagnostics and signed
     invariant calibration targets — working uniformly across graph, combinatorial
     (QIT-04), Hermitian PSD (MAT-01), quantum channel (QIT-01R), and normal-matrix
     (MAT-02) domains.
  3. ``PopulationAnalyzer`` distills once-per-generation population objective-vs-alignment
     statistics into a compact ``TapeRevisionBrief`` (structural rewrite, parameter
     calibration, and pair-local fusion directives), with automatic trust damping when
     an imperfect or adversarial teacher disagrees with exact objective progress.
  4. ``pareto_nondominated_sort`` & ``sample_truncated_rank_parent`` implement
     objective-behavior-runtime Pareto retention ``z(h) = (-F(h), -Align(h), R(h))``
     and dual-pool (objective-ranked + alignment-ranked) parent sampling while keeping
     exact ``margin_hi`` strictly authoritative for final candidate selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ce_engine.evolve.symbolic_lifter import distill_rich_structure

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ce_engine.spec.spec import ExactWitness


def _squash_descriptor(descriptor: Sequence[float], dim: int = 4) -> np.ndarray:
    raw = np.asarray(list(descriptor), dtype=np.float64)
    if raw.size < dim:
        raw = np.pad(raw, (0, dim - raw.size), mode="constant")
    elif raw.size > dim:
        raw = raw[:dim]
    raw = np.where(np.isfinite(raw), raw, 0.0)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))


@dataclass(slots=True)
class TeacherReference:
    """Single verified exact elite held inside the behavioral teacher bank."""

    witness: ExactWitness
    margin: float
    descriptor: tuple[float, ...]
    blueprint: dict[str, Any]
    invariants: dict[str, float]
    source_tag: str = "teacher"
    n: int = 0

    @property
    def family(self) -> str:
        return str(self.blueprint.get("family", "generic"))


class TeacherReferenceBank:
    """Persistent bank of verified near-miss elites acting as the TAPE behavioral teacher."""

    def __init__(self, *, max_refs: int = 24) -> None:
        self.max_refs = max(4, int(max_refs))
        self.refs: list[TeacherReference] = []
        self._dedup_keys: set[tuple[int, float, str, tuple[float, ...]]] = set()

    def __len__(self) -> int:
        return len(self.refs)

    def add(
        self,
        witness: ExactWitness,
        margin: float,
        descriptor: Sequence[float],
        *,
        source_tag: str = "teacher",
    ) -> bool:
        """Register one verified exact witness into the teacher bank."""
        if not math.isfinite(float(margin)):
            return False
        bd = tuple(round(float(x), 5) if math.isfinite(float(x)) else 0.0 for x in descriptor)
        bp = distill_rich_structure(witness)
        fam = str(bp.get("family", "generic"))
        raw_inv = bp.get("invariants")
        invs: dict[str, float] = {}
        if isinstance(raw_inv, dict):
            for k, v in raw_inv.items():
                fv = float(v)
                if math.isfinite(fv):
                    invs[str(k)] = fv

        key = (int(witness.n), round(float(margin), 7), fam, bd[:4])
        if key in self._dedup_keys:
            return False
        self._dedup_keys.add(key)

        self.refs.append(
            TeacherReference(
                witness=witness,
                margin=float(margin),
                descriptor=bd,
                blueprint=bp,
                invariants=invs,
                source_tag=source_tag,
                n=int(witness.n),
            )
        )
        self.refs.sort(key=lambda r: r.margin)
        if len(self.refs) > self.max_refs:
            self.refs = self.refs[: self.max_refs]
            self._dedup_keys = {
                (r.n, round(r.margin, 7), r.family, r.descriptor[:4]) for r in self.refs
            }
        return True

    def best_reference(self, *, n: int | None = None) -> TeacherReference | None:
        """Return tightest verified teacher anchor (preferring matching ``n`` when present)."""
        if not self.refs:
            return None
        if n is not None:
            same_n = [r for r in self.refs if r.n == int(n)]
            if same_n:
                return same_n[0]
        return self.refs[0]

    def top_references(self, *, n: int | None = None, limit: int = 5) -> list[TeacherReference]:
        if not self.refs:
            return []
        if n is not None:
            same_n = [r for r in self.refs if r.n == int(n)]
            if same_n:
                return same_n[: max(1, int(limit))]
        return self.refs[: max(1, int(limit))]

    def reference_centroid(
        self, *, n: int | None = None, limit: int = 5
    ) -> tuple[np.ndarray, dict[str, float], str]:
        """Return Boltzmann-weighted descriptor centroid, invariant centroid, and dominant family."""
        top = self.top_references(n=n, limit=limit)
        if not top:
            return np.zeros(4, dtype=np.float64), {}, "generic"
        margins = np.asarray([r.margin for r in top], dtype=np.float64)
        min_m = float(np.min(margins))
        spread = max(0.05, float(np.std(margins)))
        raw_w = np.exp(np.clip(-(margins - min_m) / spread, -20.0, 0.0))
        weights = raw_w / max(1e-12, float(np.sum(raw_w)))

        bd_mat = np.stack([_squash_descriptor(r.descriptor) for r in top], axis=0)
        bd_centroid = np.sum(bd_mat * weights[:, None], axis=0)

        inv_keys: set[str] = set()
        for r in top:
            inv_keys.update(r.invariants.keys())
        inv_centroid: dict[str, float] = {}
        for k in sorted(inv_keys):
            num = 0.0
            den = 0.0
            for r, w in zip(top, weights, strict=True):
                if k in r.invariants:
                    num += float(w) * r.invariants[k]
                    den += float(w)
            if den > 1e-12:
                inv_centroid[k] = round(num / den, 5)

        dom_family = top[0].family
        return bd_centroid, inv_centroid, dom_family


@dataclass(slots=True)
class TeacherDiagnostic:
    """On-policy behavioral comparison between a candidate witness and the teacher bank."""

    align_score: float
    bd_alignment: float
    invariant_alignment: float
    family_match: bool
    candidate_family: str
    teacher_family: str
    margin_gap_to_teacher: float
    disagreements: tuple[str, ...] = ()
    invariant_deltas: dict[str, float] = field(default_factory=dict)

    def to_summary(self) -> str:
        dis = "; ".join(self.disagreements[:3]) if self.disagreements else "aligned"
        return (
            f"Align={self.align_score:.3f} (bd={self.bd_alignment:.3f}, inv={self.invariant_alignment:.3f}) | "
            f"fam={self.candidate_family} vs teacher={self.teacher_family} | "
            f"disagreements: {dis}"
        )


def compute_teacher_alignment(
    witness: ExactWitness,
    descriptor: Sequence[float],
    margin: float,
    bank: TeacherReferenceBank,
) -> TeacherDiagnostic:
    """Compute TAPE on-policy behavioral alignment ``Align(h) in [0, 1]`` and disagreement cases."""
    best_ref = bank.best_reference(n=witness.n)
    if best_ref is None:
        return TeacherDiagnostic(
            align_score=0.0,
            bd_alignment=0.0,
            invariant_alignment=0.0,
            family_match=False,
            candidate_family="unknown",
            teacher_family="none",
            margin_gap_to_teacher=0.0,
        )

    bd_centroid, inv_centroid, teacher_fam = bank.reference_centroid(n=witness.n, limit=5)
    cand_bd = _squash_descriptor(descriptor)
    bd_dist = float(np.linalg.norm(cand_bd - bd_centroid))
    bd_align = float(math.exp(-1.5 * bd_dist))

    bp = distill_rich_structure(witness)
    cand_fam = str(bp.get("family", "generic"))
    raw_inv = bp.get("invariants")
    cand_inv: dict[str, float] = (
        {str(k): float(v) for k, v in raw_inv.items() if math.isfinite(float(v))}
        if isinstance(raw_inv, dict)
        else {}
    )

    is_structured_fam = not (
        cand_fam.startswith(("generic", "unstructured"))
        or cand_fam in ("continuous_matrix", "degenerate_matrix", "isotropic_hermitian")
    )
    family_match = bool(is_structured_fam and cand_fam == teacher_fam)

    shared_keys = sorted(set(cand_inv.keys()) & set(inv_centroid.keys()))
    deltas: dict[str, float] = {}
    dis_scored: list[tuple[float, str]] = []
    if not family_match and not teacher_fam.startswith(("generic", "unstructured")):
        dis_scored.append((1.0, f"family={cand_fam} vs teacher={teacher_fam}"))

    if shared_keys:
        abs_diffs: list[float] = []
        for k in shared_keys:
            # Signed delta (teacher - candidate): positive means candidate should increase this feature
            d_val = float(inv_centroid[k] - cand_inv[k])
            deltas[k] = round(d_val, 5)
            ad = abs(d_val)
            abs_diffs.append(ad)
            if ad >= 0.05:
                dis_scored.append(
                    (ad, f"{k}: {cand_inv[k]:.3f} vs teacher {inv_centroid[k]:.3f} (delta={d_val:+.3f})")
                )
        mean_abs = float(np.mean(abs_diffs))
        inv_align = float(1.0 / (1.0 + 2.5 * mean_abs))
        if family_match:
            inv_align = min(1.0, inv_align + 0.12)
        align_score = float(np.clip(0.45 * bd_align + 0.55 * inv_align, 0.0, 1.0))
    else:
        inv_align = 0.55 if family_match else 0.25
        align_score = float(np.clip(0.65 * bd_align + 0.35 * inv_align, 0.0, 1.0))

    dis_scored.sort(key=lambda pair: -pair[0])
    disagreements = tuple(msg for _, msg in dis_scored[:3])
    margin_gap = float(margin) - float(best_ref.margin) if math.isfinite(float(margin)) else math.inf

    return TeacherDiagnostic(
        align_score=round(align_score, 6),
        bd_alignment=round(bd_align, 6),
        invariant_alignment=round(inv_align, 6),
        family_match=family_match,
        candidate_family=cand_fam,
        teacher_family=teacher_fam,
        margin_gap_to_teacher=round(margin_gap, 6) if math.isfinite(margin_gap) else 999.0,
        disagreements=disagreements,
        invariant_deltas=deltas,
    )


@dataclass(slots=True)
class TapePopulationRecord:
    """Lightweight population summary entry consumed by :class:`PopulationAnalyzer`."""

    candidate_id: str
    fitness: float
    margin: float
    teacher_alignment: float
    eval_runtime_s: float
    candidate_family: str = "generic"
    disagreements: tuple[str, ...] = ()
    invariant_deltas: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class TapeRevisionBrief:
    """Once-per-generation TAPE analyzer brief steering rewrite, calibration & fusion."""

    generation: int
    population_size: int
    teacher_bank_size: int
    teacher_family: str
    teacher_best_margin: float
    mean_fitness: float
    best_fitness: float
    mean_alignment: float
    best_alignment: float
    objective_alignment_corr: float
    teacher_trust_weight: float
    structural_rewrite_directive: str
    calibration_deltas: dict[str, float] = field(default_factory=dict)
    dominant_disagreements: tuple[str, ...] = ()
    fusion_focus: str = ""

    def to_prompt_summary(self) -> str:
        """Render concise TAPE population brief for LLM mutation/fusion prompts."""
        dis_str = "; ".join(self.dominant_disagreements[:3]) if self.dominant_disagreements else "none"
        cal_items = sorted(self.calibration_deltas.items(), key=lambda kv: -abs(kv[1]))[:3]
        cal_str = ", ".join(f"{k}:{v:+.3f}" for k, v in cal_items) if cal_items else "none"
        return (
            f"TAPE Gen {self.generation} (pop={self.population_size}, teacher_refs={self.teacher_bank_size}, "
            f"trust={self.teacher_trust_weight:.2f}, corr={self.objective_alignment_corr:+.2f}): "
            f"mean_align={self.mean_alignment:.3f}, teacher_fam={self.teacher_family} "
            f"(teacher_m={self.teacher_best_margin:.4g}) | "
            f"Rewrite={self.structural_rewrite_directive} | Calibrate=[{cal_str}] | "
            f"Disagreements=[{dis_str}] | Fusion={self.fusion_focus}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "population_size": self.population_size,
            "teacher_bank_size": self.teacher_bank_size,
            "teacher_family": self.teacher_family,
            "teacher_best_margin": round(self.teacher_best_margin, 6)
            if math.isfinite(self.teacher_best_margin)
            else 999.0,
            "mean_fitness": round(self.mean_fitness, 6),
            "best_fitness": round(self.best_fitness, 6),
            "mean_alignment": round(self.mean_alignment, 6),
            "best_alignment": round(self.best_alignment, 6),
            "objective_alignment_corr": round(self.objective_alignment_corr, 4),
            "teacher_trust_weight": round(self.teacher_trust_weight, 4),
            "structural_rewrite_directive": self.structural_rewrite_directive,
            "calibration_deltas": dict(self.calibration_deltas),
            "dominant_disagreements": list(self.dominant_disagreements),
            "fusion_focus": self.fusion_focus,
        }


class PopulationAnalyzer:
    """Deterministic TAPE population analyzer (arXiv:2605.10634 Sec. 3.3)."""

    def analyze(
        self,
        records: Sequence[TapePopulationRecord],
        bank: TeacherReferenceBank,
        *,
        generation: int = 1,
        top_k: int = 5,
    ) -> TapeRevisionBrief:
        """Synthesize structural rewrite, calibration, and fusion directives from population state."""
        best_ref = bank.best_reference()
        teacher_fam = best_ref.family if best_ref is not None else "none"
        teacher_best_m = best_ref.margin if best_ref is not None else math.inf

        if not records:
            return TapeRevisionBrief(
                generation=generation,
                population_size=0,
                teacher_bank_size=len(bank),
                teacher_family=teacher_fam,
                teacher_best_margin=teacher_best_m,
                mean_fitness=0.0,
                best_fitness=0.0,
                mean_alignment=0.0,
                best_alignment=0.0,
                objective_alignment_corr=0.0,
                teacher_trust_weight=0.5 if len(bank) > 0 else 0.0,
                structural_rewrite_directive="explore_initial_templates",
                fusion_focus="bootstrap_seed_diversity",
            )

        fits = np.asarray([r.fitness for r in records], dtype=np.float64)
        aligns = np.asarray([r.teacher_alignment for r in records], dtype=np.float64)
        mean_fit = float(np.mean(fits))
        best_fit = float(np.max(fits))
        mean_align = float(np.mean(aligns))
        best_align = float(np.max(aligns))

        # Correlation between objective fitness and teacher alignment (guards against misleading teachers)
        corr = 0.0
        if len(records) >= 3 and float(np.std(fits)) > 1e-9 and float(np.std(aligns)) > 1e-9:
            c_mat = np.corrcoef(fits, aligns)
            if np.isfinite(c_mat[0, 1]):
                corr = float(np.clip(c_mat[0, 1], -1.0, 1.0))

        # Adaptive trust damping: trust teacher strongly when teacher margin is competitive and corr >= 0;
        # damp trust smoothly when population already outscores teacher or alignment negatively correlates!
        best_pop_m = min((r.margin for r in records if math.isfinite(r.margin)), default=math.inf)
        if len(bank) == 0:
            trust = 0.0
        else:
            corr_factor = float(np.clip(0.55 + 0.45 * corr, 0.10, 1.0))
            if math.isfinite(best_pop_m) and math.isfinite(teacher_best_m) and best_pop_m < teacher_best_m - 0.15:
                # Population strictly ahead of teacher -> allow departure while keeping soft structural prior
                trust = round(min(0.45, corr_factor * 0.60), 4)
            else:
                trust = round(corr_factor, 4)

        ranked_obj = sorted(records, key=lambda r: -r.fitness)[: max(1, int(top_k))]
        ranked_aln = sorted(records, key=lambda r: -r.teacher_alignment)[: max(1, int(top_k))]

        # Aggregate signed invariant deltas across top-K objective programs
        delta_buckets: dict[str, list[float]] = {}
        dis_counts: dict[str, int] = {}
        for rec in ranked_obj:
            for k, dv in rec.invariant_deltas.items():
                delta_buckets.setdefault(k, []).append(float(dv))
            for d_msg in rec.disagreements:
                tag = d_msg.split(":", 1)[0].strip()
                dis_counts[tag] = dis_counts.get(tag, 0) + 1

        cal_deltas = {
            k: round(float(np.mean(vals)) * trust, 5)
            for k, vals in sorted(delta_buckets.items())
            if vals and abs(float(np.mean(vals))) >= 0.03
        }

        dom_dis = tuple(
            k for k, _ in sorted(dis_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        )

        # Structural rewrite directive
        top_obj_fam = ranked_obj[0].candidate_family
        if trust < 0.25:
            rewrite_dir = "depart_from_teacher_explore_novel_mechanism"
        elif (
            teacher_fam not in ("none", "generic")
            and not teacher_fam.startswith(("generic", "unstructured"))
            and top_obj_fam != teacher_fam
        ):
            rewrite_dir = f"adopt_teacher_family:{teacher_fam}"
        elif cal_deltas:
            top_k_key = max(cal_deltas, key=lambda k: abs(cal_deltas[k]))
            direction = "increase" if cal_deltas[top_k_key] > 0.0 else "decrease"
            rewrite_dir = f"{direction}_{top_k_key}"
        else:
            rewrite_dir = "refine_structural_symmetry_and_defects"

        obj_lead = ranked_obj[0]
        aln_lead = ranked_aln[0]
        if obj_lead.candidate_id == aln_lead.candidate_id:
            fusion_focus = f"diversify_around_consensus({obj_lead.candidate_family})"
        else:
            fusion_focus = (
                f"fuse_obj({obj_lead.candidate_family},F={obj_lead.fitness:.3f})+"
                f"align({aln_lead.candidate_family},A={aln_lead.teacher_alignment:.3f})"
            )

        return TapeRevisionBrief(
            generation=generation,
            population_size=len(records),
            teacher_bank_size=len(bank),
            teacher_family=teacher_fam,
            teacher_best_margin=teacher_best_m,
            mean_fitness=mean_fit,
            best_fitness=best_fit,
            mean_alignment=mean_align,
            best_alignment=best_align,
            objective_alignment_corr=corr,
            teacher_trust_weight=trust,
            structural_rewrite_directive=rewrite_dir,
            calibration_deltas=cal_deltas,
            dominant_disagreements=dom_dis,
            fusion_focus=fusion_focus,
        )


# ---------------------------------------------------------------------------
# Multi-Objective Pareto Retention z(h) = (-F(h), -Align(h), R(h)) & Rank Sampling
# ---------------------------------------------------------------------------


def _dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Return True iff minimization vector ``a`` Pareto-dominates ``b``."""
    return (
        a[0] <= b[0] + 1e-12
        and a[1] <= b[1] + 1e-12
        and a[2] <= b[2] + 1e-12
        and (a[0] < b[0] - 1e-12 or a[1] < b[1] - 1e-12 or a[2] < b[2] - 1e-12)
    )


def pareto_nondominated_sort(
    objectives: Sequence[tuple[float, float, float]],
) -> list[list[int]]:
    """Fast NSGA-II non-dominated front decomposition over 3 minimization objectives."""
    n = len(objectives)
    if n == 0:
        return []
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(objectives[i], objectives[j]):
                dom_sets[i].append(j)
            elif _dominates(objectives[j], objectives[i]):
                dom_counts[i] += 1
        if dom_counts[i] == 0:
            fronts[0].append(i)

    cur = 0
    while cur < len(fronts) and fronts[cur]:
        nxt: list[int] = []
        for i in fronts[cur]:
            for j in dom_sets[i]:
                dom_counts[j] -= 1
                if dom_counts[j] == 0:
                    nxt.append(j)
        cur += 1
        if nxt:
            fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distances(
    indices: Sequence[int],
    objectives: Sequence[tuple[float, float, float]],
) -> dict[int, float]:
    """Compute NSGA-II crowding distance inside a single Pareto front."""
    m = len(indices)
    if m == 0:
        return {}
    if m <= 2:
        return dict.fromkeys(indices, math.inf)
    dists: dict[int, float] = dict.fromkeys(indices, 0.0)
    for dim in range(3):
        ordered = sorted(indices, key=lambda idx: objectives[idx][dim])
        dists[ordered[0]] = math.inf
        dists[ordered[-1]] = math.inf
        span = objectives[ordered[-1]][dim] - objectives[ordered[0]][dim]
        if span <= 1e-12:
            continue
        for pos in range(1, m - 1):
            if math.isfinite(dists[ordered[pos]]):
                dists[ordered[pos]] += (
                    objectives[ordered[pos + 1]][dim] - objectives[ordered[pos - 1]][dim]
                ) / span
    return dists


def select_pareto_indices(
    fitnesses: Sequence[float],
    alignments: Sequence[float],
    runtimes: Sequence[float],
    *,
    max_keep: int,
    objective_slack: float = 0.25,
) -> list[int]:
    """Retain up to ``max_keep`` indices via TAPE Eq. (3.4) Pareto sort + crowding distance."""
    n = len(fitnesses)
    if n == 0 or max_keep <= 0:
        return []
    if n <= max_keep:
        return list(range(n))

    best_f = max(fitnesses)
    slack_floor = best_f - max(0.05, abs(best_f) * float(objective_slack))
    eligible = [i for i in range(n) if fitnesses[i] >= slack_floor]
    if len(eligible) < max_keep:
        rest = sorted((i for i in range(n) if i not in set(eligible)), key=lambda i: -fitnesses[i])
        eligible.extend(rest[: max_keep - len(eligible)])

    objs = [(-float(fitnesses[i]), -float(alignments[i]), max(0.0, float(runtimes[i]))) for i in eligible]
    fronts = pareto_nondominated_sort(objs)
    chosen_local: list[int] = []
    for front in fronts:
        if len(chosen_local) + len(front) <= max_keep:
            chosen_local.extend(front)
        else:
            need = max_keep - len(chosen_local)
            cd = crowding_distances(front, objs)
            ranked = sorted(front, key=lambda loc: (-cd[loc], objs[loc][0]))
            chosen_local.extend(ranked[:need])
            break
    return [eligible[loc] for loc in chosen_local]


def sample_truncated_rank_index(
    scores: Sequence[float],
    *,
    top_k: int = 6,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample one index using TAPE truncated rank-based weighting ``w(r) = 1 / (r + 1)``."""
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot sample from empty score sequence")
    k = max(1, min(n, int(top_k)))
    order = sorted(range(n), key=lambda idx: -float(scores[idx]))[:k]
    weights = np.asarray([1.0 / float(r + 1) for r in range(k)], dtype=np.float64)
    probs = weights / float(np.sum(weights))
    gen = rng if rng is not None else np.random.default_rng(42)
    pick = int(gen.choice(k, p=probs))
    return order[pick]


__all__ = [
    "PopulationAnalyzer",
    "TapePopulationRecord",
    "TapeRevisionBrief",
    "TeacherDiagnostic",
    "TeacherReference",
    "TeacherReferenceBank",
    "compute_teacher_alignment",
    "crowding_distances",
    "pareto_nondominated_sort",
    "sample_truncated_rank_index",
    "select_pareto_indices",
]
