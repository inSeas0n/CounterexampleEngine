"""CVT-MAP-Elites archive, ShinkaEvolve parent sampling, UCB1 bandit, and tight-basin quarantine.

Adapts evolutionary archive and novelty-bandit primitives for
mathematical counterexample search, adding **Surgical Tight-Basin Quarantine** paired with
a mandatory **1-Shot Adversarial Perturbation Escape** so near-tight counterexamples are
never suppressed while true equality families (``K_n``, ``K_{a,b}``, stars, Paley, etc.)
stop wasting GPU compute.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ce_engine.evolve.tape import sample_truncated_rank_index, select_pareto_indices
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DEFAULT_OPERATOR_ARMS: tuple[str, ...] = (
    "param_scale_shift",
    "spectral_defect_inject",
    "symmetry_lift_and_break",
    "duality_template_seed",
    "crossover_pareto_merge",
    "ast_structural_mutate",
    "solver_objective_mutate",
    "patternboost_symbolic_lift",
)

DEFAULT_ISLAND_ROLES: tuple[str, ...] = (
    "algebraic_quotient",
    "gadget_grammar",
    "solver_coevolution",
    "patternboost_hybrid",
)


# ---------------------------------------------------------------------------
# ShinkaEvolve Parent Sampling & UCB1 Convex-Reward Operator Bandit
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def compute_parent_weights(
    entries: Sequence[Mapping[str, Any]],
    *,
    lam: float = 6.0,
    score_key: str = "fitness",
    offspring_key: str = "offspring_count",
) -> list[float]:
    """Compute ShinkaEvolve weights ``w_i = sigmoid(lam*(F_i - median(F))) / (1 + N_offspring)``."""
    if not entries:
        return []
    scores = [float(e.get(score_key, 0.0)) for e in entries]
    med = float(np.median(np.asarray(scores, dtype=np.float64)))
    weights: list[float] = []
    for entry, f_val in zip(entries, scores, strict=True):
        n_off = max(0, int(entry.get(offspring_key, 0)))
        w = _sigmoid(float(lam) * (f_val - med)) / float(1 + n_off)
        weights.append(max(1e-12, w))
    total = sum(weights)
    return [w / total for w in weights]


def sample_parent_shinka(
    entries: Sequence[Mapping[str, Any]],
    *,
    lam: float = 6.0,
    seed: int | None = None,
    score_key: str = "fitness",
    offspring_key: str = "offspring_count",
) -> dict[str, Any]:
    """Sample one archive parent by ShinkaEvolve performance x offspring-novelty weighting."""
    if not entries:
        raise ValueError("Cannot sample parent from empty archive")
    probs = compute_parent_weights(
        entries,
        lam=lam,
        score_key=score_key,
        offspring_key=offspring_key,
    )
    rng = np.random.default_rng(seed)
    idx = int(rng.choice(len(entries), p=np.asarray(probs, dtype=np.float64)))
    chosen = dict(entries[idx])
    chosen["_sample_weight"] = round(float(probs[idx]), 6)
    return chosen


def convex_relative_reward(score: float, baseline_score: float) -> float:
    """ShinkaEvolve convex relative-improvement reward ``exp(max(r - r_b, 0)) - 1``."""
    delta = max(0.0, float(score) - float(baseline_score))
    return math.expm1(min(delta, 5.0))


@dataclass(slots=True)
class OperatorBandit:
    """UCB1 strategy bandit over mutation operators with convex relative-improvement reward."""

    arms: tuple[str, ...] = DEFAULT_OPERATOR_ARMS
    exploration_c: float = 1.2
    pulls: dict[str, int] = field(default_factory=dict)
    reward_sums: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for arm in self.arms:
            self.pulls.setdefault(arm, 0)
            self.reward_sums.setdefault(arm, 0.0)

    def select_arm(self) -> str:
        """Select next operator arm via UCB1 (unpulled arms first in deterministic order)."""
        for arm in self.arms:
            if self.pulls.get(arm, 0) == 0:
                return arm
        total_pulls = sum(self.pulls.values())
        best_arm = self.arms[0]
        best_ucb = -math.inf
        for arm in self.arms:
            n_a = max(1, self.pulls[arm])
            mean_r = self.reward_sums[arm] / float(n_a)
            bonus = self.exploration_c * math.sqrt(math.log(float(total_pulls + 1)) / float(n_a))
            ucb = mean_r + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = arm
        return best_arm

    def update(self, arm: str, score: float, baseline_score: float) -> float:
        """Record one pull and convex reward for ``arm``."""
        if arm not in self.pulls:
            self.arms = (*self.arms, arm)
            self.pulls[arm] = 0
            self.reward_sums[arm] = 0.0
        rew = convex_relative_reward(score, baseline_score)
        self.pulls[arm] += 1
        self.reward_sums[arm] += rew
        return rew

    def summary(self) -> dict[str, dict[str, float | int]]:
        total = max(1, sum(self.pulls.values()))
        out: dict[str, dict[str, float | int]] = {}
        for arm in self.arms:
            n_a = int(self.pulls.get(arm, 0))
            mean_r = (self.reward_sums.get(arm, 0.0) / n_a) if n_a > 0 else 0.0
            ucb = (
                mean_r + self.exploration_c * math.sqrt(math.log(total + 1.0) / n_a)
                if n_a > 0
                else 999.0
            )
            out[arm] = {
                "pulls": n_a,
                "mean_reward": round(mean_r, 6),
                "ucb": round(min(ucb, 999.0), 6),
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "arms": list(self.arms),
            "exploration_c": float(self.exploration_c),
            "pulls": {k: int(v) for k, v in self.pulls.items()},
            "reward_sums": {k: round(float(v), 8) for k, v in self.reward_sums.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> OperatorBandit:
        if not data:
            return cls()
        arms = tuple(str(a) for a in (data.get("arms") or DEFAULT_OPERATOR_ARMS))
        c_val = float(data.get("exploration_c", 1.2))
        pulls = {str(k): int(v) for k, v in (data.get("pulls") or {}).items()}
        rsums = {str(k): float(v) for k, v in (data.get("reward_sums") or {}).items()}
        return cls(arms=arms, exploration_c=c_val, pulls=pulls, reward_sums=rsums)


# ---------------------------------------------------------------------------
# CVT-MAP-Elites Behavioral Diversity Archive
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CVTArchiveEntry:
    """Single elite record stored inside a CVT-MAP-Elites Voronoi cell."""

    candidate_id: str
    ast_hash: str
    fitness: float
    descriptor: tuple[float, ...]
    source_code: str = ""
    offspring_count: int = 0
    island: str = "explorer"
    quarantined: bool = False
    teacher_alignment: float = 0.0
    eval_runtime_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "ast_hash": self.ast_hash,
            "fitness": float(self.fitness),
            "descriptor": [float(x) for x in self.descriptor],
            "source_code": self.source_code,
            "offspring_count": int(self.offspring_count),
            "island": self.island,
            "quarantined": bool(self.quarantined),
            "teacher_alignment": float(self.teacher_alignment),
            "eval_runtime_s": float(self.eval_runtime_s),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CVTArchiveEntry:
        return cls(
            candidate_id=str(data["candidate_id"]),
            ast_hash=str(data.get("ast_hash") or ""),
            fitness=float(data["fitness"]),
            descriptor=tuple(float(x) for x in data["descriptor"]),
            source_code=str(data.get("source_code") or ""),
            offspring_count=int(data.get("offspring_count", 0)),
            island=str(data.get("island") or "explorer"),
            quarantined=bool(data.get("quarantined", False)),
            teacher_alignment=float(data.get("teacher_alignment", 0.0)),
            eval_runtime_s=float(data.get("eval_runtime_s", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


def _init_cvt_centroids(n_cells: int, dim: int, seed: int = 42) -> np.ndarray:
    """Deterministic Centroidal Voronoi Tessellation via farthest-point + Lloyd iterations."""
    rng = np.random.default_rng(seed)
    samples = rng.uniform(0.0, 1.0, size=(max(n_cells * 16, 256), dim))
    centroids = np.empty((n_cells, dim), dtype=np.float64)
    centroids[0] = samples[0]
    min_d2 = np.sum((samples - centroids[0]) ** 2, axis=1)
    for k in range(1, n_cells):
        nxt = int(np.argmax(min_d2))
        centroids[k] = samples[nxt]
        d2 = np.sum((samples - centroids[k]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    # 5 fast Lloyd passes to equalize Voronoi cell volumes
    for _ in range(5):
        dists = np.sum((samples[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for k in range(n_cells):
            pts = samples[labels == k]
            if pts.shape[0] > 0:
                centroids[k] = pts.mean(axis=0)
    return centroids


class CVTMapElitesArchive:
    """Fixed-cell CVT-MAP-Elites archive with exact AST deduplication & Shinka parent sampling."""

    def __init__(self, *, n_cells: int = 64, bd_dim: int = 4, seed: int = 42) -> None:
        self.n_cells = int(n_cells)
        self.bd_dim = int(bd_dim)
        self.seed = int(seed)
        self.centroids: np.ndarray = _init_cvt_centroids(self.n_cells, self.bd_dim, seed=seed)
        self.cells: dict[int, CVTArchiveEntry] = {}
        self.seen_ast_hashes: set[str] = set()

    def _normalize_bd(self, descriptor: Sequence[float]) -> np.ndarray:
        raw = np.asarray(list(descriptor), dtype=np.float64)
        if raw.size < self.bd_dim:
            raw = np.pad(raw, (0, self.bd_dim - raw.size), mode="constant")
        elif raw.size > self.bd_dim:
            raw = raw[: self.bd_dim]
        # Squash unbounded descriptors smoothly into (0, 1)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))

    def cell_index(self, descriptor: Sequence[float]) -> int:
        vec = self._normalize_bd(descriptor)
        d2 = np.sum((self.centroids - vec[None, :]) ** 2, axis=1)
        return int(np.argmin(d2))

    def add(self, entry: CVTArchiveEntry, *, dedup_ast: bool = True) -> tuple[bool, int]:
        """Insert ``entry`` if its CVT cell is empty or ``entry.fitness`` beats the incumbent."""
        if dedup_ast and entry.ast_hash and entry.ast_hash in self.seen_ast_hashes:
            return False, self.cell_index(entry.descriptor)
        c_idx = self.cell_index(entry.descriptor)
        incumbent = self.cells.get(c_idx)
        if incumbent is None or entry.fitness > incumbent.fitness + 1e-12:
            self.cells[c_idx] = entry
            if entry.ast_hash:
                self.seen_ast_hashes.add(entry.ast_hash)
            return True, c_idx
        return False, c_idx

    def active_entries(self, *, exclude_quarantined: bool = True) -> list[CVTArchiveEntry]:
        items = list(self.cells.values())
        if exclude_quarantined:
            items = [e for e in items if not e.quarantined]
        return items

    def sample_parent(self, *, seed: int | None = None, lam: float = 6.0) -> CVTArchiveEntry | None:
        pool = self.active_entries(exclude_quarantined=True)
        if not pool:
            pool = list(self.cells.values())
        if not pool:
            return None
        dicts = [e.to_dict() for e in pool]
        chosen = sample_parent_shinka(dicts, lam=lam, seed=seed, score_key="fitness")
        cid = str(chosen["candidate_id"])
        for entry in pool:
            if entry.candidate_id == cid:
                entry.offspring_count += 1
                return entry
        return pool[0]

    def sample_alignment_parent(
        self,
        *,
        seed: int | None = None,
        top_k: int = 6,
    ) -> CVTArchiveEntry | None:
        """Sample a parent via TAPE truncated rank-based weighting on ``teacher_alignment``."""
        pool = self.active_entries(exclude_quarantined=True)
        if not pool:
            pool = list(self.cells.values())
        if not pool:
            return None
        aligns = [float(e.teacher_alignment) for e in pool]
        scores = [float(e.fitness) for e in pool] if max(aligns) <= 1e-12 else aligns
        rng = np.random.default_rng(seed)
        idx = sample_truncated_rank_index(scores, top_k=top_k, rng=rng)
        chosen = pool[idx]
        chosen.offspring_count += 1
        return chosen

    def pareto_frontier(
        self,
        *,
        max_keep: int = 12,
        exclude_quarantined: bool = True,
        objective_slack: float = 0.25,
    ) -> list[CVTArchiveEntry]:
        """Return Pareto-retained entries over ``(-fitness, -teacher_alignment, eval_runtime_s)``."""
        pool = self.active_entries(exclude_quarantined=exclude_quarantined)
        if not pool:
            return []
        keep_idx = select_pareto_indices(
            [e.fitness for e in pool],
            [e.teacher_alignment for e in pool],
            [e.eval_runtime_s for e in pool],
            max_keep=max_keep,
            objective_slack=objective_slack,
        )
        return [pool[i] for i in keep_idx]

    def top_entries(self, k: int = 3, *, exclude_quarantined: bool = True) -> list[CVTArchiveEntry]:
        pool = self.active_entries(exclude_quarantined=exclude_quarantined)
        return sorted(pool, key=lambda e: -e.fitness)[:k]

    @property
    def coverage(self) -> float:
        return float(len(self.cells)) / float(max(1, self.n_cells))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cells": self.n_cells,
            "bd_dim": self.bd_dim,
            "seed": self.seed,
            "cells": {str(k): v.to_dict() for k, v in self.cells.items()},
            "seen_ast_hashes": sorted(self.seen_ast_hashes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CVTMapElitesArchive:
        arch = cls(
            n_cells=int(data.get("n_cells", 64)),
            bd_dim=int(data.get("bd_dim", 4)),
            seed=int(data.get("seed", 42)),
        )
        for k_str, rec in (data.get("cells") or {}).items():
            arch.cells[int(k_str)] = CVTArchiveEntry.from_dict(rec)
        arch.seen_ast_hashes = {str(h) for h in (data.get("seen_ast_hashes") or ())}
        return arch


class MultiIslandCVTArchive:
    """Multi-island CVT-MAP-Elites archive with periodic ring+best migration and stratified export.

    Separates distinct structural search niches (algebraic quotients, gadget grammars,
    solver/objective co-evolution, PatternBoost-distilled hybrids) so no single early basin
    crowds out orthogonal mathematical families, while migrating top elites across islands
    every ``migration_interval`` additions/generations.
    """

    def __init__(
        self,
        *,
        island_names: Sequence[str] = DEFAULT_ISLAND_ROLES,
        n_cells_per_island: int = 32,
        bd_dim: int = 4,
        migration_interval: int = 8,
        seed: int = 42,
    ) -> None:
        names = tuple(dict.fromkeys(str(x) for x in island_names if str(x).strip()))
        if not names:
            names = DEFAULT_ISLAND_ROLES
        self.island_names: tuple[str, ...] = names
        self.n_cells_per_island = int(n_cells_per_island)
        self.bd_dim = int(bd_dim)
        self.migration_interval = max(1, int(migration_interval))
        self.seed = int(seed)
        self.islands: dict[str, CVTMapElitesArchive] = {
            name: CVTMapElitesArchive(
                n_cells=self.n_cells_per_island,
                bd_dim=self.bd_dim,
                seed=self.seed + idx * 1009,
            )
            for idx, name in enumerate(self.island_names)
        }
        self.global_seen_ast_hashes: set[str] = set()
        self.migrations_performed: int = 0
        self.total_adds: int = 0

    def _resolve_island(self, island: str | None) -> str:
        if island and island in self.islands:
            return island
        return self.island_names[0]

    def add(
        self,
        entry: CVTArchiveEntry,
        *,
        island: str | None = None,
        dedup_ast: bool = True,
        global_dedup_ast: bool = False,
    ) -> tuple[bool, str, int]:
        """Insert ``entry`` into the chosen island (defaults to ``entry.island``)."""
        target = self._resolve_island(island or entry.island)
        entry.island = target
        if global_dedup_ast and entry.ast_hash and entry.ast_hash in self.global_seen_ast_hashes:
            cell = self.islands[target].cell_index(entry.descriptor)
            return False, target, cell
        accepted, cell = self.islands[target].add(entry, dedup_ast=dedup_ast)
        self.total_adds += 1
        if accepted and entry.ast_hash:
            self.global_seen_ast_hashes.add(entry.ast_hash)
        return accepted, target, cell

    def migrate(self, *, top_k: int = 2) -> int:
        """Migrate top non-quarantined elites along the island ring + global champion broadcast."""
        if len(self.island_names) < 2:
            return 0
        moved = 0
        k = max(1, int(top_k))
        snapshots: dict[str, list[CVTArchiveEntry]] = {
            name: self.islands[name].top_entries(k=k, exclude_quarantined=True)
            for name in self.island_names
        }
        n_isl = len(self.island_names)
        for idx, src_name in enumerate(self.island_names):
            dst_name = self.island_names[(idx + 1) % n_isl]
            dst_arch = self.islands[dst_name]
            for elite in snapshots[src_name]:
                clone = CVTArchiveEntry(
                    candidate_id=f"{elite.candidate_id}__mig_{dst_name}",
                    ast_hash=elite.ast_hash,
                    fitness=elite.fitness,
                    descriptor=elite.descriptor,
                    source_code=elite.source_code,
                    offspring_count=0,
                    island=dst_name,
                    quarantined=elite.quarantined,
                    teacher_alignment=elite.teacher_alignment,
                    eval_runtime_s=elite.eval_runtime_s,
                    metadata={**elite.metadata, "migrated_from": src_name},
                )
                # Allow cross-island migration even if AST exists in another island,
                # while still preventing identical clones in the destination island.
                ok, _ = dst_arch.add(clone, dedup_ast=True)
                if ok:
                    moved += 1
        self.migrations_performed += 1
        return moved

    def sample_parent(
        self,
        *,
        island: str | None = None,
        seed: int | None = None,
        lam: float = 6.0,
    ) -> CVTArchiveEntry | None:
        """Sample a parent from a specific island or across all populated islands."""
        if island is not None:
            resolved = self._resolve_island(island)
            picked = self.islands[resolved].sample_parent(seed=seed, lam=lam)
            if picked is not None:
                return picked
        # Fallback / cross-island ShinkaEvolve sampling across all islands
        pool: list[CVTArchiveEntry] = []
        for arch in self.islands.values():
            pool.extend(arch.active_entries(exclude_quarantined=True))
        if not pool:
            for arch in self.islands.values():
                pool.extend(arch.cells.values())
        if not pool:
            return None
        dicts = [e.to_dict() for e in pool]
        chosen = sample_parent_shinka(dicts, lam=lam, seed=seed, score_key="fitness")
        cid = str(chosen["candidate_id"])
        for entry in pool:
            if entry.candidate_id == cid:
                entry.offspring_count += 1
                return entry
        return pool[0]

    def sample_alignment_parent(
        self,
        *,
        island: str | None = None,
        seed: int | None = None,
        top_k: int = 6,
        exclude_ast_hash: str = "",
    ) -> CVTArchiveEntry | None:
        """Sample an alignment-ranked parent (TAPE dual-pool fusion) across islands."""
        pool: list[CVTArchiveEntry] = []
        if island is not None:
            resolved = self._resolve_island(island)
            pool.extend(self.islands[resolved].active_entries(exclude_quarantined=True))
        if not pool or (
            exclude_ast_hash and all(e.ast_hash == exclude_ast_hash for e in pool)
        ):
            pool = []
            for arch in self.islands.values():
                pool.extend(arch.active_entries(exclude_quarantined=True))
        if not pool:
            for arch in self.islands.values():
                pool.extend(arch.cells.values())
        if not pool:
            return None
        if exclude_ast_hash:
            distinct = [e for e in pool if e.ast_hash != exclude_ast_hash]
            if distinct:
                pool = distinct
        aligns = [float(e.teacher_alignment) for e in pool]
        scores = aligns if max(aligns) > 1e-12 else [float(e.fitness) for e in pool]
        rng = np.random.default_rng(seed)
        idx = sample_truncated_rank_index(scores, top_k=top_k, rng=rng)
        chosen = pool[idx]
        chosen.offspring_count += 1
        return chosen

    def pareto_frontier(
        self,
        *,
        max_keep: int = 12,
        exclude_quarantined: bool = True,
        objective_slack: float = 0.25,
    ) -> list[CVTArchiveEntry]:
        """Return deduplicated Pareto frontier over ``(-fitness, -teacher_alignment, eval_runtime_s)``."""
        by_hash: dict[str, CVTArchiveEntry] = {}
        for arch in self.islands.values():
            for entry in arch.active_entries(exclude_quarantined=exclude_quarantined):
                key = entry.ast_hash or entry.candidate_id
                prev = by_hash.get(key)
                if prev is None or entry.fitness > prev.fitness:
                    by_hash[key] = entry
        pool = list(by_hash.values())
        if not pool:
            return []
        keep_idx = select_pareto_indices(
            [e.fitness for e in pool],
            [e.teacher_alignment for e in pool],
            [e.eval_runtime_s for e in pool],
            max_keep=max_keep,
            objective_slack=objective_slack,
        )
        return [pool[i] for i in keep_idx]

    def export_stratified_elites(
        self,
        *,
        max_items: int = 64,
        temperature: float = 0.5,
    ) -> list[tuple[CVTArchiveEntry, float]]:
        """Export deduplicated, niche-balanced elites with Boltzmann / sqrt(island_niche) weights."""
        by_hash: dict[str, tuple[CVTArchiveEntry, str]] = {}
        for name, arch in self.islands.items():
            for entry in arch.active_entries(exclude_quarantined=True):
                key = entry.ast_hash or entry.candidate_id
                prev = by_hash.get(key)
                if prev is None or entry.fitness > prev[0].fitness:
                    by_hash[key] = (entry, name)
        if not by_hash:
            return []
        ranked = sorted(by_hash.values(), key=lambda pair: -pair[0].fitness)[: max(1, int(max_items))]
        island_counts: dict[str, int] = {}
        for _, name in ranked:
            island_counts[name] = island_counts.get(name, 0) + 1
        max_fit = max(e.fitness for e, _ in ranked)
        tau = max(1e-3, float(temperature))
        raw_w: list[float] = []
        for entry, name in ranked:
            boltz = math.exp(max(-40.0, (entry.fitness - max_fit) / tau))
            niche_inv = 1.0 / math.sqrt(float(max(1, island_counts[name])))
            raw_w.append(max(1e-12, boltz * niche_inv))
        tot = sum(raw_w)
        return [(entry, w / tot) for (entry, _), w in zip(ranked, raw_w, strict=True)]

    def top_entries(self, k: int = 5, *, exclude_quarantined: bool = True) -> list[CVTArchiveEntry]:
        pool: list[CVTArchiveEntry] = []
        for arch in self.islands.values():
            pool.extend(arch.active_entries(exclude_quarantined=exclude_quarantined))
        pool.sort(key=lambda e: -e.fitness)
        return pool[:k]

    @property
    def coverage(self) -> float:
        occupied = sum(len(arch.cells) for arch in self.islands.values())
        capacity = sum(arch.n_cells for arch in self.islands.values())
        return float(occupied) / float(max(1, capacity))

    def island_stats(self) -> dict[str, dict[str, float | int]]:
        stats: dict[str, dict[str, float | int]] = {}
        for name, arch in self.islands.items():
            active = arch.active_entries(exclude_quarantined=True)
            best_f = max((e.fitness for e in active), default=-math.inf)
            stats[name] = {
                "occupied": len(arch.cells),
                "capacity": arch.n_cells,
                "coverage": round(arch.coverage, 4),
                "best_fitness": round(best_f, 6) if math.isfinite(best_f) else -999.0,
            }
        return stats

    def to_dict(self) -> dict[str, Any]:
        return {
            "island_names": list(self.island_names),
            "n_cells_per_island": self.n_cells_per_island,
            "bd_dim": self.bd_dim,
            "migration_interval": self.migration_interval,
            "seed": self.seed,
            "migrations_performed": self.migrations_performed,
            "total_adds": self.total_adds,
            "islands": {name: arch.to_dict() for name, arch in self.islands.items()},
            "global_seen_ast_hashes": sorted(self.global_seen_ast_hashes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MultiIslandCVTArchive:
        arch = cls(
            island_names=tuple(data.get("island_names") or DEFAULT_ISLAND_ROLES),
            n_cells_per_island=int(data.get("n_cells_per_island", 32)),
            bd_dim=int(data.get("bd_dim", 4)),
            migration_interval=int(data.get("migration_interval", 8)),
            seed=int(data.get("seed", 42)),
        )
        arch.migrations_performed = int(data.get("migrations_performed", 0))
        arch.total_adds = int(data.get("total_adds", 0))
        arch.global_seen_ast_hashes = {str(h) for h in (data.get("global_seen_ast_hashes") or ())}
        raw_isl = data.get("islands") or {}
        for name, rec in raw_isl.items():
            arch.islands[str(name)] = CVTMapElitesArchive.from_dict(rec)
        return arch


# ---------------------------------------------------------------------------
# Surgical Tight-Basin Quarantine + Mandatory 1-Shot Adversarial Escape
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EscapeReport:
    """Outcome of 1-shot adversarial perturbation escape from a tight zero basin."""

    escaped: bool
    best_witness: ExactWitness | None
    best_exact: ExactCheckResult | None
    min_1flip_margin: float
    tried_moves: int
    escape_move_kind: str = ""


def _graph_edge_flips(
    adj: np.ndarray,
    n_flips: int,
    rng: np.random.Generator,
) -> np.ndarray:
    a = adj.copy()
    n = int(a.shape[0])
    if n < 2:
        return a
    for _ in range(n_flips):
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n - 1))
        if v >= u:
            v += 1
        val = 1 - int(a[u, v])
        a[u, v] = val
        a[v, u] = val
    return a


def _graph_pendant_attach(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = int(adj.shape[0])
    out = np.zeros((n + 1, n + 1), dtype=adj.dtype)
    out[:n, :n] = adj
    u = int(rng.integers(0, n))
    out[u, n] = 1
    out[n, u] = 1
    return out


def _graph_edge_subdivide(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    n = int(adj.shape[0])
    us, vs = np.nonzero(np.triu(adj, k=1))
    if us.size == 0:
        return None
    pick = int(rng.integers(0, us.size))
    u, v = int(us[pick]), int(vs[pick])
    out = np.zeros((n + 1, n + 1), dtype=adj.dtype)
    out[:n, :n] = adj
    out[u, v] = 0
    out[v, u] = 0
    out[u, n] = out[n, u] = 1
    out[v, n] = out[n, v] = 1
    return out


def adversarial_perturbation_escape(
    spec: ConjectureSpec,
    witness: ExactWitness,
    *,
    rng: np.random.Generator | None = None,
    max_1flip_checks: int = 32,
) -> EscapeReport:
    """Run mandatory 1-shot adversarial escape before quarantining any exact-tight witness.

    Tries 1-edge flips (checking local discrete neighborhood >= 0), 2-3 edge flips,
    pendant attachments, edge subdivisions, or continuous rank-1 symmetry breaks.
    """
    gen = np.random.default_rng(1337) if rng is None else rng
    min_1flip = math.inf
    best_w: ExactWitness | None = None
    best_res: ExactCheckResult | None = None
    best_move = ""
    tried = 0

    def _eval(cand: ExactWitness, move_name: str, is_1flip: bool = False) -> None:
        nonlocal min_1flip, best_w, best_res, best_move, tried
        tried += 1
        res = spec.check_exact(cand)
        if not res.is_valid_in_X:
            return
        if is_1flip and res.margin_hi < min_1flip:
            min_1flip = float(res.margin_hi)
        if best_res is None or res.margin_hi < best_res.margin_hi:
            best_res = res
            best_w = cand
            best_move = move_name

    if witness.kind == "graph_adj" and isinstance(witness.data, np.ndarray) and witness.data.ndim == 2:
        adj = np.asarray(witness.data, dtype=np.uint8)
        n = int(adj.shape[0])
        # Systematic / sampled 1-flip neighborhood verification
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(pairs) > max_1flip_checks:
            idxs = gen.choice(len(pairs), size=max_1flip_checks, replace=False)
            probe_pairs = [pairs[int(k)] for k in idxs]
        else:
            probe_pairs = pairs
        for u, v in probe_pairs:
            a1 = adj.copy()
            val = 1 - int(a1[u, v])
            a1[u, v] = a1[v, u] = val
            _eval(
                ExactWitness(kind="graph_adj", n=n, data=a1, metadata={"escape_from": witness.metadata.get("family_id", "")}),
                "1_edge_flip",
                is_1flip=True,
            )
            if best_res is not None and best_res.is_counterexample:
                return EscapeReport(True, best_w, best_res, min_1flip, tried, best_move)

        # 2-flip and 3-flip perturbations
        for k_flips in (2, 3):
            for _ in range(6):
                ak = _graph_edge_flips(adj, k_flips, gen)
                _eval(ExactWitness(kind="graph_adj", n=n, data=ak), f"{k_flips}_edge_flip")
                if best_res is not None and best_res.is_counterexample:
                    return EscapeReport(True, best_w, best_res, min_1flip, tried, best_move)

        # Pendant attach & edge subdivide
        for _ in range(4):
            ap = _graph_pendant_attach(adj, gen)
            _eval(ExactWitness(kind="graph_adj", n=int(ap.shape[0]), data=ap), "pendant_attach")
            if best_res is not None and best_res.is_counterexample:
                return EscapeReport(True, best_w, best_res, min_1flip, tried, best_move)
            asub = _graph_edge_subdivide(adj, gen)
            if asub is not None:
                _eval(ExactWitness(kind="graph_adj", n=int(asub.shape[0]), data=asub), "edge_subdivide")
                if best_res is not None and best_res.is_counterexample:
                    return EscapeReport(True, best_w, best_res, min_1flip, tried, best_move)

    elif isinstance(witness.data, np.ndarray):
        arr = np.asarray(witness.data)
        for scale in (1e-3, 1e-2, 5e-2):
            for _ in range(6):
                if np.iscomplexobj(arr):
                    v = gen.standard_normal(arr.shape) + 1j * gen.standard_normal(arr.shape)
                    pert = arr + scale * v
                    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                        pert = 0.5 * (pert + pert.conj().T)
                else:
                    pert = arr.astype(np.float64) + scale * gen.standard_normal(arr.shape)
                    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                        pert = 0.5 * (pert + pert.T)
                _eval(
                    ExactWitness(kind=witness.kind, n=witness.n, data=pert),
                    f"rank1_sym_break_{scale}",
                    is_1flip=(scale == 1e-3),
                )
                if best_res is not None and best_res.is_counterexample:
                    return EscapeReport(True, best_w, best_res, min_1flip, tried, best_move)

    escaped = bool(best_res is not None and best_res.is_counterexample)
    if not math.isfinite(min_1flip):
        min_1flip = 0.0
    return EscapeReport(
        escaped=escaped,
        best_witness=best_w,
        best_exact=best_res,
        min_1flip_margin=min_1flip,
        tried_moves=tried,
        escape_move_kind=best_move,
    )


@dataclass(slots=True)
class TightBasinQuarantine:
    """Surgical tight-basin quarantine satisfying the 3-condition red-team contract.

    A witness lineage is quarantined ONLY when ALL 3 conditions hold:
      1. ``|f_exact| <= 1e-9`` (exact equality hit),
      2. Local 1-flip neighborhood verified ``>= 0`` after mandatory 1-shot escape,
      3. Observed across ``>= 3`` distinct sizes ``N`` OR matches ``known_tight_families``.
    """

    known_tight_families: frozenset[str] = frozenset()
    lineage_tight_sizes: dict[str, set[int]] = field(default_factory=dict)
    quarantined_lineages: dict[str, dict[str, Any]] = field(default_factory=dict)

    def is_quarantined(self, lineage_id: str) -> bool:
        return lineage_id in self.quarantined_lineages

    def evaluate_and_maybe_quarantine(
        self,
        spec: ConjectureSpec,
        witness: ExactWitness,
        exact_res: ExactCheckResult,
        *,
        lineage_id: str,
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, EscapeReport | None]:
        """Return ``(quarantined, escape_report)``; always tries adversarial escape first!"""
        if not exact_res.is_exact_tight:
            return False, None

        escape = adversarial_perturbation_escape(spec, witness, rng=rng)
        if escape.escaped:
            # Near-tight basin actually hid a genuine counterexample — DO NOT quarantine!
            return False, escape

        local_nonneg = escape.min_1flip_margin >= -1e-9
        sizes_seen = self.lineage_tight_sizes.setdefault(lineage_id, set())
        sizes_seen.add(int(witness.n))

        fam_id = str(witness.metadata.get("family_id") or "").lower()
        tight_tags = {str(t).lower() for t in (witness.metadata.get("tight_tags") or ())}
        matches_known = any(
            kf.lower() in fam_id or kf.lower() in tight_tags or kf.lower() in lineage_id.lower()
            for kf in self.known_tight_families
        )
        repeats_3_sizes = len(sizes_seen) >= 3

        if local_nonneg and (matches_known or repeats_3_sizes):
            self.quarantined_lineages[lineage_id] = {
                "sizes_seen": sorted(sizes_seen),
                "matches_known_tight_family": matches_known,
                "min_1flip_margin": round(float(escape.min_1flip_margin), 9),
                "tried_escape_moves": escape.tried_moves,
            }
            return True, escape

        return False, escape
