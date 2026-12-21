"""AST-sandboxed co-evolution of solver/objective micro-programs ``S(theta)``.

Instead of hardcoding a single relaxed loss, concave penalty schedule, or projection loop
in ``gpu_solver.py``, this module lets AlphaEvolve / BiLevelSynthesizer mutate compact
15-50 line solver-objective programs ``modify_objective(base_loss, x_batch, step_frac, params, aux)``
that modulate:
  - Spectral-frustration & triangle/4-cycle regularizers,
  - Eigenvalue-coalescence repulsion to escape non-smooth spectral ridges,
  - Bilevel adversarial witness objectives (product-state / Rayleigh / FW inner step),
  - Ky Fan rank-tail compression & projection schedules (Dykstra vs Douglas-Rachford),
  - Homotopy concave-binary & learning-rate schedules,
  - Discrete graph SA/Tabu auxiliary potential shaping.

CRITICAL ANTI-GOODHART LAW (IMMUTABLE ORACLE):
  Evolved ``S(theta)`` ONLY steers the inner search trajectory. Candidate witness ranking,
  counterexample certification, and MAP-Elites fitness are ALWAYS graded exclusively by
  the immutable exact verifier ``spec.check_exact(witness)`` — NEVER by ``S``'s scalar loss.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ce_engine.evolve.ast_sandbox import (
    EVOLVE_END_MARKER,
    EVOLVE_START_MARKER,
    SandboxReport,
    load_generator_callable,
    validate_generator_source,
)

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_SOLVER_LOC = 90
MAX_SOLVER_AST_NODES = 600


@dataclass(slots=True)
class SolverScheduleHints:
    """Bounded numeric/mode schedule hints emitted by an evolved ``S(theta)`` program."""

    concave_lam: float | None = None
    lr_scale: float = 1.0
    proj_mode: str = "dykstra"  # "dykstra" | "douglas_rachford" | "sinkhorn"
    dykstra_iters: int | None = None
    restart_noise: float = 0.0
    bilevel_inner_steps: int = 0

    @classmethod
    def from_raw(cls, raw: Any) -> SolverScheduleHints:
        if not isinstance(raw, dict):
            return cls()
        lam_raw = raw.get("concave_lam")
        lam: float | None = None
        if lam_raw is not None:
            try:
                v = float(lam_raw)
                if math.isfinite(v):
                    lam = max(0.0, min(2.0, v))
            except (TypeError, ValueError):
                lam = None
        lr_scale = 1.0
        if "lr_scale" in raw:
            try:
                v = float(raw["lr_scale"])
                if math.isfinite(v):
                    lr_scale = max(0.1, min(4.0, v))
            except (TypeError, ValueError):
                lr_scale = 1.0
        mode = str(raw.get("proj_mode", "dykstra")).strip().lower()
        if mode not in {"dykstra", "douglas_rachford", "sinkhorn"}:
            mode = "dykstra"
        dyk_iters: int | None = None
        if raw.get("dykstra_iters") is not None:
            try:
                dyk_iters = max(2, min(64, int(raw["dykstra_iters"])))
            except (TypeError, ValueError):
                dyk_iters = None
        noise = 0.0
        if "restart_noise" in raw:
            try:
                v = float(raw["restart_noise"])
                if math.isfinite(v):
                    noise = max(0.0, min(0.5, v))
            except (TypeError, ValueError):
                noise = 0.0
        bilevel = 0
        if "bilevel_inner_steps" in raw:
            try:
                bilevel = max(0, min(12, int(raw["bilevel_inner_steps"])))
            except (TypeError, ValueError):
                bilevel = 0
        return cls(
            concave_lam=lam,
            lr_scale=lr_scale,
            proj_mode=mode,
            dykstra_iters=dyk_iters,
            restart_noise=noise,
            bilevel_inner_steps=bilevel,
        )


@dataclass(slots=True)
class SolverStrategy:
    """Validated, sandbox-loaded solver/objective modifier ``S(theta)``."""

    strategy_id: str
    ast_hash: str
    source_code: str
    params: tuple[float, ...] = (0.15, 0.05, 0.50)
    domain_tags: tuple[str, ...] = ("all",)
    _fn: Callable[..., Any] | None = field(default=None, repr=False)

    def ensure_loaded(self) -> Callable[..., Any]:
        if self._fn is None:
            fn, _ = load_generator_callable(self.source_code, entry_name="modify_objective")
            self._fn = fn
        return self._fn

    def apply_torch(
        self,
        base_loss: torch.Tensor,
        x_batch: torch.Tensor,
        *,
        step_frac: float,
        aux: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, SolverScheduleHints]:
        """Safely apply ``S(theta)`` to a GPU/CPU differentiable loss vector.

        Never allows NaN/Inf, shape corruption, or non-finite explosions to derail training:
        falls back cleanly to ``base_loss`` on any numerical fault.
        """
        fn = self.ensure_loaded()
        aux_in = dict(aux) if aux is not None else {}
        try:
            out = fn(base_loss, x_batch, float(step_frac), self.params, aux_in)
        except Exception:
            return base_loss, SolverScheduleHints()

        if isinstance(out, tuple) and len(out) == 2:
            mod_loss, raw_hints = out
            hints = SolverScheduleHints.from_raw(raw_hints)
        else:
            mod_loss, hints = out, SolverScheduleHints()

        if not isinstance(mod_loss, torch.Tensor):
            return base_loss, hints
        if mod_loss.ndim == 0 and base_loss.ndim == 1:
            mod_loss = mod_loss.expand_as(base_loss)
        if mod_loss.shape != base_loss.shape:
            return base_loss, hints
        if not bool(torch.isfinite(mod_loss).all().item()):
            return base_loss, hints
        # Anti-explosion clamp on the added delta (preserves gradients while preventing overflow)
        delta = torch.clamp(mod_loss - base_loss, min=-50.0, max=50.0)
        return base_loss + delta, hints

    def shape_discrete_score(
        self,
        exact_or_fast_score: float,
        adj: np.ndarray,
        *,
        step_frac: float,
        flags: dict[str, bool] | None = None,
    ) -> float:
        """Optional shaped auxiliary score for discrete SA/Tabu guidance ONLY.

        Note: acceptance of the best incumbent witness MUST still be checked strictly
        against the unshaped immutable oracle ``exact_or_fast_score``!
        """
        if not math.isfinite(exact_or_fast_score):
            return exact_or_fast_score
        p0 = float(self.params[0]) if len(self.params) > 0 else 0.0
        p1 = float(self.params[1]) if len(self.params) > 1 else 0.0
        p2 = float(self.params[2]) if len(self.params) > 2 else 0.5
        decay = max(0.0, 1.0 - float(step_frac))
        if decay <= 1e-6 or adj.ndim != 2 or adj.shape[0] < 3:
            return exact_or_fast_score
        a = adj.astype(np.float64, copy=False)
        n = float(a.shape[0])
        degs = a.sum(axis=1)
        deg_var = float(np.var(degs)) / max(1.0, n * n)
        bonus = 0.0
        fl = flags or {}
        if "spectral_frustration" in self.strategy_id or "triangle" in self.strategy_id:
            # Penalize unwanted triangles or modulate degree heterogeneity during early SA
            if fl.get("is_triangle_free"):
                tri = float(np.trace(a @ a @ a)) / max(1.0, 6.0 * n)
                bonus += abs(p0) * tri * decay
            else:
                bonus -= 0.05 * p0 * deg_var * decay
        elif "degree_motif" in self.strategy_id or "homotopy" in self.strategy_id:
            # Encourage exploratory degree heterogeneity early, annealing to 0 as step_frac -> 1
            bonus -= 0.08 * (p0 - 0.3) * deg_var * decay
            # Mild assortativity/disassortativity tilt controlled by p1
            edge_sum = max(1.0, float(degs.sum()))
            quad = float(degs @ (a @ degs)) / (edge_sum * max(1.0, n))
            bonus += 0.04 * (p1 - 0.1) * quad * decay
        else:
            bonus += 0.02 * (p2 - 0.5) * deg_var * decay
        shaped = exact_or_fast_score + max(-0.25, min(0.25, bonus))
        return shaped if math.isfinite(shaped) else exact_or_fast_score


def validate_solver_source(
    source: str,
    *,
    max_loc: int = MAX_SOLVER_LOC,
    max_ast_nodes: int = MAX_SOLVER_AST_NODES,
) -> SandboxReport:
    """Validate an evolved solver/objective micro-program ``S(theta)`` in the strict AST sandbox."""
    rep = validate_generator_source(
        source,
        max_loc=max_loc,
        max_ast_nodes=max_ast_nodes,
        max_size_branches=2,
        max_literal_numeric_len=24,
    )
    if not rep.ok:
        return rep
    if "def modify_objective" not in source:
        return SandboxReport(
            ok=False,
            ast_nodes=rep.ast_nodes,
            loc=rep.loc,
            ast_hash=rep.ast_hash,
            size_branch_count=rep.size_branch_count,
            max_literal_numeric_len=rep.max_literal_numeric_len,
            violations=(*rep.violations, "Missing required entrypoint `def modify_objective(...)`"),
        )
    return rep


def load_solver_strategy(
    strategy_id: str,
    source_code: str,
    *,
    params: tuple[float, ...] = (0.15, 0.05, 0.50),
    domain_tags: tuple[str, ...] = ("all",),
) -> SolverStrategy:
    """Validate and instantiate a :class:`SolverStrategy` from Python source."""
    rep = validate_solver_source(source_code)
    if not rep.ok:
        raise ValueError(f"SolverStrategy {strategy_id!r} failed AST validation: {rep.violations}")
    fn, _ = load_generator_callable(source_code, entry_name="modify_objective")
    return SolverStrategy(
        strategy_id=strategy_id,
        ast_hash=rep.ast_hash,
        source_code=source_code,
        params=tuple(float(p) for p in params),
        domain_tags=tuple(domain_tags),
        _fn=fn,
    )


# ---------------------------------------------------------------------------
# Seed Library of Compact Co-Evolvable Solver/Objective Micro-Programs S(theta)
# ---------------------------------------------------------------------------

_SEED_SOLVER_SOURCES: tuple[tuple[str, str, tuple[float, ...], tuple[str, ...]], ...] = (
    (
        "spectral_frustration_regularizer",
        f"""{EVOLVE_START_MARKER}
import math
import torch

def modify_objective(base_loss, x_batch, step_frac, params, aux):
    # Spectral frustration + cubic triangle/energy shaping + cosine concave ramp
    w_tri = max(0.0, min(0.5, abs(float(params[0]))))
    w_deg = max(-0.2, min(0.2, float(params[1])))
    ramp_pow = max(0.5, min(3.0, 0.5 + abs(float(params[2])) * 2.5))
    decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, step_frac))))
    reg = torch.zeros_like(base_loss)
    if x_batch.ndim == 3 and x_batch.shape[-1] == x_batch.shape[-2] and not x_batch.is_complex():
        n = float(max(1, x_batch.shape[-1]))
        a2 = torch.bmm(x_batch, x_batch)
        tri = torch.diagonal(torch.bmm(a2, x_batch), dim1=-2, dim2=-1).sum(dim=-1) / (6.0 * n * n)
        degs = x_batch.sum(dim=-1) / n
        deg_var = degs.var(dim=-1, unbiased=False)
        sign_tri = 1.0 if aux.get("is_triangle_free", False) else -0.25
        reg = decay * (sign_tri * w_tri * tri + w_deg * deg_var)
    lam = 0.08 * (max(0.0, step_frac - 0.25) / 0.75) ** ramp_pow if step_frac > 0.25 else 0.0
    return base_loss + reg, {{"concave_lam": lam, "lr_scale": 1.0 + 0.3 * decay, "proj_mode": "dykstra"}}
{EVOLVE_END_MARKER}
""",
        (0.18, -0.06, 0.55),
        ("graph", "digraph"),
    ),
    (
        "eigen_coalescence_repulsion",
        f"""{EVOLVE_START_MARKER}
import torch

def modify_objective(base_loss, x_batch, step_frac, params, aux):
    # Repels near-degenerate top eigenvalues to smooth non-differentiable spectral ridges
    w_rep = max(0.0, min(0.25, abs(float(params[0]))))
    eps = max(1e-3, min(0.2, abs(float(params[1])) + 0.02))
    decay = max(0.0, 1.0 - step_frac)
    reg = torch.zeros_like(base_loss)
    if x_batch.ndim == 3 and x_batch.shape[-1] == x_batch.shape[-2] and x_batch.shape[-1] <= 64:
        sym = 0.5 * (x_batch + x_batch.conj().transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(sym).real
        if eigs.shape[-1] >= 3:
            gaps = (eigs[:, -3:] - eigs[:, -4:-1]).clamp_min(1e-4) if eigs.shape[-1] >= 4 else (eigs[:, 1:] - eigs[:, :-1]).clamp_min(1e-4)
            rep = (1.0 / (gaps * gaps + eps)).mean(dim=-1)
            reg = decay * w_rep * 0.01 * rep
    lam = 0.06 * (step_frac * step_frac)
    return base_loss + reg, {{"concave_lam": lam, "lr_scale": 0.9 + 0.4 * decay, "proj_mode": "dykstra"}}
{EVOLVE_END_MARKER}
""",
        (0.12, 0.05, 0.40),
        ("graph", "matrix_psd", "matrix_normal", "all"),
    ),
    (
        "bilevel_witness_adversarial",
        f"""{EVOLVE_START_MARKER}
import torch

def modify_objective(base_loss, x_batch, step_frac, params, aux):
    # Bilevel adversarial witness term: pushes Hermitian/PSD/Choi states away from low-rank
    # extremal witness atoms (generalizes bare CCNR -> bilevel min-max witness ascent)
    w_adv = max(0.0, min(0.6, abs(float(params[0]))))
    w_rank = max(0.0, min(0.4, abs(float(params[1]))))
    reg = torch.zeros_like(base_loss)
    if x_batch.ndim == 3 and x_batch.shape[-1] == x_batch.shape[-2] and x_batch.shape[-1] <= 81:
        sym = 0.5 * (x_batch + x_batch.conj().transpose(-1, -2))
        eigs, vecs = torch.linalg.eigh(sym)
        eigs_r = eigs.real
        n_dim = eigs_r.shape[-1]
        k_tail = max(1, n_dim // 4)
        # Ky Fan bottom-tail compression drives states onto extremal cone faces
        tail_mass = eigs_r[:, :k_tail].clamp_min(0.0).sum(dim=-1) / max(1.0, float(k_tail))
        # Adversarial witness separation from leading rank-1 eigenvector outer product
        top_v = vecs[:, :, -1].detach()
        atom = torch.einsum("bi,bj->bij", top_v, top_v.conj())
        tr_norm = eigs_r.clamp_min(0.0).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        x_norm = sym / tr_norm.unsqueeze(-1)
        dist2 = ((x_norm - atom).abs() ** 2).sum(dim=(-2, -1)).real
        reg = w_rank * tail_mass - w_adv * 0.25 * dist2
    return base_loss + reg, {{
        "concave_lam": 0.04 * step_frac,
        "lr_scale": 1.0,
        "proj_mode": "douglas_rachford" if step_frac > 0.5 else "dykstra",
        "bilevel_inner_steps": 4,
    }}
{EVOLVE_END_MARKER}
""",
        (0.25, 0.20, 0.50),
        ("quantum_channel", "quantum_state", "matrix_psd", "all"),
    ),
    (
        "homotopy_entropy_annealing",
        f"""{EVOLVE_START_MARKER}
import math
import torch

def modify_objective(base_loss, x_batch, step_frac, params, aux):
    # Entropy-smoothed convex exploration early -> sharp concave boundary snap late
    w_ent = max(0.0, min(0.3, abs(float(params[0]))))
    cutoff = max(0.15, min(0.75, abs(float(params[1]))))
    lam_max = max(0.02, min(0.35, abs(float(params[2]))))
    reg = torch.zeros_like(base_loss)
    if x_batch.ndim == 3 and not x_batch.is_complex():
        p = x_batch.clamp(1e-5, 1.0 - 1e-5)
        ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean(dim=(-2, -1))
        if step_frac < cutoff:
            # Maximize entropy slightly during early exploration to avoid premature snapping
            reg = -w_ent * (1.0 - step_frac / cutoff) * ent
        else:
            # Push toward crisp binary faces in late phase
            reg = w_ent * ((step_frac - cutoff) / max(1e-3, 1.0 - cutoff)) * ent
    lam = 0.0 if step_frac < cutoff else lam_max * ((step_frac - cutoff) / max(1e-3, 1.0 - cutoff)) ** 2
    kick = 0.05 if abs(step_frac - cutoff) < 0.04 else 0.0
    return base_loss + reg, {{
        "concave_lam": lam,
        "lr_scale": 1.25 if step_frac < cutoff else 0.75,
        "proj_mode": "sinkhorn" if step_frac < 0.3 else "dykstra",
        "restart_noise": kick,
    }}
{EVOLVE_END_MARKER}
""",
        (0.08, 0.38, 0.14),
        ("graph", "digraph", "step_graphon", "combinatorial", "all"),
    ),
    (
        "discrete_degree_motif_shaper",
        f"""{EVOLVE_START_MARKER}
import torch

def modify_objective(base_loss, x_batch, step_frac, params, aux):
    # Shapes degree assortativity & 4-cycle frustration to unlock asymmetric extremal graphs
    w_c4 = max(-0.2, min(0.2, float(params[0])))
    w_assort = max(-0.2, min(0.2, float(params[1])))
    decay = max(0.0, 1.0 - step_frac)
    reg = torch.zeros_like(base_loss)
    if x_batch.ndim == 3 and x_batch.shape[-1] == x_batch.shape[-2] and not x_batch.is_complex():
        n = float(max(1, x_batch.shape[-1]))
        a2 = torch.bmm(x_batch, x_batch)
        c4_proxy = (a2 * a2).mean(dim=(-2, -1)) / max(1.0, n)
        degs = x_batch.sum(dim=-1, keepdim=True) / n
        assort = (degs.transpose(-1, -2) @ x_batch @ degs).squeeze(-1).squeeze(-1) / max(1.0, n)
        reg = decay * (w_c4 * c4_proxy + w_assort * assort)
    return base_loss + reg, {{"concave_lam": 0.05 * step_frac * step_frac, "lr_scale": 1.0, "proj_mode": "dykstra"}}
{EVOLVE_END_MARKER}
""",
        (0.05, -0.08, 0.45),
        ("graph", "digraph"),
    ),
)


def get_seed_solver_strategies(domain_type: str = "all") -> list[SolverStrategy]:
    """Return validated seed :class:`SolverStrategy` instances prioritized for ``domain_type``."""
    primary: list[SolverStrategy] = []
    secondary: list[SolverStrategy] = []
    for sid, src, params, tags in _SEED_SOLVER_SOURCES:
        strat = load_solver_strategy(sid, src, params=params, domain_tags=tags)
        if domain_type in tags or "all" in tags:
            primary.append(strat)
        else:
            secondary.append(strat)
    return primary + secondary


def mutate_solver_strategy(
    parent: SolverStrategy,
    rng: np.random.Generator,
    *,
    domain_type: str = "all",
) -> SolverStrategy:
    """Deterministic structural + parameter mutation of a solver strategy ``S(theta)``."""
    mode = int(rng.integers(0, 3))
    pool = get_seed_solver_strategies(domain_type)
    if mode == 0 and len(pool) >= 2:
        # Structural swap / schedule mutation from another solver family
        other = pool[int(rng.integers(0, len(pool)))]
        new_src = other.source_code
        new_params = tuple(
            round(float(p) + float(rng.normal(0.0, 0.08)), 4) for p in other.params
        )
        new_src = _toggle_proj_mode(new_src, rng)
        return load_solver_strategy(
            f"{other.strategy_id}_mut",
            new_src,
            params=new_params,
            domain_tags=other.domain_tags,
        )

    # Parameter + literal constant + schedule mode mutation on parent
    new_params = tuple(
        round(float(p) + float(rng.normal(0.0, 0.07)), 4) for p in parent.params
    )
    new_src = _toggle_proj_mode(parent.source_code, rng) if mode == 1 else parent.source_code

    def _jitter_num(m: re.Match[str]) -> str:
        val = float(m.group(0))
        if val in (0.0, 1.0):
            return m.group(0)
        return f"{val * float(rng.uniform(0.75, 1.30)):.4f}"

    new_src = re.sub(r"\b0\.\d+\b", _jitter_num, new_src, count=2)
    return load_solver_strategy(
        f"{parent.strategy_id}_m{int(rng.integers(100, 999))}",
        new_src,
        params=new_params,
        domain_tags=parent.domain_tags,
    )


def _toggle_proj_mode(source: str, rng: np.random.Generator) -> str:
    modes = ("dykstra", "douglas_rachford", "sinkhorn")
    pick = modes[int(rng.integers(0, len(modes)))]
    for old in modes:
        token = f'"{old}"'
        if token in source:
            return source.replace(token, f'"{pick}"', 1)
    return source


__all__ = [
    "MAX_SOLVER_AST_NODES",
    "MAX_SOLVER_LOC",
    "SolverScheduleHints",
    "SolverStrategy",
    "get_seed_solver_strategies",
    "load_solver_strategy",
    "mutate_solver_strategy",
    "validate_solver_source",
]
