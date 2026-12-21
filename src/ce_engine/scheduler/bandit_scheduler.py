"""Resumable SQLite + atomic JSONL 4-stage 48-hour breach-probability bandit scheduler.

Implements the 4-stage compute allocation architecture:
  - **Stage 0 (Zoo Pre-Flight & Tight-Locus Registration)**: Evaluates canonical
    extremal witnesses from ``ce_engine.spec.zoo``, fires mandatory 1-shot
    adversarial escapes on exact-tight hits, and registers verified equality basins.
  - **Stage 1 (Rapid 5-Size Basin & Scaling Probe + Cold-Archive Demotion)**: Runs
    multi-scale solver probes, fits >=5-point BIC scaling laws, and demotes flat
    non-crossing conjectures (``P_breach < 0.05``, ``v_i <= 1e-4``, ``f_tilde >= -1e-5``).
  - **Stage 2 (Successive Halving)**: Promotes top-K active targets to bi-level
    ``G(N, theta)`` generator evolution + 9800X3D exact lane LNS.
  - **Stage 3 (Discounted UCB/Thompson Breach-Probability Bandit)**: Allocates
    compute slices via::

        U_i(t) = w1 * P_breach(i,t)
               + w2 * max(0, -f_tilde_i*(t)) * I[gap_shrinking]
               + w3 * v_i_nonQ(t)
               + beta * sqrt(ln(1 + T_total) / (1 + T_i))

    with hard per-target cap (360 min without active downward slope), immediate
    early-stop on Lean-certified disproof, and full SQLite crash/resume persistence.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ce_engine.evolve.archive import TightBasinQuarantine
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.evolve.telemetry import fit_bic_scaling_laws
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness
from ce_engine.spec.zoo import filter_zoo

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

_DEFAULT_RESEARCH_CONTROL_SRC = (
    Path.home() / ".gemini" / "config" / "tools" / "research-control" / "src"
)


def _is_test_isolated_env() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST", "").strip()) or (
        os.environ.get("CE_ISOLATE_STATE", "").strip() == "1"
    )


def _import_barrier_monitor_module() -> Any | None:
    src_override = os.environ.get("RESEARCH_CONTROL_SRC", "").strip()
    cand = Path(src_override) if src_override else _DEFAULT_RESEARCH_CONTROL_SRC
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
    try:
        return importlib.import_module("research_control.barrier_monitor")
    except ImportError:
        return None


def _import_ev_engine_module() -> Any | None:
    src_override = os.environ.get("RESEARCH_CONTROL_SRC", "").strip()
    cand = Path(src_override) if src_override else _DEFAULT_RESEARCH_CONTROL_SRC
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
    try:
        return importlib.import_module("research_control.ev_engine")
    except ImportError:
        return None


@dataclass(slots=True)
class SchedulerConfig:
    """Budget, stage, and UCB bandit hyperparameters for a hunt campaign."""

    total_budget_min: float = 2880.0  # 48 hours
    stage1_probe_min: float = 6.0
    stage2_top_k: int = 20
    stage2_slice_min: float = 45.0
    stage3_slice_min: float = 20.0
    max_target_min_no_slope: float = 360.0
    demote_p_breach_thresh: float = 0.05
    demote_velocity_thresh: float = 1e-4
    w1_p_breach: float = 1.5
    w2_relax_gap: float = 0.8
    w3_velocity: float = 0.5
    ucb_beta: float = 0.7
    use_thompson_jitter: bool = True
    run_lean_on_hit: bool = True
    seed: int = 42
    stop_file: Path | None = None
    allow_spec_rebase: bool = False
    enable_verifier_controls: bool = False
    enable_tms_filter: bool = False
    tms_state_dir: Path | None = None
    tms_relations_path: Path | None = None
    tms_allow_live_state: bool = False
    enable_barrier_monitor: bool = False
    barrier_config: dict[str, Any] | None = None
    enable_slack_arbiter: bool = False
    slack_budget: dict[str, Any] | None = None
    slack_slice_vram_mib: float = 0.0
    slack_slice_cpu_slots: int = 1
    enable_ev_mode: bool = False
    use_evsi_allocator: bool = False
    evsi_state_dir: Path | None = None
    ev_shrinkage_mult: float = 1.0
    ev_discovery_payoff: float = 100.0
    ev_prior_breach_prob: float = 0.12

    def __post_init__(self) -> None:
        if self.stop_file is not None:
            self.stop_file = Path(self.stop_file)
        if self.tms_state_dir is not None:
            self.tms_state_dir = Path(self.tms_state_dir)
        if self.tms_relations_path is not None:
            self.tms_relations_path = Path(self.tms_relations_path)
        if self.evsi_state_dir is not None:
            self.evsi_state_dir = Path(self.evsi_state_dir)


def compute_spec_lineage_sha256(spec: ConjectureSpec) -> str:
    """Compute semantic lineage hash over conjecture domain, bound & exact checker (ignoring prose)."""
    meta = spec.meta
    prov = meta.provenance
    checker_fn = getattr(type(spec), "check_exact", None)
    checker_id = (
        f"{type(spec).__module__}.{type(spec).__qualname__}."
        f"{getattr(checker_fn, '__qualname__', 'check_exact')}"
    )
    canonical = {
        "conjecture_id": meta.conjecture_id,
        "domain_type": meta.domain_type,
        "n_range": [int(meta.n_range[0]), int(meta.n_range[1])],
        "cert_family": meta.cert_family,
        "max_lean_kernel_n": int(meta.max_lean_kernel_n),
        "preferred_manifolds": list(meta.preferred_manifolds),
        "lane": meta.lane,
        "polarity_slack": prov.polarity_slack,
        "n_min_open": int(prov.n_min_open),
        "exact_hypotheses_math": " ".join(prov.exact_hypotheses_math.split()),
        "checker_id": checker_id,
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(slots=True)
class TargetState:
    """Persistent scheduler state for one conjecture target."""

    conjecture_id: str
    stage: int = 0
    status: str = "queued"  # queued | active | demoted | disproved | tight_quarantined | verifier_control_failed | capped | tms_settled
    spent_min: float = 0.0
    slices_run: int = 0
    best_exact_margin: float = math.inf
    best_relaxed_loss: float = math.inf
    integrality_gap: float = math.inf
    prev_integrality_gap: float = math.inf
    bic_slope: float = 0.0
    p_breach_512: float = 0.0
    n_breach_hat: float | None = None
    progress_velocity: float = 0.0
    tight_hits: int = 0
    lean_disproved: bool = False
    last_updated: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    spec_lineage_sha256: str = ""

    def gap_shrinking(self) -> bool:
        return (
            math.isfinite(self.integrality_gap)
            and math.isfinite(self.prev_integrality_gap)
            and self.integrality_gap < self.prev_integrality_gap - 1e-6
        )

    def _ev_posterior_params(self, cfg: SchedulerConfig) -> tuple[float, float, float, float, float, float]:
        """Return ``(alpha_post, beta_post, p_shrunk, eff_payoff, slice_cost, net_ev)``."""
        raw_p = max(0.0, min(1.0, self.p_breach_512))
        nu0 = 6.0 * max(1.0, float(cfg.ev_shrinkage_mult))
        eff_n = max(1.0, float(self.slices_run) + 1.0)
        mu0 = max(0.001, min(0.999, float(cfg.ev_prior_breach_prob)))
        alpha_post = mu0 * nu0 + raw_p * eff_n
        beta_post = (1.0 - mu0) * nu0 + (1.0 - raw_p) * eff_n
        tot = alpha_post + beta_post
        p_shrunk = alpha_post / tot
        slice_cost = max(1.0, float(cfg.stage3_slice_min))
        payoff = max(1.0, float(cfg.ev_discovery_payoff))
        vel_bonus = 1.0 + 0.15 * max(0.0, min(self.progress_velocity, 5.0))
        if self.gap_shrinking():
            vel_bonus += 0.10
        eff_payoff = payoff * vel_bonus
        net_ev = p_shrunk * eff_payoff - slice_cost
        return alpha_post, beta_post, p_shrunk, eff_payoff, slice_cost, net_ev

    def posterior_net_ev(self, cfg: SchedulerConfig) -> float:
        """Exact empirical-Bayes shrunk expected net EV for KG competitor benchmarking."""
        return float(self._ev_posterior_params(cfg)[5])

    def acquisition_score(
        self,
        total_spent_min: float,
        cfg: SchedulerConfig,
        rng: np.random.Generator | None = None,
        *,
        competitor_ev: float = 0.0,
    ) -> float:
        jitter = float(rng.normal(0.0, 0.02)) if (cfg.use_thompson_jitter and rng is not None) else 0.0
        if cfg.enable_ev_mode:
            # Decision Spine v2: Empirical-Bayes shrunk EV/min + exact 1-step Beta-Bernoulli KG/min.
            alpha_post, beta_post, p_shrunk, eff_payoff, slice_cost, net_ev = self._ev_posterior_params(cfg)
            tot = alpha_post + beta_post

            # Exact closed-form 1-step Beta-Bernoulli Knowledge Gradient vs competitor & 0-threshold.
            p_succ = (alpha_post + 1.0) / (tot + 1.0)
            p_fail = alpha_post / (tot + 1.0)
            ev_succ = p_succ * eff_payoff - slice_cost
            ev_fail = p_fail * eff_payoff - slice_cost
            comp = max(0.0, float(competitor_ev))
            kg_comp = max(0.0, (p_shrunk * max(ev_succ, comp) + (1.0 - p_shrunk) * max(ev_fail, comp)) - max(net_ev, comp))
            kg_zero = max(0.0, (p_shrunk * max(ev_succ, 0.0) + (1.0 - p_shrunk) * max(ev_fail, 0.0)) - max(net_ev, 0.0))
            kg_val = max(kg_comp, 0.5 * kg_zero)

            ev_per_min = (
                (net_ev + kg_val) / slice_cost
                if net_ev >= 0.0
                else (kg_val / slice_cost if kg_val > 0.0 else net_ev / slice_cost)
            )
            return float(ev_per_min + jitter)

        p_term = cfg.w1_p_breach * max(0.0, min(1.0, self.p_breach_512))
        relax_neg = max(0.0, -self.best_relaxed_loss) if math.isfinite(self.best_relaxed_loss) else 0.0
        gap_ind = 1.0 if self.gap_shrinking() else 0.0
        relax_term = cfg.w2_relax_gap * min(relax_neg, 5.0) * gap_ind
        vel_term = cfg.w3_velocity * max(0.0, min(self.progress_velocity, 5.0))
        ucb_term = cfg.ucb_beta * math.sqrt(
            math.log(1.0 + max(0.0, total_spent_min) + 1e-6) / (1.0 + max(0.0, self.spent_min))
        )
        return float(p_term + relax_term + vel_term + ucb_term + jitter)


@dataclass(slots=True)
class SliceOutcome:
    """Single logged scheduler slice event."""

    conjecture_id: str
    stage: int
    action: str
    elapsed_min: float
    best_exact_margin: float
    best_relaxed_loss: float
    p_breach_512: float
    disproved: bool
    status_after: str
    notes: str = ""


@dataclass(slots=True)
class SchedulerSummary:
    """Campaign summary returned by :meth:`BanditScheduler.run`."""

    state_dir: Path
    total_spent_min: float
    slices_executed_this_run: int
    disproved_ids: list[str]
    demoted_ids: list[str]
    quarantined_ids: list[str]
    active_ids: list[str]
    targets: dict[str, dict[str, Any]]
    stopped_reason: str = "completed"
    tms_reopened_ids: list[str] = field(default_factory=list)
    barrier_alarm_triggered: bool = False
    slack_denials: int = 0


def ladder_for_spec(spec: ConjectureSpec) -> tuple[int, ...]:
    """Build a general multi-resolution size ladder covering smooth Cayley, cubic, tree, and parity regimes."""
    lo, hi = int(spec.meta.n_range[0]), int(spec.meta.n_range[1])
    n_open = max(lo, min(hi, int(spec.meta.provenance.n_min_open)))
    if hi <= lo:
        return (lo,)
    if hi <= 12:
        up = list(range(n_open, hi + 1))
        down = list(range(n_open - 1, lo - 1, -1))
        return tuple((up + down)[:6])

    hyp_low = (
        f"{spec.meta.provenance.title} {spec.meta.provenance.exact_hypotheses_math}"
    ).lower()
    manifolds_low = " ".join(spec.meta.preferred_manifolds).lower()

    # 1. Abelian Cayley / symmetry-quotient targets: smooth 2^a * 3^b composite orders
    if spec.meta.lane == "symmetry_quotient_gpu" or "cayley" in manifolds_low:
        smooth = [n for n in (16, 24, 32, 48, 64, 96, 120) if lo <= n <= hi]
        if smooth:
            return tuple(smooth[:6])

    # 2. Cubic / subcubic targets: even multiples of 6/8 so 12, 18, 24, 30, 36 are naturally probed
    if "cubic" in hyp_low or "subcubic" in hyp_low:
        even_cubic = [n for n in (12, 16, 18, 24, 30, 32, 36) if lo <= n <= hi]
        if even_cubic:
            return tuple(even_cubic[:6])

    # 3. Tree-domain conjectures (exclude general graphs mentioning 'induced tree' / 'spanning tree')
    is_tree_domain = (
        ("tree" in hyp_low)
        and ("induced tree" not in hyp_low)
        and ("spanning tree" not in hyp_low)
        and ("tree(" not in hyp_low)
    )
    if is_tree_domain and hi <= 80:
        tree_ns = [n for n in (16, 20, 24, 26, 28, 30, 32) if lo <= n <= hi]
        if tree_ns:
            return tuple(tree_ns)

    # 4. General medium graphs (hi <= 64): parity pair + medium dense orders (14..32)
    if hi <= 64:
        med = [n for n in (14, 15, 19, 24, 28, 31, 32) if lo <= n <= hi]
        if med:
            return tuple(med)

    # 5. Large graphs (hi > 64): compact GPU ladder while bilevel_evolve leaps up to min(hi, 400)
    start = max(n_open, 14) if hi >= 15 else n_open
    hi_cap = min(hi, 80) if hi > 80 else hi
    pts: list[int] = [start]
    if start + 1 <= hi_cap:
        pts.append(start + 1)
    if hi_cap > start + 2:
        geo = np.unique(np.round(np.geomspace(max(2, start + 2), hi_cap, num=5)).astype(int))
        pts.extend(int(max(lo, min(hi_cap, x))) for x in geo)
    return tuple(dict.fromkeys(pts))


def exact_probe_sizes_for_spec(spec: ConjectureSpec) -> tuple[int, ...]:
    """Choose target-appropriate ``n`` values for the 9800X3D exact lane."""
    lo, hi = int(spec.meta.n_range[0]), int(spec.meta.n_range[1])
    n_open = max(lo, min(hi, int(spec.meta.provenance.n_min_open)))
    if hi <= 12 or spec.meta.domain_type in ("quantum_state", "quantum_channel", "matrix_psd", "matrix_normal"):
        return tuple(range(n_open, min(hi, n_open + 3) + 1))
    ladder = ladder_for_spec(spec)
    return tuple(n for n in ladder if n <= min(hi, 36))[:5] or (n_open,)


def _default_solver_call(
    spec: ConjectureSpec,
    budget_s: float,
    seed_witnesses: list[ExactWitness] | None = None,
) -> Any:
    from ce_engine.gpu.gpu_solver import SolveConfig, solve_conjecture

    cfg = SolveConfig(
        n_values=ladder_for_spec(spec),
        time_budget_s=max(1.0, budget_s),
    )
    return solve_conjecture(spec, config=cfg, seed_witnesses=seed_witnesses)


def _default_exact_call(spec: ConjectureSpec, n: int, budget_s: float) -> Any:
    from ce_engine.exact_lane.exact_solvers import run_exact_lane

    return run_exact_lane(spec, n=n, time_budget_s=max(1.0, budget_s))


def _default_certify_call(
    spec: ConjectureSpec,
    witness: ExactWitness,
    out_dir: Path,
    run_lean: bool,
) -> Any:
    from ce_engine.certify.mirage_gate import screen_witness_mirage
    from ce_engine.certify.snap_and_certify import certify_candidate

    killed = screen_witness_mirage(spec, witness)
    if killed is not None:
        return killed
    return certify_candidate(spec, witness, out_dir=out_dir, run_lean=run_lean)


def _default_evolve_call(spec: ConjectureSpec, seed: int) -> Any:
    cfg = BiLevelConfig(
        time_budget_s=18.0,
        use_multi_island=True,
        co_evolve_solver=True,
        enable_pattern_boost=True,
        pattern_boost_rounds=2,
        pattern_boost_budget_frac=0.35,
        seed=seed,
    )
    return BiLevelSynthesizer(spec, config=cfg).run()


class BanditScheduler:
    """Crash-safe SQLite + JSONL 4-stage breach-probability scheduler."""

    def __init__(
        self,
        specs: Sequence[ConjectureSpec],
        *,
        state_dir: Path,
        config: SchedulerConfig | None = None,
        solver_fn: Callable[[ConjectureSpec, float, list[ExactWitness] | None], Any] | None = None,
        exact_fn: Callable[[ConjectureSpec, int, float], Any] | None = None,
        certify_fn: Callable[[ConjectureSpec, ExactWitness, Path, bool], Any] | None = None,
        evolve_fn: Callable[[ConjectureSpec, int], Any] | None = None,
        negative_control_fn: Callable[[ConjectureSpec], ExactWitness | None] | None = None,
        tms_filter_fn: Callable[..., tuple[list[str], dict[str, dict[str, Any]]]] | None = None,
        barrier_monitor: Any | None = None,
        slack_arbiter: Any | None = None,
    ) -> None:
        self.specs_by_id: dict[str, ConjectureSpec] = {s.meta.conjecture_id: s for s in specs}
        self.spec_order: list[str] = [s.meta.conjecture_id for s in specs]
        self.spec_lineage_by_id: dict[str, str] = {
            cid: compute_spec_lineage_sha256(spec) for cid, spec in self.specs_by_id.items()
        }
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "scheduler_state.sqlite"
        self.jsonl_path = self.state_dir / "slices.jsonl"
        self.certs_dir = self.state_dir / "certs"
        self.certs_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or SchedulerConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.solver_fn = solver_fn or _default_solver_call
        self.exact_fn = exact_fn or _default_exact_call
        self.certify_fn = certify_fn or _default_certify_call
        self.evolve_fn = evolve_fn or _default_evolve_call
        self.negative_control_fn = negative_control_fn
        self.tms_filter_fn = tms_filter_fn
        self._init_db()
        self.targets: dict[str, TargetState] = self._load_or_seed_targets()
        self.tms_blocked: dict[str, dict[str, Any]] = {}
        self.tms_reopened: dict[str, dict[str, Any]] = {}
        self.barrier_verdicts: list[dict[str, Any]] = []
        self.slack_decisions: list[dict[str, Any]] = []
        self.evsi_allocations: list[dict[str, Any]] = []
        self.evsi_fallback_count: int = 0

        # Opt-in Wave-3 scaffolds (strictly zero-overhead when disabled)
        self.barrier_monitor: Any | None = barrier_monitor
        if self.barrier_monitor is None and self.config.enable_barrier_monitor:
            bm = _import_barrier_monitor_module()
            if bm is not None:
                bcfg = (
                    bm.BarrierChannelConfig(**self.config.barrier_config)
                    if self.config.barrier_config
                    else None
                )
                self.barrier_monitor = bm.BarrierDriftMonitor(config=bcfg)

        self.slack_arbiter: Any | None = slack_arbiter
        if self.slack_arbiter is None and self.config.enable_slack_arbiter:
            bm = _import_barrier_monitor_module()
            if bm is not None:
                budget = (
                    bm.ResourceBudget(**self.config.slack_budget)
                    if self.config.slack_budget
                    else None
                )
                self.slack_arbiter = bm.JointSlackArbiter(budget=budget)

        self._maybe_refresh_tms()

    def _tms_filter_enabled(self) -> bool:
        if self.tms_filter_fn is not None:
            return True
        if self.config.enable_tms_filter:
            return True
        return os.environ.get("CE_ENABLE_TMS_FILTER", "").strip() == "1"

    def _resolve_tms_state_dir(
        self,
        state_dir: Path | str | None,
    ) -> tuple[Path | None, bool]:
        """Resolve TMS state_dir while isolating default/test runs from live host connectome state.

        Returns ``(resolved_state_dir, is_isolated_skip)``.
        """
        if state_dir is not None:
            return Path(state_dir), False
        if self.config.tms_state_dir is not None:
            return Path(self.config.tms_state_dir), False
        for env_key in ("RESEARCH_CONTROL_STATE_DIR", "CONNECTOME_STATE_DIR"):
            override = os.environ.get(env_key, "").strip()
            if override:
                return Path(override), False
        if (
            self.config.tms_allow_live_state
            or os.environ.get("CE_ENABLE_TMS_FILTER", "").strip() == "1"
        ) and not _is_test_isolated_env():
            return None, False
        local_db = self.state_dir / "ledger.sqlite"
        if local_db.is_file():
            return self.state_dir, False
        return None, True

    def _maybe_refresh_tms(self) -> dict[str, dict[str, Any]]:
        if not self._tms_filter_enabled():
            return {}
        return self.apply_tms_queue_filter(
            state_dir=self.config.tms_state_dir,
            relations_path=self.config.tms_relations_path,
        )

    def apply_tms_queue_filter(
        self,
        *,
        state_dir: Path | str | None = None,
        relations_path: Path | str | None = None,
        fail_open: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Sync queue against Wave 3.1 dred-tms: block settled targets and re-open retracted ones."""
        from ce_engine.certify.mirage_gate import filter_tms_active_targets

        eff_state_dir, is_isolated_skip = self._resolve_tms_state_dir(state_dir)
        if is_isolated_skip and self.tms_filter_fn is None:
            return {}

        eff_rel = relations_path if relations_path is not None else self.config.tms_relations_path
        candidates = [
            cid
            for cid in self.spec_order
            if self.targets[cid].status in ("queued", "active", "tms_settled")
        ]
        if not candidates:
            self.tms_blocked = {}
            return {}

        filter_fn = self.tms_filter_fn or filter_tms_active_targets
        active_ids, blocked = filter_fn(
            candidates,
            state_dir=eff_state_dir,
            relations_path=eff_rel,
            fail_open=fail_open,
        )
        active_set = set(active_ids)

        for cid in candidates:
            st = self.targets[cid]
            if cid in blocked:
                if st.status != "tms_settled":
                    st.extra["tms_prior_status"] = st.status
                st.status = "tms_settled"
                st.extra["tms_blocked"] = blocked[cid]
                st.extra.pop("tms_reopened", None)
                self._save_target(st)
            elif st.status == "tms_settled" and cid in active_set:
                # TMS retracted settlement: re-open cleanly to 'active', preserving bandit stats!
                prev_block = st.extra.pop("tms_blocked", None)
                st.extra.pop("tms_prior_status", None)
                st.status = "active"
                retraction_event = {
                    "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                    "from_status": "tms_settled",
                    "to_status": "active",
                    "previous_block": prev_block,
                }
                history = list(st.extra.get("tms_retraction_history") or [])
                history.append(retraction_event)
                st.extra["tms_retraction_history"] = history
                st.extra["tms_reopened"] = True
                self.tms_reopened[cid] = retraction_event
                self._save_target(st)

        self.tms_blocked = dict(blocked)
        return dict(blocked)

    def record_barrier_heartbeat(
        self,
        outcome: SliceOutcome,
        st: TargetState,
    ) -> dict[str, Any] | None:
        """Feed one slice telemetry heartbeat into the opt-in `BarrierDriftMonitor`."""
        if self.barrier_monitor is None:
            return None
        bm = _import_barrier_monitor_module()
        if bm is None:
            return None
        kkt_val = max(0.0, float(st.integrality_gap)) if math.isfinite(st.integrality_gap) else None
        conv_val = (
            max(0.0, float(outcome.best_exact_margin))
            if math.isfinite(outcome.best_exact_margin)
            else None
        )
        sample = bm.SolverHeartbeatSample(
            step=len(self.barrier_verdicts),
            kkt_slack=kkt_val,
            gpu_convergence_gap=conv_val,
            metadata={
                "conjecture_id": outcome.conjecture_id,
                "stage": outcome.stage,
                "action": outcome.action,
            },
        )
        verdict = self.barrier_monitor.update(sample).to_dict()
        verdict["conjecture_id"] = outcome.conjecture_id
        verdict["stage"] = outcome.stage
        self.barrier_verdicts.append(verdict)
        st.extra["last_barrier_verdict"] = verdict
        self._save_target(st)
        return verdict

    def acquire_slice_slack(
        self,
        cid: str,
        stage: int,
        *,
        vram_mib: float | None = None,
        cpu_slots: int | None = None,
        aux_ram_mib: float = 0.0,
        lsp_ram_mib: float = 0.0,
        ollama_vram_mib: float = 0.0,
    ) -> dict[str, Any] | None:
        """Request a resource lease from the opt-in `JointSlackArbiter` before dispatching a slice."""
        if self.slack_arbiter is None:
            return None
        bm = _import_barrier_monitor_module()
        if bm is None:
            return None
        req_kwargs: dict[str, Any] = {
            "dispatch_id": f"{cid}:s{stage}:{len(self.slack_decisions)}",
            "kind": f"ce_stage{stage}",
            "vram_mib": (
                float(vram_mib) if vram_mib is not None else float(self.config.slack_slice_vram_mib)
            ),
            "lsp_ram_mib": float(lsp_ram_mib),
            "ollama_vram_mib": float(ollama_vram_mib),
            "cpu_slots": (
                int(cpu_slots) if cpu_slots is not None else int(self.config.slack_slice_cpu_slots)
            ),
        }
        if aux_ram_mib > 0.0:
            fields = getattr(bm.DispatchRequest, "__dataclass_fields__", {})
            if "aux_ram_mib" in fields:
                req_kwargs["aux_ram_mib"] = float(aux_ram_mib)
        req = bm.DispatchRequest(**req_kwargs)
        decision = self.slack_arbiter.acquire(req).to_dict()
        decision["conjecture_id"] = cid
        decision["stage"] = stage
        self.slack_decisions.append(decision)
        return decision

    def release_slice_slack(self, lease_id: str | None) -> bool:
        """Release an active `JointSlackArbiter` lease."""
        if self.slack_arbiter is None or not lease_id:
            return False
        return bool(self.slack_arbiter.release(lease_id))

    def _execute_gated_slice(
        self,
        cid: str,
        stage: int,
        slice_fn: Callable[[], SliceOutcome],
    ) -> tuple[SliceOutcome | None, bool]:
        """Run one slice with optional `JointSlackArbiter` gating and `BarrierDriftMonitor` check.

        Returns ``(outcome, slack_denied)``.
        """
        lease_id: str | None = None
        if self.slack_arbiter is not None:
            dec = self.acquire_slice_slack(cid, stage)
            if dec is not None and not bool(dec.get("admitted", True)):
                st = self.targets[cid]
                st.extra["last_slack_denial"] = dec
                self._save_target(st)
                return None, True
            if dec is not None:
                lease_id = dec.get("lease_id")
        try:
            out = slice_fn()
        finally:
            if lease_id is not None:
                self.release_slice_slack(lease_id)
        self._log_slice(out)
        if self.barrier_monitor is not None:
            self.record_barrier_heartbeat(out, self.targets[cid])
        return out, False

    @contextlib.contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path))
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            with con:
                yield con
        finally:
            con.close()

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS targets (
                    conjecture_id TEXT PRIMARY KEY,
                    stage INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    spent_min REAL NOT NULL,
                    slices_run INTEGER NOT NULL,
                    best_exact_margin REAL NOT NULL,
                    best_relaxed_loss REAL NOT NULL,
                    integrality_gap REAL NOT NULL,
                    prev_integrality_gap REAL NOT NULL,
                    bic_slope REAL NOT NULL,
                    p_breach_512 REAL NOT NULL,
                    n_breach_hat REAL,
                    progress_velocity REAL NOT NULL,
                    tight_hits INTEGER NOT NULL,
                    lean_disproved INTEGER NOT NULL,
                    last_updated TEXT NOT NULL,
                    extra_json TEXT NOT NULL,
                    spec_lineage_sha256 TEXT NOT NULL DEFAULT ''
                )
                """
            )
            cols = {
                str(row[1]) for row in con.execute("PRAGMA table_info(targets)").fetchall()
            }
            if "spec_lineage_sha256" not in cols:
                con.execute(
                    "ALTER TABLE targets ADD COLUMN spec_lineage_sha256 TEXT NOT NULL DEFAULT ''"
                )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS slice_log (
                    slice_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    conjecture_id TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    elapsed_min REAL NOT NULL,
                    best_exact_margin REAL NOT NULL,
                    best_relaxed_loss REAL NOT NULL,
                    p_breach_512 REAL NOT NULL,
                    disproved INTEGER NOT NULL,
                    status_after TEXT NOT NULL,
                    notes TEXT NOT NULL
                )
                """
            )
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)",
                (datetime.now(UTC).isoformat(timespec="seconds"),),
            )

    def _load_or_seed_targets(self) -> dict[str, TargetState]:
        loaded: dict[str, TargetState] = {}
        rebased_ids: list[str] = []
        stamped_ids: list[str] = []
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT conjecture_id, stage, status, spent_min, slices_run,
                       best_exact_margin, best_relaxed_loss, integrality_gap,
                       prev_integrality_gap, bic_slope, p_breach_512, n_breach_hat,
                       progress_velocity, tight_hits, lean_disproved, last_updated,
                       extra_json, spec_lineage_sha256
                FROM targets
                """
            ).fetchall()
            for r in rows:
                cid = str(r[0])
                if cid not in self.specs_by_id:
                    continue
                saved_lineage = str(r[17] or "")
                current_lineage = self.spec_lineage_by_id[cid]
                if saved_lineage and saved_lineage != current_lineage:
                    if not self.config.allow_spec_rebase:
                        raise ValueError(
                            f"Spec lineage mismatch for {cid!r} in {self.db_path}: "
                            f"saved={saved_lineage[:12]} != current={current_lineage[:12]} "
                            "(pass allow_spec_rebase=True to reset stale scores)"
                        )
                    rebased = TargetState(
                        conjecture_id=cid,
                        spec_lineage_sha256=current_lineage,
                        extra={"rebased_from_lineage": saved_lineage},
                    )
                    loaded[cid] = rebased
                    rebased_ids.append(cid)
                    continue

                st = TargetState(
                    conjecture_id=cid,
                    stage=int(r[1]),
                    status=str(r[2]),
                    spent_min=float(r[3]),
                    slices_run=int(r[4]),
                    best_exact_margin=float(r[5]),
                    best_relaxed_loss=float(r[6]),
                    integrality_gap=float(r[7]),
                    prev_integrality_gap=float(r[8]),
                    bic_slope=float(r[9]),
                    p_breach_512=float(r[10]),
                    n_breach_hat=(None if r[11] is None else float(r[11])),
                    progress_velocity=float(r[12]),
                    tight_hits=int(r[13]),
                    lean_disproved=bool(r[14]),
                    last_updated=str(r[15]),
                    extra=json.loads(str(r[16] or "{}")),
                    spec_lineage_sha256=saved_lineage or current_lineage,
                )
                loaded[cid] = st
                if not saved_lineage:
                    stamped_ids.append(cid)
        for cid in rebased_ids:
            self._save_target(loaded[cid])
        for cid in stamped_ids:
            self._save_target(loaded[cid])
        for cid in self.spec_order:
            if cid not in loaded:
                st = TargetState(
                    conjecture_id=cid,
                    spec_lineage_sha256=self.spec_lineage_by_id[cid],
                )
                loaded[cid] = st
                self._save_target(st)
        return loaded

    def _save_target(self, st: TargetState) -> None:
        st.last_updated = datetime.now(UTC).isoformat(timespec="seconds")
        if not st.spec_lineage_sha256 and st.conjecture_id in self.spec_lineage_by_id:
            st.spec_lineage_sha256 = self.spec_lineage_by_id[st.conjecture_id]

        def _db_float(v: float) -> float:
            return 1e30 if (math.isinf(v) and v > 0) else (-1e30 if math.isinf(v) else float(v))

        with self._connect() as con:
            con.execute(
                """
                INSERT INTO targets(
                    conjecture_id, stage, status, spent_min, slices_run,
                    best_exact_margin, best_relaxed_loss, integrality_gap,
                    prev_integrality_gap, bic_slope, p_breach_512, n_breach_hat,
                    progress_velocity, tight_hits, lean_disproved, last_updated,
                    extra_json, spec_lineage_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conjecture_id) DO UPDATE SET
                    stage=excluded.stage,
                    status=excluded.status,
                    spent_min=excluded.spent_min,
                    slices_run=excluded.slices_run,
                    best_exact_margin=excluded.best_exact_margin,
                    best_relaxed_loss=excluded.best_relaxed_loss,
                    integrality_gap=excluded.integrality_gap,
                    prev_integrality_gap=excluded.prev_integrality_gap,
                    bic_slope=excluded.bic_slope,
                    p_breach_512=excluded.p_breach_512,
                    n_breach_hat=excluded.n_breach_hat,
                    progress_velocity=excluded.progress_velocity,
                    tight_hits=excluded.tight_hits,
                    lean_disproved=excluded.lean_disproved,
                    last_updated=excluded.last_updated,
                    extra_json=excluded.extra_json,
                    spec_lineage_sha256=excluded.spec_lineage_sha256
                """,
                (
                    st.conjecture_id,
                    int(st.stage),
                    st.status,
                    float(st.spent_min),
                    int(st.slices_run),
                    _db_float(st.best_exact_margin),
                    _db_float(st.best_relaxed_loss),
                    _db_float(st.integrality_gap),
                    _db_float(st.prev_integrality_gap),
                    float(st.bic_slope),
                    float(st.p_breach_512),
                    st.n_breach_hat,
                    float(st.progress_velocity),
                    int(st.tight_hits),
                    1 if st.lean_disproved else 0,
                    st.last_updated,
                    json.dumps(st.extra, sort_keys=True),
                    st.spec_lineage_sha256,
                ),
            )

    def _log_slice(self, outcome: SliceOutcome) -> None:
        ts = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO slice_log(
                    ts, conjecture_id, stage, action, elapsed_min,
                    best_exact_margin, best_relaxed_loss, p_breach_512,
                    disproved, status_after, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    outcome.conjecture_id,
                    int(outcome.stage),
                    outcome.action,
                    float(outcome.elapsed_min),
                    1e30 if math.isinf(outcome.best_exact_margin) else float(outcome.best_exact_margin),
                    1e30 if math.isinf(outcome.best_relaxed_loss) else float(outcome.best_relaxed_loss),
                    float(outcome.p_breach_512),
                    1 if outcome.disproved else 0,
                    outcome.status_after,
                    outcome.notes,
                ),
            )
        rec = {"ts": ts, **asdict(outcome)}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def total_spent_min(self) -> float:
        return sum(t.spent_min for t in self.targets.values())

    def _try_certify_hit(
        self,
        spec: ConjectureSpec,
        witness: ExactWitness,
        exact_res: ExactCheckResult,
        st: TargetState,
    ) -> bool:
        if not exact_res.is_counterexample:
            return False
        cert_out = self.certs_dir / spec.meta.conjecture_id
        cert_out.mkdir(parents=True, exist_ok=True)
        cert_res = self.certify_fn(spec, witness, cert_out, self.config.run_lean_on_hit)
        passed = bool(getattr(cert_res, "passed", False))
        if passed:
            st.lean_disproved = True
            st.status = "disproved"
            st.best_exact_margin = min(st.best_exact_margin, float(exact_res.margin_hi))
            st.extra["cert_stage"] = str(getattr(cert_res, "stage_reached", "certified"))
            pos_path = getattr(cert_res, "pos_lean_path", None)
            if pos_path is not None:
                st.extra["pos_lean_path"] = str(pos_path)
            return True
        return False

    def _resolve_negative_control_witness(self, spec: ConjectureSpec) -> ExactWitness | None:
        if self.negative_control_fn is not None:
            custom = self.negative_control_fn(spec)
            if isinstance(custom, ExactWitness):
                return custom
        hook = getattr(spec, "negative_control_witness", None)
        if hook is not None:
            val = hook() if callable(hook) else hook
            if isinstance(val, ExactWitness):
                return val
        if self.config.enable_verifier_controls:
            return ExactWitness(
                kind="__invalid_negative_control__",
                n=1,
                data=None,
                metadata={"negative_control": True},
            )
        return None

    def _run_stage0_zoo(self, cid: str) -> SliceOutcome:
        """Stage 0: Opt-in verifier negative control + Extremal Zoo pre-flight."""
        t0 = time.perf_counter()
        spec = self.specs_by_id[cid]
        st = self.targets[cid]

        # Opt-in Stage-0 Verifier Negative Control: quarantine specs accepting invalid witnesses
        neg_witness = self._resolve_negative_control_witness(spec)
        if neg_witness is not None:
            neg_res: ExactCheckResult | None
            try:
                neg_res = spec.check_exact(neg_witness)
            except (TypeError, ValueError):
                neg_res = None
            if neg_res is not None and (neg_res.is_valid_in_X or neg_res.is_counterexample):
                elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
                st.stage = 1
                st.status = "verifier_control_failed"
                st.spent_min += elapsed
                st.slices_run += 1
                st.extra["verifier_control_failed"] = {
                    "witness_kind": neg_witness.kind,
                    "is_valid_in_X": bool(neg_res.is_valid_in_X),
                    "is_counterexample": bool(neg_res.is_counterexample),
                }
                self._save_target(st)
                return SliceOutcome(
                    cid,
                    0,
                    "stage0_verifier_control_failed",
                    elapsed,
                    math.inf,
                    math.inf,
                    0.0,
                    False,
                    st.status,
                    "quarantined: verifier accepted invalid negative-control witness",
                )

        quarantine = TightBasinQuarantine(
            known_tight_families=frozenset(spec.meta.provenance.known_tight_families)
        )
        zoo_items = filter_zoo(domain_type=spec.meta.domain_type)
        best_non_q = math.inf
        tight_count = 0
        quarantined_fams: list[str] = []

        for wit in zoo_items:
            res = spec.check_exact(wit)
            if not res.is_valid_in_X:
                continue
            if res.is_counterexample and self._try_certify_hit(spec, wit, res, st):
                elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
                st.stage = 1
                st.spent_min += elapsed
                st.slices_run += 1
                self._save_target(st)
                return SliceOutcome(
                    cid, 0, "stage0_zoo_hit", elapsed, res.margin_hi, res.margin_hi, 1.0, True, st.status, "disproved in Stage 0 zoo"
                )
            if res.is_exact_tight:
                tight_count += 1
                fam = str(wit.metadata.get("family_id") or f"zoo_n{wit.n}")
                is_q, esc = quarantine.evaluate_and_maybe_quarantine(
                    spec, wit, res, lineage_id=fam, rng=self.rng
                )
                if (
                    esc is not None
                    and esc.escaped
                    and esc.best_witness is not None
                    and esc.best_exact is not None
                    and self._try_certify_hit(spec, esc.best_witness, esc.best_exact, st)
                ):
                        elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
                        st.stage = 1
                        st.spent_min += elapsed
                        st.slices_run += 1
                        self._save_target(st)
                        return SliceOutcome(
                            cid,
                            0,
                            "stage0_escape_hit",
                            elapsed,
                            esc.best_exact.margin_hi,
                            esc.best_exact.margin_hi,
                            1.0,
                            True,
                            st.status,
                            f"disproved via 1-shot escape ({esc.escape_move_kind})",
                        )
                if is_q:
                    quarantined_fams.append(fam)
            elif res.margin_hi < best_non_q:
                best_non_q = float(res.margin_hi)

        elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
        st.stage = 1
        st.status = "active"
        st.spent_min += elapsed
        st.slices_run += 1
        st.tight_hits += tight_count
        if math.isfinite(best_non_q):
            st.best_exact_margin = min(st.best_exact_margin, best_non_q)
        st.extra["stage0_quarantined_families"] = quarantined_fams[:20]
        self._save_target(st)
        return SliceOutcome(
            cid,
            0,
            "stage0_zoo",
            elapsed,
            st.best_exact_margin,
            st.best_relaxed_loss,
            st.p_breach_512,
            False,
            st.status,
            f"zoo={len(zoo_items)} tight={tight_count} quarantined={len(quarantined_fams)}",
        )

    def _run_stage1_probe(self, cid: str) -> SliceOutcome:
        """Stage 1: Rapid 5-size GPU/CPU basin & scaling probe + Cold-Archive Demotion."""
        t0 = time.perf_counter()
        spec = self.specs_by_id[cid]
        st = self.targets[cid]
        prev_best = st.best_exact_margin

        solve_res = self.solver_fn(spec, self.config.stage1_probe_min * 60.0, None)
        best_w = getattr(solve_res, "best_witness", None)
        best_ex = getattr(solve_res, "best_exact", None)
        best_rel = float(getattr(solve_res, "best_relaxed_loss", math.inf))
        gap = float(getattr(solve_res, "integrality_gap", math.inf))
        per_n = dict(getattr(solve_res, "per_n_margins", None) or {})

        if best_w is not None and best_ex is not None and self._try_certify_hit(spec, best_w, best_ex, st):
            elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
            st.stage = 2
            st.spent_min += elapsed
            st.slices_run += 1
            self._save_target(st)
            return SliceOutcome(
                cid, 1, "stage1_probe_hit", elapsed, best_ex.margin_hi, best_rel, 1.0, True, st.status, "disproved in Stage 1"
            )

        if per_n:
            ns = sorted(int(k) for k in per_n)
            ys = [float(per_n[k]) for k in ns]
            fit = fit_bic_scaling_laws(ns, ys, seed=self.config.seed)
            st.bic_slope = fit.bic_slope
            st.p_breach_512 = fit.p_breach_512
            st.n_breach_hat = fit.n_breach_hat

        elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
        st.prev_integrality_gap = st.integrality_gap
        st.integrality_gap = gap
        st.best_relaxed_loss = min(st.best_relaxed_loss, best_rel)
        if best_ex is not None and best_ex.is_valid_in_X:
            if best_ex.is_exact_tight:
                st.tight_hits += 1
            else:
                st.best_exact_margin = min(st.best_exact_margin, float(best_ex.margin_hi))

        if math.isfinite(prev_best) and math.isfinite(st.best_exact_margin) and st.best_exact_margin < prev_best:
            st.progress_velocity = max(0.0, (prev_best - st.best_exact_margin) / max(elapsed, 0.05))
        elif math.isfinite(st.best_exact_margin) and st.bic_slope < -1e-4:
            st.progress_velocity = abs(st.bic_slope)
        else:
            st.progress_velocity = 0.0

        # Cold-Archive Demotion rule (and tight-decoy quarantine)
        if (
            st.p_breach_512 < self.config.demote_p_breach_thresh
            and st.progress_velocity <= self.config.demote_velocity_thresh
            and st.best_relaxed_loss >= -1e-5
        ):
            st.status = "tight_quarantined" if st.tight_hits >= 2 else "demoted"
        else:
            st.status = "active"

        st.stage = 2
        st.spent_min += elapsed
        st.slices_run += 1
        self._save_target(st)
        return SliceOutcome(
            cid,
            1,
            "stage1_probe",
            elapsed,
            st.best_exact_margin,
            st.best_relaxed_loss,
            st.p_breach_512,
            False,
            st.status,
            f"slope={st.bic_slope:.4g} p_breach={st.p_breach_512:.3f}",
        )

    def _run_stage2_or_3_slice(self, cid: str, stage: int) -> SliceOutcome:
        """Stage 2 (Successive Halving) or Stage 3 (Bandit): Bi-level evolution + exact lane."""
        t0 = time.perf_counter()
        spec = self.specs_by_id[cid]
        st = self.targets[cid]
        prev_best = st.best_exact_margin

        # Run bi-level generator evolution
        ev_res = self.evolve_fn(spec, self.config.seed + st.slices_run * 31)
        if getattr(ev_res, "found_counterexample", False):
            wit = getattr(ev_res, "counterexample_witness", None)
            ex = getattr(ev_res, "counterexample_exact", None)
            if wit is not None and ex is not None and self._try_certify_hit(spec, wit, ex, st):
                elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
                st.stage = max(st.stage, stage + 1)
                st.spent_min += elapsed
                st.slices_run += 1
                self._save_target(st)
                return SliceOutcome(
                    cid, stage, f"stage{stage}_evolve_hit", elapsed, ex.margin_hi, ex.margin_hi, 1.0, True, st.status, "disproved by bi-level evolution"
                )

        # Update telemetry from best evolved generator
        best_cand = getattr(ev_res, "best_candidate", None)
        if best_cand is not None:
            tel = getattr(best_cand, "telemetry", None)
            if tel is not None:
                st.bic_slope = float(tel.bic_slope)
                st.p_breach_512 = max(st.p_breach_512 * 0.5, float(tel.p_breach_512))
                st.n_breach_hat = tel.n_breach_hat
            bex = getattr(best_cand, "best_exact", None)
            if bex is not None and bex.is_valid_in_X and not bex.is_exact_tight:
                st.best_exact_margin = min(st.best_exact_margin, float(bex.margin_hi))

        # Also invoke exact combinatorial/SDP lane when primary or gap persists
        if spec.meta.lane == "exact_cpsat_sms_cpu" or spec.meta.domain_type in (
            "quantum_state",
            "quantum_channel",
        ) or (math.isfinite(st.integrality_gap) and st.integrality_gap > 0.05):
            for n_exact in exact_probe_sizes_for_spec(spec):
                ex_search = self.exact_fn(spec, n_exact, 5.0)
                if getattr(ex_search, "found", False):
                    ew = getattr(ex_search, "witness", None)
                    er = getattr(ex_search, "exact_result", None)
                    if ew is not None and er is not None and self._try_certify_hit(spec, ew, er, st):
                        elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
                        st.stage = max(st.stage, stage + 1)
                        st.spent_min += elapsed
                        st.slices_run += 1
                        self._save_target(st)
                        return SliceOutcome(
                            cid, stage, f"stage{stage}_exact_hit", elapsed, er.margin_hi, er.margin_hi, 1.0, True, st.status, "disproved by exact lane"
                        )

        elapsed = max(1e-4, (time.perf_counter() - t0) / 60.0)
        if math.isfinite(prev_best) and math.isfinite(st.best_exact_margin) and st.best_exact_margin < prev_best:
            st.progress_velocity = max(0.0, (prev_best - st.best_exact_margin) / max(elapsed, 0.05))
        else:
            st.progress_velocity *= 0.7

        st.spent_min += elapsed
        st.slices_run += 1
        st.stage = max(st.stage, 3)

        # Hard per-target cap without an active downward slope
        if st.spent_min >= self.config.max_target_min_no_slope and st.bic_slope >= -1e-4:
            st.status = "capped"

        self._save_target(st)
        return SliceOutcome(
            cid,
            stage,
            f"stage{stage}_slice",
            elapsed,
            st.best_exact_margin,
            st.best_relaxed_loss,
            st.p_breach_512,
            False,
            st.status,
            f"slope={st.bic_slope:.4g} p_breach={st.p_breach_512:.3f}",
        )

    def _resolve_evsi_state_dir(self) -> Path:
        if self.config.evsi_state_dir is not None:
            return Path(self.config.evsi_state_dir)
        if self.config.tms_state_dir is not None:
            return Path(self.config.tms_state_dir)
        for env_key in ("RESEARCH_CONTROL_STATE_DIR", "CONNECTOME_STATE_DIR"):
            override = os.environ.get(env_key, "").strip()
            if override:
                return Path(override)
        return self.state_dir

    def _rank_targets_evsi(
        self,
        candidates: Sequence[TargetState],
        *,
        remaining_budget_min: float,
    ) -> list[TargetState] | None:
        """Opt-in Wave 5C EVSI-VoI + EFE target ranking via research_control.ev_engine.

        Returns ranked TargetState list or None (triggering graceful fallback to Stage-3 UCB).
        """
        if not candidates:
            return []
        ev_mod = _import_ev_engine_module()
        if ev_mod is None or not hasattr(ev_mod, "allocate_conjecture_budget"):
            self.evsi_fallback_count += 1
            return None

        payload: list[dict[str, Any]] = []
        by_id: dict[str, TargetState] = {}
        for st in candidates:
            by_id[st.conjecture_id] = st
            payload.append(
                {
                    "conjecture_id": st.conjecture_id,
                    "domain": "conjecture",
                    "p_breach": max(0.0, min(1.0, float(st.p_breach_512))),
                    "trials": float(max(0, st.slices_run)),
                    "prior_prob": float(self.config.ev_prior_breach_prob),
                    "discovery_payoff": float(self.config.ev_discovery_payoff),
                    "slice_cost_min": max(1.0, float(self.config.stage3_slice_min)),
                    "progress_velocity": max(0.0, float(st.progress_velocity)),
                    "gap_shrinking": bool(st.gap_shrinking()),
                    "tms_status": "settled" if st.status == "tms_settled" else "open",
                    "spent_min": max(0.0, float(st.spent_min)),
                }
            )
        tms_overlay = (
            {"blocked_targets": list(self.tms_blocked.values())}
            if self.tms_blocked
            else None
        )
        try:
            rep = ev_mod.allocate_conjecture_budget(
                payload,
                total_budget_min=max(1.0, float(remaining_budget_min)),
                state_dir=self._resolve_evsi_state_dir(),
                tms_report=tms_overlay,
                use_tms=False,
                calibration_domain="conjecture",
                shrinkage_multiplier=float(self.config.ev_shrinkage_mult),
            )
        except Exception:
            self.evsi_fallback_count += 1
            return None

        allocs = rep.get("allocations") if isinstance(rep, dict) else None
        if not isinstance(allocs, list) or not allocs:
            self.evsi_fallback_count += 1
            return None

        ranked: list[TargetState] = []
        seen: set[str] = set()
        for row in allocs:
            if not isinstance(row, dict):
                continue
            cid = str(row.get("conjecture_id") or "")
            if cid in by_id and cid not in seen:
                seen.add(cid)
                st = by_id[cid]
                st.extra["last_evsi_allocation"] = {
                    "efe_evsi_score": row.get("efe_evsi_score"),
                    "kg_value": row.get("kg_value"),
                    "kg_per_min": row.get("kg_per_min"),
                    "weitzman_index": row.get("weitzman_index"),
                    "cvar_05": row.get("cvar_05"),
                    "allocated_budget_min": row.get("allocated_budget_min"),
                    "shrunk_p_breach": row.get("shrunk_p_breach"),
                    "decision": row.get("decision"),
                    "ruin_veto": bool(row.get("ruin_veto", False)),
                }
                ranked.append(st)
        ranked.extend(st for st in candidates if st.conjecture_id not in seen)

        self.evsi_allocations.append(
            {
                "chosen_id": ranked[0].conjecture_id if ranked else None,
                "shrinkage_multiplier": rep.get("shrinkage_multiplier"),
                "open_count": rep.get("open_count"),
                "settled_vetoed_count": rep.get("settled_vetoed_count"),
            }
        )
        return ranked

    def _stop_file_triggered(self) -> bool:
        return self.config.stop_file is not None and self.config.stop_file.exists()

    def run(self, *, max_slices: int | None = None) -> SchedulerSummary:
        """Run or resume the 4-stage campaign up to ``total_budget_min``, ``max_slices``, or ``stop_file``."""
        slices_done = 0
        stopped_reason = "completed"

        def _budget_ok() -> bool:
            nonlocal stopped_reason
            if self._stop_file_triggered():
                stopped_reason = "stop_file"
                return False
            if max_slices is not None and slices_done >= max_slices:
                stopped_reason = "max_slices"
                return False
            if self.total_spent_min() >= self.config.total_budget_min:
                stopped_reason = "budget_exhausted"
                return False
            return True

        # Refresh TMS status before starting stages (re-opens retracted tms_settled targets)
        self._maybe_refresh_tms()

        # Stage 0: Zoo Pre-Flight for any target at stage 0
        for cid in self.spec_order:
            if not _budget_ok():
                break
            st = self.targets[cid]
            if st.stage == 0 and st.status in ("queued", "active"):
                out, denied = self._execute_gated_slice(
                    cid, 0, lambda _c=cid: self._run_stage0_zoo(_c)
                )
                if denied:
                    stopped_reason = "slack_budget_denied"
                    break
                if out is not None:
                    slices_done += 1

        # Stage 1: Rapid 5-Size Basin & Scaling Probe
        if stopped_reason == "completed":
            for cid in self.spec_order:
                if not _budget_ok():
                    break
                st = self.targets[cid]
                if st.stage == 1 and st.status == "active":
                    out, denied = self._execute_gated_slice(
                        cid, 1, lambda _c=cid: self._run_stage1_probe(_c)
                    )
                    if denied:
                        stopped_reason = "slack_budget_denied"
                        break
                    if out is not None:
                        slices_done += 1

        # Stage 2: Successive Halving (top-K active targets still at stage 2)
        if stopped_reason == "completed" and _budget_ok():
            stage2_candidates = [
                st for st in self.targets.values() if st.stage == 2 and st.status == "active"
            ]
            evsi_s2 = (
                self._rank_targets_evsi(
                    stage2_candidates,
                    remaining_budget_min=max(1.0, self.config.total_budget_min - self.total_spent_min()),
                )
                if self.config.use_evsi_allocator
                else None
            )
            if evsi_s2 is not None:
                stage2_candidates = evsi_s2
            elif self.config.enable_ev_mode and len(stage2_candidates) > 1:
                tot_s2 = self.total_spent_min()
                base_evs = {
                    s.conjecture_id: s.posterior_net_ev(self.config)
                    for s in stage2_candidates
                }
                stage2_candidates.sort(
                    key=lambda s: (
                        -s.acquisition_score(
                            tot_s2,
                            self.config,
                            rng=None,
                            competitor_ev=max(
                                (v for cid, v in base_evs.items() if cid != s.conjecture_id),
                                default=0.0,
                            ),
                        ),
                        s.conjecture_id,
                    )
                )
            else:
                stage2_candidates.sort(
                    key=lambda s: (
                        -s.acquisition_score(self.total_spent_min(), self.config, rng=None),
                        s.conjecture_id,
                    )
                )
            promoted = stage2_candidates[: self.config.stage2_top_k]
            for dem in stage2_candidates[self.config.stage2_top_k :]:
                dem.status = "demoted"
                self._save_target(dem)
            for st in promoted:
                if not _budget_ok():
                    break
                out, denied = self._execute_gated_slice(
                    st.conjecture_id,
                    2,
                    lambda _c=st.conjecture_id: self._run_stage2_or_3_slice(_c, stage=2),
                )
                if denied:
                    stopped_reason = "slack_budget_denied"
                    break
                if out is not None:
                    slices_done += 1

        # Stage 3: Discounted UCB/Thompson Bandit over active targets
        while stopped_reason == "completed" and _budget_ok():
            self._maybe_refresh_tms()
            active = [st for st in self.targets.values() if st.status == "active"]
            if not active:
                break
            reopened_s0 = [st for st in active if st.stage == 0]
            if reopened_s0:
                chosen = reopened_s0[0]
                out, denied = self._execute_gated_slice(
                    chosen.conjecture_id,
                    0,
                    lambda _c=chosen.conjecture_id: self._run_stage0_zoo(_c),
                )
            else:
                reopened_s1 = [st for st in active if st.stage == 1]
                if reopened_s1:
                    chosen = reopened_s1[0]
                    out, denied = self._execute_gated_slice(
                        chosen.conjecture_id,
                        1,
                        lambda _c=chosen.conjecture_id: self._run_stage1_probe(_c),
                    )
                else:
                    tot_spent = self.total_spent_min()
                    evsi_s3 = (
                        self._rank_targets_evsi(
                            active,
                            remaining_budget_min=max(1.0, self.config.total_budget_min - tot_spent),
                        )
                        if self.config.use_evsi_allocator
                        else None
                    )
                    if evsi_s3:
                        chosen = evsi_s3[0]
                    elif self.config.enable_ev_mode and len(active) > 1:
                        base_evs = {
                            s.conjecture_id: s.posterior_net_ev(self.config)
                            for s in active
                        }
                        chosen = max(
                            active,
                            key=lambda s: s.acquisition_score(
                                tot_spent,
                                self.config,
                                rng=self.rng,
                                competitor_ev=max(
                                    (v for cid, v in base_evs.items() if cid != s.conjecture_id),
                                    default=0.0,
                                ),
                            ),
                        )
                    else:
                        chosen = max(
                            active,
                            key=lambda s: s.acquisition_score(tot_spent, self.config, rng=self.rng),
                        )
                    out, denied = self._execute_gated_slice(
                        chosen.conjecture_id,
                        3,
                        lambda _c=chosen.conjecture_id: self._run_stage2_or_3_slice(_c, stage=3),
                    )
            if denied:
                stopped_reason = "slack_budget_denied"
                break
            if out is not None:
                slices_done += 1

        return self.summary(
            slices_executed_this_run=slices_done,
            stopped_reason=stopped_reason,
        )

    def summary(
        self,
        *,
        slices_executed_this_run: int = 0,
        stopped_reason: str = "completed",
    ) -> SchedulerSummary:
        disproved = [c for c, s in self.targets.items() if s.status == "disproved"]
        demoted = [c for c, s in self.targets.items() if s.status == "demoted"]
        quarantined = [
            c
            for c, s in self.targets.items()
            if s.status in ("tight_quarantined", "verifier_control_failed")
        ]
        active = [c for c, s in self.targets.items() if s.status == "active"]
        alarm = bool(
            self.barrier_monitor is not None and getattr(self.barrier_monitor, "alarm_triggered", False)
        )
        denials = sum(1 for d in self.slack_decisions if not bool(d.get("admitted", True)))
        return SchedulerSummary(
            state_dir=self.state_dir,
            total_spent_min=round(self.total_spent_min(), 4),
            slices_executed_this_run=slices_executed_this_run,
            disproved_ids=sorted(disproved),
            demoted_ids=sorted(demoted),
            quarantined_ids=sorted(quarantined),
            active_ids=sorted(active),
            targets={cid: asdict(st) for cid, st in self.targets.items()},
            stopped_reason=stopped_reason,
            tms_reopened_ids=sorted(self.tms_reopened),
            barrier_alarm_triggered=alarm,
            slack_denials=denials,
        )
