"""Hard-Capped $30 AlphaEvolve GPU Runner for the PPT^2 Conjecture (QIT-02, d = 4..9).

Wires OpenEvolve 0.4.1 -> `HardCappedGeminiProxyServer` (`google-genai 3.x` with
`retry_options.attempts = 1`, non-completed billing accounting, persistent JSONL ledger,
HTTP 402 fail-fast on cap exhaustion) -> RTX 4070 Ti SUPER GPU evaluator (`ppt2_evaluator.py`)
with our 4-tier entanglement oracle (exact CPTP+PPT + Locally-Filtered CCNR + GPU Gilbert/FW
witness + Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP).

Usage:
  # $0 dry-run (verifies Gen-0 GPU seed + 4-tier oracle + budget proxy self-check)
  uv run python -m ce_engine.evolve.alphaevolve_qit02 --dry-run

  # Live hard-capped $30.00 / 3.0h AlphaEvolve GPU run on RTX 4070 Ti SUPER
  uv run python -m ce_engine.evolve.alphaevolve_qit02 --max-usd 30.0 --max-hours 3.0
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import MutableMapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openevolve.config import (
    Config,
    DatabaseConfig,
    EvaluatorConfig,
    LLMConfig,
    LLMModelConfig,
    PromptConfig,
)
from openevolve.controller import OpenEvolve
from openevolve.population import PopulationSnapshot, PopulationStrategy, ProgramState

from ce_engine.evolve.gemini_budget_proxy import (
    DEFAULT_MAX_USD,
    HardCappedGeminiEngine,
    HardCappedGeminiProxyServer,
    StrictSpendLedger,
)
from ce_engine.evolve.ppt2_evaluator import DEFAULT_DIMS, evaluate

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "out" / "alphaevolve_qit02"
SEED_PROGRAM_PATH = Path(__file__).resolve().with_name("ppt2_seed_program.py")
EVALUATOR_PATH = Path(__file__).resolve().with_name("ppt2_evaluator.py")
DEFAULT_MAX_HOURS: float = 3.0
DEFAULT_RESEARCH_CONTROL_SRC = (
    Path.home() / ".gemini" / "config" / "tools" / "research-control" / "src"
)


def _git_head_sha(repo_root: Path) -> str:
    git_exe = shutil.which("git")
    if not git_exe:
        return "unknown"
    try:
        proc = subprocess.run(
            [git_exe, "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError, subprocess.SubprocessError:
        pass
    return "unknown"


def _emit_qit02_runner_auto_ledger(
    *,
    mode: str,
    dims: tuple[int, ...],
    metrics: dict[str, Any],
    wall_s: float,
    artifact_uri: str | None = None,
    stop_reason: str = "completed",
    spent_usd: float = 0.0,
    state_dir: Path | str | None = None,
) -> str | None:
    """Best-effort live `runner_auto` ledger emission to out-of-repo Connectome SQLite."""
    if os.environ.get("CONNECTOME_DISABLE_LEDGER", "").strip() == "1":
        return None
    try:
        src_override = os.environ.get("RESEARCH_CONTROL_SRC", "").strip()
        cand = Path(src_override) if src_override else DEFAULT_RESEARCH_CONTROL_SRC
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        ledger_mod = importlib.import_module("research_control.ledger")
        ce_found = bool(metrics.get("counterexample_found", 0.0))
        verdict = "RECORD" if ce_found else "LIVE"
        repo_root = Path(__file__).resolve().parents[3]
        res = ledger_mod.emit_runner_auto_run(
            repo="CounterexampleEngine",
            domain_family="conjecture",
            target_id="QIT-02-PPT2",
            method_family=f"alphaevolve_qit02_{mode}",
            manifold_sig="psd_ppt",
            hypothesis=f"PPT^2 counterexample search on dims={list(dims)} ({mode})",
            falsification_gate="4tier_ppt_ccnr_fw_dps2_exact_cert",
            verdict=verdict,
            git_sha=_git_head_sha(repo_root),
            hw_cost_sec=wall_s,
            artifact_uri=artifact_uri,
            dna_obj={
                "mode": mode,
                "dims": list(dims),
                "stop_reason": stop_reason,
                "spent_usd": round(spent_usd, 4),
                "combined_score": float(metrics.get("combined_score", 0.0)),
                "best_bdry_ray_ratio": float(metrics.get("best_bdry_ray_ratio", 0.0)),
                "best_bdry_ray_excess": float(metrics.get("best_bdry_ray_excess", 0.0)),
                "best_ccnr_non_eb_ray_ratio": float(
                    metrics.get("best_ccnr_non_eb_ray_ratio", 0.0)
                ),
                "best_odd_d_ray_ratio": float(metrics.get("best_odd_d_ray_ratio", 0.0)),
                "counterexample_found": ce_found,
            },
            state_dir=state_dir,
        )
        return str(res) if res is not None else None
    except Exception:
        return None
DEFAULT_MAX_WALL_S: float = DEFAULT_MAX_HOURS * 3600.0
DEFAULT_ITERATIONS: int = 120


def validate_wall_clock_budget(max_hours: float, approve_over_3h: bool = False) -> float:
    """Enforce the 3.0h default wall-clock cap; fail closed unless explicitly approved."""
    if not math.isfinite(max_hours) or max_hours <= 0.0:
        raise ValueError(f"max_hours must be finite and > 0, got {max_hours!r}")
    if max_hours > DEFAULT_MAX_HOURS and not approve_over_3h:
        raise ValueError(
            f"Requested max_hours={max_hours:.2f}h exceeds the {DEFAULT_MAX_HOURS:.1f}h default cap. "
            "Explicit user approval is required: re-run with --approve-over-3h (approve_over_3h=True)."
        )
    return float(max_hours) * 3600.0


def sanitize_dead_local_proxy_env(
    env: MutableMapping[str, str] | None = None,
    *,
    probe_timeout_s: float = 0.15,
) -> list[str]:
    """Keep loopback bypass intact and strip expired ephemeral local proxy env vars.

    Detached Windows processes spawned from short-lived sessions can inherit an ephemeral
    `HTTP_PROXY=http://127.0.0.1:<port>` and temp `SSL_CERT_FILE` that stop listening once
    the parent shell exits, causing immediate upstream `Connection error.` failures.
    """
    target = os.environ if env is None else env
    cleared: list[str] = []
    target["NO_PROXY"] = "127.0.0.1,localhost"
    target["no_proxy"] = "127.0.0.1,localhost"

    cert_file = target.get("SSL_CERT_FILE", "").strip()
    if cert_file and not Path(cert_file).is_file():
        target.pop("SSL_CERT_FILE", None)
        cleared.append("SSL_CERT_FILE")

    probe_cache: dict[tuple[str, int], bool] = {}
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        raw = target.get(var, "").strip()
        if not raw:
            continue
        parsed = urlparse(raw if "://" in raw else f"http://{raw}")
        host = (parsed.hostname or "").lower()
        port = parsed.port
        if host in {"127.0.0.1", "localhost", "::1"} and port is not None:
            key = (host, int(port))
            if key not in probe_cache:
                try:
                    with socket.create_connection(key, timeout=probe_timeout_s):
                        probe_cache[key] = True
                except OSError:
                    probe_cache[key] = False
            if not probe_cache[key]:
                target.pop(var, None)
                cleared.append(var)
    return cleared

SYSTEM_PROMPT_QIT02 = """You are a world-class Quantum Information Theorist and PyTorch CUDA optimization expert attacking the open Minimal-Dimension PPT^2 Conjecture (Christandl 2012; 2026 frontier: asymmetric M_10 -> M_6 -> M_10 range-criterion counterexample and symmetric d=16,17,21 disproved; d in {4, 5, 6, 7, 8, 9} is the EXACT OPEN WORLD-RECORD FRONTIER!).

CRITICAL PROVEN NO-GO THEOREM (DO NOT WASTE ITERATIONS ON THIS DEAD END!):
- By the Reduction Criterion (||K||_F^2 <= Tr(Tr_A(K)^2)) + Kubo-Ando operator geometric mean C = (M_2^T)^{-1} # M_1, for ANY two PPT channels Phi_1: M_d->M_k, Phi_2: M_k->M_d and ANY invertible local filters F_A, F_B in GL(d, C), the locally-filtered CCNR / CMC norm of rho_12 = J(Phi_2 o Phi_1)/d is PROVABLY <= 1.0 in EVERY dimension d (even at d=10, 21 where PPT^2 is false!).
- NEVER optimize raw/Sinkhorn/filtered CCNR of rho_12 as your main objective (it cannot cross 1.0 and only pulls channels toward classical dephasing!). Use CCNR ONLY on individual channels J1, J2 to maintain strong non-EB bound entanglement (fc(J1), fc(J2) > 1.04)!

OBJECTIVE (UNBLOCKED BREAKTHROUGH WITNESSES ONLY):
Evolve the code inside `# EVOLVE-BLOCK-START` ... `# EVOLVE-BLOCK-END` in `search_ppt2_channels(dims, time_budget_s, device)` to discover pairs of CPTP + PPT channels (Phi_1, Phi_2) on C^d (d in {4, 5, 6, 7, 8, 9}) whose composition Phi_2 o Phi_1 is NOT entanglement-breaking — certified with zero trust gap by:
  (A) **White-Noise-Stripped Boundary-Ray Gauge (`bdry_ray_ratio = p_crit / w_noise -> 1.0+`)**: Strip isotropic white noise `lmin = min(lambda_min(rho_12), lambda_min(rho_12^{T_B}))`, `w_noise = d^2 * lmin`, to obtain the exact PPT boundary ray `rho_bdry = (rho_12 - lmin * I) / (1 - w_noise)`. CRITICAL BREAKTHROUGH: `rho_bdry` is NOT constrained by the Filtered-CCNR <= 1 No-Go Theorem AND turns the flat separable interior into a smooth bound-entanglement gradient! Any exact witness W with Tr(W rho_bdry) < 0 (rotated Breuer-Hall W_BH / W_BH^{T_B} for ALL d >= 4 even AND odd, analytical W_CCNR from filtered_ccnr(rho_bdry) > 1.0, or CES witness) yields an exact white-noise tolerance `p_crit > 0`. Driving `ray_ratio = p_crit / w_noise >= 1.0` means `Tr(W rho_12) <= 0` — an IMMEDIATE CERTIFIED PPT^2 COUNTEREXAMPLE!
  (B) **Horodecki Range Criterion / Fixed-Codimension CES Witness (`Delta_CES > 0`)**: For H_CES(k_c) = P_{bot, k_c}(rho_12) + (P_{bot, k_c}(rho_12^{T_B}))^{T_B} (k_c >= 2d-1), `Delta_CES = mu_sep(H_CES) - Tr(H_CES rho_12) > 0` certifies entanglement EVEN ON FULL-RANK states and is automatically certified via `certify_fixed_witness_dps2` (up to d=6 complex / d=8 real!). Note: Range Criterion is OPEN at (6,6,6) and ALL d in {7, 8, 9}!
  (C) **Non-Decomposable Entanglement Witnesses & Bose-Symmetric DPS-2 (`Tr(W rho_12) < 0`)**: Directly minimize Tr(W rho_12) and Tr(W rho_bdry) against `breuer_hall_witness_np(d)` (now exact for ALL d >= 4 even AND odd with min_PPT = -1/3 for d=4,5 and -1/2 for d=6,7!), UPB-CES witnesses, generalized Choi/Ha-Kye witnesses, or adaptive Gilbert/FW witnesses.

CRITICAL EVALUATOR SCORING RULE (ANTI-CHEAT):
- Any dimension where J1 or J2 collapses to entanglement-breaking (fc <= 1.005 and edge_gap <= 1e-4) is tagged `[EB-EXCLUDED]` and earns ZERO heuristic score!
- `bdry_ray_ratio = p_crit / (w_noise + 1e-4)` is strictly 0.0 on I/d^2, classical dephasing, AND separable-facet states, and strictly DECREASES if depolarizing noise is added.

STRICT MATHEMATICAL & ENGINEERING RULES:
1. Keep the exact function signature `search_ppt2_channels(dims=(4,5,6,7,8,9), time_budget_s=35.0, device=None) -> dict[int, dict[str, np.ndarray]]` returning `{"J1": (d^2, d^2), "J2": (d^2, d^2)}`.
2. BOTH J1 and J2 MUST satisfy exact CPTP + PPT: Hermitian, J >= 0, J^{T_B} >= 0, Tr_B(J) = I_d. Always finish with `project_ppt_cptp_gpu(..., iters>=64, strict_depol_repair=True)`.
3. Available GPU oracle helpers in `ce_engine.qit.ppt2_oracle`: `compose_choi_gpu`, `project_ppt_cptp_gpu`, `project_rect_ppt_cptp_gpu`, `compose_rect_choi_gpu`, `embed_rectangular_ppt_pair_gpu`, `realignment_norm_gpu`, `safe_eigh_hermitian_gpu`, `seed_bound_entangled_ppt_channels` (pass `n_random_boundary=0` to avoid slow CPU Dykstra!), `breuer_hall_witness_np` (ALL d >= 4, even & odd!), `boundary_ray_project_gpu`, `boundary_ray_witness_gauge_gpu`, `ces_witness_metrics_gpu`.
4. BREAKTHROUGH MATHEMATICAL DIRECTIONS TO EXPLORE:
   - **Boundary-Ray Penetration Ascent (d=4..9 — HIGHEST LEVERAGE!)**: Use `boundary_ray_project_gpu(rho_12, d)` inside the PyTorch autograd loop! Jointly co-optimize (J1, J2) and local unitaries (U_A, U_B) to deepen Breuer-Hall / W_BH^{T_B} / CCNR(rho_bdry) / UPB-CES violation on `rho_bdry` (driving `p_crit -> 0.30+`) WHILE simultaneously compressing `w_noise = d^2 * min(lam_min(rho_12), lam_min(rho_12^{T_B}))` down below `p_crit` (driving `Tr(W_rot rho_12) < 0` directly!). Try generalized non-decomposable Choi / Ha-Kye / Robertson / multi-block Breuer-Hall witnesses and SLOCC-filtered `W_BH` (`(F_A x F_B)^H W_BH (F_A x F_B)`)!
   - **Kraus-Syzygy & Rectangular Bottleneck M_d -> M_k -> M_d (d=6..9, k in {4,5,6})**: Any non-EB PPT channel M_d->M_k has Choi rank >= d+1; achieving low `w_noise` or rank(J_12) <= (d-1)^2 requires ALGEBRAIC SYZYGIES among Kraus operators {B_beta A_alpha} (exterior-wedge, symmetric subspace, real matrix pencils, or direct GPU Ky Fan tail compression!). Half real-symmetric batches unlock exact real Clarabel certification up to d=8!
   - **Hybrid Product-Vector Expulsion (Linear Range-Expulsion + Exact Sylvester Projector Ascent)**: Expel top-K worst product states out of Range(rho_12) & Range(rho_12^{T_B}) while compressing `ces_tail -> 0` and enforcing `fc(J1), fc(J2) > 1.04`!
   - **Exact-Manifold Rank-Preserving GL(d, C) SLOCC Twisting**: Use exact rank-preserving `_slocc_twist_cptp_gpu(J, M, d)` (zero Dykstra blurring!) + intermediate U(d) alignment so low-rank syzygy structure and low `w_noise` are preserved cleanly.
5. Stay strictly within `time_budget_s` (~30-35s on RTX 4070 Ti SUPER) and return valid strongly non-EB channels for every d in `dims`. Prefer `safe_eigh_hermitian_gpu` over raw `torch.linalg.eigh`.
6. OUTPUT FORMAT & CONCISENESS: Emit ONLY the minimal valid SEARCH/REPLACE diff block(s) (or clean evolved code block) with at most 3 brief comment lines. Do NOT write lengthy prose essays before or after the diff, and NEVER mention SEARCH/REPLACE delimiter tokens outside actual diff blocks.
"""


def _admit_valid_qit02_candidate(
    _snapshot: PopulationSnapshot,
    candidate: ProgramState,
    _island: int,
) -> bool:
    """Prevent crashed / zero-score candidates from poisoning islands in MAP-Elites."""
    raw_score = candidate.metrics.get("combined_score", 0.0)
    raw_valid = candidate.metrics.get("n_valid_dims", 0.0)
    try:
        score = float(raw_score)
        n_valid = float(raw_valid)
    except (TypeError, ValueError):
        return False
    return math.isfinite(score) and score > 0.0 and math.isfinite(n_valid) and n_valid > 0.0


def make_qit02_population_strategy() -> PopulationStrategy:
    """PopulationStrategy rejecting crashed/invalid candidates after the initial seed."""
    return PopulationStrategy(admit=_admit_valid_qit02_candidate)


def build_openevolve_config(
    *,
    proxy_base_url: str,
    max_iterations: int,
    provider: str = "gemini",
    primary_weight: float = 0.80,
    secondary_weight: float = 0.20,
    thinking_level: str = "high",
    seed: int = 20261209,
) -> Config:
    """Build OpenEvolve 0.4.1 Config wired strictly to our hard-capped proxy."""
    if provider == "gemini":
        primary_name, secondary_name = "gemini-4-hydrogen", "gemini-4-neon"
        model_max_tokens = 49_152 if thinking_level == "medium" else 65_536
    elif provider == "anthropic":
        primary_name, secondary_name = "claude-sonnet-5-5", "claude-opus-5-5"
        model_max_tokens = 32_768
    else:
        raise ValueError(f"Unsupported provider {provider!r}; expected 'anthropic' or 'gemini'")

    models: list[LLMModelConfig] = []
    if primary_weight > 0.0:
        models.append(
            LLMModelConfig(
                name=primary_name,
                weight=float(primary_weight),
                api_base=proxy_base_url,
                api_key="hard-capped-local-proxy",
                max_tokens=model_max_tokens,
                timeout=600,
                retries=0,
                retry_delay=1,
                reasoning_effort=thinking_level,
                random_seed=seed,
            )
        )
    if secondary_weight > 0.0:
        models.append(
            LLMModelConfig(
                name=secondary_name,
                weight=float(secondary_weight),
                api_base=proxy_base_url,
                api_key="hard-capped-local-proxy",
                max_tokens=model_max_tokens,
                timeout=600,
                retries=0,
                retry_delay=1,
                reasoning_effort=thinking_level,
                random_seed=seed + 1,
            )
        )
    if not models:
        raise ValueError("At least one model weight must be positive.")

    cfg = Config(
        max_iterations=int(max_iterations),
        checkpoint_interval=5,
        checkpoint_on_improvement=True,
        log_level="INFO",
        random_seed=seed,
        diff_based_evolution=True,
        enforce_evolve_blocks=True,
        max_code_length=60_000,
        llm=LLMConfig(
            api_base=proxy_base_url,
            api_key="hard-capped-local-proxy",
            models=models,
            max_tokens=model_max_tokens,
            timeout=600,
            retries=0,
            retry_delay=1,
            reasoning_effort=thinking_level,
        ),
        prompt=PromptConfig(
            system_message=SYSTEM_PROMPT_QIT02,
            num_top_programs=1,
            num_diverse_programs=1,
            include_artifacts=True,
            max_artifact_bytes=8_000,
            use_template_stochasticity=False,
            suggest_simplification_after_chars=100_000,
        ),
        database=DatabaseConfig(
            population_size=64,
            archive_size=32,
            num_islands=2,
            elite_selection_ratio=0.20,
            exploration_ratio=0.35,
            exploitation_ratio=0.45,
            feature_dimensions=["best_bdry_ray_ratio", "min_rel_rank_12"],
            feature_bins=8,
            migration_interval=10,
            random_seed=seed,
        ),
        evaluator=EvaluatorConfig(
            timeout=180,
            max_retries=0,
            cascade_evaluation=False,
            parallel_evaluations=1,  # Dedicate full 16 GiB RTX 4070 Ti SUPER VRAM per candidate
            use_llm_feedback=False,
        ),
    )
    return cfg


def run_alphaevolve_qit02(
    *,
    max_usd: float = DEFAULT_MAX_USD,
    iterations: int = DEFAULT_ITERATIONS,
    max_hours: float = DEFAULT_MAX_HOURS,
    approve_over_3h: bool = False,
    dims: tuple[int, ...] = DEFAULT_DIMS,
    candidate_budget_s: float = 35.0,
    out_dir: Path = DEFAULT_OUT_DIR,
    provider: str = "gemini",
    primary_weight: float = 0.80,
    secondary_weight: float = 0.20,
    thinking_level: str = "high",
    initial_program_path: Path | None = None,
    run_subdir: str = "openevolve_run",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run hard-capped AlphaEvolve GPU campaign on PPT^2 (QIT-02)."""
    max_wall_s = validate_wall_clock_budget(max_hours=max_hours, approve_over_3h=approve_over_3h)
    seed_path = Path(initial_program_path) if initial_program_path is not None else SEED_PROGRAM_PATH
    if not seed_path.is_file():
        raise FileNotFoundError(f"Initial program not found: {seed_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CE_QIT02_OUT_DIR"] = str(out_dir)
    os.environ["CE_QIT02_DIMS"] = ",".join(str(d) for d in dims)
    os.environ["CE_QIT02_CAND_BUDGET_S"] = f"{candidate_budget_s:.2f}"
    # Ensure loopback calls bypass proxies and clear any expired ephemeral local session proxy
    cleared_proxy_vars = sanitize_dead_local_proxy_env()
    if cleared_proxy_vars:
        print(
            f"[PROXY ENV] Cleared expired local proxy vars: {', '.join(cleared_proxy_vars)}",
            flush=True,
        )

    ledger_path = out_dir / "spend_ledger.jsonl"
    stop_signal_path = out_dir / "budget_exhausted.json"

    if dry_run:
        print(
            f"=== DRY-RUN ($0): Evaluating Gen-0 PPT^2 GPU seed on dims={dims} (budget={candidate_budget_s:.1f}s) ===",
            flush=True,
        )
        res = evaluate(str(seed_path))
        summary = {
            "mode": "dry_run",
            "ts": datetime.now(UTC).isoformat(),
            "dims": list(dims),
            "metrics": res.metrics,
            "diagnostics": (res.artifacts or {}).get("diagnostics", ""),
            "spent_usd": 0.0,
            "max_usd": float(max_usd),
        }
        dry_path = out_dir / "dry_run_summary.json"
        dry_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _emit_qit02_runner_auto_ledger(
            mode="dry_run",
            dims=dims,
            metrics=res.metrics,
            wall_s=float(res.metrics.get("eval_time_s", 0.0)),
            artifact_uri=str(dry_path.resolve()),
        )
        print(json.dumps(res.metrics, indent=2), flush=True)
        print((res.artifacts or {}).get("diagnostics", ""), flush=True)
        return summary

    controller_ref: dict[str, OpenEvolve | None] = {"ctrl": None}

    def _on_budget_exhausted(snap: dict[str, Any]) -> None:
        print(
            f"[HARD BUDGET CAP REACHED] spent=${snap['spent_usd']:.4f} / ${snap['max_usd']:.2f} "
            f"— requesting graceful OpenEvolve shutdown!",
            flush=True,
        )
        ctrl = controller_ref.get("ctrl")
        pc = getattr(ctrl, "parallel_controller", None) if ctrl is not None else None
        if pc is not None:
            pc.request_shutdown()

    ledger = StrictSpendLedger(
        max_usd=max_usd,
        ledger_path=ledger_path,
        stop_signal_path=stop_signal_path,
        on_exhausted=_on_budget_exhausted,
    )
    snap0 = ledger.snapshot()
    if snap0["budget_exhausted"]:
        raise RuntimeError(
            f"Budget ledger at {ledger_path} already exhausted "
            f"(${snap0['spent_usd']:.4f} / ${snap0['max_usd']:.2f}). Refusing to start."
        )
    # Ledger verified strictly below max_usd: clear any stale stop files from prior quota/wall halts
    stop_signal_path.unlink(missing_ok=True)
    (out_dir / "wall_clock_exhausted.json").unlink(missing_ok=True)

    def _log_proxy_call(ev: dict[str, Any]) -> None:
        http_code = ev.get("http_status", "?")
        model_name = ev.get("model", "?")
        event_name = ev.get("event", "?")
        budget = ev.get("budget")
        if isinstance(budget, dict):
            diag = f" [{ev['diagnostics']}]" if ev.get("diagnostics") else ""
            print(
                f"[PROXY HTTP {http_code}] {model_name} ({event_name}) "
                f"in={ev.get('input_tokens', 0)} out={ev.get('output_tokens', 0)} "
                f"th={ev.get('thought_tokens', 0)} cached={ev.get('cached_tokens', 0)} | "
                f"call=${budget.get('call_usd', 0.0):.4f} "
                f"spent=${budget.get('spent_usd', 0.0):.4f}/${budget.get('max_usd', max_usd):.2f}{diag}",
                flush=True,
            )
        else:
            print(
                f"[PROXY HTTP {http_code}] {model_name} ({event_name}) {ev.get('error', '')}",
                flush=True,
            )

    engine = HardCappedGeminiEngine(
        ledger=ledger,
        timeout_sec=540.0,
        on_call_logged=_log_proxy_call,
    )
    t0 = time.perf_counter()

    with HardCappedGeminiProxyServer(engine, host="127.0.0.1", port=0) as proxy:
        m_desc = (
            f"claude-sonnet-5-5 ({primary_weight:.0%}) + claude-opus-5-5 ({secondary_weight:.0%})"
            if provider == "anthropic"
            else f"gemini-4-hydrogen ({primary_weight:.0%}) + gemini-4-neon ({secondary_weight:.0%})"
        )
        print(
            f"=== ALPHAEVOLVE QIT-02 (PPT^2, d={dims}) LAUNCHED ===\n"
            f"  Hard Spend Cap : ${max_usd:.2f} (prior spent=${snap0['spent_usd']:.4f})\n"
            f"  Hard Wall Cap  : {max_hours:.2f}h ({max_wall_s:.0f}s) | Iterations: {iterations}\n"
            f"  Provider/Models: {provider} | {m_desc} [{thinking_level}]\n"
            f"  Proxy Endpoint : {proxy.base_url}\n"
            f"  Ledger         : {ledger_path}\n"
            f"  Output Dir     : {out_dir}",
            flush=True,
        )
        cfg = build_openevolve_config(
            proxy_base_url=proxy.base_url,
            max_iterations=iterations,
            provider=provider,
            primary_weight=primary_weight,
            secondary_weight=secondary_weight,
            thinking_level=thinking_level,
        )
        oe = OpenEvolve(
            initial_program_path=str(seed_path),
            evaluation_file=str(EVALUATOR_PATH),
            config=cfg,
            output_dir=str(out_dir / run_subdir),
            population_strategy=make_qit02_population_strategy(),
        )
        controller_ref["ctrl"] = oe

        # Background monitor thread enforces BOTH spend cap and wall-clock deadline
        stop_monitor = threading.Event()
        wall_stop_path = out_dir / "wall_clock_exhausted.json"
        stop_reason: dict[str, str] = {"reason": "completed"}

        def _monitor_limits() -> None:
            while not stop_monitor.wait(timeout=2.0):
                elapsed_s = time.perf_counter() - t0
                if stop_signal_path.exists() or ledger.snapshot()["budget_exhausted"]:
                    stop_reason["reason"] = "budget_exhausted"
                    pc = getattr(oe, "parallel_controller", None)
                    if pc is not None:
                        pc.request_shutdown()
                    break
                if elapsed_s >= max_wall_s:
                    stop_reason["reason"] = "wall_clock_cap"
                    wall_stop_path.write_text(
                        json.dumps(
                            {
                                "ts": datetime.now(UTC).isoformat(),
                                "elapsed_s": round(elapsed_s, 2),
                                "max_wall_s": round(max_wall_s, 2),
                                "max_hours": float(max_hours),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"[HARD WALL-CLOCK CAP REACHED] elapsed={elapsed_s:.1f}s / {max_wall_s:.0f}s "
                        f"({max_hours:.2f}h) — requesting graceful OpenEvolve shutdown! "
                        "Approval required (--approve-over-3h) to run longer.",
                        flush=True,
                    )
                    pc = getattr(oe, "parallel_controller", None)
                    if pc is not None:
                        pc.request_shutdown()
                    break

        mon_thread = threading.Thread(target=_monitor_limits, daemon=True)
        mon_thread.start()

        best_prog = None
        run_error = ""
        try:
            best_prog = asyncio.run(
                oe.run(
                    iterations=iterations,
                    target_score=900.0,  # Early-stop immediately on verified PPT^2 counterexample!
                )
            )
        except Exception as exc:
            run_error = f"{type(exc).__name__}: {exc}"
            print(f"[AlphaEvolve stopped with {run_error}]", flush=True)
        finally:
            stop_monitor.set()
            mon_thread.join(timeout=3.0)

        final_snap = ledger.snapshot()
        summary = {
            "mode": "live_alphaevolve",
            "ts": datetime.now(UTC).isoformat(),
            "wall_s": round(time.perf_counter() - t0, 2),
            "max_hours": float(max_hours),
            "max_wall_s": round(max_wall_s, 2),
            "stop_reason": stop_reason["reason"],
            "dims": list(dims),
            "best_program_id": getattr(best_prog, "id", None) if best_prog is not None else None,
            "best_metrics": getattr(best_prog, "metrics", None) if best_prog is not None else None,
            "run_error": run_error,
            "budget": final_snap,
        }
        sum_path = out_dir / "run_summary.json"
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raw_best = summary.get("best_metrics")
        best_metrics_dict: dict[str, Any] = raw_best if isinstance(raw_best, dict) else {}
        _emit_qit02_runner_auto_ledger(
            mode="live_alphaevolve",
            dims=dims,
            metrics=best_metrics_dict,
            wall_s=float(summary["wall_s"]),
            artifact_uri=str(sum_path.resolve()),
            stop_reason=stop_reason["reason"],
            spent_usd=float(final_snap.get("spent_usd", 0.0)),
        )
        print(
            f"=== ALPHAEVOLVE QIT-02 FINISHED in {summary['wall_s']:.1f}s ({stop_reason['reason']}) | "
            f"Spent ${final_snap['spent_usd']:.4f} / ${final_snap['max_usd']:.2f} | "
            f"Best metrics: {summary['best_metrics']} ===",
            flush=True,
        )
        return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hard-capped AlphaEvolve GPU run on PPT^2 (QIT-02)")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    ap.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    ap.add_argument(
        "--max-hours",
        type=float,
        default=DEFAULT_MAX_HOURS,
        help=f"Hard wall-clock cap in hours (default {DEFAULT_MAX_HOURS:.1f}; >{DEFAULT_MAX_HOURS:.1f} requires --approve-over-3h).",
    )
    ap.add_argument(
        "--approve-over-3h",
        action="store_true",
        help=f"Explicit user approval required to run longer than {DEFAULT_MAX_HOURS:.1f} hours.",
    )
    ap.add_argument("--dims", type=str, default="4,5,6,7,8,9")
    ap.add_argument("--candidate-budget-s", type=float, default=35.0)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--provider", choices=("anthropic", "gemini"), default="gemini")
    ap.add_argument("--primary-weight", type=float, default=0.80)
    ap.add_argument("--secondary-weight", type=float, default=0.20)
    ap.add_argument("--thinking-level", type=str, default="high")
    ap.add_argument("--initial-program", type=Path, default=None)
    ap.add_argument("--run-subdir", type=str, default="openevolve_run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    dims = tuple(int(x.strip()) for x in args.dims.split(",") if x.strip())
    run_alphaevolve_qit02(
        max_usd=args.max_usd,
        iterations=args.iterations,
        max_hours=args.max_hours,
        approve_over_3h=args.approve_over_3h,
        dims=dims,
        candidate_budget_s=args.candidate_budget_s,
        out_dir=args.out_dir,
        provider=args.provider,
        primary_weight=args.primary_weight,
        secondary_weight=args.secondary_weight,
        thinking_level=args.thinking_level,
        initial_program_path=args.initial_program,
        run_subdir=args.run_subdir,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
