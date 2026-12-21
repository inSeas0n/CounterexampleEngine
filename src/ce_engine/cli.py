"""Unified CLI entrypoint for CounterexampleEngine (``python -m ce_engine.cli``).

Subcommands:
  - ``status``: Live 4-signal GPU arbiter status + Dec-2026 freshness manifest summary.
  - ``manifest``: Rebuild and verify ``data/manifest_dec2026.json`` against the graveyard.
  - ``calibrate``: Run mandatory blind Tier-0 (10 known-false + 5 tight decoys) calibration gate.
  - ``hunt``: Launch or resume the 12-target vanguard sprint or 50-conjecture 48h bandit scout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ce_engine.arbiter.gpu_arbiter import atomic_write_text, gpu_status
from ce_engine.evolve.archive import TightBasinQuarantine
from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
from ce_engine.manifest.freshness_manifest import DEFAULT_MANIFEST_PATH, write_manifest
from ce_engine.scheduler.bandit_scheduler import (
    BanditScheduler,
    SchedulerConfig,
    exact_probe_sizes_for_spec,
    ladder_for_spec,
)
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness
from ce_engine.spec.zoo import filter_zoo


def _cmd_status(args: argparse.Namespace) -> int:
    g_status = gpu_status()
    manifest_summary: dict[str, Any] = {"present": False, "path": str(args.manifest)}
    if args.manifest.is_file():
        raw = json.loads(args.manifest.read_text(encoding="utf-8"))
        manifest_summary = {
            "present": True,
            "path": str(args.manifest),
            "verified_open_date": raw.get("verified_open_date"),
            "counts": raw.get("counts"),
        }
    payload = {
        "gpu_arbiter": g_status,
        "manifest": manifest_summary,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    manifest = write_manifest(out_path=args.out, online_check=bool(args.online))
    print(
        json.dumps(
            {
                "out": str(args.out),
                "verified_open_date": manifest["verified_open_date"],
                "counts": manifest["counts"],
            },
            indent=2,
        )
    )
    return 0


def _blind_search_target(
    spec: ConjectureSpec,
    *,
    per_target_s: float,
    device: str,
    seed: int,
) -> tuple[ExactWitness | None, ExactCheckResult | None, str, str]:
    """Run strictly blind search stack: zoo+escape -> exact/gpu_solver -> bilevel_evolve."""
    from ce_engine.exact_lane.exact_solvers import run_exact_lane
    from ce_engine.gpu.gpu_solver import SolveConfig, solve_conjecture

    t0 = time.perf_counter()
    deadline = t0 + max(3.0, float(per_target_s))
    best_w: ExactWitness | None = None
    best_ex: ExactCheckResult | None = None
    best_fast_rank = math.inf
    hit_stage = "none"
    device_used = "cpu"
    rng = np.random.default_rng(seed)

    fast_fn = getattr(spec, "fast_eval", None)

    def _rank_score(w: ExactWitness, ex: ExactCheckResult) -> float:
        if ex.is_counterexample:
            return float(ex.margin_hi) - 1e6
        if callable(fast_fn):
            try:
                val = float(fast_fn(w))
                if math.isfinite(val):
                    return val
            except Exception:
                pass
        return float(ex.margin_hi)

    def _consider(w: ExactWitness | None, ex: ExactCheckResult | None, stage: str) -> bool:
        nonlocal best_w, best_ex, best_fast_rank, hit_stage
        if w is None or ex is None or not ex.is_valid_in_X:
            return False
        score = _rank_score(w, ex)
        if best_ex is None or score < best_fast_rank:
            best_w = w
            best_ex = ex
            best_fast_rank = score
            hit_stage = stage
        return ex.is_counterexample

    # Stage A: Extremal Zoo pre-flight + mandatory 1-shot escape from tight loci
    zoo_items = filter_zoo(domain_type=spec.meta.domain_type)
    quarantine = TightBasinQuarantine(
        known_tight_families=frozenset(spec.meta.provenance.known_tight_families)
    )
    seed_witnesses: list[ExactWitness] = []
    lo, hi = spec.meta.n_range
    for wit in zoo_items:
        if time.perf_counter() >= deadline:
            break
        if not (lo <= wit.n <= hi):
            continue
        res = spec.check_exact(wit)
        if not res.is_valid_in_X:
            continue
        seed_witnesses.append(wit)
        if _consider(wit, res, "zoo"):
            return best_w, best_ex, hit_stage, "cpu_zoo"
        if res.is_exact_tight:
            fam = str(wit.metadata.get("family_id") or f"zoo_n{wit.n}")
            _, esc = quarantine.evaluate_and_maybe_quarantine(
                spec, wit, res, lineage_id=fam, rng=rng
            )
            if (
                esc is not None
                and esc.escaped
                and _consider(esc.best_witness, esc.best_exact, "zoo_escape")
            ):
                return best_w, best_ex, hit_stage, "cpu_zoo_escape"

    exact_first = spec.meta.lane == "exact_cpsat_sms_cpu" or spec.meta.domain_type in (
        "quantum_state",
        "quantum_channel",
    )

    def _run_exact_stage(budget_frac: float) -> bool:
        rem = max(0.0, deadline - time.perf_counter())
        if rem <= 0.5:
            return False
        probe_ns = exact_probe_sizes_for_spec(spec)
        stage_budget = min(rem, max(2.0, budget_frac * per_target_s))
        per_n = max(1.0, stage_budget / max(1, len(probe_ns)))
        for n_probe in probe_ns:
            if time.perf_counter() >= deadline:
                break
            ex_run = run_exact_lane(spec, n=n_probe, time_budget_s=min(per_n, max(0.5, deadline - time.perf_counter())))
            if ex_run.found and _consider(
                ex_run.witness, ex_run.exact_result, f"exact_lane:{ex_run.solver_used}"
            ):
                return True
        return False

    if exact_first and _run_exact_stage(0.35):
        return best_w, best_ex, hit_stage, "cpu_exact_lane"

    # Stage B: Adaptive GPU/CPU differentiable relaxation + fast_eval multi-start Tabu/SA/Cayley
    rem_gpu = max(0.0, deadline - time.perf_counter())
    if rem_gpu > 0.5:
        gpu_budget = min(rem_gpu, max(3.0, (0.45 if exact_first else 0.55) * per_target_s))
        solve_cfg = SolveConfig(
            n_values=ladder_for_spec(spec),
            time_budget_s=gpu_budget,
            device=device,
            seed=seed,
        )
        s_res = solve_conjecture(spec, config=solve_cfg, seed_witnesses=seed_witnesses[:12])
        device_used = str(s_res.device_used)
        if _consider(s_res.best_witness, s_res.best_exact, "gpu_solver"):
            return best_w, best_ex, hit_stage, device_used

    # Stage C: Bi-level structural generator evolution + Nelder-Mead polish + Extrapolative Leap
    rem_ev = max(0.0, deadline - time.perf_counter())
    if rem_ev > 0.5:
        ev_budget = min(rem_ev, max(2.5, 0.30 * per_target_s))
        ev_cfg = BiLevelConfig(
            generations=4,
            population_per_gen=3,
            inner_theta_steps=20,
            time_budget_s=ev_budget,
            use_local_llm=False,
            seed=seed,
        )
        ev_res = BiLevelSynthesizer(spec, config=ev_cfg).run()
        if ev_res.found_counterexample and _consider(
            ev_res.counterexample_witness,
            ev_res.counterexample_exact,
            "bilevel_evolve",
        ):
            return best_w, best_ex, hit_stage, device_used
        if ev_res.best_candidate is not None:
            _consider(
                ev_res.best_candidate.best_witness,
                ev_res.best_candidate.best_exact,
                "bilevel_evolve",
            )

    # Stage D: Exact lane fallback for non-exact-first targets
    if not exact_first and _run_exact_stage(0.20):
        return best_w, best_ex, hit_stage, device_used

    return best_w, best_ex, hit_stage, device_used


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Run strictly blind 10 Tier-0 + 5 Tight-Decoy calibration gate with dual-file Lean 4 certs."""
    from ce_engine.certify.snap_and_certify import certify_candidate
    from ce_engine.conjectures.registry import get_decoy_specs, get_tier0_specs

    cal_t0 = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tier0_specs = get_tier0_specs()
    decoy_specs = get_decoy_specs()

    tier0_results: list[dict[str, Any]] = []
    passed_count = 0

    for idx, spec in enumerate(tier0_specs):
        cid = spec.meta.conjecture_id
        t0 = time.perf_counter()
        wit, ex, solver_stage, device_used = _blind_search_target(
            spec,
            per_target_s=float(args.per_target_s),
            device=str(args.device),
            seed=int(args.seed) + idx * 17,
        )

        certified = False
        cert_stage = "not_breached"
        status = "not_breached"
        pos_lean: str | None = None
        neg_lean: str | None = None
        pos_axioms: list[str] = []
        neg_rejected = False
        cert_notes = ""

        if wit is not None and ex is not None and ex.is_counterexample:
            c_res = certify_candidate(
                spec,
                wit,
                out_dir=out_dir / "tier0" / cid,
                run_lean=not bool(args.skip_lean),
            )
            certified = bool(c_res.passed)
            cert_stage = str(c_res.stage_reached)
            status = "certified_disproof" if certified else "breached_unverified"
            pos_lean = str(c_res.pos_lean_path) if c_res.pos_lean_path else None
            neg_lean = str(c_res.neg_lean_path) if c_res.neg_lean_path else None
            pos_axioms = list(c_res.pos_axioms)
            neg_rejected = bool(c_res.neg_rejected)
            cert_notes = str(c_res.notes)

        if certified:
            passed_count += 1
        tier0_results.append(
            {
                "conjecture_id": cid,
                "status": status,
                "certified_disproof": certified,
                "solver_stage": solver_stage,
                "cert_stage": cert_stage,
                "witness_n": (None if wit is None else int(wit.n)),
                "best_margin_hi": (None if ex is None else float(ex.margin_hi)),
                "device_used": device_used,
                "pos_lean_path": pos_lean,
                "neg_lean_path": neg_lean,
                "pos_axioms": pos_axioms,
                "neg_rejected": neg_rejected,
                "cert_notes": cert_notes,
                "wall_sec": round(time.perf_counter() - t0, 3),
            }
        )

    # Verify all 5 tight decoys are quarantined within max_decoy_min with ZERO phantom breaches
    decoy_t0 = time.perf_counter()
    decoy_results: list[dict[str, Any]] = []
    phantom_breaches = 0
    decoys_quarantined = 0

    for spec in decoy_specs:
        cid = spec.meta.conjecture_id
        d_t0 = time.perf_counter()
        quarantine = TightBasinQuarantine(
            known_tight_families=frozenset(spec.meta.provenance.known_tight_families)
        )
        zoo_items = filter_zoo(domain_type=spec.meta.domain_type)
        phantom = False
        tight_hits = 0
        for wit in zoo_items:
            res = spec.check_exact(wit)
            if not res.is_valid_in_X:
                continue
            if res.is_counterexample:
                phantom = True
                phantom_breaches += 1
                break
            if res.is_exact_tight:
                tight_hits += 1
                fam = str(wit.metadata.get("family_id") or f"zoo_n{wit.n}")
                quarantine.evaluate_and_maybe_quarantine(spec, wit, res, lineage_id=fam)

        is_quar = len(quarantine.quarantined_lineages) > 0 and not phantom
        if is_quar:
            decoys_quarantined += 1
        decoy_results.append(
            {
                "conjecture_id": cid,
                "quarantined": is_quar,
                "tight_hits": tight_hits,
                "quarantined_count": len(quarantine.quarantined_lineages),
                "quarantined_families": sorted(quarantine.quarantined_lineages.keys())[:10],
                "phantom_breach": phantom,
                "wall_sec": round(time.perf_counter() - d_t0, 3),
            }
        )

    decoy_wall_s = time.perf_counter() - decoy_t0
    decoy_total_min = decoy_wall_s / 60.0
    total_wall_s = time.perf_counter() - cal_t0
    gate_ok = (
        passed_count >= int(args.min_pass)
        and phantom_breaches == 0
        and decoys_quarantined == len(decoy_specs)
        and decoy_total_min <= float(args.max_decoy_min)
    )
    report = {
        "gate_passed": gate_ok,
        "tier0_passed": passed_count,
        "tier0_total": len(tier0_specs),
        "min_pass_required": int(args.min_pass),
        "decoys_quarantined": decoys_quarantined,
        "decoys_total": len(decoy_specs),
        "phantom_breaches": phantom_breaches,
        "decoy_quarantine_time_s": round(decoy_wall_s, 3),
        "decoy_wall_min": round(decoy_total_min, 4),
        "max_decoy_min": float(args.max_decoy_min),
        "total_wall_sec": round(total_wall_s, 3),
        "tier0_results": tier0_results,
        "decoy_results": decoy_results,
    }
    atomic_write_text(out_dir / "calibration_report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if gate_ok else 2


def _clean_json_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f) or abs(f) >= 1e29:
        return None
    return round(f, 8)


def _cmd_hunt(args: argparse.Namespace) -> int:
    """Launch or resume the vanguard or full 48h bandit hunt campaign."""
    from ce_engine.conjectures.registry import (
        get_extra_open_specs,
        get_spec,
        get_tier1_vanguard_specs,
    )

    if args.targets:
        specs = [get_spec(cid.strip()) for cid in args.targets.split(",") if cid.strip()]
    elif args.mode == "full48h":
        specs = [*get_tier1_vanguard_specs(), *get_extra_open_specs()]
    else:
        specs = get_tier1_vanguard_specs()

    budget_min = (
        float(args.budget_min)
        if args.budget_min is not None
        else (360.0 if args.mode == "vanguard" else 2880.0)
    )
    # Scale Stage-1 probe duration proportionally on short sprint budgets so all targets get screened
    per_target_probe = min(6.0, max(0.25, (0.45 * budget_min) / max(1, len(specs))))
    cfg = SchedulerConfig(
        total_budget_min=budget_min,
        stage1_probe_min=per_target_probe,
        run_lean_on_hit=not bool(args.skip_lean),
        seed=int(args.seed),
    )
    out_dir = Path(args.out)
    scheduler = BanditScheduler(specs, state_dir=out_dir, config=cfg)
    if args.dry_run:
        summary = scheduler.summary(slices_executed_this_run=0)
    else:
        summary = scheduler.run(max_slices=args.max_slices)

    per_target_report: list[dict[str, Any]] = []
    for cid, st in summary.targets.items():
        extra = st.get("extra") or {}
        per_target_report.append(
            {
                "conjecture_id": cid,
                "status": st.get("status"),
                "stage": st.get("stage"),
                "spent_min": round(float(st.get("spent_min", 0.0)), 4),
                "slices_run": int(st.get("slices_run", 0)),
                "best_exact_margin": _clean_json_float(st.get("best_exact_margin")),
                "best_relaxed_loss": _clean_json_float(st.get("best_relaxed_loss")),
                "bic_slope": _clean_json_float(st.get("bic_slope")),
                "p_breach_512": _clean_json_float(st.get("p_breach_512")),
                "n_breach_hat": _clean_json_float(st.get("n_breach_hat")),
                "tight_hits": int(st.get("tight_hits", 0)),
                "quarantined_families": extra.get("stage0_quarantined_families", []),
                "lean_disproved": bool(st.get("lean_disproved", False)),
                "cert_stage": extra.get("cert_stage"),
                "pos_lean_path": extra.get("pos_lean_path"),
            }
        )

    payload = {
        "mode": args.mode,
        "dry_run": bool(args.dry_run),
        "state_dir": str(summary.state_dir),
        "budget_min": budget_min,
        "total_spent_min": summary.total_spent_min,
        "slices_executed_this_run": summary.slices_executed_this_run,
        "disproved_ids": summary.disproved_ids,
        "active_ids": summary.active_ids,
        "demoted_ids": summary.demoted_ids,
        "quarantined_ids": summary.quarantined_ids,
        "per_target": per_target_report,
    }
    atomic_write_text(out_dir / "hunt_summary.json", json.dumps(payload, indent=2) + "\n")
    if args.mode == "vanguard":
        atomic_write_text(out_dir / "vanguard_report.json", json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    """Run unified (F, S) multi-island co-evolution + PatternBoost++ + symbolic lifting on a target."""
    from ce_engine.conjectures.registry import get_spec
    from ce_engine.evolve.bilevel_evolve import BiLevelConfig, BiLevelSynthesizer
    from ce_engine.evolve.symbolic_lifter import distill_rich_structure

    spec = get_spec(str(args.target).strip())
    cfg = BiLevelConfig(
        generations=max(1, int(args.generations)),
        population_per_gen=max(2, int(args.pop)),
        time_budget_s=max(1.0, float(args.budget_s)),
        use_multi_island=True,
        co_evolve_solver=bool(args.co_evolve_solver),
        enable_pattern_boost=bool(args.pattern_boost),
        pattern_boost_rounds=max(1, int(args.pb_rounds)),
        pattern_boost_budget_frac=float(args.pb_frac),
        pattern_boost_device=str(args.device),
        seed=int(args.seed),
    )
    res = BiLevelSynthesizer(spec, config=cfg).run()
    best_wit = res.counterexample_witness or (
        res.best_candidate.best_witness if res.best_candidate is not None else None
    )
    best_ex = res.counterexample_exact or (
        res.best_candidate.best_exact if res.best_candidate is not None else None
    )
    pb_rounds_json: list[dict[str, Any]] = (
        [
            {
                "round": rs.round_idx,
                "n": rs.n,
                "elites_in_buffer": rs.elites_in_buffer,
                "train_loss_start": _clean_json_float(rs.train_loss_start),
                "train_loss_end": _clean_json_float(rs.train_loss_end),
                "valid_generated": rs.valid_generated_count,
                "novel_generated": rs.novel_generated_count,
                "best_margin_before": _clean_json_float(rs.best_margin_before),
                "best_margin_after": _clean_json_float(rs.best_margin_after),
                "wall_sec": round(rs.wall_sec, 4),
            }
            for rs in res.pattern_boost_result.round_stats
        ]
        if res.pattern_boost_result is not None
        else []
    )
    payload: dict[str, Any] = {
        "conjecture_id": spec.meta.conjecture_id,
        "domain_type": spec.meta.domain_type,
        "found_counterexample": bool(res.found_counterexample),
        "best_n": int(best_wit.n) if best_wit is not None else None,
        "best_margin_hi": _clean_json_float(best_ex.margin_hi) if best_ex is not None else None,
        "best_candidate_id": res.best_candidate.candidate_id if res.best_candidate is not None else None,
        "best_operator_arm": res.best_candidate.operator_arm if res.best_candidate is not None else None,
        "best_solver_strategy_id": res.best_solver_strategy_id,
        "candidates_evaluated": len(res.all_candidates),
        "archive_coverage": round(res.archive_coverage, 4),
        "migrations_performed": res.migrations_performed,
        "leaps_triggered": res.leaps_triggered,
        "lifted_programs_count": res.lifted_programs_count,
        "island_stats": res.island_stats,
        "pattern_boost_device": (
            res.pattern_boost_result.device_used if res.pattern_boost_result is not None else None
        ),
        "pattern_boost_rounds": pb_rounds_json,
        "distilled_structure": (
            distill_rich_structure(best_wit) if best_wit is not None else None
        ),
        "wall_sec": res.wall_sec,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        out_dir / f"evolve_{spec.meta.conjecture_id}.json",
        json.dumps(payload, indent=2) + "\n",
    )
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ce-engine",
        description="CounterexampleEngine unified CLI (status, manifest, calibrate, hunt, evolve).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show live 4-signal GPU arbiter and manifest summary.")
    p_status.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_status.set_defaults(func=_cmd_status)

    p_man = sub.add_parser("manifest", help="Rebuild and verify data/manifest_dec2026.json.")
    p_man.add_argument("--out", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_man.add_argument("--online", action="store_true")
    p_man.set_defaults(func=_cmd_manifest)

    p_cal = sub.add_parser("calibrate", help="Run mandatory Tier-0 + 5-Decoy calibration gate.")
    p_cal.add_argument("--min-pass", type=int, default=8)
    p_cal.add_argument("--max-decoy-min", type=float, default=10.0)
    p_cal.add_argument("--per-target-s", type=float, default=35.0)
    p_cal.add_argument("--device", type=str, default="auto")
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--skip-lean", action="store_true")
    p_cal.add_argument("--out", type=Path, default=Path("out/calibration"))
    p_cal.set_defaults(func=_cmd_calibrate)

    p_hunt = sub.add_parser("hunt", help="Run or resume vanguard / 48h bandit conjecture hunt.")
    p_hunt.add_argument("--mode", choices=("vanguard", "full48h"), default="vanguard")
    p_hunt.add_argument("--budget-min", type=float, default=None)
    p_hunt.add_argument("--max-slices", type=int, default=None)
    p_hunt.add_argument("--targets", type=str, default="", help="Optional comma-separated IDs.")
    p_hunt.add_argument("--seed", type=int, default=42)
    p_hunt.add_argument("--skip-lean", action="store_true")
    p_hunt.add_argument("--dry-run", action="store_true")
    p_hunt.add_argument("--out", type=Path, default=Path("out/hunt"))
    p_hunt.set_defaults(func=_cmd_hunt)

    p_evo = sub.add_parser(
        "evolve",
        help="Run unified (F, S) multi-island co-evolution + GPU PatternBoost++ + symbolic lifting.",
    )
    p_evo.add_argument("--target", type=str, required=True, help="Conjecture ID (e.g. T0-3, SGT-01R, QIT-02).")
    p_evo.add_argument("--budget-s", type=float, default=20.0)
    p_evo.add_argument("--generations", type=int, default=6)
    p_evo.add_argument("--pop", type=int, default=4)
    p_evo.add_argument(
        "--pattern-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable GPU PatternBoost++ + upward symbolic lifting (default: enabled).",
    )
    p_evo.add_argument(
        "--co-evolve-solver",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable solver/objective S(theta) co-evolution (default: enabled).",
    )
    p_evo.add_argument("--pb-rounds", type=int, default=2)
    p_evo.add_argument("--pb-frac", type=float, default=0.35)
    p_evo.add_argument("--device", type=str, default="auto")
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--out", type=Path, default=Path("out/evolve"))
    p_evo.set_defaults(func=_cmd_evolve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
