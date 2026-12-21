"""Trusted OpenEvolve 0.4.1 Evaluator for GPU AlphaEvolve on PPT^2 (QIT-02, d = 4..9).

Executes each evolved candidate program inside a clean child Python process with full
RTX 4070 Ti SUPER GPU access (guaranteeing VRAM reclamation and fault isolation), then
grades every returned channel pair (J1, J2) with the 4-tier `PPT2Oracle` (exact CPTP+PPT
feasibility, raw + locally-filtered CCNR, GPU Gilbert/Frank-Wolfe separability witness,
and exact Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP).

Any independently verified counterexample is atomically archived with its full dual
certificate `(W, P, Q)` and/or invertible SLOCC filter `(F_A, F_B)` and cross-checked
through `Tier1QIT02PPT2MinimalDim.check_exact(...)`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from openevolve.evaluation_result import EvaluationResult

from ce_engine.conjectures.tier1_open.specs import Tier1QIT02PPT2MinimalDim
from ce_engine.qit.ppt2_oracle import (
    PPT2EvalReport,
    bh_covariant_ray_baseline,
    evaluate_ppt2_pair,
    repair_ppt_channel_np,
    verify_ppt_channel_exact,
)
from ce_engine.spec import ExactWitness

DEFAULT_DIMS: tuple[int, ...] = (4, 5, 6, 7, 8, 9)
DEFAULT_CANDIDATE_BUDGET_S = 35.0
DEFAULT_SUBPROCESS_TIMEOUT_S = 70.0


def _get_out_dir() -> Path:
    raw = os.environ.get("CE_QIT02_OUT_DIR", "")
    p = Path(raw) if raw else Path(__file__).resolve().parents[3] / "out" / "alphaevolve_qit02"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _get_dims() -> tuple[int, ...]:
    raw = os.environ.get("CE_QIT02_DIMS", "")
    if not raw.strip():
        return DEFAULT_DIMS
    parsed = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    return parsed or DEFAULT_DIMS


def _get_candidate_budget_s() -> float:
    raw = os.environ.get("CE_QIT02_CAND_BUDGET_S", "")
    try:
        val = float(raw)
        if math.isfinite(val) and val > 1.0:
            return val
    except ValueError:
        pass
    return DEFAULT_CANDIDATE_BUDGET_S


def _run_candidate_subprocess(
    program_path: str,
    dims: tuple[int, ...],
    budget_s: float,
    timeout_s: float,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]] | None, float, str]:
    """Run evolved program in an isolated child process and return {(d): (J1, J2)}."""
    runner_code = """
import importlib.util, json, sys, traceback
import numpy as np

prog_path = sys.argv[1]
dims = tuple(int(x) for x in sys.argv[2].split(",") if x)
budget_s = float(sys.argv[3])
out_npz = sys.argv[4]

try:
    spec = importlib.util.spec_from_file_location("evolved_ppt2_cand", prog_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create module spec for candidate")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "search_ppt2_channels"):
        raise AttributeError("Candidate module must define search_ppt2_channels(dims, time_budget_s, device)")
    res = mod.search_ppt2_channels(dims=dims, time_budget_s=budget_s, device=None)
    if not isinstance(res, dict):
        raise TypeError(f"search_ppt2_channels must return dict, got {type(res).__name__}")
    arrays = {}
    for d_key, pair in res.items():
        d_int = int(d_key)
        if not isinstance(pair, dict) or "J1" not in pair or "J2" not in pair:
            continue
        j1 = np.asarray(pair["J1"], dtype=np.complex128)
        j2 = np.asarray(pair["J2"], dtype=np.complex128)
        if j1.shape == (d_int * d_int, d_int * d_int) and j2.shape == (d_int * d_int, d_int * d_int):
            arrays[f"J1_{d_int}"] = j1
            arrays[f"J2_{d_int}"] = j2
    np.savez(out_npz, **arrays)
except Exception:
    traceback.print_exc()
    sys.exit(2)
"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ppt2_eval_") as td:
        out_npz = Path(td) / "cand_out.npz"
        script_file = Path(td) / "_runner.py"
        script_file.write_text(runner_code, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONSAFEPATH"] = "1"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        # Strip candidate directory from PYTHONPATH to prevent stdlib shadowing.
        cand_parent = str(Path(program_path).resolve().parent).lower()
        if "PYTHONPATH" in env:
            safe_entries = [
                p
                for p in env["PYTHONPATH"].split(os.pathsep)
                if p.strip() and str(Path(p.strip()).resolve()).lower() != cand_parent
            ]
            if safe_entries:
                env["PYTHONPATH"] = os.pathsep.join(safe_entries)
            else:
                env.pop("PYTHONPATH", None)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-P",
                    str(script_file),
                    str(program_path),
                    ",".join(str(d) for d in dims),
                    f"{budget_s:.2f}",
                    str(out_npz),
                ],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=max(timeout_s, budget_s + 25.0),
                env=env,
            )
        except subprocess.TimeoutExpired:
            return None, time.perf_counter() - t0, f"TIMEOUT after {timeout_s:.1f}s"

        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "unknown error").strip()[-1200:]
            return None, elapsed, f"CRASH rc={proc.returncode}:\n{err_tail}"
        if not out_npz.exists():
            return None, elapsed, "Candidate produced no output archive."

        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        with np.load(out_npz) as loaded:
            for d in dims:
                k1, k2 = f"J1_{d}", f"J2_{d}"
                if k1 in loaded and k2 in loaded:
                    out[d] = (
                        np.asarray(loaded[k1], dtype=np.complex128),
                        np.asarray(loaded[k2], dtype=np.complex128),
                    )
        return out, elapsed, "ok"


def _archive_breakthrough(
    d: int,
    j1: np.ndarray,
    j2: np.ndarray,
    report: PPT2EvalReport,
    program_path: str,
) -> dict[str, Any]:
    """Independently cross-verify via `Tier1QIT02PPT2MinimalDim.check_exact` and archive atomically."""
    # Ensure exact feasibility without drift before independent check_exact
    ok1, _, _ = verify_ppt_channel_exact(j1, d)
    ok2, _, _ = verify_ppt_channel_exact(j2, d)
    if not ok1:
        j1 = repair_ppt_channel_np(j1, d, iters=100)
    if not ok2:
        j2 = repair_ppt_channel_np(j2, d, iters=100)

    witness_data: dict[str, Any] = {"J1": j1, "J2": j2}
    if report.F_A is not None and report.F_B is not None:
        witness_data["F_A"] = report.F_A
        witness_data["F_B"] = report.F_B
    if report.dps2_cert is not None and report.dps2_cert.W is not None:
        witness_data["dps2_cert"] = {
            "W": report.dps2_cert.W,
            "P": report.dps2_cert.P,
            "Q": report.dps2_cert.Q,
            "side": report.dps2_cert.side,
        }

    spec = Tier1QIT02PPT2MinimalDim()
    exact_res = spec.check_exact(ExactWitness(kind="quantum_channel", n=d, data=witness_data))

    out_dir = _get_out_dir() / "breakthroughs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    stem = f"ppt2_d{d}_{ts}"
    npz_path = out_dir / f"{stem}.npz"
    save_dict: dict[str, np.ndarray] = {"J1": j1, "J2": j2}
    if report.F_A is not None and report.F_B is not None:
        save_dict["F_A"] = report.F_A
        save_dict["F_B"] = report.F_B
    if report.dps2_cert is not None and report.dps2_cert.W is not None:
        save_dict["W"] = report.dps2_cert.W
        if report.dps2_cert.P is not None:
            save_dict["P"] = report.dps2_cert.P
        if report.dps2_cert.Q is not None:
            save_dict["Q"] = report.dps2_cert.Q
    from typing import cast

    np.savez(str(npz_path), **cast(dict[str, Any], save_dict))

    meta = {
        "ts": datetime.now(UTC).isoformat(),
        "d": d,
        "independent_check_exact_valid": bool(exact_res.is_valid_in_X),
        "independent_is_counterexample": bool(exact_res.is_counterexample),
        "margin_lo": float(exact_res.margin_lo),
        "margin_hi": float(exact_res.margin_hi),
        "raw_ccnr_12": float(report.raw_ccnr_12),
        "filtered_ccnr_12": float(report.filtered_ccnr_12),
        "filter_cond_a": float(report.filter_cond_a),
        "filter_cond_b": float(report.filter_cond_b),
        "dps2_certified_margin": (
            float(report.dps2_cert.certified_margin) if report.dps2_cert is not None else None
        ),
        "dps2_status": report.dps2_cert.status if report.dps2_cert is not None else None,
        "npz_path": str(npz_path),
        "source_program": str(program_path),
    }
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _channel_cert_tag(fc: float, bh: float, edge_gap: float) -> str:
    """Return explicit certification provenance for a single input PPT channel."""
    tags: list[str] = []
    if fc > 1.005:
        tags.append("CCNR")
    if bh < -1e-4:
        tags.append("BH")
    if edge_gap > 1e-4:
        tags.append("EDGE")
    return "+".join(tags) if tags else "EB"


def _is_ccnr_non_eb_pair(r: PPT2EvalReport) -> bool:
    """Return True iff BOTH J1 and J2 are certified non-EB via filtered CCNR (fc > 1.005)."""
    return bool(r.filtered_ccnr_j1 > 1.005 and r.filtered_ccnr_j2 > 1.005)


def _is_non_eb_pair(r: PPT2EvalReport) -> bool:
    """Return True iff BOTH J1 and J2 have a strict non-entanglement-breaking certificate.

    Accepts any of three sound non-EB signals per channel:
      - Locally-filtered CCNR > 1.005,
      - Exact zero-trust-gap analytical Breuer-Hall witness Tr(W_BH rho) < -1e-4 (even & odd d >= 4),
      - Horodecki Range-Criterion edge gap > 1e-4.
    """
    j1_ent = r.filtered_ccnr_j1 > 1.005 or r.bh_witness_j1 < -1e-4 or r.edge_gap_j1 > 1e-4
    j2_ent = r.filtered_ccnr_j2 > 1.005 or r.bh_witness_j2 < -1e-4 or r.edge_gap_j2 > 1e-4
    return bool(j1_ent and j2_ent)


def _ray_excess_over_bh_covariant(r: PPT2EvalReport) -> float:
    """Positive excess of ray_ratio strictly beyond the provably-separable J_BH(d) o J_BH(d) ceiling."""
    if r.bdry_ray_ratio_12 <= 1e-4:
        return 0.0
    base = bh_covariant_ray_baseline(r.d)
    return float(max(0.0, r.bdry_ray_ratio_12 - base))


def _error_metrics(eval_s: float) -> dict[str, float]:
    return {
        "combined_score": 0.0,
        "best_sinkhorn_ccnr": 0.0,
        "best_filtered_ccnr": 0.0,
        "best_raw_ccnr": 0.0,
        "best_dps2_margin": -1.0,
        "best_fw_dist": 0.0,
        "best_edge_gap": 0.0,
        "best_ces_mu": 0.0,
        "best_ces_gap": -2.0,
        "best_ces_progress": 0.0,
        "min_ces_tail": 2.0,
        "best_bdry_ray_ratio": 0.0,
        "best_bdry_ray_excess": 0.0,
        "best_ccnr_non_eb_ray_ratio": 0.0,
        "best_odd_d_ray_ratio": 0.0,
        "best_bdry_p_crit": 0.0,
        "best_bdry_fc": 0.0,
        "min_bdry_bh": 1.0,
        "min_w_noise": 1.0,
        "min_rel_rank_12": 1.0,
        "n_valid_dims": 0.0,
        "n_non_eb_pairs": 0.0,
        "counterexample_found": 0.0,
        "eval_time_s": eval_s,
    }


def evaluate(program_path: str) -> EvaluationResult:
    """OpenEvolve entry point evaluating an evolved PPT^2 GPU candidate program."""
    dims = _get_dims()
    budget_s = _get_candidate_budget_s()
    t0 = time.perf_counter()

    cand_map, run_s, status = _run_candidate_subprocess(
        program_path,
        dims=dims,
        budget_s=budget_s,
        timeout_s=max(DEFAULT_SUBPROCESS_TIMEOUT_S, budget_s + 30.0),
    )
    if cand_map is None or not cand_map:
        eval_s = round(time.perf_counter() - t0, 3)
        eval_log = _get_out_dir() / "eval_history.jsonl"
        with eval_log.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": datetime.now(UTC).isoformat(),
                        "combined_score": 0.0,
                        "best_sinkhorn_ccnr": 0.0,
                        "best_filtered_ccnr": 0.0,
                        "best_raw_ccnr": 0.0,
                        "best_dps2_margin": -1.0,
                        "best_fw_dist": 0.0,
                        "best_edge_gap": 0.0,
                        "best_ces_mu": 0.0,
                        "best_ces_gap": -2.0,
                        "best_ces_progress": 0.0,
                        "min_ces_tail": 2.0,
                        "best_bdry_ray_ratio": 0.0,
                        "best_bdry_ray_excess": 0.0,
                        "best_ccnr_non_eb_ray_ratio": 0.0,
                        "best_odd_d_ray_ratio": 0.0,
                        "best_bdry_p_crit": 0.0,
                        "best_bdry_fc": 0.0,
                        "min_bdry_bh": 1.0,
                        "min_w_noise": 1.0,
                        "min_rel_rank_12": 1.0,
                        "n_valid_dims": 0,
                        "n_non_eb_pairs": 0,
                        "counterexample_found": False,
                        "eval_time_s": round(eval_s, 2),
                        "error": status[-600:],
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
        return EvaluationResult(
            metrics=_error_metrics(eval_s),
            artifacts={
                "diagnostics": (
                    f"Candidate execution failed ({status}) in {run_s:.2f}s. "
                    "Fix syntax/runtime/shape issues so `search_ppt2_channels(dims, time_budget_s, device)` "
                    "returns `{d: {'J1': (d^2, d^2), 'J2': (d^2, d^2)}}`."
                )
            },
        )

    reports: list[PPT2EvalReport] = []
    breakthrough_metas: list[dict[str, Any]] = []
    lines: list[str] = [f"Candidate runtime: {run_s:.2f}s | Evaluated dims: {sorted(cand_map)}"]

    for d in sorted(cand_map):
        j1, j2 = cand_map[d]
        rep = evaluate_ppt2_pair(
            j1,
            j2,
            d,
            allow_repair=True,
            max_repair_drift=1e-2,
            run_filter_gpu=True,
            filter_steps=45,
            run_fw_gpu=True,
            fw_iters=50,
            run_dps2=True,
            dps2_max_d=5,
            dps2_max_d_real=6,
        )
        reports.append(rep)
        if rep.is_verified_counterexample:
            meta = _archive_breakthrough(d, j1, j2, rep, program_path)
            if meta["independent_is_counterexample"]:
                breakthrough_metas.append(meta)

        dps_str = "n/a"
        if rep.dps2_cert is not None:
            dps_str = (
                f"raw={rep.dps2_cert.raw_value:+.5f},cert={rep.dps2_cert.certified_margin:+.5f}"
                f"[{rep.dps2_cert.status},side={rep.dps2_cert.side}]"
            )
        eb_tag = (
            ""
            if (not (rep.valid_j1 and rep.valid_j2) or _is_non_eb_pair(rep) or rep.is_verified_counterexample)
            else " [EB-EXCLUDED]"
        )
        edge_str = (
            f"{rep.edge_gap_12:.5f}({rep.edge_mode_12})"
            if rep.edge_gap_12 > 1e-5
            else f"{rep.edge_gap_12:.5f}"
        )
        c1_tag = _channel_cert_tag(rep.filtered_ccnr_j1, rep.bh_witness_j1, rep.edge_gap_j1)
        c2_tag = _channel_cert_tag(rep.filtered_ccnr_j2, rep.bh_witness_j2, rep.edge_gap_j2)
        j1_extra = (
            f",bh={rep.bh_witness_j1:+.3f},eg={rep.edge_gap_j1:.3f}"
            if rep.filtered_ccnr_j1 <= 1.005 and (rep.bh_witness_j1 < -1e-4 or rep.edge_gap_j1 > 1e-4)
            else ""
        )
        j2_extra = (
            f",bh={rep.bh_witness_j2:+.3f},eg={rep.edge_gap_j2:.3f}"
            if rep.filtered_ccnr_j2 <= 1.005 and (rep.bh_witness_j2 < -1e-4 or rep.edge_gap_j2 > 1e-4)
            else ""
        )
        ray_ex = _ray_excess_over_bh_covariant(rep)
        bdry_str = (
            f"ray={rep.bdry_ray_ratio_12:.4f}({rep.bdry_mode_12},ex={ray_ex:+.4f},pc={rep.bdry_p_crit_12:.4f},wn={rep.w_noise_12:.4f})"
            if rep.bdry_p_crit_12 > 1e-4
            else f"ray=0.0000(wn={rep.w_noise_12:.4f},bfc={rep.bdry_fc_12:.4f},bh={rep.bdry_bh_12:+.4f})"
        )
        lines.append(
            f"  d={d}: valid={rep.valid_j1 and rep.valid_j2}{eb_tag} "
            f"| J1(fc={rep.filtered_ccnr_j1:.4f}{j1_extra},rk={rep.rank_j1}/{rep.rank_j1_pt})[{c1_tag}] "
            f"| J2(fc={rep.filtered_ccnr_j2:.4f}{j2_extra},rk={rep.rank_j2}/{rep.rank_j2_pt})[{c2_tag}] "
            f"| J12({bdry_str}, rk={rep.rank_12}/{rep.rank_12_pt}, "
            f"ces_mu={rep.ces_mu_12:.4f}, ces_tail={rep.ces_tail_12:.4f}, "
            f"edge={edge_str}, fw_w={rep.fw_witness_val_12:+.5f}, dps2={dps_str})"
        )

    valid_reps = [r for r in reports if r.valid_j1 and r.valid_j2]
    if not valid_reps:
        eval_s = round(time.perf_counter() - t0, 3)
        eval_log = _get_out_dir() / "eval_history.jsonl"
        with eval_log.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": datetime.now(UTC).isoformat(),
                        "combined_score": 0.0,
                        "best_sinkhorn_ccnr": 0.0,
                        "best_filtered_ccnr": 0.0,
                        "best_raw_ccnr": 0.0,
                        "best_dps2_margin": -1.0,
                        "best_fw_dist": 0.0,
                        "best_edge_gap": 0.0,
                        "best_ces_mu": 0.0,
                        "best_ces_gap": -2.0,
                        "best_ces_progress": 0.0,
                        "min_ces_tail": 2.0,
                        "best_bdry_ray_ratio": 0.0,
                        "best_bdry_ray_excess": 0.0,
                        "best_ccnr_non_eb_ray_ratio": 0.0,
                        "best_odd_d_ray_ratio": 0.0,
                        "best_bdry_p_crit": 0.0,
                        "best_bdry_fc": 0.0,
                        "min_bdry_bh": 1.0,
                        "min_w_noise": 1.0,
                        "min_rel_rank_12": 1.0,
                        "n_valid_dims": 0,
                        "n_non_eb_pairs": 0,
                        "counterexample_found": False,
                        "eval_time_s": round(eval_s, 2),
                        "error": "no_valid_ppt_cptp_dims",
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
        return EvaluationResult(
            metrics=_error_metrics(eval_s),
            artifacts={"diagnostics": "\n".join(lines)},
        )

    # STRICT NON-EB GATING: exclude classical dephasing / EB-collapsed dims from heuristic
    # headline metrics (while ALWAYS honoring any independently verified counterexample!).
    non_eb_reps = [r for r in valid_reps if _is_non_eb_pair(r)]
    non_eb_pairs = len(non_eb_reps)
    score_reps = valid_reps if breakthrough_metas else non_eb_reps

    if breakthrough_metas:
        best_fc = max(r.filtered_ccnr_12 for r in score_reps)
        best_sk = max(r.sinkhorn_ccnr_12 for r in score_reps)
        best_raw = max(r.raw_ccnr_12 for r in score_reps)
        best_fw = max(r.fw_dist_12 for r in score_reps)
        best_edge_gap = max(r.edge_gap_12 for r in score_reps)
        best_ces_mu = max(r.ces_mu_12 for r in score_reps)
        best_ces_gap = max(r.ces_gap_12 for r in score_reps)
        best_ces_progress = max(r.ces_progress_12 for r in score_reps)
        min_ces_tail = min(r.ces_tail_12 for r in score_reps)
        best_bdry_ray_ratio = max(r.bdry_ray_ratio_12 for r in score_reps)
        best_bdry_ray_excess = max(_ray_excess_over_bh_covariant(r) for r in score_reps)
        ccnr_ray_vals = [r.bdry_ray_ratio_12 for r in score_reps if _is_ccnr_non_eb_pair(r)]
        best_ccnr_non_eb_ray_ratio = max(ccnr_ray_vals) if ccnr_ray_vals else 0.0
        odd_ray_vals = [r.bdry_ray_ratio_12 for r in score_reps if r.d % 2 == 1]
        best_odd_d_ray_ratio = max(odd_ray_vals) if odd_ray_vals else 0.0
        best_bdry_p_crit = max(r.bdry_p_crit_12 for r in score_reps)
        best_bdry_fc = max(r.bdry_fc_12 for r in score_reps)
        min_bdry_bh = min(r.bdry_bh_12 for r in score_reps)
        min_w_noise = min(r.w_noise_12 for r in score_reps)
        min_rel_rank_12 = min(
            min(r.rank_12, r.rank_12_pt) / float(r.d * r.d) for r in score_reps
        )
        dps_vals = [
            r.dps2_cert.certified_margin
            for r in score_reps
            if r.dps2_cert is not None and math.isfinite(r.dps2_cert.certified_margin)
        ]
        best_dps = max(dps_vals) if dps_vals else -0.25
        min_ce_d = min(int(m["d"]) for m in breakthrough_metas)
        combined = (
            1000.0
            + float(25 - min_ce_d)
            + best_fc
            + max(0.0, best_dps)
            + max(0.0, best_edge_gap)
        )
        lines.append(
            f"*** VERIFIED PPT^2 COUNTEREXAMPLE FOUND AT d={min_ce_d}! "
            f"Archived under {_get_out_dir() / 'breakthroughs'} ***"
        )
    elif not non_eb_reps:
        # All dims collapsed to EB (e.g. classical dephasing): heavy penalty, zero MAP-Elites lift!
        best_fc = 0.0
        best_sk = 0.0
        best_raw = 0.0
        best_fw = 0.0
        best_dps = -0.50
        best_edge_gap = 0.0
        best_ces_mu = 0.0
        best_ces_gap = -2.0
        best_ces_progress = 0.0
        min_ces_tail = 2.0
        best_bdry_ray_ratio = 0.0
        best_bdry_ray_excess = 0.0
        best_ccnr_non_eb_ray_ratio = 0.0
        best_odd_d_ray_ratio = 0.0
        best_bdry_p_crit = 0.0
        best_bdry_fc = 0.0
        min_bdry_bh = 1.0
        min_w_noise = 1.0
        min_rel_rank_12 = 1.0
        max_raw_any = max(r.raw_ccnr_12 for r in valid_reps)
        combined = 0.15 * min(1.0, max(0.0, max_raw_any))
        lines.append(
            "HINT: ALL dimensions collapsed to EB channels ([EB-EXCLUDED], fc <= 1.005 & edge_gap <= 1e-4) "
            "and were strictly zeroed out! Keep BOTH J1 and J2 genuinely bound-entangled "
            "(native GenTiles2 / QuadRes / low-rank PPT edge channels, NOT classical dephasing padding)."
        )
    else:
        best_fc = max(r.filtered_ccnr_12 for r in non_eb_reps)
        best_sk = max(r.sinkhorn_ccnr_12 for r in non_eb_reps)
        mean_sk = float(np.mean([r.sinkhorn_ccnr_12 for r in non_eb_reps]))
        best_raw = max(r.raw_ccnr_12 for r in non_eb_reps)
        best_fw = max(r.fw_dist_12 for r in non_eb_reps)
        best_fw_neg = max(-r.fw_witness_val_12 for r in non_eb_reps)
        best_edge_gap = max(r.edge_gap_12 for r in non_eb_reps)
        best_ces_mu = max(r.ces_mu_12 for r in non_eb_reps)
        best_ces_gap = max(r.ces_gap_12 for r in non_eb_reps)
        best_ces_progress = max(r.ces_progress_12 for r in non_eb_reps)
        min_ces_tail = min(r.ces_tail_12 for r in non_eb_reps)
        best_bdry_ray_ratio = max(r.bdry_ray_ratio_12 for r in non_eb_reps)
        best_bdry_ray_excess = max(_ray_excess_over_bh_covariant(r) for r in non_eb_reps)
        ccnr_ray_vals = [r.bdry_ray_ratio_12 for r in non_eb_reps if _is_ccnr_non_eb_pair(r)]
        best_ccnr_non_eb_ray_ratio = max(ccnr_ray_vals) if ccnr_ray_vals else 0.0
        odd_ray_vals = [r.bdry_ray_ratio_12 for r in non_eb_reps if r.d % 2 == 1]
        best_odd_d_ray_ratio = max(odd_ray_vals) if odd_ray_vals else 0.0
        best_bdry_p_crit = max(r.bdry_p_crit_12 for r in non_eb_reps)
        best_bdry_fc = max(r.bdry_fc_12 for r in non_eb_reps)
        min_bdry_bh = min(r.bdry_bh_12 for r in non_eb_reps)
        min_w_noise = min(r.w_noise_12 for r in non_eb_reps)
        min_rel_rank_12 = min(
            min(r.rank_12, r.rank_12_pt) / float(r.d * r.d) for r in non_eb_reps
        )
        dps_vals = [
            r.dps2_cert.certified_margin
            for r in non_eb_reps
            if r.dps2_cert is not None and math.isfinite(r.dps2_cert.certified_margin)
        ]
        best_dps = max(dps_vals) if dps_vals else -0.25
        mean_chan_strength = float(
            np.mean([min(r.filtered_ccnr_j1, r.filtered_ccnr_j2) for r in non_eb_reps])
        )

        # UNBLOCKED FRONTIER SCORING (calibrated against both the Filtered-CCNR <= 1.0 No-Go
        # AND the provably-separable Sp(d)-covariant J_BH(d) o J_BH(d) static plateau!):
        # 1. White-Noise-Stripped Boundary-Ray Gauge:
        #    - Static covariant J_BH o J_BH anchor (ray <= baseline) earns only modest baseline
        #      credit so untouched closed-form anchors cannot monopolize MAP-Elites!
        #    - Breaking STRICTLY ABOVE the covariant BH ceiling (ray_excess > 0) or driving live
        #      ray_ratio > 0 on CCNR-entangled (fc > 1.005) / odd-d pairs earns steep frontier lift!
        best_ray_rep = max(non_eb_reps, key=lambda r: (r.bdry_ray_ratio_12, _ray_excess_over_bh_covariant(r)))
        best_ray_base = bh_covariant_ray_baseline(best_ray_rep.d)
        covariant_anchor_cap = min(best_ray_base, max(0.0, best_ray_rep.bdry_ray_ratio_12))
        ray_term = (
            0.75 * covariant_anchor_cap
            + 6.00 * min(1.50, max(0.0, best_bdry_ray_excess))
            + 4.50 * min(1.50, max(0.0, best_ccnr_non_eb_ray_ratio))
            + 0.75 * min(1.00, max(0.0, best_odd_d_ray_ratio))
            + 0.40 * min(0.50, max(0.0, best_bdry_p_crit))
            + 1.00 * max(0.0, best_bdry_fc - 1.0)
        )
        # 2. Anti-cheat CES / Horodecki Range-Criterion progress & edge gap
        ces_term = 3.00 * min(2.0, max(0.0, best_ces_progress)) + 4.00 * min(0.50, max(0.0, best_edge_gap))
        # 3. Genuine negative FW witness & DPS-2 entanglement signal
        fw_term = 0.15 * min(0.15, best_fw) + 3.00 * max(0.0, best_fw_neg)
        dps_term = 2.50 * max(0.0, 0.05 + min(0.25, best_dps))
        # 4. Strongly-non-EB gated CES tail compression toward rank(J12) <= (d-1)^2 (immune to near-dephasing!)
        tail_scores: list[float] = []
        for r in non_eb_reps:
            ch_min = min(r.filtered_ccnr_j1, r.filtered_ccnr_j2)
            eb_gate_w = min(1.0, max(0.0, (ch_min - 1.015) / 0.06))
            tail_scores.append(eb_gate_w * max(0.0, 1.0 - min(1.0, r.ces_tail_12 / 0.50)))
        tail_compress_term = 0.90 * max(tail_scores) if tail_scores else 0.0
        # 5. Non-EB channel integrity + 6/6 coverage + small CCNR tie-breaker (demoted 5x from dead-end ceiling!)
        chan_bonus = 0.45 * min(1.35, mean_chan_strength)
        coverage_bonus = 0.30 * (float(non_eb_pairs) / float(len(valid_reps)))
        ccnr_tiebreak = 0.20 * min(1.0, best_sk) + 0.05 * min(1.0, mean_sk)
        feas_penalty = 0.02 * sum(1 for r in non_eb_reps if r.repaired_from_drift)

        combined = (
            ray_term
            + ces_term
            + fw_term
            + dps_term
            + tail_compress_term
            + chan_bonus
            + coverage_bonus
            + ccnr_tiebreak
            - feas_penalty
        )
        # Actionable, dimension-consistent mathematical guidance (never conflating metrics across dims!)
        if non_eb_pairs < len(valid_reps):
            lines.append(
                f"HINT: {len(valid_reps) - non_eb_pairs}/{len(valid_reps)} dims collapsed to EB [EB-EXCLUDED] "
                "and earned 0 score! Keep BOTH J1 and J2 certified non-EB (fc > 1.03, or exact BH/EDGE witness) "
                "and hard-filter EB replicas."
            )
        elif best_bdry_ray_excess > 1e-3 or best_ccnr_non_eb_ray_ratio > 1e-3:
            lead = max(
                non_eb_reps,
                key=lambda r: (
                    _ray_excess_over_bh_covariant(r)
                    + (r.bdry_ray_ratio_12 if _is_ccnr_non_eb_pair(r) else 0.0)
                ),
            )
            c1_t = _channel_cert_tag(lead.filtered_ccnr_j1, lead.bh_witness_j1, lead.edge_gap_j1)
            c2_t = _channel_cert_tag(lead.filtered_ccnr_j2, lead.bh_witness_j2, lead.edge_gap_j2)
            lines.append(
                f"HINT: SYMMETRY-BROKEN BOUNDARY-RAY EXCESS AT d={lead.d} "
                f"(ray={lead.bdry_ray_ratio_12:.4f}, excess={_ray_excess_over_bh_covariant(lead):+.4f} over BH ceiling, "
                f"pc={lead.bdry_p_crit_12:.4f}, wn={lead.w_noise_12:.4f}, J1={c1_t}, J2={c2_t}; "
                f"odd_d_ray={best_odd_d_ray_ratio:.4f}, ccnr_ray={best_ccnr_non_eb_ray_ratio:.4f})! "
                "Push ray_ratio -> 1.0+ (crossing 1.0 = Tr(W rho_12) < 0 = CERTIFIED COUNTEREXAMPLE) "
                "by deepening non-decomposable witness violation on rho_bdry while compressing w_noise!"
            )
        elif best_bdry_ray_ratio > 1e-4:
            c1_t = _channel_cert_tag(
                best_ray_rep.filtered_ccnr_j1, best_ray_rep.bh_witness_j1, best_ray_rep.edge_gap_j1
            )
            c2_t = _channel_cert_tag(
                best_ray_rep.filtered_ccnr_j2, best_ray_rep.bh_witness_j2, best_ray_rep.edge_gap_j2
            )
            lines.append(
                f"HINT: STATIC COVARIANT BREUER-HALL PLATEAU AT d={best_ray_rep.d} "
                f"(ray={best_ray_rep.bdry_ray_ratio_12:.4f} <= BH_base={best_ray_base:.4f}, "
                f"pc={best_ray_rep.bdry_p_crit_12:.4f}, wn={best_ray_rep.w_noise_12:.4f}, "
                f"J1={c1_t}[fc={best_ray_rep.filtered_ccnr_j1:.4f},bh={best_ray_rep.bh_witness_j1:+.3f}], "
                f"J2={c2_t}[fc={best_ray_rep.filtered_ccnr_j2:.4f},bh={best_ray_rep.bh_witness_j2:+.3f}]; "
                f"odd_d_ray={best_odd_d_ray_ratio:.4f}, ccnr_ray={best_ccnr_non_eb_ray_ratio:.4f})! "
                "J_BH inputs ARE genuinely certified bound-entangled despite fc < 1, BUT Sp(d)-covariant "
                "J_BH o J_BH is provably separable (excess=0.0). Break Sp(d) symmetry (non-unital/asymmetric "
                "J1 != J2 or rectangular M_d->M_6->M_d) to push ray_excess > 0 and unlock odd-d / CCNR ray leverage!"
            )
        elif best_ces_mu <= 1e-4 and best_edge_gap <= 1e-4:
            lines.append(
                f"HINT: Filtered-CCNR on rho_12 is PROVABLY <= 1.0 (Reduction+Kubo-Ando No-Go), BUT on "
                f"rho_bdry=(rho_12 - lmin_PPT*I)/(1 - d^2*lmin_PPT) it is UNBLOCKED! Current ray_ratio=0.0, "
                f"bdry_fc={best_bdry_fc:.4f}, bdry_bh={min_bdry_bh:+.4f}, min_ces_tail={min_ces_tail:.4f}. "
                "Attack UNBLOCKED witnesses: (1) drive rotated breuer_hall_witness_np(d) < 0 & realignment_norm(rho_bdry) > 1.0 "
                "on rho_bdry while shrinking w_noise; (2) compress CES tail & expel product states on d=6..9 via rectangular M_d->M_k->M_d!"
            )
        else:
            lines.append(
                f"HINT: LIVE CES PRODUCT-EXPULSION SIGNAL (ces_mu={best_ces_mu:.5f}, ces_prog={best_ces_progress:.4f}, "
                f"min_ces_tail={min_ces_tail:.4f}, edge={best_edge_gap:.5f}, ray_ratio={best_bdry_ray_ratio:.4f})! "
                "Combine Boundary-Ray penetration (p_crit/w_noise -> 1+) with Sylvester projector ascent + rectangular M_d->M_k->M_d!"
            )

    # Append compact telemetry line to persistent evaluation log
    eval_log = _get_out_dir() / "eval_history.jsonl"
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "combined_score": round(float(combined), 6),
        "best_sinkhorn_ccnr": round(float(best_sk), 6),
        "best_filtered_ccnr": round(float(best_fc), 6),
        "best_raw_ccnr": round(float(best_raw), 6),
        "best_dps2_margin": round(float(best_dps), 6),
        "best_fw_dist": round(float(best_fw), 6),
        "best_edge_gap": round(float(best_edge_gap), 6),
        "best_ces_mu": round(float(best_ces_mu), 6),
        "best_ces_gap": round(float(best_ces_gap), 6),
        "best_ces_progress": round(float(best_ces_progress), 6),
        "min_ces_tail": round(float(min_ces_tail), 6),
        "best_bdry_ray_ratio": round(float(best_bdry_ray_ratio), 6),
        "best_bdry_ray_excess": round(float(best_bdry_ray_excess), 6),
        "best_ccnr_non_eb_ray_ratio": round(float(best_ccnr_non_eb_ray_ratio), 6),
        "best_odd_d_ray_ratio": round(float(best_odd_d_ray_ratio), 6),
        "best_bdry_p_crit": round(float(best_bdry_p_crit), 6),
        "best_bdry_fc": round(float(best_bdry_fc), 6),
        "min_bdry_bh": round(float(min_bdry_bh), 6),
        "min_w_noise": round(float(min_w_noise), 6),
        "min_rel_rank_12": round(float(min_rel_rank_12), 4),
        "n_valid_dims": len(valid_reps),
        "n_non_eb_pairs": non_eb_pairs,
        "counterexample_found": bool(breakthrough_metas),
        "eval_time_s": round(time.perf_counter() - t0, 2),
    }
    with eval_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    return EvaluationResult(
        metrics={
            "combined_score": float(combined),
            "best_sinkhorn_ccnr": float(best_sk),
            "best_filtered_ccnr": float(best_fc),
            "best_raw_ccnr": float(best_raw),
            "best_dps2_margin": float(best_dps),
            "best_fw_dist": float(best_fw),
            "best_edge_gap": float(best_edge_gap),
            "best_ces_mu": float(best_ces_mu),
            "best_ces_gap": float(best_ces_gap),
            "best_ces_progress": float(best_ces_progress),
            "min_ces_tail": float(min_ces_tail),
            "best_bdry_ray_ratio": float(best_bdry_ray_ratio),
            "best_bdry_ray_excess": float(best_bdry_ray_excess),
            "best_ccnr_non_eb_ray_ratio": float(best_ccnr_non_eb_ray_ratio),
            "best_odd_d_ray_ratio": float(best_odd_d_ray_ratio),
            "best_bdry_p_crit": float(best_bdry_p_crit),
            "best_bdry_fc": float(best_bdry_fc),
            "min_bdry_bh": float(min_bdry_bh),
            "min_w_noise": float(min_w_noise),
            "min_rel_rank_12": float(min_rel_rank_12),
            "n_valid_dims": float(len(valid_reps)),
            "n_non_eb_pairs": float(non_eb_pairs),
            "counterexample_found": 1.0 if breakthrough_metas else 0.0,
            "eval_time_s": round(time.perf_counter() - t0, 3),
        },
        artifacts={"diagnostics": "\n".join(lines)},
    )
