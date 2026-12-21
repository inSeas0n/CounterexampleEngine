"""Pre-certification Manifold Mirage Needle-Tester Gate for CounterexampleEngine.

Optionally bridges ``ce_engine`` hot leads into a CPU-only 6-manifold mirage
needle-tester (when ``research_control`` is installed or ``RESEARCH_CONTROL_SRC``
is configured) before spending Lean 4 / Arb certification cycles, failing open
gracefully in standalone environments.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ce_engine.certify.flywheel_trace import emit_flywheel_failure_record
from ce_engine.certify.snap_and_certify import CertifyResult
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness

DEFAULT_RESEARCH_CONTROL_SRC = (
    Path.home() / ".gemini" / "config" / "tools" / "research-control" / "src"
)

_KIND_TO_MANIFOLD: dict[str, str] = {
    "birkhoff": "birkhoff",
    "doubly_stochastic": "birkhoff",
    "stochastic_matrix": "birkhoff",
    "psd": "psd_ppt",
    "psd_ppt": "psd_ppt",
    "density_matrix": "psd_ppt",
    "choi_matrix": "psd_ppt",
    "ppt_state": "psd_ppt",
    "sphere": "sphere",
    "spherical_code": "sphere",
    "grassmannian": "grassmannian",
    "subspace_packing": "grassmannian",
    "graph_adj": "graph_adj",
    "adjacency_matrix": "graph_adj",
    "lattice_basis": "lattice_basis",
}


def _import_mirage_module() -> Any | None:
    src_override = os.environ.get("RESEARCH_CONTROL_SRC", "").strip()
    cand = Path(src_override) if src_override else DEFAULT_RESEARCH_CONTROL_SRC
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
    try:
        return importlib.import_module("research_control.mirage")
    except ImportError:
        return None


def infer_manifold_for_witness(spec: ConjectureSpec, witness: ExactWitness) -> str | None:
    kind_key = witness.kind.strip().lower()
    if kind_key in _KIND_TO_MANIFOLD:
        return _KIND_TO_MANIFOLD[kind_key]
    meta_manifold = str(witness.metadata.get("manifold_sig", "")).strip().lower()
    if meta_manifold in _KIND_TO_MANIFOLD:
        return _KIND_TO_MANIFOLD[meta_manifold]
    domain = str(getattr(spec.meta.provenance, "domain", "")).strip().lower()
    if (
        domain in {"qit", "quantum"}
        and isinstance(witness.data, np.ndarray)
        and witness.data.ndim == 2
    ):
        return "psd_ppt"
    return None


def screen_witness_mirage(
    spec: ConjectureSpec,
    witness: ExactWitness,
    *,
    emit_ledger: bool = True,
    state_dir: Path | str | None = None,
    flywheel_trace_path: Path | str | None = None,
    freeze_ledger_path: Path | str | None = None,
) -> CertifyResult | None:
    """Run the 2-second CPU mirage needle-tester; return failed CertifyResult iff KILLED_MIRAGE.

    Returns ``None`` when the witness passes (or does not map to one of the 6 manifolds /
    ``research_control`` is not installed), allowing normal ``certify_candidate`` to proceed.
    """
    if os.environ.get("CE_DISABLE_MIRAGE_GATE", "").strip() == "1":
        return None
    manifold = infer_manifold_for_witness(spec, witness)
    if manifold is None:
        return None
    if not isinstance(witness.data, (np.ndarray, list, tuple)):
        return None
    arr = np.asarray(witness.data)
    if arr.ndim < 2 or arr.size == 0:
        return None

    mirage_mod = _import_mirage_module()
    if mirage_mod is None:
        return None

    origin_dtype = "float32" if arr.dtype in (np.float32, np.complex64) else "float64"
    kind_key = witness.kind.strip().lower()
    d_a = witness.metadata.get("d_a")
    d_b = witness.metadata.get("d_b")
    if (
        d_a is None
        and d_b is None
        and kind_key == "ppt_state"
        and arr.ndim == 2
        and arr.shape[0] == arr.shape[1]
        and arr.shape[0] >= 4
    ):
        side = math.isqrt(int(arr.shape[0]))
        if side * side == int(arr.shape[0]):
            d_a = side
            d_b = side
    expected_trace = witness.metadata.get("expected_trace")
    if expected_trace is None and kind_key == "choi_matrix" and d_a is not None:
        expected_trace = float(d_a)
    cfg = mirage_mod.MirageConfig(
        origin_dtype=origin_dtype,
        d_a=int(d_a) if d_a is not None else None,
        d_b=int(d_b) if d_b is not None else None,
        expected_trace=float(expected_trace) if expected_trace is not None else None,
    )

    def _spec_exact_eval(mat: np.ndarray) -> float:
        probe_wit = ExactWitness(
            kind=witness.kind,
            n=witness.n,
            data=mat,
            metadata=dict(witness.metadata),
        )
        chk = spec.check_exact(probe_wit)
        if not chk.is_valid_in_X:
            # Signal out-of-domain probe (not "conjecture holds") so open-interior leads
            # near excluded Birkhoff corners are not misclassified as corner collapse.
            return float("nan")
        # CounterexampleEngine convention: f(x) >= 0 holds, margin_hi < 0 is a counterexample.
        # Negate margin_hi to map directly onto mirage.py's margin > 0 violation convention.
        return -float(chk.margin_hi)

    mres = mirage_mod.run_mirage_probe(
        manifold=manifold,
        witness=arr,
        exact_eval=_spec_exact_eval,
        config=cfg,
        target_id=spec.meta.conjecture_id,
        repo="CounterexampleEngine",
        domain_family="conjecture",
        method_family="ce_pre_certify_gate",
        emit_ledger=emit_ledger,
        state_dir=state_dir,
    )
    if mres.verdict == "KILLED_MIRAGE":
        reason = f"Mirage needle-test killed ({manifold}): {', '.join(mres.kill_codes)}"
        killed_res = CertifyResult(
            passed=False,
            stage_reached="mirage_needle_gate",
            exact_result=ExactCheckResult(
                is_valid_in_X=False,
                margin_lo=0.0,
                margin_hi=0.0,
                reason=reason,
            ),
            wall_sec=float(mres.elapsed_ms) / 1000.0,
            notes=reason,
        )
        if flywheel_trace_path is not None:
            emit_flywheel_failure_record(
                flywheel_trace_path,
                spec=spec,
                witness=witness,
                result=killed_res,
                manifold=manifold,
                kill_codes=list(mres.kill_codes),
                freeze_ledger_path=freeze_ledger_path,
            )
        return killed_res
    return None


def filter_tms_active_targets(
    target_ids: list[str] | tuple[str, ...],
    *,
    state_dir: Path | str | None = None,
    relations_path: Path | str | None = None,
    fail_open: bool = True,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Wave 3.1 (#2) dred-tms active queue filter (fail-open if unavailable).

    Returns ``(active_target_ids, blocked_target_reasons)`` where each blocked
    target carries its deterministic ``reasons``, ``class_members``, and optional
    ``proof_dag`` / ``reduction_chain`` from ``dred-tms.exe``.
    """
    ordered = [str(t) for t in target_ids]
    if not ordered or os.environ.get("CE_DISABLE_TMS_FILTER", "").strip() == "1":
        return ordered, {}

    src_override = os.environ.get("RESEARCH_CONTROL_SRC", "").strip()
    cand = Path(src_override) if src_override else DEFAULT_RESEARCH_CONTROL_SRC
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
    try:
        tms_mod = importlib.import_module("research_control.tms_bridge")
    except ImportError:
        if fail_open:
            return ordered, {}
        raise

    return tms_mod.filter_active_queue(
        ordered,
        state_dir=state_dir,
        relations_path=relations_path,
        fail_open=fail_open,
    )
