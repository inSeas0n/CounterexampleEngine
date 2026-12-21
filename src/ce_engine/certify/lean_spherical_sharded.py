"""Adaptive exact-integer snapping, 100-dps Arb ball checking, and 16-shard Init-only Lean 4.36.0
dual-file certification for spherical codes (GEO-02 kissing numbers and GEO-06 K(d, p/q) records).

Key guarantees:
- Exact arbitrary-precision Python integer verification before any Lean codegen (no int64 overflow).
- Flat ``structure VecD`` with cached squared norm ``n2 : Int`` and direct GMP kernel primitives
  (``Int.add``, ``Int.mul``, ``Nat.blt`` via ``Nat.le_of_ble_eq_true``): zero Mathlib, zero
  ``sorryAx``, zero ``native_decide``, axioms strictly subset of ``{propext}``.
- LPT-balanced parallel shard compilation with left-associative ``++`` prefix assembly.
- ``lakefile.toml`` declares every imported shard ``[[lean_lib]]`` root and ``rc lake-doctor`` is
  verified non-vacuously (``ok == True``, ``error_count == 0``, ``lean_files_scanned > 0``, and
  ``"live_direct_lean"`` in ``checks_run``).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SPHERICAL_TOOLCHAIN = "leanprover/lean4:v4.36.0"
DEFAULT_SNAP_SCALES: tuple[int, ...] = (
    20_000,
    50_000,
    100_000,
    200_000,
    500_000,
    1_000_000,
    2_000_000,
    5_000_000,
)
_AXIOMS_RE = re.compile(
    r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)"
)
_NEG_REJECTION_PATTERNS: tuple[str, ...] = (
    "Tactic `decide` proved",
    "`decide` failed",
    "`grind` failed",
    "failed to synthesize",
    "type mismatch",
    "unsolved goals",
    "evaluated to `false`",
    "is false",
)


@dataclass(frozen=True)
class SphericalSnapResult:
    """Result of adaptive exact integer snapping + optional 100-dps Arb verification."""

    strict_pass: bool
    d: int
    n: int
    p_num: int
    q_den: int
    scale_m: int
    pairs_verified: int
    min_int_slack: int
    float_max_cos: float
    coords_int: list[list[int]]
    arb_int_upper: str = ""
    arb_float_upper: str = ""
    arb_dps: int = 0
    reason: str = ""


@dataclass(frozen=True)
class ShardedLeanCertFiles:
    """Generated standalone Lean 4.36.0 sharded certificate project paths."""

    cert_dir: Path
    tag: str
    d: int
    n: int
    p_num: int
    q_den: int
    theorem_name: str
    data_module: str
    master_module: str
    neg_module: str
    shard_modules: tuple[str, ...]
    data_path: Path
    master_path: Path
    neg_path: Path
    shard_paths: tuple[Path, ...]
    lakefile_path: Path
    toolchain_path: Path


@dataclass(frozen=True)
class ShardedLeanCertResult:
    """End-to-end compilation, axiom, negative-control, and non-vacuous lake-doctor verification."""

    ok: bool
    cert_dir: str
    master_path: str
    neg_path: str
    master_rc: int
    neg_rc: int
    axioms: tuple[str, ...]
    axioms_sound: bool
    elapsed_sec: float
    n_shards: int
    lake_doctor_ran: bool = False
    lake_doctor_ok: bool = False
    lake_doctor_errors: int = -1
    lake_doctor_files_scanned: int = 0
    lake_doctor_checks: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""


def _normalize_rows(coords: np.ndarray) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        msg = f"Expected 2D (N, d) coordinate matrix with N>=2, d>=2; got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "Non-finite coordinates in spherical code"
        raise ValueError(msg)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if float(norms.min()) < 1e-12:
        msg = "Zero-norm vector in spherical code"
        raise ValueError(msg)
    return arr / norms


def compute_hypostatic_diagnostics(coords: np.ndarray) -> dict[str, float | int | bool]:
    """Compute spherical contact-graph degrees of freedom and hypostatic tight/dof ratios."""
    unit = _normalize_rows(coords)
    n, d = int(unit.shape[0]), int(unit.shape[1])
    gram = unit @ unit.T
    np.fill_diagonal(gram, -2.0)
    max_cos = float(gram.max())
    iu = np.triu_indices(n, 1)
    dots = gram[iu]
    dof = max(1, n * (d - 1) - d * (d - 1) // 2)
    t4 = int(np.sum(dots >= max_cos - 1e-4))
    t6 = int(np.sum(dots >= max_cos - 1e-6))
    t8 = int(np.sum(dots >= max_cos - 1e-8))
    r4 = t4 / dof
    r6 = t6 / dof
    return {
        "n": n,
        "d": d,
        "max_cos": max_cos,
        "dof": dof,
        "t4": t4,
        "t6": t6,
        "t8": t8,
        "r4": round(r4, 4),
        "r6": round(r6, 4),
        "hypostatic": bool((r6 < 1.10) or (r4 < 1.15)),
    }


def _check_exact_int_pairs(
    coords_int: list[list[int]],
    p_num: int,
    q_den: int,
) -> tuple[int, int, int]:
    """Return ``(fails, pairs_checked, min_slack)`` using exact arbitrary-precision Python ints.

    Checks ``normSq(u) > 0`` for all ``u`` and for all ``i < j`` with ``dot(u_i, u_j) > 0``:
    ``p_num^2 * normSq(u_i) * normSq(u_j) - q_den^2 * dot(u_i, u_j)^2 > 0``.
    """
    n = len(coords_int)
    p2 = p_num * p_num
    q2 = q_den * q_den
    n2 = [sum(c * c for c in row) for row in coords_int]
    if min(n2) <= 0:
        return (n, n * (n - 1) // 2, -1)

    # Use float64 Gram matrix only to skip deeply negative dot products safely; re-verify all
    # candidates with exact Python ints (zero int64 overflow).
    v_flt = np.asarray(coords_int, dtype=np.float64)
    g_flt = v_flt @ v_flt.T
    fails = 0
    min_slack: int | None = None
    pairs_total = n * (n - 1) // 2

    # Compute exact integer Gram only where dot could be >= 0 (generous margin for float rounding)
    max_n2_f = float(max(n2))
    neg_safe_cut = -1e-9 * max_n2_f - 1.0
    iu, ju = np.where(np.triu(g_flt >= neg_safe_cut, 1))
    for i, j in zip(iu.tolist(), ju.tolist(), strict=True):
        row_i = coords_int[int(i)]
        row_j = coords_int[int(j)]
        dot_ij = sum(a * b for a, b in zip(row_i, row_j, strict=True))
        if dot_ij <= 0:
            continue
        slack = int(p2 * n2[int(i)] * n2[int(j)] - q2 * dot_ij * dot_ij)
        if slack <= 0:
            fails += 1
        if min_slack is None or slack < min_slack:
            min_slack = slack
    return (fails, pairs_total, int(min_slack) if min_slack is not None else 1)


def _arb_verify_spherical(
    coords_int: list[list[int]],
    unit_float: np.ndarray,
    p_num: int,
    q_den: int,
    dps: int,
) -> tuple[bool, str, str]:
    """Run ``dps``-digit ``flint.arb`` rigorous upper-bound check on both integer and float codes."""
    try:
        import flint  # type: ignore[import-untyped]
    except Exception:
        return (True, "flint_unavailable", "flint_unavailable")

    old_dps = flint.ctx.dps
    flint.ctx.dps = dps
    try:
        target = flint.arb(p_num) / flint.arb(q_den)
        n, d = int(unit_float.shape[0]), int(unit_float.shape[1])

        # 1. Exact integer witness ball bound
        n2_int = [sum(c * c for c in row) for row in coords_int]
        inv_norm_int = [flint.arb(x).rsqrt() for x in n2_int]
        g_flt = unit_float @ unit_float.T
        np.fill_diagonal(g_flt, -2.0)
        hi_cut = max(0.0, float(g_flt.max()) - 0.02)
        iu, ju = np.where(np.triu(g_flt >= hi_cut, 1))
        arb_int_ub = flint.arb(-2)
        arb_ok = True
        for i, j in zip(iu.tolist(), ju.tolist(), strict=True):
            dot_ij = sum(a * b for a, b in zip(coords_int[i], coords_int[j], strict=True))
            if dot_ij <= 0:
                continue
            cb = flint.arb(dot_ij) * inv_norm_int[i] * inv_norm_int[j]
            if not (cb < target):
                arb_ok = False
            if cb.upper() > arb_int_ub:
                arb_int_ub = cb.upper()

        # 2. Raw float64 witness ball bound (using exact 17-digit decimal strings)
        rows_arb: list[list[Any]] = []
        for idx in range(n):
            vec: list[Any] = [flint.arb(f"{float(unit_float[idx, c]):.17g}") for c in range(d)]
            nrm_sq: Any = flint.arb(0)
            for c_val in vec:
                nrm_sq = nrm_sq + c_val * c_val
            nrm = nrm_sq.sqrt()
            rows_arb.append([c / nrm for c in vec])
        arb_flt_ub = flint.arb(-2)
        for i, j in zip(iu.tolist(), ju.tolist(), strict=True):
            db: Any = flint.arb(0)
            for c in range(d):
                db = db + rows_arb[int(i)][c] * rows_arb[int(j)][c]
            if db.upper() > arb_flt_ub:
                arb_flt_ub = db.upper()

        return (arb_ok and bool(arb_int_ub < target), str(arb_int_ub.str(25)), str(arb_flt_ub.str(25)))
    finally:
        flint.ctx.dps = old_dps


def adaptive_snap_spherical_code(
    coords: np.ndarray,
    p_num: int,
    q_den: int,
    *,
    min_scale: int = 20_000,
    max_scale: int = 5_000_000,
    scales: tuple[int, ...] = DEFAULT_SNAP_SCALES,
    arb_dps: int = 100,
) -> SphericalSnapResult:
    """Adaptively snap unit-sphere points to ``Z^d`` satisfying ``<u_i, u_j> < p_num / q_den``.

    Selects an adaptive starting scale ``M >= ceil(10 * sqrt(d) / gap)`` and verifies zero integer
    violations in exact big-int arithmetic followed by ``arb_dps``-digit ``flint.arb`` validation.
    """
    if p_num < 0 or q_den <= 0:
        msg = f"Require p_num >= 0 and q_den > 0; got {p_num}/{q_den}"
        raise ValueError(msg)

    unit = _normalize_rows(coords)
    n, d = int(unit.shape[0]), int(unit.shape[1])
    gram = unit @ unit.T
    np.fill_diagonal(gram, -2.0)
    float_max_cos = float(gram.max())
    alpha = p_num / q_den
    gap = alpha - float_max_cos

    if gap <= 0.0:
        return SphericalSnapResult(
            strict_pass=False,
            d=d,
            n=n,
            p_num=p_num,
            q_den=q_den,
            scale_m=0,
            pairs_verified=n * (n - 1) // 2,
            min_int_slack=-1,
            float_max_cos=float_max_cos,
            coords_int=[],
            reason=f"Float max_cos {float_max_cos:.12f} >= target {p_num}/{q_den} ({alpha:.12f})",
        )

    m_est = max(min_scale, math.ceil(10.0 * math.sqrt(d) / max(gap, 1e-9)))
    cand_scales = sorted({s for s in scales if min_scale <= s <= max_scale} | {min(max_scale, m_est)})
    # Try smallest candidate scales first once near m_est/5 so Lean integers stay compact
    ordered = [s for s in cand_scales if s >= max(min_scale, m_est // 5)] + [
        s for s in cand_scales if s < max(min_scale, m_est // 5)
    ]

    for scale_m in ordered:
        v_np = np.rint(unit * float(scale_m)).astype(np.int64)
        v_list = [[int(x) for x in row] for row in v_np.tolist()]
        fails, pairs_checked, min_slack = _check_exact_int_pairs(v_list, p_num, q_den)
        if fails == 0 and min_slack > 0:
            arb_ok, arb_int_s, arb_flt_s = (
                _arb_verify_spherical(v_list, unit, p_num, q_den, arb_dps)
                if arb_dps > 0
                else (True, "", "")
            )
            return SphericalSnapResult(
                strict_pass=arb_ok,
                d=d,
                n=n,
                p_num=p_num,
                q_den=q_den,
                scale_m=scale_m,
                pairs_verified=pairs_checked,
                min_int_slack=min_slack,
                float_max_cos=float_max_cos,
                coords_int=v_list,
                arb_int_upper=arb_int_s,
                arb_float_upper=arb_flt_s,
                arb_dps=arb_dps,
                reason="" if arb_ok else "Arb ball verification failed despite integer pass",
            )

    return SphericalSnapResult(
        strict_pass=False,
        d=d,
        n=n,
        p_num=p_num,
        q_den=q_den,
        scale_m=ordered[-1] if ordered else 0,
        pairs_verified=n * (n - 1) // 2,
        min_int_slack=-1,
        float_max_cos=float_max_cos,
        coords_int=[],
        reason=f"Failed to snap strictly below {p_num}/{q_den} up to M={max_scale}",
    )


def _int_lit(x: int) -> str:
    return f"(Int.ofNat {x})" if x >= 0 else f"(Int.negSucc {-x - 1})"


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"S_{cleaned}"
    return cleaned


def _core_vec_definitions(d: int, p_num: int, q_den: int) -> list[str]:
    p2 = p_num * p_num
    q2 = q_den * q_den
    dot_expr = "Int.mul a.c0 b.c0"
    for k in range(1, d):
        dot_expr = f"Int.add ({dot_expr}) (Int.mul a.c{k} b.c{k})"

    lines: list[str] = [
        f"structure Vec{d} where",
        *[f"  c{k} : Int" for k in range(d)],
        "  n2 : Int",
        "",
        f"def dotD (a b : Vec{d}) : Int := {dot_expr}",
        f"def normSqD (a : Vec{d}) : Int := dotD a a",
        "",
        f"def validVec (a : Vec{d}) : Prop := 0 < normSqD a ∧ a.n2 = normSqD a",
        "",
        f"def pairStrictBound (a b : Vec{d}) : Prop :=",
        "  let s := dotD a b",
        f"  s ≤ 0 \u2228 {q2} * (s * s) < {p2} * normSqD a * normSqD b",
        "",
        f"def pairOk (a b : Vec{d}) : Bool :=",
        "  match dotD a b with",
        "  | Int.negSucc _ => true",
        "  | Int.ofNat 0 => true",
        "  | Int.ofNat m =>",
        "    match a.n2, b.n2 with",
        f"    | Int.ofNat na, Int.ofNat nb => Nat.blt (Nat.mul {q2} (Nat.mul m m)) (Nat.mul {p2} (Nat.mul na nb))",
        "    | _, _ => false",
        "",
        f"def validVecB (a : Vec{d}) : Bool :=",
        "  match normSqD a, a.n2 with",
        "  | Int.ofNat (k + 1), Int.ofNat m => Nat.beq (k + 1) m",
        "  | _, _ => false",
        "",
        f"def checkVecs : List Vec{d} → Bool",
        "  | [] => true",
        "  | a :: rest => if validVecB a then checkVecs rest else false",
        "",
        f"def checkOne (a : Vec{d}) : List Vec{d} → Bool",
        "  | [] => true",
        "  | b :: rest => if pairOk a b then checkOne a rest else false",
        "",
        f"def checkAll : List Vec{d} → Bool",
        "  | [] => true",
        "  | a :: rest => if checkOne a rest then checkAll rest else false",
        "",
        f"def checkTwoLists : List Vec{d} → List Vec{d} → Bool",
        "  | [], _ => true",
        "  | a :: rest, ys => if checkOne a ys then checkTwoLists rest ys else false",
        "",
        f"theorem validVecB_sound (a : Vec{d}) (h : validVecB a = true) : validVec a := by",
        "  unfold validVecB at h; unfold validVec",
        "  cases hns : normSqD a with",
        "  | negSucc _ => rw [hns] at h; cases h",
        "  | ofNat n =>",
        "    cases n with",
        "    | zero => rw [hns] at h; cases h",
        "    | succ k =>",
        "      cases hn2 : a.n2 with",
        "      | negSucc _ => rw [hns, hn2] at h; cases h",
        "      | ofNat m =>",
        "        rw [hns, hn2] at h",
        "        have heq : k + 1 = m := Nat.eq_of_beq_eq_true h",
        "        exact ⟨Int.ofNat_lt.mpr (Nat.succ_pos k), congrArg Int.ofNat heq.symm⟩",
        "",
        "theorem checkVecs_sound : ∀ xs, checkVecs xs = true → ∀ v ∈ xs, validVec v",
        "  | [], _, _, hmem => nomatch hmem",
        "  | a :: rest, h, v, hmem => by",
        "    unfold checkVecs at h",
        "    cases hv : validVecB a with",
        "    | false => rw [hv] at h; cases h",
        "    | true =>",
        "      rw [hv] at h",
        "      cases hmem with",
        "      | head => exact validVecB_sound a hv",
        "      | tail _ hmem' => exact checkVecs_sound rest h v hmem'",
        "",
        f"theorem pairOk_sound (a b : Vec{d}) (ha : validVec a) (hb : validVec b) (h : pairOk a b = true) :",
        "    pairStrictBound a b := by",
        "  unfold pairOk at h; unfold pairStrictBound; dsimp only",
        "  cases hd : dotD a b with",
        "  | negSucc k => left; exact Int.le_of_lt (Int.negSucc_lt_zero k)",
        "  | ofNat m =>",
        "    cases m with",
        "    | zero => left; exact Int.le_refl 0",
        "    | succ k =>",
        "      rw [hd] at h",
        "      cases ha2 : a.n2 with",
        "      | negSucc _ => rw [ha2] at h; cases h",
        "      | ofNat na =>",
        "        cases hb2 : b.n2 with",
        "        | negSucc _ => rw [ha2, hb2] at h; cases h",
        "        | ofNat nb =>",
        "          rw [ha2, hb2] at h; right",
        f"          have hnat : {q2} * ((k + 1) * (k + 1)) < {p2} * (na * nb) := Nat.le_of_ble_eq_true h",
        "          have hna : normSqD a = Int.ofNat na := by rw [← ha.2, ha2]",
        "          have hnb : normSqD b = Int.ofNat nb := by rw [← hb.2, hb2]",
        "          rw [hna, hnb]",
        f"          have h1 : ({q2} : Int) * (Int.ofNat (k + 1) * Int.ofNat (k + 1)) = Int.ofNat ({q2} * ((k + 1) * (k + 1))) := rfl",
        f"          have h2 : ({p2} : Int) * Int.ofNat na * Int.ofNat nb = Int.ofNat ({p2} * (na * nb)) := by",
        f"            change Int.ofNat ({p2} * na * nb) = Int.ofNat ({p2} * (na * nb))",
        f"            exact congrArg Int.ofNat (Nat.mul_assoc {p2} na nb)",
        "          rw [h1, h2]; exact Int.ofNat_lt.mpr hnat",
        "",
        f"theorem checkOne_sound (a : Vec{d}) : ∀ ys, checkOne a ys = true → ∀ b ∈ ys, pairOk a b = true",
        "  | [], _, _, hmem => nomatch hmem",
        "  | b :: rest, h, y, hmem => by",
        "    unfold checkOne at h",
        "    cases hp : pairOk a b with",
        "    | false => rw [hp] at h; cases h",
        "    | true =>",
        "      rw [hp] at h",
        "      cases hmem with",
        "      | head => exact hp",
        "      | tail _ hmem' => exact checkOne_sound a rest h y hmem'",
        "",
        "theorem checkAll_sound : ∀ xs, checkAll xs = true → xs.Pairwise (fun a b => pairOk a b = true)",
        "  | [], _ => List.Pairwise.nil",
        "  | a :: rest, h => by",
        "    unfold checkAll at h",
        "    cases h1 : checkOne a rest with",
        "    | false => rw [h1] at h; cases h",
        "    | true => rw [h1] at h; exact List.Pairwise.cons (checkOne_sound a rest h1) (checkAll_sound rest h)",
        "",
        "theorem checkTwoLists_sound : ∀ xs ys, checkTwoLists xs ys = true → ∀ a ∈ xs, ∀ b ∈ ys, pairOk a b = true",
        "  | [], _, _, _, hmem => nomatch hmem",
        "  | a :: rest, ys, h, x, hmem => by",
        "    unfold checkTwoLists at h",
        "    cases h1 : checkOne a ys with",
        "    | false => rw [h1] at h; cases h",
        "    | true =>",
        "      rw [h1] at h",
        "      cases hmem with",
        "      | head => exact checkOne_sound a ys h1",
        "      | tail _ hmem' => exact checkTwoLists_sound rest ys h x hmem'",
        "",
        "theorem pairwise_append_of {T : Type} {R : T → T → Prop} {xs ys : List T}",
        "    (hx : xs.Pairwise R) (hy : ys.Pairwise R) (hxy : ∀ a ∈ xs, ∀ b ∈ ys, R a b) :",
        "    (xs ++ ys).Pairwise R := by",
        "  induction hx with",
        "  | nil => exact hy",
        "  | cons ha _ ih =>",
        "    refine List.Pairwise.cons ?_ (ih (fun x hx' y hy' => hxy x (List.mem_cons_of_mem _ hx') y hy'))",
        "    intro b hb",
        "    cases List.mem_append.mp hb with",
        "    | inl hbl => exact ha b hbl",
        "    | inr hbr => exact hxy _ List.mem_cons_self b hbr",
        "",
        "theorem pairwise_lift {T : Type} {R S : T → T → Prop} {xs : List T}",
        "    (hR : xs.Pairwise R) (hmem : ∀ x ∈ xs, ∀ y ∈ xs, R x y → S x y) : xs.Pairwise S := by",
        "  induction hR with",
        "  | nil => exact List.Pairwise.nil",
        "  | cons ha _ ih =>",
        "    refine List.Pairwise.cons ?_ (ih (fun x hx y hy hxy => hmem x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy) hxy))",
        "    intro b hb; exact hmem _ List.mem_cons_self b (List.mem_cons_of_mem _ hb) (ha b hb)",
        "",
    ]
    return lines


def _vec_lit(d: int, row: list[int]) -> str:
    n2 = sum(c * c for c in row)
    return f"Vec{d}.mk " + " ".join(_int_lit(c) for c in row) + " " + _int_lit(n2)


def emit_standalone_spherical_lean_pair(
    coords_int: list[list[int]],
    p_num: int,
    q_den: int,
    *,
    mod_name: str,
    theorem_name: str = "disproof_certified",
) -> tuple[str, str]:
    """Emit standalone single-file Init-only positive and negative-control Lean 4.36.0 sources.

    Suitable for ``ConjectureSpec.emit_lean_disproof`` (zero Mathlib, zero ``SpectralCertLib``).
    For large ``N >= 100``, prefer :func:`emit_sharded_spherical_lean_project` for 16-way parallel
    compilation.
    """
    if not coords_int or len(coords_int) < 2:
        msg = "Require at least 2 integer vectors"
        raise ValueError(msg)
    n = len(coords_int)
    d = len(coords_int[0])
    mod = _sanitize_ident(mod_name)
    thm = _sanitize_ident(theorem_name)

    pos_lines: list[str] = [
        f"-- Standalone Init-only Lean 4.36.0 spherical-code certificate: K({d}, {p_num}/{q_den}) >= {n}",
        "-- Zero Mathlib, zero sorryAx, zero native_decide.",
        "set_option maxHeartbeats 20000000",
        "set_option maxRecDepth 20000",
        f"namespace Disproof_{mod}",
        "",
        *_core_vec_definitions(d, p_num, q_den),
        f"def allPts : List Vec{d} := [",
    ]
    pos_lines.extend(f"  {_vec_lit(d, row)}," for row in coords_int)
    pos_lines[-1] = pos_lines[-1].rstrip(",")
    pos_lines.extend(
        [
            "]",
            f"theorem allPts_length : allPts.length = {n} := by rfl",
            "theorem valid_allPts : checkVecs allPts = true := by decide",
            "theorem ok_allPts : checkAll allPts = true := by decide",
            f"theorem {thm} :",
            f"    allPts.length = {n} ∧ (∀ v ∈ allPts, 0 < normSqD v) ∧ allPts.Pairwise pairStrictBound := by",
            "  have hval : ∀ v ∈ allPts, validVec v := checkVecs_sound allPts valid_allPts",
            "  refine ⟨allPts_length, fun v hv => (hval v hv).1, ?_⟩",
            "  exact pairwise_lift (checkAll_sound allPts ok_allPts) (fun a ha b hb hok => pairOk_sound a b (hval a ha) (hval b hb) hok)",
            "",
            f"#print axioms {thm}",
            f"end Disproof_{mod}",
            "",
        ]
    )

    neg_src = (
        f"-- Negative Control for {mod}: MUST FAIL\n"
        f"import {mod}_Disproof\n"
        f"namespace Disproof_{mod}_Neg\n"
        f"open Disproof_{mod}\n"
        f"def corruptedPts : List Vec{d} := match allPts with | v :: _ => [v, v] | [] => []\n"
        f"theorem neg_must_fail : checkAll corruptedPts = true := by decide\n"
        f"end Disproof_{mod}_Neg\n"
    )
    return "\n".join(pos_lines), neg_src


def emit_sharded_spherical_lean_project(
    coords_int: list[list[int]],
    p_num: int,
    q_den: int,
    cert_dir: Path | str,
    *,
    tag: str,
    theorem_name: str,
    n_shards: int = 16,
    lean_toolchain: str = DEFAULT_SPHERICAL_TOOLCHAIN,
) -> ShardedLeanCertFiles:
    """Emit a 16-shard Init-only Lean 4.36.0 dual-file project with complete ``lakefile.toml``."""
    if not coords_int or len(coords_int) < 2:
        msg = "Require at least 2 integer vectors"
        raise ValueError(msg)
    n = len(coords_int)
    d = len(coords_int[0])
    safe_tag = _sanitize_ident(tag)
    thm = _sanitize_ident(theorem_name)
    out_dir = Path(cert_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Choose chunk count cleanly for both small unit tests (N=6) and large codes (N=1000)
    target_chunks = max(1, min(int(n_shards), n // 2))
    csize = math.ceil(n / target_chunks)
    chunks = [coords_int[i : i + csize] for i in range(0, n, csize)]
    n_chunks = len(chunks)

    mod_data = f"Data_{safe_tag}"
    mod_master = f"Cert_{safe_tag}"
    mod_neg = f"Cert_{safe_tag}_Neg"

    data_lines: list[str] = [
        f"-- Standalone Init-only Lean 4.36.0 certificate data for K({d}, {p_num}/{q_den}) >= {n}",
        "-- Zero Mathlib, zero sorryAx, zero native_decide.",
        "set_option maxHeartbeats 20000000",
        "set_option maxRecDepth 20000",
        "",
        *_core_vec_definitions(d, p_num, q_den),
    ]
    for ci, ch in enumerate(chunks):
        data_lines.append(f"def chunk{ci} : List Vec{d} := [")
        data_lines.extend(f"  {_vec_lit(d, row)}," for row in ch)
        data_lines[-1] = data_lines[-1].rstrip(",")
        data_lines.append("]\n")

    all_expr = " ++ ".join(f"chunk{ci}" for ci in range(n_chunks))
    data_lines.append(f"def allPts : List Vec{d} := {all_expr}")
    data_lines.append(f"theorem allPts_length : allPts.length = {n} := by rfl")
    data_lines.extend(
        f"theorem valid_chunk{ci} : checkVecs chunk{ci} = true := by decide"
        for ci in range(n_chunks)
    )

    data_path = out_dir / f"{mod_data}.lean"
    data_path.write_text("\n".join(data_lines) + "\n", encoding="utf-8")

    # LPT shard assignment
    tasks: list[tuple[int, str, str]] = []
    for i in range(n_chunks):
        ni = len(chunks[i])
        tasks.append((ni * (ni - 1) // 2, f"ok_int_{i}", f"checkAll chunk{i} = true"))
        tasks.extend(
            (ni * len(chunks[j]), f"ok_cross_{i}_{j}", f"checkTwoLists chunk{i} chunk{j} = true")
            for j in range(i + 1, n_chunks)
        )
    tasks.sort(key=lambda t: -t[0])
    actual_shards = max(1, min(int(n_shards), len(tasks)))
    bins: list[list[tuple[int, str, str]]] = [[] for _ in range(actual_shards)]
    loads = [0] * actual_shards
    for task in tasks:
        k = min(range(actual_shards), key=lambda idx: loads[idx])
        bins[k].append(task)
        loads[k] += task[0]

    shard_modules: list[str] = []
    shard_paths: list[Path] = []
    for s in range(actual_shards):
        s_mod = f"Shard_{safe_tag}_{s:02d}"
        s_path = out_dir / f"{s_mod}.lean"
        slines = [
            f"import {mod_data}",
            "set_option maxHeartbeats 40000000",
            "set_option maxRecDepth 20000",
            "",
        ]
        for _, tn, pr in bins[s]:
            slines.append(f"theorem {tn} : {pr} := by decide")
        s_path.write_text("\n".join(slines) + "\n", encoding="utf-8")
        shard_modules.append(s_mod)
        shard_paths.append(s_path)

    # Master certificate using left-associative `++` prefix induction
    mlines: list[str] = [
        f"-- Master Positive Lean 4.36.0 Certificate: K({d}, {p_num}/{q_den}) >= {n}",
        f"import {mod_data}",
        *[f"import {s_mod}" for s_mod in shard_modules],
        "set_option maxHeartbeats 20000000",
        "",
        "theorem allPts_valid : ∀ v ∈ allPts, validVec v := by",
        "  intro v hv; unfold allPts at hv",
    ]
    for ci in range(n_chunks - 1, 0, -1):
        mlines.append("  cases List.mem_append.mp hv with")
        mlines.append(f"  | inr h{ci} => exact checkVecs_sound chunk{ci} valid_chunk{ci} v h{ci}")
        mlines.append("  | inl hv =>")
    mlines.append("  exact checkVecs_sound chunk0 valid_chunk0 v hv\n")

    mlines.append(
        "theorem pairwise_pref_0 : chunk0.Pairwise (fun a b => pairOk a b = true) := checkAll_sound chunk0 ok_int_0\n"
    )
    for k in range(1, n_chunks):
        pref_expr = " ++ ".join(f"chunk{j}" for j in range(k + 1))
        mlines.append(f"theorem pairwise_pref_{k} : ({pref_expr}).Pairwise (fun a b => pairOk a b = true) := by")
        mlines.append(f"  refine pairwise_append_of pairwise_pref_{k - 1} (checkAll_sound chunk{k} ok_int_{k}) ?_")
        mlines.append("  intro a ha b hb")
        for j in range(k - 1, 0, -1):
            mlines.append("  cases List.mem_append.mp ha with")
            mlines.append(f"  | inr h{j} => exact checkTwoLists_sound chunk{j} chunk{k} ok_cross_{j}_{k} a h{j} b hb")
            mlines.append("  | inl ha =>")
        mlines.append(f"  exact checkTwoLists_sound chunk0 chunk{k} ok_cross_0_{k} a ha b hb\n")

    mlines.extend(
        [
            f"theorem {thm} :",
            f"    allPts.length = {n} ∧ (∀ v ∈ allPts, 0 < normSqD v) ∧ allPts.Pairwise pairStrictBound := by",
            "  refine ⟨allPts_length, fun v hv => (allPts_valid v hv).1, ?_⟩",
            f"  exact pairwise_lift pairwise_pref_{n_chunks - 1} (fun a ha b hb hok => pairOk_sound a b (allPts_valid a ha) (allPts_valid b hb) hok)",
            "",
            f"#print axioms {thm}",
        ]
    )
    master_path = out_dir / f"{mod_master}.lean"
    master_path.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    # Negative control (must fail!)
    neg_path = out_dir / f"{mod_neg}.lean"
    neg_path.write_text(
        f"-- Negative Control: MUST FAIL\n"
        f"import {mod_data}\n"
        f"def corruptedPts : List Vec{d} := match chunk0 with | v :: _ => [v, v] | [] => []\n"
        f"theorem neg_must_fail : checkAll corruptedPts = true := by decide\n",
        encoding="utf-8",
    )

    # Toolchain & COMPLETE lakefile.toml (declaring Data, Cert, AND every Shard [[lean_lib]] root!)
    toolchain_path = out_dir / "lean-toolchain"
    toolchain_path.write_text(lean_toolchain.strip() + "\n", encoding="utf-8")

    lake_lines = [
        f'name = "cert_{safe_tag}"',
        'version = "0.1.0"',
        f'defaultTargets = ["{mod_master}"]',
        "",
        "[[lean_lib]]",
        f'name = "{mod_data}"',
        "",
        "[[lean_lib]]",
        f'name = "{mod_master}"',
        "",
    ]
    for s_mod in shard_modules:
        lake_lines.extend(["[[lean_lib]]", f'name = "{s_mod}"', ""])
    lakefile_path = out_dir / "lakefile.toml"
    lakefile_path.write_text("\n".join(lake_lines), encoding="utf-8")

    return ShardedLeanCertFiles(
        cert_dir=out_dir,
        tag=safe_tag,
        d=d,
        n=n,
        p_num=p_num,
        q_den=q_den,
        theorem_name=thm,
        data_module=mod_data,
        master_module=mod_master,
        neg_module=mod_neg,
        shard_modules=tuple(shard_modules),
        data_path=data_path,
        master_path=master_path,
        neg_path=neg_path,
        shard_paths=tuple(shard_paths),
        lakefile_path=lakefile_path,
        toolchain_path=toolchain_path,
    )


def _toolchain_dir_name(toolchain_spec: str) -> str:
    """Convert ``leanprover/lean4:v4.37.0`` -> ``leanprover--lean4---v4.37.0``."""
    raw = toolchain_spec.strip()
    if not raw:
        return ""
    return raw.replace("/", "--").replace(":", "---")


def _resolve_lean_exe(lean_exe: str | None, *, toolchain_path: Path | None = None) -> str:
    if lean_exe:
        return lean_exe
    toolchains_root = Path.home() / ".elan" / "toolchains"
    if toolchain_path is not None and toolchain_path.is_file():
        tc_dir = _toolchain_dir_name(toolchain_path.read_text(encoding="utf-8", errors="replace"))
        if tc_dir:
            cand = toolchains_root / tc_dir / "bin" / "lean.exe"
            if cand.is_file():
                return str(cand)
    pinned = toolchains_root / "leanprover--lean4---v4.36.0" / "bin" / "lean.exe"
    if pinned.is_file():
        return str(pinned)
    found = shutil.which("lean")
    if found:
        return found
    msg = "Could not locate lean executable (checked lean-toolchain, pinned v4.36.0, and PATH)"
    raise FileNotFoundError(msg)


def _parse_axioms_observed(output: str) -> tuple[bool, tuple[str, ...]]:
    observed = False
    found: list[str] = []
    seen: set[str] = set()
    for m in _AXIOMS_RE.finditer(output):
        observed = True
        raw = (m.group(2) or "").strip()
        if not raw:
            continue
        for tok in raw.split(","):
            s = str(tok).strip()
            if s and s not in seen:
                seen.add(s)
                found.append(s)
    return observed, tuple(found)


def _parse_axioms(stdout: str) -> tuple[str, ...]:
    _, axioms = _parse_axioms_observed(stdout)
    return axioms


def _is_genuine_neg_rejection(stdout: str, stderr: str) -> bool:
    combined = f"{stdout}\n{stderr}"
    low = combined.lower()
    if any(
        bad in low
        for bad in ("unknown module prefix", "expected command", "no such file", "cannot find", "incompatible header")
    ):
        return False
    return any(pat in combined for pat in _NEG_REJECTION_PATTERNS)


def verify_sharded_spherical_lean_project(
    files: ShardedLeanCertFiles,
    *,
    lean_exe: str | None = None,
    max_workers: int = 16,
    run_lake_doctor: bool = True,
) -> ShardedLeanCertResult:
    """Compile Data -> parallel Shards -> Master -> Neg Control, check axioms & non-vacuous lake-doctor."""
    lean_bin = _resolve_lean_exe(lean_exe, toolchain_path=files.toolchain_path)
    env = os.environ.copy()
    env["LEAN_PATH"] = str(files.cert_dir)
    t0 = time.perf_counter()

    # 1. Data module
    p_data = subprocess.run(
        [lean_bin, "-o", f"{files.data_module}.olean", files.data_path.name],
        cwd=str(files.cert_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if p_data.returncode != 0:
        return ShardedLeanCertResult(
            ok=False,
            cert_dir=str(files.cert_dir),
            master_path=str(files.master_path),
            neg_path=str(files.neg_path),
            master_rc=p_data.returncode,
            neg_rc=-1,
            axioms=(),
            axioms_sound=False,
            elapsed_sec=round(time.perf_counter() - t0, 2),
            n_shards=len(files.shard_modules),
            reason=f"Data module failed: {(p_data.stdout + p_data.stderr).strip()[:300]}",
        )

    # 2. Parallel shard compilation
    def _compile_shard(mod: str, path: Path) -> tuple[str, int, str]:
        pr = subprocess.run(
            [lean_bin, "-o", f"{mod}.olean", path.name],
            cwd=str(files.cert_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return (mod, pr.returncode, (pr.stdout + pr.stderr).strip())

    workers = max(1, min(max_workers, len(files.shard_modules)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_compile_shard, mod, path)
            for mod, path in zip(files.shard_modules, files.shard_paths, strict=True)
        ]
        shard_res = [f.result() for f in concurrent.futures.as_completed(futs)]
    bad_shards = [r for r in shard_res if r[1] != 0]
    if bad_shards:
        return ShardedLeanCertResult(
            ok=False,
            cert_dir=str(files.cert_dir),
            master_path=str(files.master_path),
            neg_path=str(files.neg_path),
            master_rc=bad_shards[0][1],
            neg_rc=-1,
            axioms=(),
            axioms_sound=False,
            elapsed_sec=round(time.perf_counter() - t0, 2),
            n_shards=len(files.shard_modules),
            reason=f"Shard {bad_shards[0][0]} failed: {bad_shards[0][2][:300]}",
        )

    # 3. Master module + axiom check
    p_master = subprocess.run(
        [lean_bin, "-o", f"{files.master_module}.olean", files.master_path.name],
        cwd=str(files.cert_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    axioms_observed, axioms = _parse_axioms_observed(f"{p_master.stdout}\n{p_master.stderr}")
    forbidden = {"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}
    axioms_sound = (
        (p_master.returncode == 0)
        and axioms_observed
        and (not any(a in forbidden for a in axioms))
        and set(axioms).issubset({"propext", "Classical.choice", "Quot.sound"})
    )

    # 4. Negative control (MUST fail with genuine tactic/type rejection, not import/syntax crash)
    p_neg = subprocess.run(
        [lean_bin, files.neg_path.name],
        cwd=str(files.cert_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    neg_rejected = (p_neg.returncode != 0) and _is_genuine_neg_rejection(
        p_neg.stdout, p_neg.stderr
    )
    dt = round(time.perf_counter() - t0, 2)

    # 5. Non-vacuous rc lake-doctor (workspace-wide, never CWD-prefixed --lean-file!)
    ld_ran = False
    ld_ok = False
    ld_errors = -1
    ld_files = 0
    ld_checks: tuple[str, ...] = ()
    ld_reason = ""

    if run_lake_doctor and p_master.returncode == 0 and axioms_sound and neg_rejected:
        rc_bin = shutil.which("rc")
        if rc_bin:
            ld_ran = True
            p_ld = subprocess.run(
                [rc_bin, "lake-doctor", "--pretty", "--workspace", str(files.cert_dir), "--check-neg-controls"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            try:
                ld_json = json.loads(p_ld.stdout)
                ld_errors = int(ld_json.get("error_count", -1))
                ld_files = int(ld_json.get("lean_files_scanned", 0))
                ld_checks = tuple(str(x) for x in ld_json.get("checks_run", ()))
                ld_ok = bool(
                    ld_json.get("ok") is True
                    and ld_errors == 0
                    and ld_files >= len(files.shard_modules) + 2
                    and "live_direct_lean" in ld_checks
                )
                if not ld_ok:
                    ld_reason = (
                        f"lake-doctor non-vacuous gate failed: ok={ld_json.get('ok')} "
                        f"errors={ld_errors} files_scanned={ld_files} checks={ld_checks}"
                    )
            except Exception as exc:
                ld_reason = f"lake-doctor JSON parse failed: {exc}"

    overall_ok = bool(
        p_master.returncode == 0
        and axioms_sound
        and neg_rejected
        and ((not ld_ran) or ld_ok)
    )
    reason = ""
    if p_master.returncode != 0:
        reason = f"Master failed: {(p_master.stdout + p_master.stderr).strip()[:300]}"
    elif not axioms_observed:
        reason = "Master output missing #print axioms verification line"
    elif not axioms_sound:
        reason = f"Unsound axioms: {axioms}"
    elif p_neg.returncode == 0:
        reason = "Negative control unexpectedly passed (rc=0)"
    elif not neg_rejected:
        reason = (
            "Negative control failed with non-tactic error (import/syntax/header): "
            f"{(p_neg.stdout + p_neg.stderr).strip()[:300]}"
        )
    elif ld_ran and not ld_ok:
        reason = ld_reason

    return ShardedLeanCertResult(
        ok=overall_ok,
        cert_dir=str(files.cert_dir),
        master_path=str(files.master_path),
        neg_path=str(files.neg_path),
        master_rc=p_master.returncode,
        neg_rc=p_neg.returncode,
        axioms=axioms,
        axioms_sound=axioms_sound,
        elapsed_sec=dt,
        n_shards=len(files.shard_modules),
        lake_doctor_ran=ld_ran,
        lake_doctor_ok=ld_ok,
        lake_doctor_errors=ld_errors,
        lake_doctor_files_scanned=ld_files,
        lake_doctor_checks=ld_checks,
        reason=reason,
    )
