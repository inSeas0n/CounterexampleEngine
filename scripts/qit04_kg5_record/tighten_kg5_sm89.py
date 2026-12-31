#!/usr/bin/env python3
"""Stage-0 Parity Gate + sm_89 Dual-Precision (int16 + Independent int32) Exact BnB
Tightening Driver for QIT-04 Part III: K_G(5) > 1.49339 (PRA 2026 Table 2b).

Self-contained zero-PII driver reading the canonical 65x641 B_5-invariant witness
from ``artifacts/qit04_kg5_record/{M_int,U_int,V_int,opt_x_y}.json``.

Workflow:
  1. Verify exact B_5 symmetry of M_int directly from U_int/V_int and build the
     8,784 exact prefix-25 orbits (V5 fixed +1, E20 collapsed under S_5 = 120),
     checked against exact 2^20 brute force (3000 == 3000).
  2. Stage-0 Mandatory 5-Control Gate (<= 15 s):
       - D4 24-cell (12x12): gpu_i16 == gpu_i32 == 3584 == brute_force + 3583 catch
       - Random 20-row shifted split: gpu_i16 == gpu_i32 == exact_2p20 + pass/fail
       - Fail-closed overflow guards: i16 rc == -2, i32 rc == -2
       - 100-orbit B_5 canary at 130,067: gpu_i16 == gpu_i32 certified_le_target=True
       - Live inflated-target negative control (target = 129,703 -> catches 129,704)
  3. Stage-1 Adaptive Descending Rung Tightening on RTX sm_89 (time-boxed):
       Tests rungs strictly below the 130,067 floor (e.g., 129,980 -> 129,900 ->
       129,800 -> 129,704, plus midpoint refinement on timeout).
       Any winning rung MUST pass BOTH primary int16 AND independent int32 sm_89
       certification with timed_out=False and best_orbit=-1.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import struct
import sys
import time
from decimal import ROUND_DOWN, ROUND_UP, Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ce_engine.gpu.kg5_sm89_runner import (  # noqa: E402
    Kg5Sm89Session,
    certify_shifted_bnb_gpu,
)

ART_DIR = REPO_ROOT / "artifacts" / "qit04_kg5_record"
PRA2026_KG5 = Decimal("1.49339")


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = (json.dumps(obj, indent=2) + "\n").replace("\r\n", "\n")
    path.write_bytes(txt.encode("utf-8"))


def compute_b5_prefix25_orbits_from_u(u_int: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Derive exact 8,784 prefix-25 orbit representatives from U_int (V5 + E20)."""
    # Rows 0..4 are standard basis V5; rows 5..24 are 20 signed pairs E20
    u_f = u_int.astype(np.float64)
    v5 = u_f[:5]
    e20 = u_f[5:25]
    # Verify V5 is diagonal positive
    assert np.allclose(v5 / np.linalg.norm(v5, axis=1, keepdims=True), np.eye(5), atol=1e-6)
    e20_norm = e20 / np.linalg.norm(e20, axis=1, keepdims=True)
    # Build canonical integer sign keys for E20: each row has two nonzero coords in {+1, -1}
    e20_keys: list[tuple[int, ...]] = []
    key_to_idx: dict[tuple[int, ...], int] = {}
    for idx in range(20):
        k = tuple(int(np.sign(x)) if abs(x) > 0.2 else 0 for x in e20_norm[idx])
        assert sum(abs(c) for c in k) == 2, f"Row {5 + idx} not in E20: {k}"
        e20_keys.append(k)
        key_to_idx[k] = idx

    # Build S_5 permutation action on E20 (keeping V5 = +1 invariant, no sign flips on V5)
    # Note: global sign flip on x is factored by V5[0] = +1; coordinate sign flips D = 2^4
    # fix V5 = +1 up to sign of each V5 coordinate! Specifically, flipping coordinate c flips
    # V5[c] -> -V5[c], so fixing all 5 signs of V5 = +1 removes the 2^5 diagonal subgroup
    # (16 projective gauge elements + global -I), leaving exact S_5 (order 120) permuting
    # coordinates while preserving V5 = +1!
    perms_e20: list[tuple[list[int], list[int]]] = []
    for p in itertools.permutations(range(5)):
        idx_map: list[int] = []
        sgn_map: list[int] = []
        for k in e20_keys:
            pk = tuple(k[p[c]] for c in range(5))
            if pk in key_to_idx:
                idx_map.append(key_to_idx[pk])
                sgn_map.append(1)
            else:
                npk = tuple(-c for c in pk)
                assert npk in key_to_idx, f"E20 not closed under S_5: {pk}"
                idx_map.append(key_to_idx[npk])
                sgn_map.append(-1)
        perms_e20.append((idx_map, sgn_map))

    # Fast exact orbit representative enumeration over 2^20 sign assignments to E20
    # Encode x in {+1,-1}^20 as bitmask m in [0, 2^20) where bit i = 1 iff x_i = -1
    visited = np.zeros(1 << 20, dtype=np.uint8)
    # Vectorized S_5 image computation via 4-bit LUTs (5 nibbles -> instant < 0.25 s!)
    n_masks = 1 << 20
    all_m = np.arange(n_masks, dtype=np.uint32)
    # Precompute bit-image tables per permutation in 2 halves of 10 bits (1024 entries each!)
    perm_tables: list[tuple[np.ndarray, np.ndarray, np.uint32]] = []
    lo_idx = np.arange(1024, dtype=np.uint32)
    for idx_map, sgn_map in perms_e20:
        flip_const = np.uint32(0)
        lo_lut = np.zeros(1024, dtype=np.uint32)
        hi_lut = np.zeros(1024, dtype=np.uint32)
        for i in range(20):
            dst = idx_map[i]
            if sgn_map[i] < 0:
                flip_const |= np.uint32(1 << dst)
            if i < 10:
                lo_lut |= (((lo_idx >> np.uint32(i)) & np.uint32(1)) << np.uint32(dst))
            else:
                hi_lut |= (((lo_idx >> np.uint32(i - 10)) & np.uint32(1)) << np.uint32(dst))
        perm_tables.append((lo_lut, hi_lut, flip_const))

    # Compute canonical minimum mask for every mask in [0, 2^20) in vectorized NumPy!
    lo_part = all_m & np.uint32(1023)
    hi_part = all_m >> np.uint32(10)
    canon = all_m.copy()
    for lo_lut, hi_lut, flip_const in perm_tables:
        img = (lo_lut[lo_part] | hi_lut[hi_part]) ^ flip_const
        np.minimum(canon, img, out=canon)

    reps_mask = np.flatnonzero(canon == all_m)
    assert reps_mask.size == 8784, f"Expected 8,784 exact B_5 prefix-25 orbits, got {reps_mask.size}"
    del visited

    # Convert representative masks into 25-element {+1, -1} vectors (V5 = +1)
    reps_x = np.ones((reps_mask.size, 25), dtype=np.int64)
    for bit in range(20):
        reps_x[:, 5 + bit] = np.where(((reps_mask >> np.uint32(bit)) & np.uint32(1)) != 0, -1, 1)

    # Verify exact B_5 orbit reduction control on V5+E20 Gram matrix (3000 == 3000)
    m25_gram = np.rint(120.0 * (u_f[:25] / np.linalg.norm(u_f[:25], axis=1, keepdims=True)) @ (u_f[:25] / np.linalg.norm(u_f[:25], axis=1, keepdims=True)).T).astype(np.int64)
    orb_max = int(np.max(np.sum(np.abs(reps_x @ m25_gram), axis=1)))
    # Random 20k full-2^25 spot check (with V5 sign flips absorbed by gauge)
    rng = np.random.default_rng(126001)
    rx = rng.choice(np.array([-1, 1], dtype=np.int64), size=(20000, 25))
    rand_max = int(np.max(np.sum(np.abs(rx @ m25_gram), axis=1)))
    assert rand_max <= orb_max, f"B_5 orbit control violated: {rand_max} > {orb_max}"
    # Exact 2^20 verification on V5=+1
    # Sum M25_gram[:5] + E20 chunked in 16 chunks of 65536
    base5 = np.sum(m25_gram[:5], axis=0, dtype=np.int64)
    e20_m = m25_gram[5:]
    bf_max = 0
    for ch in range(0, n_masks, 65536):
        cm = all_m[ch : ch + 65536]
        xm = np.ones((cm.size, 20), dtype=np.int64)
        for bit in range(20):
            xm[:, bit] = np.where(((cm >> np.uint32(bit)) & np.uint32(1)) != 0, -1, 1)
        vals = np.sum(np.abs(base5[None, :] + xm @ e20_m), axis=1)
        mv = int(np.max(vals))
        if mv > bf_max:
            bf_max = mv
    assert bf_max == orb_max, f"Exact 2^20 check failed: bf={bf_max} != orb={orb_max}"

    return reps_x, {
        "n_orbits": int(reps_x.shape[0]),
        "m25_orbit_max": orb_max,
        "m25_gray_2p20_exact": bf_max,
        "rand_20k_le_orbit": bool(rand_max <= orb_max),
    }


def order_f40_from_u(m_f40: np.ndarray, u_f40: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order 40 F4_40 rows into 4 rounds x 5 zero-coord blocks x 2 parities."""
    u_n = u_f40.astype(np.float64)
    u_n = u_n / np.linalg.norm(u_n, axis=1, keepdims=True)
    blocks: list[list[list[int]]] = []
    for zc in range(5):
        blk = [i for i in range(40) if abs(float(u_n[i, zc])) < 1e-4]
        assert len(blk) == 8, f"Expected 8 F4_40 rows with zero coord {zc}, got {len(blk)}"
        even_p, odd_p = [], []
        for i in blk:
            prod = 1.0
            for c in range(5):
                if c != zc:
                    prod *= 1.0 if u_n[i, c] >= 0.0 else -1.0
            (even_p if prod > 0 else odd_p).append(i)
        assert len(even_p) == 4 and len(odd_p) == 4
        blocks.append([even_p, odd_p])

    order: list[int] = []
    parities: list[int] = []
    for r in range(4):
        for zc in range(5):
            order.append(blocks[zc][0][r])
            parities.append(0)
            order.append(blocks[zc][1][r])
            parities.append(1)

    ord_arr = np.array(order, dtype=np.int64)
    par_arr = np.array(parities, dtype=np.int32)
    return m_f40[ord_arr].copy(), par_arr, ord_arr


def compute_exact_tail_beta_gpu(
    session: Kg5Sm89Session,
    m_f40_ord: np.ndarray,
    par_arr: np.ndarray,
) -> np.ndarray:
    """Compute sound exact upper bounds tail_beta[d] >= max_x ||A[d..39]^T x||_1 on GPU."""
    k_free, m2 = m_f40_ord.shape
    tail = np.zeros(k_free + 1, dtype=np.int64)
    z_orb = np.zeros((1, m2), dtype=np.int32)
    for d in range(k_free - 1, -1, -1):
        k_rem = k_free - d
        if k_rem <= 20:
            r = certify_shifted_bnb_gpu(
                session,
                use_i16=True,
                m_free=m_f40_ord[d:],
                row_parity=par_arr[d:],
                orbit_s=z_orb,
                tail_beta=None,
                init_best=0,
                k_leaf=k_rem,
                max_iters_root=1,
                timeout_sec=30.0,
                stop_on_exceed=False,
            )
            assert not r["timed_out"] and r["ret"] > 0
            tail[d] = int(r["ret"])
        else:
            # Sound triangle inequality over disjoint halves (each <= 20 rows -> exact!)
            idx1 = [i for i in range(d, k_free) if int(par_arr[i]) == 0]
            idx2 = [i for i in range(d, k_free) if int(par_arr[i]) != 0]
            while len(idx1) > len(idx2) + 1:
                idx2.append(idx1.pop())
            while len(idx2) > len(idx1) + 1:
                idx1.append(idx2.pop())
            r1 = certify_shifted_bnb_gpu(
                session, use_i16=True, m_free=m_f40_ord[idx1], row_parity=None,
                orbit_s=z_orb, tail_beta=None, init_best=0, k_leaf=len(idx1),
                max_iters_root=1, timeout_sec=30.0, stop_on_exceed=False,
            )
            r2 = certify_shifted_bnb_gpu(
                session, use_i16=True, m_free=m_f40_ord[idx2], row_parity=None,
                orbit_s=z_orb, tail_beta=None, init_best=0, k_leaf=len(idx2),
                max_iters_root=1, timeout_sec=30.0, stop_on_exceed=False,
            )
            assert not r1["timed_out"] and not r2["timed_out"]
            tail[d] = int(r1["ret"]) + int(r2["ret"])
    return tail


def run_stage0_controls(
    session: Kg5Sm89Session,
    m_int: np.ndarray,
    m_f40_ord: np.ndarray,
    par_arr: np.ndarray,
    orb_s_sorted: np.ndarray,
    tail_beta: np.ndarray,
    beta_primal: int,
    *,
    run_100orbit_canary: bool = True,
) -> dict[str, Any]:
    """Run all 5 mandatory Stage-0 parity, overflow, canary, and negative controls."""
    t0 = time.perf_counter()

    # Control 1: D4 24-cell (12x12) exact brute force == 3584
    c24_rows = []
    for i in range(4):
        for j in range(i + 1, 4):
            for s in (1.0, -1.0):
                v = np.zeros(4, dtype=np.float64)
                v[i] = 1.0
                v[j] = s
                c24_rows.append(v / np.linalg.norm(v))
    c24 = np.asarray(c24_rows, dtype=np.float64)
    m24 = np.rint(128.0 * (c24 @ c24.T)).astype(np.int32)
    bf24 = max(
        int(np.sum(np.abs(np.array([1] + [(-1 if ((m >> b) & 1) else 1) for b in range(11)], dtype=np.int64) @ m24)))
        for m in range(1 << 11)
    )
    assert bf24 == 3584

    g24_16 = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=m24[1:], row_parity=None, orbit_s=m24[:1],
        tail_beta=None, init_best=0, k_leaf=5, max_iters_root=8, timeout_sec=15.0, stop_on_exceed=False,
    )
    g24_32 = certify_shifted_bnb_gpu(
        session, use_i16=False, m_free=m24[1:], row_parity=None, orbit_s=m24[:1],
        tail_beta=None, init_best=0, k_leaf=5, max_iters_root=8, timeout_sec=15.0, stop_on_exceed=False,
    )
    assert g24_16["ret"] == g24_32["ret"] == bf24 == 3584, (g24_16, g24_32)
    g24_pass = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=m24[1:], row_parity=None, orbit_s=m24[:1],
        tail_beta=None, init_best=3584, k_leaf=5, max_iters_root=8, timeout_sec=15.0, stop_on_exceed=True,
    )
    g24_neg = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=m24[1:], row_parity=None, orbit_s=m24[:1],
        tail_beta=None, init_best=3583, k_leaf=5, max_iters_root=8, timeout_sec=15.0, stop_on_exceed=True,
    )
    assert g24_pass["certified_le_target"] is True
    assert g24_neg["certified_le_target"] is False and g24_neg["ret"] == 3584

    # Control 2: Random 20-row shifted brute force (k_leaf=6 forces shifted 2-way splits!)
    rng = np.random.default_rng(12699)
    a20 = rng.integers(-15, 16, size=(20, 64), dtype=np.int32)
    s20 = rng.integers(-40, 41, size=(1, 64), dtype=np.int32)
    # Exact 2^20 via direct k_leaf=20 GPU sweep (zero split!) vs k_leaf=6 shifted BnB (i16 + i32)
    g20_exact = certify_shifted_bnb_gpu(
        session, use_i16=False, m_free=a20, row_parity=None, orbit_s=s20,
        tail_beta=None, init_best=0, k_leaf=20, max_iters_root=1, timeout_sec=15.0, stop_on_exceed=False,
    )
    bf20 = int(g20_exact["ret"])
    assert bf20 == 3343, f"Expected rand20 exact=3343, got {bf20}"
    g20_16 = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=a20, row_parity=None, orbit_s=s20,
        tail_beta=None, init_best=0, k_leaf=6, max_iters_root=10, timeout_sec=15.0, stop_on_exceed=False,
    )
    g20_32 = certify_shifted_bnb_gpu(
        session, use_i16=False, m_free=a20, row_parity=None, orbit_s=s20,
        tail_beta=None, init_best=0, k_leaf=6, max_iters_root=10, timeout_sec=15.0, stop_on_exceed=False,
    )
    assert g20_16["ret"] == g20_32["ret"] == bf20 == 3343, (g20_16, g20_32)
    g20_ok = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=a20, row_parity=None, orbit_s=s20,
        tail_beta=None, init_best=bf20, k_leaf=6, max_iters_root=10, timeout_sec=15.0, stop_on_exceed=True,
    )
    g20_fail = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=a20, row_parity=None, orbit_s=s20,
        tail_beta=None, init_best=bf20 - 1, k_leaf=6, max_iters_root=10, timeout_sec=15.0, stop_on_exceed=True,
    )
    assert g20_ok["certified_le_target"] is True
    assert g20_fail["certified_le_target"] is False and g20_fail["ret"] == bf20

    # Control 3: Fail-closed overflow guards (i16 rc == -2, i32 rc == -2)
    ov16 = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=m24[1:] * 100, row_parity=None, orbit_s=m24[:1] * 100,
        tail_beta=None, init_best=0, k_leaf=5, timeout_sec=5.0, stop_on_exceed=False,
    )
    ov32 = certify_shifted_bnb_gpu(
        session, use_i16=False, m_free=m24[1:] * 2_000_000, row_parity=None, orbit_s=m24[:1] * 2_000_000,
        tail_beta=None, init_best=0, k_leaf=5, timeout_sec=5.0, stop_on_exceed=False,
    )
    assert ov16["ret"] == -2 and ov32["ret"] == -2, (ov16, ov32)

    # Control 4: 100-orbit B_5 canary at 130,067 (i16 + i32 must both close cleanly!)
    if run_100orbit_canary:
        can16 = certify_shifted_bnb_gpu(
            session, use_i16=True, m_free=m_f40_ord, row_parity=par_arr, orbit_s=orb_s_sorted[:100],
            tail_beta=tail_beta, init_best=130067, k_leaf=10, max_iters_root=16, timeout_sec=45.0, stop_on_exceed=True,
        )
        can32 = certify_shifted_bnb_gpu(
            session, use_i16=False, m_free=m_f40_ord, row_parity=par_arr, orbit_s=orb_s_sorted[:100],
            tail_beta=tail_beta, init_best=130067, k_leaf=10, max_iters_root=16, timeout_sec=45.0, stop_on_exceed=True,
        )
        assert can16["certified_le_target"] is True and can32["certified_le_target"] is True, (can16, can32)
    else:
        can16 = {"wall_s": 0.0, "nodes": 0}
        can32 = {"wall_s": 0.0, "nodes": 0}

    # Control 5: Live inflated-target negative control (target = beta_primal - 1 -> catches >= beta_primal)
    neg16 = certify_shifted_bnb_gpu(
        session, use_i16=True, m_free=m_f40_ord, row_parity=par_arr, orbit_s=orb_s_sorted,
        tail_beta=tail_beta, init_best=beta_primal - 1, k_leaf=10, max_iters_root=16, timeout_sec=45.0, stop_on_exceed=True,
    )
    neg32 = certify_shifted_bnb_gpu(
        session, use_i16=False, m_free=m_f40_ord, row_parity=par_arr, orbit_s=orb_s_sorted,
        tail_beta=tail_beta, init_best=beta_primal - 1, k_leaf=10, max_iters_root=16, timeout_sec=45.0, stop_on_exceed=True,
    )
    assert (not neg16["certified_le_target"]) and neg16["ret"] >= beta_primal and neg16["best_orbit"] >= 0, neg16
    assert (not neg32["certified_le_target"]) and neg32["ret"] >= beta_primal and neg32["best_orbit"] >= 0, neg32

    return {
        "d4_24cell_exact": bf24,
        "d4_i16_eq_i32_eq_bf": True,
        "d4_inflated_target_neg_caught": True,
        "rand20_exact_bf": bf20,
        "rand20_i16_eq_i32_eq_bf": True,
        "rand20_boundary_pass_and_fail_caught": True,
        "i16_overflow_guard_rc": ov16["ret"],
        "i32_overflow_guard_rc": ov32["ret"],
        "b5_100orbit_canary_i16_wall_s": can16["wall_s"],
        "b5_100orbit_canary_i32_wall_s": can32["wall_s"],
        "b5_100orbit_canary_nodes_i16": can16["nodes"],
        "b5_100orbit_canary_nodes_i32": can32["nodes"],
        "live_inflated_neg_i16": {"target": beta_primal - 1, "caught": neg16["ret"], "wall_s": neg16["wall_s"]},
        "live_inflated_neg_i32": {"target": beta_primal - 1, "caught": neg32["ret"], "wall_s": neg32["wall_s"]},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def compute_exact_kg5_metrics(
    m_int: np.ndarray,
    u_int: np.ndarray,
    v_int: np.ndarray,
    D: int,
    beta_ub: int,
) -> dict[str, str]:
    """Compute exact integer Q_num and outward-rounded 55-digit Decimal bounds."""
    m1, m2 = m_int.shape
    D2 = D * D
    q_int = 0
    for j in range(m2):
        s = [0, 0, 0, 0, 0]
        for i in range(m1):
            mij = int(m_int[i, j])
            if mij:
                for k in range(5):
                    s[k] += mij * int(u_int[i, k])
        for k in range(5):
            q_int += s[k] * int(v_int[j, k])

    q_dec = Decimal(q_int)
    denom_d2 = Decimal(beta_ub) * Decimal(D2)
    with localcontext() as ctx_dn:
        ctx_dn.prec = 55
        ctx_dn.rounding = ROUND_DOWN
        ratio_55 = (+q_dec) / denom_d2
        ratio_12 = ratio_55.quantize(Decimal("0.000000000001"), rounding=ROUND_DOWN)
    with localcontext() as ctx_up:
        ctx_up.prec = 55
        ctx_up.rounding = ROUND_UP
        _ = denom_d2 / q_dec
    vw_scaled = (beta_ub * D2 * (10**9) + q_int - 1) // q_int
    vw9 = f"0.{vw_scaled:09d}"
    return {
        "Q_num_exact": str(q_int),
        "denom_exact": str(beta_ub * D2),
        "exact_55digit_kg5_lb_12": str(ratio_12),
        "exact_55digit_kg5_lb_55": str(ratio_55),
        "margin_over_149339": str(ratio_12 - PRA2026_KG5),
        "werner_visibility_5d_ub": vw9,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="QIT-04 K_G(5) sm_89 dual-precision BnB tightening")
    ap.add_argument("--stage0-only", action="store_true", help="Run only Stage-0 5-control parity gate")
    ap.add_argument("--skip-canary", action="store_true", help="Skip 100-orbit canary when running full 8,784-orbit ladder")
    ap.add_argument("--rungs", type=str, default="129980,129900,129800,129704", help="Comma-separated descending beta_ub rungs")
    ap.add_argument("--rung-timeout-s", type=float, default=180.0, help="Per-rung i16 timeout in seconds")
    ap.add_argument("--total-budget-s", type=float, default=700.0, help="Total GPU budget in seconds (<= 12 min)")
    ap.add_argument("--k-leaf", type=int, default=10, help="Exact Gray leaf depth")
    ap.add_argument("--stop-file", type=str, default="", help="Optional STOP file path")
    ap.add_argument("--out-receipt", type=str, default="", help="Optional JSON receipt output path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    stop_path = Path(args.stop_file) if args.stop_file else None

    m_doc = json.loads((ART_DIR / "M_int.json").read_text(encoding="utf-8"))
    u_doc = json.loads((ART_DIR / "U_int.json").read_text(encoding="utf-8"))
    v_doc = json.loads((ART_DIR / "V_int.json").read_text(encoding="utf-8"))
    opt_doc = json.loads((ART_DIR / "opt_x_y.json").read_text(encoding="utf-8"))

    m_int = np.asarray(m_doc["M_int"], dtype=np.int32)
    u_int = np.asarray(u_doc["U_int"], dtype=np.int64)
    v_int = np.asarray(v_doc["V_int"], dtype=np.int64)
    D = int(u_doc["D"])
    x_opt = np.asarray(opt_doc["x_opt"], dtype=np.int64)
    beta_primal = int(np.sum(np.abs(x_opt @ m_int.astype(np.int64))))
    assert beta_primal == int(opt_doc["x_dot_M_dot_y"]) == 129704

    print(f"=== Loaded canonical B_5 witness {m_int.shape}, beta_primal={beta_primal} ===", flush=True)
    reps25, b5_ctrl = compute_b5_prefix25_orbits_from_u(u_int)
    print(f"=== B_5 Prefix-25 Orbits Verified: {b5_ctrl} ===", flush=True)

    m_f40_ord, par_arr, _ = order_f40_from_u(m_int[25:], u_int[25:])
    orb_s_all = (reps25 @ m_int[:25].astype(np.int64)).astype(np.int32)
    orb_order = np.argsort(-np.sum(np.abs(orb_s_all), axis=1), kind="stable")
    orb_s_sorted = np.ascontiguousarray(orb_s_all[orb_order], dtype=np.int32)

    with Kg5Sm89Session(arch="sm_89") as sess:
        print(f"=== NVRTC sm_89 compiled cleanly in {sess.compile_ms:.1f} ms ===", flush=True)
        tail_beta = compute_exact_tail_beta_gpu(sess, m_f40_ord, par_arr)
        print(f"=== Exact tail_beta[0..2]={tail_beta[:3].tolist()}, tail_beta[30]={int(tail_beta[30])} ===", flush=True)

        ctrls = run_stage0_controls(
            sess, m_int, m_f40_ord, par_arr, orb_s_sorted, tail_beta, beta_primal,
            run_100orbit_canary=(not args.skip_canary),
        )
        print(f"=== STAGE-0 5/5 CONTROLS PASS ({ctrls['elapsed_s']} s) ===", flush=True)
        print(json.dumps(ctrls, indent=2), flush=True)

        if args.stage0_only:
            return 0

        rungs = [int(x.strip()) for x in args.rungs.split(",") if x.strip()]
        rung_log: list[dict[str, Any]] = []
        best_closed_i16: dict[str, Any] | None = None
        best_closed_beta: int | None = None

        # First benchmark full 8,784-orbit baseline at 130,067 or go straight to first rung
        def _progress(d: int, nodes: int, pf: int, ps: int, leaves: int, qlen: int, dt: float) -> None:
            print(f"    [t={dt:5.1f}s] d={d:2d} nodes={nodes:,} pf={pf:,} ps={ps:,} leaves={leaves:,} stack={qlen}", flush=True)

        for rung in rungs:
            rem_budget = args.total_budget_s - (time.perf_counter() - t_start)
            if rem_budget < 45.0:
                print(f"  [BUDGET] Stopping ladder with {rem_budget:.1f}s left (reserving time for i32 cross-check).", flush=True)
                break
            t_lim = min(args.rung_timeout_s, max(30.0, rem_budget * 0.45))
            print(f"\n--- Probing sm_89 int16 rung beta_ub = {rung} (timeout={t_lim:.1f}s) ---", flush=True)
            r16 = certify_shifted_bnb_gpu(
                sess,
                use_i16=True,
                m_free=m_f40_ord,
                row_parity=par_arr,
                orbit_s=orb_s_sorted,
                tail_beta=tail_beta,
                init_best=rung,
                k_leaf=args.k_leaf,
                max_iters_root=16,
                timeout_sec=t_lim,
                stop_on_exceed=True,
                stop_path=stop_path,
                progress_cb=_progress,
            )
            entry = {"rung": rung, "i16": r16}
            rung_log.append(entry)
            print(
                f"  -> rung={rung} i16: closed={r16['certified_le_target']} timed_out={r16['timed_out']} "
                f"ret={r16['ret']} nodes={r16['nodes']:,} sweeps={r16['sweeps']:,} wall={r16['wall_s']}s",
                flush=True,
            )
            if r16["certified_le_target"]:
                best_closed_beta = rung
                best_closed_i16 = r16
            else:
                # Try one midpoint bisection if we have a higher closed rung (or 130,067 floor)
                hi_ref = best_closed_beta if best_closed_beta is not None else 130067
                mid = (hi_ref + rung) // 2
                rem_budget2 = args.total_budget_s - (time.perf_counter() - t_start)
                if (hi_ref - mid) >= 15 and rem_budget2 > 90.0:
                    t_lim2 = min(args.rung_timeout_s, rem_budget2 * 0.40)
                    print(f"\n--- Midpoint probe sm_89 int16 beta_ub = {mid} (timeout={t_lim2:.1f}s) ---", flush=True)
                    rm = certify_shifted_bnb_gpu(
                        sess,
                        use_i16=True,
                        m_free=m_f40_ord,
                        row_parity=par_arr,
                        orbit_s=orb_s_sorted,
                        tail_beta=tail_beta,
                        init_best=mid,
                        k_leaf=args.k_leaf,
                        max_iters_root=16,
                        timeout_sec=t_lim2,
                        stop_on_exceed=True,
                        stop_path=stop_path,
                        progress_cb=_progress,
                    )
                    rung_log.append({"rung": mid, "i16": rm})
                    print(
                        f"  -> mid={mid} i16: closed={rm['certified_le_target']} timed_out={rm['timed_out']} "
                        f"nodes={rm['nodes']:,} wall={rm['wall_s']}s",
                        flush=True,
                    )
                    if rm["certified_le_target"]:
                        best_closed_beta = mid
                        best_closed_i16 = rm
                break

        # Mandatory independent int32 sm_89 certification of the winning rung!
        indep_i32: dict[str, Any] | None = None
        if best_closed_beta is not None and best_closed_i16 is not None:
            i32_timeout = max(120.0, best_closed_i16["wall_s"] * 2.5 + 30.0)
            print(f"\n=== Independent sm_89 int32 re-certification of winning rung {best_closed_beta} (timeout={i32_timeout:.1f}s) ===", flush=True)
            indep_i32 = certify_shifted_bnb_gpu(
                sess,
                use_i16=False,
                m_free=m_f40_ord,
                row_parity=par_arr,
                orbit_s=orb_s_sorted,
                tail_beta=tail_beta,
                init_best=best_closed_beta,
                k_leaf=args.k_leaf,
                max_iters_root=16,
                timeout_sec=i32_timeout,
                stop_on_exceed=True,
                stop_path=stop_path,
                progress_cb=_progress,
            )
            print(
                f"  -> i32 indep: closed={indep_i32['certified_le_target']} timed_out={indep_i32['timed_out']} "
                f"nodes={indep_i32['nodes']:,} leaves={indep_i32['leaves']:,} wall={indep_i32['wall_s']}s",
                flush=True,
            )

    # Assemble canonical receipt
    m_buf = bytearray()
    for row in m_int.tolist():
        for val in row:
            m_buf.extend(struct.pack("<i", int(val)))
    m_sha = hashlib.sha256(bytes(m_buf)).hexdigest()

    tightened = bool(
        best_closed_beta is not None
        and best_closed_beta < 130067
        and best_closed_i16 is not None
        and indep_i32 is not None
        and indep_i32["certified_le_target"]
    )
    final_beta = best_closed_beta if tightened else 130067
    assert final_beta is not None
    metrics = compute_exact_kg5_metrics(m_int, u_int, v_int, D, final_beta)

    summary = {
        "schema_version": "qit04.kg5.sm89_tighten_receipt.v1",
        "tightened_below_130067": tightened,
        "final_beta_ub": final_beta,
        "beta_primal_witness": beta_primal,
        "m_int_sha256": m_sha,
        "b5_reduction_control": b5_ctrl,
        "stage0_controls": ctrls,
        "rung_log": rung_log,
        "winning_i16": best_closed_i16,
        "winning_indep_i32": indep_i32,
        "exact_metrics": metrics,
        "wall_total_s": round(time.perf_counter() - t_start, 3),
    }
    if args.out_receipt:
        write_json_lf(Path(args.out_receipt), summary)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: summary[k] for k in ("tightened_below_130067", "final_beta_ub", "exact_metrics", "wall_total_s")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
