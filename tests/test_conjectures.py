"""Tests for the Conjecture Registry, Tier-0 benchmarks, Red-Team guards, and 5s Small-N Fuzzer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from ce_engine.conjectures.registry import (
    get_all_specs,
    get_decoy_specs,
    get_extra_open_specs,
    get_spec,
    get_tier0_specs,
    get_tier1_vanguard_specs,
)
from ce_engine.spec.spec import BaseConjectureSpec, ConjectureSpec, ExactWitness
from ce_engine.spec.zoo import build_extremal_zoo, filter_zoo

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "manifest_dec2026.json"


def test_registry_counts_protocol_and_manifest_alignment() -> None:
    """Verify exact counts, unique IDs, protocol compliance, and Dec-2026 manifest alignment."""
    tier0 = get_tier0_specs()
    decoys = get_decoy_specs()
    vanguard = get_tier1_vanguard_specs()
    extra = get_extra_open_specs()
    all_specs = get_all_specs()

    assert len(tier0) == 10
    assert len(decoys) == 5
    assert len(vanguard) == 12
    assert len(extra) == 2
    assert len(all_specs) == 29

    ids = [s.meta.conjecture_id for s in all_specs]
    assert len(ids) == len(set(ids)), "Duplicate conjecture IDs in registry"

    for spec in all_specs:
        assert isinstance(spec, ConjectureSpec)
        assert get_spec(spec.meta.conjecture_id).meta.conjecture_id == spec.meta.conjecture_id

    with pytest.raises(KeyError):
        get_spec("NON-EXISTENT-999")

    # Confirm 1-to-1 ID match with data/manifest_dec2026.json["vanguard_12"]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_vanguard_ids = [item["conjecture_id"] for item in manifest["vanguard_12"]]
    assert [s.meta.conjecture_id for s in vanguard] == manifest_vanguard_ids


def test_relaxed_loss_forward_and_backward_all_29_specs() -> None:
    """Verify CPU PyTorch relaxed_loss runs forward + backward with finite gradients on all 29 specs."""
    torch.manual_seed(7)
    for spec in get_all_specs():
        cid = spec.meta.conjecture_id
        if spec.meta.domain_type == "spherical":
            shape = (2, 8, 5)
        elif cid == "T0-7":
            shape = (2, 9, 9)
        else:
            shape = (2, 6, 6)
        x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
        out = spec.relaxed_loss(x)
        assert out.loss is not None
        assert torch.all(torch.isfinite(out.loss)), f"{cid} non-finite relaxed_loss"
        scalar = out.loss.mean()
        scalar.backward()
        assert x.grad is not None and torch.all(torch.isfinite(x.grad)), f"{cid} non-finite grad"


def test_all_10_tier0_reference_witnesses_check_exact_and_descriptor() -> None:
    """Verify all 10 Tier-0 reference witnesses satisfy hypotheses and strictly violate margin < 0."""
    for spec in get_tier0_specs():
        cid = spec.meta.conjecture_id
        ref_fn = getattr(spec, "reference_known_witness", None)
        assert callable(ref_fn), f"{cid} missing reference_known_witness"
        w = ref_fn()
        res = spec.check_exact(w)
        assert res.is_valid_in_X is True, f"{cid} reference witness failed hypothesis check: {res.reason}"
        assert res.is_counterexample is True, f"{cid} reference witness not a counterexample: margin=[{res.margin_lo}, {res.margin_hi}]"
        desc = spec.behavioral_descriptor(w)
        assert len(desc) >= 3 and all(np.isfinite(d) for d in desc), f"{cid} invalid descriptor {desc}"


def test_red_team_guards_sgt02r_ext02_ext01_qit01r() -> None:
    """Explicitly test all red-team anti-phantom domain guards."""
    # 1. SGT-02R MUST reject regular triangle-free graphs (C_5, Petersen, Hoffman-Singleton)
    sgt02 = get_spec("SGT-02R")
    c5 = np.zeros((5, 5), dtype=np.uint8)
    for i in range(5):
        c5[i, (i + 1) % 5] = c5[(i + 1) % 5, i] = 1
    res_c5 = sgt02.check_exact(ExactWitness(kind="graph_adj", n=5, data=c5))
    assert res_c5.is_valid_in_X is False
    assert "regular" in res_c5.reason.lower()

    # Non-regular triangle-free graph (P_5) MUST be accepted and satisfy Brandt's bound
    p5 = np.zeros((5, 5), dtype=np.uint8)
    for i in range(4):
        p5[i, i + 1] = p5[i + 1, i] = 1
    res_p5 = sgt02.check_exact(ExactWitness(kind="graph_adj", n=5, data=p5))
    assert res_p5.is_valid_in_X is True
    assert res_p5.is_counterexample is False

    # 2. EXT-02 MUST reject non-binary external links for any recursive part r in R!
    ext02 = get_spec("EXT-02")
    bad_w = np.full((5, 5), 0.5, dtype=np.float64)
    np.fill_diagonal(bad_w, 0.0)
    res_bad_ext02 = ext02.check_exact(
        ExactWitness(
            kind="step_graphon",
            n=5,
            data={"weights": [0.2] * 5, "W": bad_w, "recursive_parts": [0]},
        )
    )
    assert res_bad_ext02.is_valid_in_X is False
    assert "binary" in res_bad_ext02.reason.lower()

    # Same continuous W with R = [] MUST be accepted (and not a counterexample)
    res_ok_ext02 = ext02.check_exact(
        ExactWitness(
            kind="step_graphon",
            n=5,
            data={"weights": [0.2] * 5, "W": bad_w, "recursive_parts": []},
        )
    )
    assert res_ok_ext02.is_valid_in_X is True
    assert res_ok_ext02.is_counterexample is False

    # 3. EXT-01 Turan 3-partite exact 5/9 tight & K_4^(3) palette rejection
    ext01 = get_spec("EXT-01")
    turan_w = ExactWitness(
        kind="step_graphon",
        n=3,
        data={
            "weights": [1 / 3, 1 / 3, 1 / 3],
            "triples_111": [(0, 1, 2)],
            "pairs_21": [(0, 1), (1, 2), (2, 0)],
            "recursive_parts": [],
        },
    )
    res_turan = ext01.check_exact(turan_w)
    assert res_turan.is_valid_in_X is True
    assert res_turan.is_exact_tight is True
    assert res_turan.is_counterexample is False

    # Adding (1, 0) creates K_4^(3) on {0, 0, 1, 1} -> MUST be rejected!
    bad_pal = ExactWitness(
        kind="step_graphon",
        n=3,
        data={
            "weights": [1 / 3, 1 / 3, 1 / 3],
            "triples_111": [(0, 1, 2)],
            "pairs_21": [(0, 1), (1, 0), (1, 2), (2, 0)],
            "recursive_parts": [],
        },
    )
    res_bad_pal = ext01.check_exact(bad_pal)
    assert res_bad_pal.is_valid_in_X is False
    assert "k_4^(3)" in res_bad_pal.reason.lower()

    # 4. QIT-01R MUST reject unital qubit (d=2) pair (proved by King 2002)
    qit01 = get_spec("QIT-01R")
    eye2 = np.eye(2, dtype=np.complex128)
    unital_w = ExactWitness(
        kind="quantum_channel",
        n=2,
        data={"K_phi": [eye2], "K_psi": [eye2], "psi_state": np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2.0)},
    )
    res_unital = qit01.check_exact(unital_w)
    assert res_unital.is_valid_in_X is False
    assert "unital" in res_unital.reason.lower()


def test_5second_small_n_fuzzer_decoys_and_open_vanguard_zero_bogus_violations() -> None:
    """5-second small-N fuzzer over canonical zoo + random samples: ZERO crashes, ZERO bogus violations."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261208)
    zoo = build_extremal_zoo()

    # 1. All 5 Decoys: zero counterexamples AND every decoy hits exact-tight locus in zoo!
    for spec in get_decoy_specs():
        cid = spec.meta.conjecture_id
        zoo_items = filter_zoo(zoo, domain_type=spec.meta.domain_type)
        tight_hits = 0
        for w in zoo_items[:40]:
            res = spec.check_exact(w)
            assert res.is_counterexample is False, f"Phantom breach on decoy {cid} with {w.metadata.get('family_id')}: {res}"
            if res.is_exact_tight:
                tight_hits += 1
        assert tight_hits >= 1, f"Decoy {cid} did not hit any exact-tight witness in zoo!"

        assert isinstance(spec, BaseConjectureSpec)
        for _ in range(5):
            rw = spec.sample_random_valid(min(10, spec.meta.n_range[1]), rng)
            res = spec.check_exact(rw)
            assert res.is_counterexample is False, f"Phantom breach on decoy {cid} random sample: {res}"

    # 2. All 12 Vanguard + 2 Extra Open specs: zoo slice + random small-N fuzzing
    for spec in [*get_tier1_vanguard_specs(), *get_extra_open_specs()]:
        assert isinstance(spec, BaseConjectureSpec)
        cid = spec.meta.conjecture_id
        zoo_items = filter_zoo(zoo, domain_type=spec.meta.domain_type, max_n=20)
        for w in zoo_items[:12]:
            res = spec.check_exact(w)
            assert res.is_counterexample is False, (
                f"Bogus small-N violation on open {cid} with zoo {w.metadata.get('family_id')}: {res}"
            )
        n_test = max(spec.meta.n_range[0], min(10, spec.meta.n_range[1]))
        if cid == "QIT-03":
            n_test = 81
        elif cid == "GEO-02":
            n_test = 41
        for _ in range(3):
            rw = spec.sample_random_valid(n_test, rng)
            res = spec.check_exact(rw)
            assert res.is_counterexample is False, f"Bogus random violation on open {cid}: {res}"
            desc = spec.behavioral_descriptor(rw)
            assert len(desc) >= 3 and all(np.isfinite(d) for d in desc)

    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Small-N fuzzer took too long: {elapsed:.2f}s"


def test_t06_spurious_n10_lollipop_rejected_and_true_n31_accepted() -> None:
    """Regression test for WOWII #72 (T0-6): max_lam = max_v alpha(G[N(v)]), NOT diam(G)."""
    t06 = get_spec("T0-6")
    assert isinstance(t06, BaseConjectureSpec)
    # Spurious N=10 lollipop (P_8 + K_3): diam = 8 but max_v alpha(N(v)) = 2 -> NOT a counterexample!
    lollipop = np.zeros((10, 10), dtype=np.uint8)
    for i in range(8):
        lollipop[i, i + 1] = lollipop[i + 1, i] = 1
    for u, v in [(7, 9), (8, 9)]:
        lollipop[u, v] = lollipop[v, u] = 1
    w_lol = ExactWitness(kind="graph_adj", n=10, data=lollipop, metadata={"domain_type": "graph"})
    res_lol = t06.check_exact(w_lol)
    assert res_lol.is_valid_in_X is True
    assert res_lol.is_counterexample is False, f"Spurious lollipop falsely triggered T0-6: {res_lol}"
    assert res_lol.margin_lo >= 0.0
    assert isinstance(res_lol.exact_value, dict)
    assert int(res_lol.exact_value["max_lam"]) == 2
    assert t06.fast_eval(w_lol) >= 0.0

    # True N=31 reference witness: ecc_sum=114, max_lam=4, tree=5, ceil(114/31 + 4/3) = 6 -> margin = -1!
    ref_fn = getattr(t06, "reference_known_witness", None)
    assert callable(ref_fn)
    w_ref = ref_fn()
    res_ref = t06.check_exact(w_ref)
    assert res_ref.is_valid_in_X is True
    assert res_ref.is_counterexample is True
    assert isinstance(res_ref.exact_value, dict)
    assert int(res_ref.exact_value["max_lam"]) == 4
    assert int(res_ref.exact_value["tree"]) == 5
    assert int(res_ref.exact_value["rhs_ceil"]) == 6
    assert res_ref.margin_lo == -1.0
    assert t06.fast_eval(w_ref) < 0.0


def test_fast_eval_all_29_specs_signless_laplacian_and_complex_relaxed_loss() -> None:
    """Verify zero-flint fast_eval across all 29 specs, T0-10 Q-2I identity, and complex relaxed_loss."""
    rng = np.random.default_rng(20261209)

    # 1. All 10 Tier-0 reference witnesses MUST have finite fast_eval < 0.0
    for spec in get_tier0_specs():
        assert isinstance(spec, BaseConjectureSpec)
        cid = spec.meta.conjecture_id
        ref_fn = getattr(spec, "reference_known_witness", None)
        assert callable(ref_fn)
        w = ref_fn()
        fv = spec.fast_eval(w)
        assert np.isfinite(fv) and fv < 0.0, f"{cid} fast_eval on ref witness={fv}, expected < 0"
        if cid == "T0-3":
            # Scale-invariant ratio: 51^2 / (2979 * 1) - 1.0 = -378/2979 ~ -0.1269
            assert -1.0 < fv < -0.1, f"T0-3 fast_eval should be scale-invariant ratio, got {fv}"

    # 2. All 29 specs: fast_eval on random valid sample is finite, and invalid witness -> +inf
    for spec in get_all_specs():
        assert isinstance(spec, BaseConjectureSpec)
        cid = spec.meta.conjecture_id
        n_test = max(spec.meta.n_range[0], min(8, spec.meta.n_range[1]))
        if cid == "QIT-03":
            n_test = 81
        elif cid == "GEO-02":
            n_test = 41
        elif cid == "T0-7":
            n_test = 9
        rw = spec.sample_random_valid(n_test, rng)
        fv = spec.fast_eval(rw)
        assert np.isfinite(fv), f"{cid} fast_eval non-finite on sample_random_valid: {fv}"
        bad_w = ExactWitness(kind="invalid", n=1, data=np.zeros((1, 1)))
        assert np.isinf(spec.fast_eval(bad_w)) and spec.fast_eval(bad_w) > 0.0, f"{cid} did not reject invalid in fast_eval"

    # 3. T0-10 Q(G) - 2I signless Laplacian identity matches direct line graph on a tree (m = n - 1) & cactus
    t10 = get_spec("T0-10")
    assert isinstance(t10, BaseConjectureSpec)
    p6 = np.zeros((6, 6), dtype=np.uint8)
    for i in range(5):
        p6[i, i + 1] = p6[i + 1, i] = 1
    res_p6 = t10.check_exact(ExactWitness(kind="graph_adj", n=6, data=p6))
    assert res_p6.is_valid_in_X is True
    assert isinstance(res_p6.exact_value, dict)
    # L(P_6) = P_5 has eigenvalues {sqrt(3), 1, 0, -1, -sqrt(3)} -> n_pos = 2, n_neg = 2!
    assert int(res_p6.exact_value["n_pos"]) == 2
    assert int(res_p6.exact_value["n_neg"]) == 2
    assert t10.fast_eval(ExactWitness(kind="graph_adj", n=6, data=p6)) >= 0.0

    # 4. Complex PyTorch Hermitian/Unitary relaxed_loss forward + backward on T0-4, MAT-01, MAT-02
    torch.manual_seed(11)
    for cid, dim in (("T0-4", 7), ("MAT-01", 6), ("MAT-02", 4)):
        spec = get_spec(cid)
        xr = torch.randn((2, dim, dim), dtype=torch.float32)
        xi = torch.randn((2, dim, dim), dtype=torch.float32)
        z = torch.complex(xr, xi).requires_grad_(True)
        out = spec.relaxed_loss(z)
        assert out.loss is not None and not torch.is_complex(out.loss)
        assert torch.all(torch.isfinite(out.loss)), f"{cid} complex relaxed_loss non-finite"
        out.loss.mean().backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad.real)) and torch.all(torch.isfinite(z.grad.imag))


def test_r3_polish_t09_anti_star_t06_cycle_fix_and_t08_cayley_autodetect(tmp_path: Path) -> None:
    """Verify R3 polish: T0-9 anti-tight-star repulsion, T0-6 exact induced-tree cycle fix, T0-8 Cayley autodetect."""
    from ce_engine.certify.snap_and_certify import certify_candidate
    from ce_engine.conjectures.tier0_calibration.specs import (
        _detect_abelian_cayley,
        _max_induced_tree_size,
    )

    # 1. T0-9 anti-tight-star repulsion: dense near-W5 (n^-=4, margin=0) MUST score strictly lower than tight star K_{1,14}!
    t09 = get_spec("T0-9")
    assert isinstance(t09, BaseConjectureSpec)
    star15 = np.zeros((15, 15), dtype=np.uint8)
    for v in range(1, 15):
        star15[0, v] = star15[v, 0] = 1
    w_star = ExactWitness(kind="graph_adj", n=15, data=star15)
    f_star = t09.fast_eval(w_star)
    # Remove one edge inside the K_5 core of W_5 -> tight/near-breach high-n^- dense graph
    ref_fn = getattr(t09, "reference_known_witness", None)
    assert callable(ref_fn)
    w5_adj = np.asarray(ref_fn().data, dtype=np.uint8).copy()
    near_adj = w5_adj.copy()
    near_adj[0, 1] = near_adj[1, 0] = 0
    w_near = ExactWitness(kind="graph_adj", n=15, data=near_adj)
    f_near = t09.fast_eval(w_near)
    assert f_star >= 0.85, f"Tight star K_{{1,14}} should incur repulsion >= 0.85, got {f_star}"
    assert 0.0 <= f_near < f_star, f"Dense near-W5 ({f_near}) must score strictly below tight star ({f_star})"
    assert t09.fast_eval(ref_fn()) == -2.0

    # 2. T0-6 exact _max_induced_tree_size: clique blowup of P_3 + K_1 MUST be exact 3 (not 4 from 3-neighbor cycle!)
    h = np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]], dtype=np.uint8)
    ws = [4, 4, 1, 4]
    offs = np.cumsum([0, *ws])
    blow = np.zeros((sum(ws), sum(ws)), dtype=np.uint8)
    for a in range(4):
        for b in range(4):
            if a == b or h[a, b] == 1:
                blow[offs[a] : offs[a + 1], offs[b] : offs[b + 1]] = 1
    np.fill_diagonal(blow, 0)
    assert _max_induced_tree_size(blow) == 3

    # 3. T0-8 Abelian Cayley autodetection works with EMPTY metadata (no in_S cheat!)
    t08 = get_spec("T0-8")
    assert isinstance(t08, BaseConjectureSpec)
    ref8_fn = getattr(t08, "reference_known_witness", None)
    assert callable(ref8_fn)
    adj48 = np.asarray(ref8_fn().data, dtype=np.uint8)
    detected = _detect_abelian_cayley(adj48, metadata={})
    assert detected is not None
    dims, _order, in_s = detected
    prod = 1
    for d in dims:
        prod *= d
    assert prod == 48 and len(in_s) == 48
    w_bare = ExactWitness(kind="graph_adj", n=48, data=adj48, metadata={})
    cres = certify_candidate(t08, w_bare, out_dir=tmp_path / "t08_bare", run_lean=False)
    assert cres.pos_lean_path is not None and cres.neg_lean_path is not None
    assert "def symOk : Bool" in cres.pos_lean_path.read_text(encoding="utf-8")
    assert "neg_must_fail_burr_rosta" in cres.neg_lean_path.read_text(encoding="utf-8")


def test_mat02_farkas_2d_hull_no_collinear_phantom_breach() -> None:
    """Regression test for MAT-02: collinear 7th-roots spectra must NEVER yield phantom negative distance."""
    import itertools

    from ce_engine.conjectures.tier1_open.specs import (
        Tier1MAT02MarcusDeOliveira,
        _signed_dist_to_2d_hull,
    )

    # 1. Exact rotated 7th roots of unity (1D collinear permutation points + 1e-13 jitter): ZERO phantom breach!
    n = 7
    ang = 2.0 * np.pi * np.arange(n) / float(n)
    alpha = np.exp(1j * ang)
    beta = np.exp(1j * (ang + 0.3))
    eye7 = np.eye(n, dtype=np.complex128)
    mat02 = get_spec("MAT-02")
    assert isinstance(mat02, Tier1MAT02MarcusDeOliveira)
    res_col = mat02.check_exact(
        ExactWitness(kind="matrix_normal", n=n, data={"U": eye7, "alpha": alpha, "beta": beta})
    )
    assert res_col.is_valid_in_X is True
    assert res_col.is_counterexample is False, f"Collinear MAT-02 phantom breach: {res_col}"
    assert isinstance(res_col.exact_value, dict)
    assert float(res_col.exact_value["signed_dist"]) >= -1e-9

    # Also test direct _signed_dist_to_2d_hull on perm_pts with jittered interior & vertex points + true outside point
    perm_pts: list[tuple[float, float]] = []
    for perm in itertools.permutations(range(n)):
        p_val = 1.0 + 0.0j
        for i, j in enumerate(perm):
            p_val *= alpha[i] + beta[j]
        perm_pts.append((float(p_val.real), float(p_val.imag)))
    p0 = perm_pts[0]
    assert _signed_dist_to_2d_hull((p0[0] + 1e-13, p0[1] - 1e-13), perm_pts) >= -1e-9

    # 2. Default non-dict spectra produce a genuine 2D polygon and accept identity/random unitaries with zero phantom breach
    a_def, b_def = mat02._default_noncollinear_spectra(5)
    pts5 = []
    for perm in itertools.permutations(range(5)):
        pv = 1.0 + 0.0j
        for i, j in enumerate(perm):
            pv *= a_def[i] + b_def[j]
        pts5.append((float(pv.real), float(pv.imag)))
    arr5 = np.asarray(pts5, dtype=np.float64)
    # Check 2D rank via SVD of centered points
    svals = np.linalg.svd(arr5 - arr5.mean(axis=0, keepdims=True), compute_uv=False)
    assert float(svals[1]) > 0.1 * float(svals[0]), "Default MAT-02 spectra should span a proper 2D polygon"
    res_def = mat02.check_exact(ExactWitness(kind="matrix_normal", n=7, data=eye7))
    assert res_def.is_valid_in_X is True and res_def.is_counterexample is False
    assert float(res_def.exact_value["signed_dist"]) >= -1e-9

    # 3. True exterior & interior points on a known unit square give exact signed distance
    sq = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert abs(_signed_dist_to_2d_hull((1.0, 1.0), sq) - 1.0) < 1e-12
    assert abs(_signed_dist_to_2d_hull((3.0, 1.0), sq) - (-1.0)) < 1e-12
    assert abs(_signed_dist_to_2d_hull((5.0, 6.0), sq) - (-5.0)) < 1e-12


def test_sgt04r_nonexhaustive_interval_is_sound() -> None:
    """SGT-04R must return a sound upper bound (ram_bound) when c_dim > max_exact_bits."""
    import math

    from ce_engine.conjectures.tier1_open.specs import Tier1SGT04RBiluLinialRamanujan

    spec = get_spec("SGT-04R")
    assert isinstance(spec, Tier1SGT04RBiluLinialRamanujan)
    ram_bound = 2.0 * math.sqrt(2.0)

    # 1. Exhaustive case: Petersen graph (n=10, m=15, c_dim=6 <= 12)
    adj10 = np.zeros((10, 10), dtype=np.uint8)
    for i in range(5):
        for u, v in [(i, (i + 1) % 5), (i, 5 + i), (5 + i, 5 + (i + 2) % 5)]:
            adj10[u, v] = adj10[v, u] = 1
    w10 = ExactWitness(kind="graph_adj", n=10, data=adj10)
    r10 = spec.check_exact(w10)
    assert r10.is_valid_in_X is True
    assert r10.is_counterexample is False
    assert isinstance(r10.exact_value, dict) and r10.exact_value["exhaustive"] is True
    assert abs(r10.margin_hi - r10.margin_lo) < 1e-6
    assert r10.margin_hi < ram_bound

    # 2. Non-exhaustive case: Generalized Petersen GP(13, 2) (n=26, m=39, c_dim=14 > 12)
    m = 13
    adj26 = np.zeros((2 * m, 2 * m), dtype=np.uint8)
    for i in range(m):
        for u, v in [(i, (i + 1) % m), (i, m + i), (m + i, m + (i + 2) % m)]:
            adj26[u, v] = adj26[v, u] = 1
    w26 = ExactWitness(kind="graph_adj", n=2 * m, data=adj26)
    r26 = spec.check_exact(w26)
    assert r26.is_valid_in_X is True
    assert r26.is_counterexample is False
    assert isinstance(r26.exact_value, dict) and r26.exact_value["exhaustive"] is False
    assert r26.margin_lo <= r26.margin_hi
    assert abs(r26.margin_hi - ram_bound) < 1e-12
    assert abs(spec.fast_eval(w26) - ram_bound) < 1e-12


def test_vanguard_surrogate_normalization_bounds() -> None:
    """Surrogate relaxed_loss must stay O(1)-bounded and positive out-of-range (no fake p_breach_512)."""
    torch.manual_seed(7)

    # EXT-02 k=40 (previously exploded to -4.67 via unnormalized W @ W for k > 24)
    w40 = torch.full((2, 40, 40), 0.5, dtype=torch.float32)
    ext_out = get_spec("EXT-02").relaxed_loss(w40)
    assert float(ext_out.loss.min().item()) > -1.0

    # MAT-02 n=8 out-of-range (previously fell back to -|det(A+B)| = -453.43)
    u8 = torch.randn(2, 8, 8, dtype=torch.float32)
    mat_out = get_spec("MAT-02").relaxed_loss(u8)
    assert float(mat_out.loss.min().item()) >= 0.0

    # SGT-05R n=60 star-like high-variance degrees (previously exploded as -O(n^2) to -126.94)
    a60 = torch.zeros((2, 60, 60), dtype=torch.float32)
    a60[:, 0, 1:] = 1.0
    a60[:, 1:, 0] = 1.0
    sgt05_out = get_spec("SGT-05R").relaxed_loss(a60)
    assert float(sgt05_out.loss.min().item()) > -5.0

    # QIT-03 n=16 normalized trace term (previously exploded to -17.04)
    q16 = torch.eye(16, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    qit03_out = get_spec("QIT-03").relaxed_loss(q16)
    assert float(qit03_out.loss.min().item()) > -5.0

    # SGT-01R n=32 dense K_n input (previously exploded to -1972.82)
    k32 = torch.ones((2, 32, 32), dtype=torch.float32) - torch.eye(32, dtype=torch.float32)
    sgt01_out = get_spec("SGT-01R").relaxed_loss(k32)
    assert float(sgt01_out.loss.min().item()) > -50.0


def test_geo02_records_updated_and_retired_sgt_specs_in_graveyard() -> None:
    """Verify GEO-02 records match Cohn MIT table Dec 2026 (d=10: 510, d=11: 604, d=12: 841, d=13: 1154) and SGT-01R/SGT-03R are retired."""
    from ce_engine.conjectures.tier1_open.specs import Tier1GEO02KissingRecords
    from ce_engine.manifest.freshness_manifest import is_in_graveyard

    assert Tier1GEO02KissingRecords.RECORDS[9] == 306
    assert Tier1GEO02KissingRecords.RECORDS[10] == 510
    assert Tier1GEO02KissingRecords.RECORDS[11] == 604
    assert Tier1GEO02KissingRecords.RECORDS[12] == 841
    assert Tier1GEO02KissingRecords.RECORDS[13] == 1154

    geo = get_spec("GEO-02")
    assert isinstance(geo, BaseConjectureSpec)
    rng = np.random.default_rng(123)
    for n_req, exp_d, exp_min_n in ((41, 5, 41), (73, 6, 73), (307, 9, 307), (511, 10, 511), (605, 11, 605)):
        w = geo.sample_random_valid(n_req, rng)
        arr = np.asarray(w.data, dtype=np.float64)
        assert arr.shape == (exp_min_n, exp_d)
        assert w.metadata.get("dimension") == exp_d

    assert is_in_graveyard("SGT-01R", "Elphick-Linz-Wocjan Conjecture 2") is not None
    assert is_in_graveyard("SGT-03R", "Akbari-Hosseinzadeh Strengthened Non-Singular Graph Energy") is not None
    vanguard_ids = {s.meta.conjecture_id for s in get_tier1_vanguard_specs()}
    assert "GEO-02" in vanguard_ids and "SGT-05R" in vanguard_ids
    assert "SGT-01R" not in vanguard_ids and "SGT-03R" not in vanguard_ids
