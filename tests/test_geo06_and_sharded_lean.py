"""Tests for GEO-06 general spherical codes and 16-shard Init-only Lean 4.36.0 spherical certification."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from ce_engine.certify import (
    adaptive_snap_spherical_code,
    compute_hypostatic_diagnostics,
    emit_sharded_spherical_lean_project,
    emit_standalone_spherical_lean_pair,
    verify_sharded_spherical_lean_project,
)
from ce_engine.conjectures.registry import get_all_specs, get_reserve_open_specs, get_spec
from ce_engine.conjectures.tier1_open.specs import (
    Tier1GEO02KissingRecords,
    Tier1GEO06SphericalCodes,
)
from ce_engine.spec.spec import ExactWitness, GeomIntCert


def _octahedron_3d() -> np.ndarray:
    """6 unit vectors in R^3 with max pairwise dot product 0.0 < 1/2."""
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


def test_geo06_registered_without_breaking_locked_29_count() -> None:
    """GEO-06 is addressable via get_spec and get_reserve_open_specs while preserving 29 locked specs."""
    assert len(get_all_specs()) == 29
    reserves = get_reserve_open_specs()
    assert any(s.meta.conjecture_id == "GEO-06" for s in reserves)
    spec = get_spec("GEO-06")
    assert isinstance(spec, Tier1GEO06SphericalCodes)
    assert spec.RECORDS[(19, 3, 10)] == 623
    assert spec.RECORDS[(12, 3, 8)] == 218
    assert spec.RECORDS[(7, 7, 10)] == 466


def test_geo06_check_exact_guard_fast_eval_and_bounded_log_riesz() -> None:
    """Verify GEO-06 record-size guard, strict breach detection, and O(1) bounded Log-Riesz loss."""
    spec = Tier1GEO06SphericalCodes()
    pts = _octahedron_3d()

    # Non-breach when N <= record_n even if max_cos < alpha
    w_guard = ExactWitness(
        kind="spherical",
        n=6,
        data=pts,
        metadata={"dimension": 3, "p_num": 1, "q_den": 2, "record_n": 6},
    )
    res_guard = spec.check_exact(w_guard)
    assert res_guard.is_valid_in_X
    assert res_guard.margin_lo >= 0.0
    assert spec.fast_eval(w_guard) >= 0.0

    # Strict breach when N > record_n and max_cos = 0 < 1/2
    w_breach = ExactWitness(
        kind="spherical",
        n=6,
        data=pts,
        metadata={"dimension": 3, "p_num": 1, "q_den": 2, "record_n": 5},
    )
    res_breach = spec.check_exact(w_breach)
    assert res_breach.is_valid_in_X
    assert res_breach.margin_hi < 0.0
    assert spec.fast_eval(w_breach) < 0.0

    # O(1)-normalized Log-Riesz relaxed_loss runs forward + backward with finite gradients
    x = torch.randn((2, 24, 6), dtype=torch.float32, requires_grad=True)
    out = spec.relaxed_loss(x)
    assert out.loss.shape == (2,)
    assert torch.isfinite(out.loss).all()
    assert float(out.loss.min().item()) > -5.0
    out.loss.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_hypostatic_diagnostics_and_adaptive_snap() -> None:
    """Verify hypostatic DOF calculations and adaptive integer snapping (pass + fail-closed reject)."""
    pts = _octahedron_3d()
    diag = compute_hypostatic_diagnostics(pts)
    assert diag["n"] == 6 and diag["d"] == 3
    assert diag["dof"] == 9  # 6*2 - 3*2/2 = 9
    assert abs(float(diag["max_cos"])) < 1e-12

    snap_ok = adaptive_snap_spherical_code(pts, 1, 2, arb_dps=100)
    assert snap_ok.strict_pass
    assert snap_ok.pairs_verified == 15
    assert snap_ok.min_int_slack > 0
    assert len(snap_ok.coords_int) == 6

    # Fail-closed when max_cos == 0.0 >= 0/1 (strict inequality fails)
    snap_fail = adaptive_snap_spherical_code(pts, 0, 1, arb_dps=0)
    assert not snap_fail.strict_pass


def test_geo02_and_geo06_emit_standalone_init_only_lean() -> None:
    """Upgraded GEO-02 and GEO-06 emitters produce Init-only GMP Lean sources (zero SpectralCertLib)."""
    pts = _octahedron_3d()
    w = ExactWitness(
        kind="spherical",
        n=6,
        data=pts,
        metadata={"dimension": 3, "p_num": 1, "q_den": 2, "record_n": 5},
    )
    cert = GeomIntCert(dimension=3, coords_a=())
    for spec in (Tier1GEO02KissingRecords(), Tier1GEO06SphericalCodes()):
        pos_src, neg_src = spec.emit_lean_disproof(w, cert)
        assert "import SpectralCertLib" not in pos_src
        assert "structure Vec3 where" in pos_src
        assert "Nat.le_of_ble_eq_true" in pos_src
        assert "#print axioms" in pos_src
        assert "neg_must_fail" in neg_src

    pos_direct, neg_direct = emit_standalone_spherical_lean_pair(
        [[10, 0, 0], [-10, 0, 0], [0, 10, 0], [0, -10, 0]],
        1,
        2,
        mod_name="TestOcta",
    )
    assert "structure Vec3 where" in pos_direct
    assert "import TestOcta_Disproof" in neg_direct


def test_sharded_lean_project_compile_and_nonvacuous_lake_doctor(tmp_path: Path) -> None:
    """Compile a live sharded Init-only Lean 4.36.0 proof + neg control and verify non-vacuous lake-doctor."""
    lean_pinned = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin" / "lean.exe"
    if not lean_pinned.is_file() and shutil.which("lean") is None:
        pytest.skip("Lean 4 executable not installed in environment")

    pts = _octahedron_3d()
    snap = adaptive_snap_spherical_code(pts, 1, 2, arb_dps=100)
    assert snap.strict_pass

    files = emit_sharded_spherical_lean_project(
        snap.coords_int,
        1,
        2,
        tmp_path / "cert_octa",
        tag="octa_d3_N6",
        theorem_name="K_3_half_ge_6",
        n_shards=4,
    )
    # Every shard must be declared as a [[lean_lib]] root in lakefile.toml
    lake_txt = files.lakefile_path.read_text(encoding="utf-8")
    for smod in files.shard_modules:
        assert f'name = "{smod}"' in lake_txt

    res = verify_sharded_spherical_lean_project(files, max_workers=4, run_lake_doctor=True)
    assert res.ok, f"Sharded Lean certification failed: {res.reason}"
    assert res.master_rc == 0
    assert res.neg_rc != 0
    assert res.axioms_sound
    assert "sorryAx" not in res.axioms
    if res.lake_doctor_ran:
        assert res.lake_doctor_ok
        assert res.lake_doctor_errors == 0
        assert res.lake_doctor_files_scanned >= res.n_shards + 2
        assert "live_direct_lean" in res.lake_doctor_checks
