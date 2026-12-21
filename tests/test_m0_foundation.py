"""Milestone 0A foundation tests: GPU arbiter, ConjectureSpec/zoo, freshness manifest, and CUDA."""

from __future__ import annotations

import importlib
import json
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ce_engine.arbiter.gpu_arbiter import (
    GpuContentionError,
    GpuTelemetry,
    OllamaPsStatus,
    WindowsJobObject,
    acquire_gpu,
    atomic_file_lock,
    classify_compute_apps,
    gpu_status,
    is_ollama_cpu_only_llama_server,
)
from ce_engine.manifest.freshness_manifest import (
    DEFAULT_MANIFEST_PATH,
    GRAVEYARD_DENYLIST,
    assert_no_graveyard_leak,
    build_manifest,
    is_in_graveyard,
)
from ce_engine.spec.spec import (
    CERTIFICATE_REGISTRY,
    AlgebraicCertificate,
    BaseConjectureSpec,
    CholeskyGershgorinCert,
    ConjectureMeta,
    ConjectureSpec,
    ExactCheckResult,
    ExactWitness,
    ProvenanceCard,
    RayleighCert,
    RelaxedLossOut,
)
from ce_engine.spec.zoo import build_extremal_zoo, filter_zoo, list_family_ids

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# 1. GPU Arbiter 4-Signal Guard Tests (Mocked & Atomic Lock)
# ---------------------------------------------------------------------------


def test_ollama_cpu_only_ngl0_filter() -> None:
    assert is_ollama_cpu_only_llama_server(
        r"D:\opt\Ollama\lib\ollama\llama-server.exe",
        "llama-server.exe --model embeddinggemma-2 -ngl 0 --port 54321",
    )
    assert not is_ollama_cpu_only_llama_server(
        r"D:\opt\llama.cpp\llama-server.exe",
        "llama-server.exe --models-preset D:/opt/llama.cpp/models-2tier.ini --port 8081 -ngl 999",
    )
    assert not is_ollama_cpu_only_llama_server(
        r"D:\work\solvers\sphere_v3_sm89.exe",
        "sphere_v3_sm89.exe solve 16 216",
    )


def test_gpu_arbiter_blocks_active_external_cuda_solver_even_with_high_free_vram(
    tmp_path: Path,
) -> None:
    lock_file = tmp_path / "gpu.lock"
    telemetry = GpuTelemetry(
        memory_total_mib=16376,
        memory_used_mib=2713,
        memory_free_mib=13349,
        utilization_gpu_pct=99,
    )
    raw_apps: list[tuple[int, str, int | None]] = [
        (2024, r"C:\Windows\System32\dwm.exe", None),
        (17096, r"C:\Program Files\Google\Chrome\Application\chrome.exe", None),
        (11984, r"D:\work\solvers\sphere_v3_sm89.exe", None),
        (5555, r"D:\opt\Ollama\llama-server.exe", None),
    ]
    cmdlines = {
        11984: "sphere_v3_sm89.exe holes 16 216",
        5555: "llama-server.exe --model embeddinggemma-2 -ngl 0",
    }
    ollama_ok = OllamaPsStatus(reachable=True, zero_vram=True, total_vram_bytes=0, models=[])

    st = gpu_status(
        lock_path=lock_file,
        _query_gpu_fn=lambda: telemetry,
        _query_apps_fn=lambda: raw_apps,
        _query_cmdlines_fn=lambda _: cmdlines,
        _query_ollama_fn=lambda _: ollama_ok,
    )
    assert st["ready_coresident"] is False
    assert st["ready_exclusive_burst"] is False
    assert len(st["active_external_compute_apps"]) == 1
    assert st["active_external_compute_apps"][0]["pid"] == 11984
    assert len(st["ignored_ollama_cpu_apps"]) == 1
    assert st["benign_gui_count"] == 2
    assert any("sphere_v3_sm89.exe" in r for r in st["coresident_blocking_reasons"])

    with pytest.raises(GpuContentionError, match=r"sphere_v3_sm89\.exe"), acquire_gpu(
        mode="coresident",
        wait_timeout_s=0.1,
        poll_interval_s=0.05,
        lock_path=lock_file,
        _query_gpu_fn=lambda: telemetry,
        _query_apps_fn=lambda: raw_apps,
        _query_cmdlines_fn=lambda _: cmdlines,
        _query_ollama_fn=lambda _: ollama_ok,
        _apply_cap_fn=lambda f: f,
    ):
        pass
    assert not lock_file.exists()


def test_gpu_arbiter_coresident_allows_worker_and_ignores_ollama_ngl0(tmp_path: Path) -> None:
    lock_file = tmp_path / "gpu.lock"
    telemetry = GpuTelemetry(
        memory_total_mib=16376,
        memory_used_mib=7200,
        memory_free_mib=9000,
        utilization_gpu_pct=4,
    )
    raw_apps: list[tuple[int, str, int | None]] = [
        (2024, r"C:\Windows\System32\dwm.exe", None),
        (5555, r"D:\opt\Ollama\llama-server.exe", None),
        (8081, r"D:\opt\llama.cpp\llama-server.exe", 6210),
    ]
    cmdlines = {
        5555: "llama-server.exe --model embeddinggemma-2 -ngl 0",
        8081: "llama-server.exe --port 8081 --models-preset D:/opt/llama.cpp/models-2tier.ini",
    }
    ollama_ok = OllamaPsStatus(reachable=True, zero_vram=True, total_vram_bytes=0, models=[])
    cap_calls: list[float] = []

    with acquire_gpu(
        mode="coresident",
        min_free_mib=7500,
        max_util_pct=15,
        wait_timeout_s=1.0,
        lock_path=lock_file,
        _query_gpu_fn=lambda: telemetry,
        _query_apps_fn=lambda: raw_apps,
        _query_cmdlines_fn=lambda _: cmdlines,
        _query_ollama_fn=lambda _: ollama_ok,
        _apply_cap_fn=lambda f: (cap_calls.append(f) or f),
    ) as lease:
        assert lock_file.exists()
        assert lease.mode == "coresident"
        assert lease.memory_fraction_cap == pytest.approx(0.45)
        assert lease.status_at_acquire["ready_coresident"] is True
        assert lease.status_at_acquire["ready_exclusive_burst"] is False
    assert cap_calls == [pytest.approx(0.45)]
    assert not lock_file.exists()


def test_gpu_arbiter_exclusive_burst_unloads_router_and_rejects_ollama_vram(
    tmp_path: Path,
) -> None:
    lock_file = tmp_path / "gpu.lock"
    unload_called: list[str] = []
    polls = {"count": 0}

    def _query_gpu() -> GpuTelemetry:
        polls["count"] += 1
        used = 6500 if polls["count"] == 1 else 980
        return GpuTelemetry(16376, used, 16376 - used, 2)

    ollama_ok = OllamaPsStatus(reachable=True, zero_vram=True, total_vram_bytes=0, models=[])
    with acquire_gpu(
        mode="exclusive_burst",
        wait_timeout_s=2.0,
        poll_interval_s=0.05,
        lock_path=lock_file,
        _query_gpu_fn=_query_gpu,
        _query_apps_fn=list,
        _query_cmdlines_fn=lambda _: {},
        _query_ollama_fn=lambda _: ollama_ok,
        _unload_router_fn=lambda url: (unload_called.append(url) or True),
    ) as lease:
        assert lease.router_unloaded is True
        assert polls["count"] == 2
    assert len(unload_called) == 1

    # Non-zero Ollama VRAM must block both modes
    ollama_bad = OllamaPsStatus(reachable=True, zero_vram=False, total_vram_bytes=679_000_000)
    st_bad = gpu_status(
        lock_path=lock_file,
        _query_gpu_fn=lambda: GpuTelemetry(16376, 900, 15400, 0),
        _query_apps_fn=list,
        _query_cmdlines_fn=lambda _: {},
        _query_ollama_fn=lambda _: ollama_bad,
    )
    assert st_bad["ready_coresident"] is False
    assert st_bad["ready_exclusive_burst"] is False
    assert any("ollama_vram_violation" in r for r in st_bad["coresident_blocking_reasons"])


def test_atomic_lock_and_windows_job_object(tmp_path: Path) -> None:
    lock_file = tmp_path / "nested" / "gpu.lock"
    with atomic_file_lock(lock_file, timeout_sec=1.0):
        assert lock_file.exists()
        with pytest.raises(TimeoutError), atomic_file_lock(
            lock_file, timeout_sec=0.1, poll_interval_sec=0.02
        ):
            pass
    assert not lock_file.exists()

    apps = classify_compute_apps([(os.getpid(), "python.exe", 512)])
    assert apps[0].classification == "self"

    with WindowsJobObject() as job:
        if os.name == "nt":
            assert job.active is True


# ---------------------------------------------------------------------------
# 2. ConjectureSpec Protocol, Certificates & Extremal Zoo Tests
# ---------------------------------------------------------------------------


class _DummySpec(BaseConjectureSpec):
    def __init__(self) -> None:
        prov = ProvenanceCard(
            conjecture_id="TEST-01",
            title="Synthetic test conjecture",
            domain="SGT",
            citation="Unit test",
            verified_open_date="2026-12-08",
            prior_refutation_checks=("2026-12-08 check",),
            exact_hypotheses_math="Connected simple graph n >= 3; f(G) >= 0",
            lean_statement_stub="theorem test_01 : True := trivial",
            polarity_slack="Universal-Strict",
            n_min_open=3,
            known_tight_families=("complete",),
            small_n_fuzzer_passed=True,
        )
        self.meta = ConjectureMeta(
            provenance=prov,
            domain_type="graph",
            n_range=(3, 50),
            cert_family="rayleigh",
            max_lean_kernel_n=40,
            preferred_manifolds=("hypercube_concave",),
            lane="concave_discrete_gpu",
        )

    def check_exact(self, witness: ExactWitness) -> ExactCheckResult:
        return ExactCheckResult(is_valid_in_X=True, margin_lo=-0.5, margin_hi=-0.25, exact_value=-1)

    def relaxed_loss(self, x_batch: Any, aux_state: Any = None) -> RelaxedLossOut:
        return RelaxedLossOut(loss=x_batch, aux_state=aux_state, metrics={"gap": 0.0})

    def behavioral_descriptor(self, witness: ExactWitness) -> tuple[float, ...]:
        return (float(witness.n),)

    def emit_lean_disproof(
        self, witness: ExactWitness, cert: AlgebraicCertificate
    ) -> tuple[str, str]:
        _ = (witness, cert)
        return ("theorem pos : True := trivial", "theorem neg : False := by decide")


def test_spec_protocol_certificates_and_check_result() -> None:
    spec = _DummySpec()
    assert isinstance(spec, ConjectureSpec)
    assert spec.meta.conjecture_id == "TEST-01"
    assert spec.discrete_delta_spec() is None
    assert spec.build_exact_model(10) is None

    res_hit = ExactCheckResult(is_valid_in_X=True, margin_lo=-0.02, margin_hi=-0.01)
    assert res_hit.is_counterexample is True
    assert res_hit.is_exact_tight is False

    # Phantom crossing bracketing zero is NOT a counterexample
    res_phantom = ExactCheckResult(is_valid_in_X=True, margin_lo=-1e-6, margin_hi=1e-6)
    assert res_phantom.is_counterexample is False

    # Invalid domain witness with negative margin is NOT a counterexample
    res_invalid = ExactCheckResult(is_valid_in_X=False, margin_lo=-5.0, margin_hi=-4.0)
    assert res_invalid.is_counterexample is False

    res_tight = ExactCheckResult(is_valid_in_X=True, margin_lo=-1e-12, margin_hi=1e-12)
    assert res_tight.is_exact_tight is True

    assert len(CERTIFICATE_REGISTRY) == 12
    rc = RayleighCert(vector_num=(1, 1, 1), bound_num=5, bound_den=2)
    assert rc.cert_kind == "rayleigh"
    cc = CholeskyGershgorinCert(mode="ldlt", d_diag_num=(1, 2), d_diag_den=(1, 1))
    assert cc.cert_kind == "cholesky_gershgorin"


def test_extremal_zoo_invariants() -> None:
    zoo = build_extremal_zoo()
    assert 150 <= len(zoo) <= 260, f"Unexpected zoo size: {len(zoo)}"
    fids = list_family_ids(zoo)
    assert len(fids) == len(set(fids)), "Duplicate family_id detected in extremal zoo"

    graphs = filter_zoo(zoo, domain_type="graph")
    assert len(graphs) >= 120
    for gw in graphs:
        adj = np.asarray(gw.data)
        assert adj.shape == (gw.n, gw.n)
        assert np.array_equal(adj, adj.T), f"Non-symmetric graph in zoo: {gw.metadata['family_id']}"
        assert int(np.trace(adj)) == 0, f"Self-loop in zoo: {gw.metadata['family_id']}"
        assert set(np.unique(adj)).issubset({0, 1})

    # Verify key mathematical landmarks exist with exact degrees
    by_id = {w.metadata["family_id"]: w for w in zoo}
    hs = by_id["hoffman_singleton_50"]
    assert hs.n == 50
    assert np.all(hs.data.sum(axis=1) == 7)
    assert int(np.trace(hs.data.astype(np.int64) @ hs.data @ hs.data)) == 0  # triangle-free!

    assert "paley_P17" in by_id
    assert "spherical_roots_E8" in by_id and by_id["spherical_roots_E8"].n == 240
    assert "turan_k4_3_exact_5_over_9" in by_id


# ---------------------------------------------------------------------------
# 3. Freshness Manifest & Graveyard Denylist Tests
# ---------------------------------------------------------------------------


def test_freshness_manifest_graveyard_rejection_and_counts() -> None:
    assert len(GRAVEYARD_DENYLIST) >= 30

    # Verify known 2026 settled conjectures are caught immediately
    assert is_in_graveyard("SGT-01", "Elphick-Farber-Goldberg-Wocjan Square-Energy") is not None
    assert is_in_graveyard("MAT-X", "Crouzeix's Conjecture") is not None
    assert is_in_graveyard("MAT-Y", "Chollet Permanent Conjecture") is not None
    assert is_in_graveyard("QIT-01", "Pankowski 2-copy distillability") is not None
    assert is_in_graveyard("EXT-X", "Hadamard 668 existence") is not None

    with pytest.raises(ValueError, match="Graveyard leak"):
        assert_no_graveyard_leak([{"conjecture_id": "BAD-1", "title": "Crouzeix's Conjecture"}])

    manifest = build_manifest(online_check=False)
    assert manifest["counts"]["vanguard_12"] == 12
    assert manifest["counts"]["queue_50"] == 50
    assert manifest["counts"]["tier0_calibration"] == 10
    assert_no_graveyard_leak(manifest["queue_50"])

    # Every queue item must carry polarity_slack and n_min_open
    for item in manifest["queue_50"]:
        assert item["polarity_slack"] in ("Universal-Strict", "Existence-ZeroSlack")
        assert int(item["n_min_open"]) >= 1

    # Confirm red-team #13 implementation guards are baked into SGT-02R & EXT-02
    vanguard_by_id = {v["conjecture_id"]: v for v in manifest["vanguard_12"]}
    assert "non-regular" in vanguard_by_id["SGT-02R"]["exact_hypotheses_math"].lower()
    assert "binary" in vanguard_by_id["EXT-02"]["exact_hypotheses_math"].lower()

    if DEFAULT_MANIFEST_PATH.is_file():
        on_disk = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        assert on_disk["counts"]["vanguard_12"] == 12
        assert on_disk["counts"]["queue_50"] == 50


# ---------------------------------------------------------------------------
# 4. Live Environment, PyTorch CUDA & Core Package Imports
# ---------------------------------------------------------------------------


def test_core_packages_and_torch_cuda_available() -> None:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        assert torch.cuda.is_available() is False
    else:
        assert torch.cuda.is_available() is True
        assert torch.cuda.device_count() >= 1

    for mod_name in (
        "numpy",
        "scipy",
        "sympy",
        "mpmath",
        "gmpy2",
        "flint",
        "z3",
        "networkx",
        "pysat",
        "cvxpy",
        "ortools",
        "highspy",
        "openevolve",
        "optuna",
        "httpx",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
