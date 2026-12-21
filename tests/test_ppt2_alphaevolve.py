"""Comprehensive $0 unit & GPU integration tests for QIT-02 PPT^2 Oracle & Hard-Capped AlphaEvolve.

Verifies without spending a single cent on paid APIs:
  1. Batched GPU Dykstra CPTP + PPT Choi projector (real & complex, exact TP/PSD/PPT).
  2. Bound-entangled state -> CPTP + PPT channel lifting lemma (Tiles UPB, Pyramid UPB,
     Horodecki 3x3, 4x4 Checkerboard) produces strictly valid, NON-entanglement-breaking channels.
  3. Locally-filtered CCNR (= optimal SLOCC / CMC) detects non-unital bound entanglement
     and stays <= 1.0 on separable states.
  4. GPU Gilbert / Frank-Wolfe separability distance distinguishes separable vs bound-entangled.
  5. Exact Direct-Dual Bose-Symmetric DPS-2 + PPT Witness SDP + independent dual algebraic
     certificate `(W, P, Q)` passes on Tiles UPB (real & complex rotated) and rejects separable.
  6. Upgraded `Tier1QIT02PPT2MinimalDim.check_exact` verifies both filtered CCNR and DPS-2 certs.
  7. `StrictSpendLedger` + `HardCappedGeminiEngine` + `HardCappedGeminiProxyServer`:
     - Hard $30.00 cap enforced BEFORE crossing cap with HTTP 402 (never 429) + stop signal file.
     - Persistent reload across restarts prevents cumulative double-spending.
     - Non-completed (`incomplete`/`failed`/`cancelled`) & `ContinuationInterruptedError.partial_interaction`
       billed tokens are ALWAYS debited while never returning incomplete assistant output.
     - Deprecated Gemini 4 keys (`temperature`, `top_p`, `top_k`, `seed`) stripped; `store=False`,
       `automatic_continuation=False`, `retry_options.attempts == 1` enforced.
     - Dual `APIError` hierarchy (`google.genai.errors.APIError` & `_interactions_errors.APIError`
       & `httpx2.HTTPError`) handled cleanly.
"""

from __future__ import annotations

import json
import socket
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
import torch

from ce_engine.conjectures.tier1_open.specs import Tier1QIT02PPT2MinimalDim
from ce_engine.evolve.alphaevolve_qit02 import (
    DEFAULT_ITERATIONS,
    DEFAULT_MAX_HOURS,
    build_openevolve_config,
    make_qit02_population_strategy,
    run_alphaevolve_qit02,
    sanitize_dead_local_proxy_env,
    validate_wall_clock_budget,
)
from ce_engine.evolve.gemini_budget_proxy import (
    GEMINI4_POLICIES,
    HardCappedGeminiEngine,
    HardCappedGeminiProxyServer,
    StrictSpendLedger,
    build_strict_genai_client,
    compute_gemini_cost_usd,
    describe_interaction_diagnostics,
    estimate_call_reservation_usd,
    extract_interaction_text,
    redact_secrets,
)
from ce_engine.qit.ppt2_oracle import (
    _embed_state_direct_sum,
    _tiles_upb_3x3,
    compose_choi_np,
    evaluate_ppt2_pair,
    filtered_ccnr_gpu,
    gilbert_fw_separability_gpu,
    lift_ppt_state_to_channel,
    project_ppt_cptp_gpu,
    safe_eigh_hermitian_gpu,
    seed_bound_entangled_ppt_channels,
    solve_dps2_witness_sdp,
    verify_dps2_dual_certificate,
    verify_ppt_channel_exact,
)


def test_gpu_dykstra_ppt_cptp_projector_exact_feasibility() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = 4
    rng = np.random.default_rng(101)
    raw = rng.standard_normal((4, d * d, d * d)) + 1j * rng.standard_normal((4, d * d, d * d))
    raw_t = torch.as_tensor(raw, dtype=torch.complex128, device=dev)
    proj = project_ppt_cptp_gpu(raw_t, d, iters=60, strict_depol_repair=True).cpu().numpy()
    for idx in range(4):
        ok, max_viol, reason = verify_ppt_channel_exact(proj[idx], d)
        assert ok, f"Replica {idx} failed exact CPTP+PPT check: {reason} (viol={max_viol:.3e})"


def test_daleckii_krein_complex_psd_backward_matches_finite_diff() -> None:
    from ce_engine.qit.ppt2_oracle import _project_psd_hermitian_gpu

    rng = np.random.default_rng(314)
    n = 6
    a_re = rng.standard_normal((n, n))
    a_im = rng.standard_normal((n, n))
    h0 = 0.5 * ((a_re + 1j * a_im) + (a_re - 1j * a_im).T)
    w_re = rng.standard_normal((n, n))
    w_im = rng.standard_normal((n, n))
    w_herm = 0.5 * ((w_re + 1j * w_im) + (w_re - 1j * w_im).T)

    x_re = torch.tensor(h0.real, dtype=torch.float64, requires_grad=True)
    x_im = torch.tensor(h0.imag, dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(w_herm, dtype=torch.complex128)
    proj = _project_psd_hermitian_gpu(torch.complex(x_re, x_im))
    loss = torch.real((w_t.conj() * proj).sum())
    loss.backward()
    assert x_re.grad is not None and x_im.grad is not None
    assert torch.all(torch.isfinite(x_re.grad)) and torch.all(torch.isfinite(x_im.grad))

    # Numerical directional finite difference along a random complex Hermitian direction dH
    d_re = rng.standard_normal((n, n))
    d_im = rng.standard_normal((n, n))
    dh = 0.5 * ((d_re + 1j * d_im) + (d_re - 1j * d_im).T)
    eps = 1e-6
    with torch.no_grad():
        p_plus = _project_psd_hermitian_gpu(torch.tensor(h0 + eps * dh, dtype=torch.complex128))
        p_minus = _project_psd_hermitian_gpu(torch.tensor(h0 - eps * dh, dtype=torch.complex128))
        num_dir = float(
            torch.real((w_t.conj() * (p_plus - p_minus)).sum()).item() / (2.0 * eps)
        )
    ana_dir = float(
        np.sum(x_re.grad.numpy() * dh.real) + np.sum(x_im.grad.numpy() * dh.imag)
    )
    assert abs(ana_dir - num_dir) < 1e-5, f"Daleckii-Krein grad mismatch: {ana_dir} vs {num_dir}"


def test_bound_entangled_state_lift_to_non_eb_ppt_channels() -> None:
    rng = np.random.default_rng(42)
    bank = seed_bound_entangled_ppt_channels(4, rng=rng, n_random_boundary=2)
    assert len(bank) >= 7
    non_eb_count = 0
    for name, j_mat in bank:
        ok, max_viol, reason = verify_ppt_channel_exact(j_mat, 4)
        assert ok, f"Seed {name} not CPTP+PPT: {reason} (viol={max_viol:.3e})"
        fc, _, _, ca, cb = filtered_ccnr_gpu(j_mat / 4.0, 4, steps=15, n_restarts=4)
        if fc > 1.005 and ca < 500 and cb < 500:
            non_eb_count += 1
    # Tiles UPB, Pyramid UPB, Horodecki, Checkerboard, unitary-twirled Tiles are all genuinely non-EB!
    assert non_eb_count >= 4, f"Expected >= 4 non-EB bound-entangled PPT seeds, got {non_eb_count}"


def test_direct_dual_dps2_witness_and_independent_certificate() -> None:
    # 1. Separable maximally mixed state must NOT be certified entangled
    sep4 = np.eye(16, dtype=np.complex128) / 16.0
    cert_sep = solve_dps2_witness_sdp(sep4, 4, check_both_sides=False)
    assert not cert_sep.is_certified_entangled
    assert cert_sep.certified_margin <= 1e-6

    # 2. Known bound-entangled Tiles UPB embedded in d=4 (real symmetric) -> strictly certified!
    rho_upb4 = _embed_state_direct_sum(_tiles_upb_3x3(), 3, 4)
    # Remove diagonal separable padding so pure embedded UPB has full bound entanglement margin
    rho_pure = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    rho_pure[:3, :3, :3, :3] = _tiles_upb_3x3().reshape(3, 3, 3, 3)
    rho_pure = rho_pure.reshape(16, 16)

    cert_real = solve_dps2_witness_sdp(rho_pure, 4, check_both_sides=False)
    assert cert_real.is_real
    assert cert_real.is_certified_entangled
    assert cert_real.certified_margin > 0.008
    assert cert_real.dual_residual < 1e-7
    assert cert_real.W is not None and cert_real.P is not None and cert_real.Q is not None
    # Independent re-verification
    m_re, res_re, _, _ = verify_dps2_dual_certificate(
        rho_pure, cert_real.W, cert_real.P, cert_real.Q, 4, side=cert_real.side
    )
    assert m_re > 0.008 and res_re < 1e-7

    # 3. Direct-sum embedded UPB lifted to a valid CPTP+PPT channel is ALSO certified entangled!
    j_upb = lift_ppt_state_to_channel(rho_upb4, 4, reg=1e-9)
    ok, _, _ = verify_ppt_channel_exact(j_upb, 4)
    assert ok
    cert_lift = solve_dps2_witness_sdp(j_upb / 4.0, 4, check_both_sides=True)
    assert cert_lift.is_certified_entangled, f"Expected lifted UPB channel to be entangled: {cert_lift}"

    # 4. Complex unitarily rotated bound-entangled state -> still strictly certified!
    rng = np.random.default_rng(7)
    u, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    v, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    uv = np.kron(u, v)
    rho_cplx = uv @ rho_pure @ uv.conj().T
    cert_cplx = solve_dps2_witness_sdp(rho_cplx, 4, check_both_sides=False)
    assert not cert_cplx.is_real
    assert cert_cplx.is_certified_entangled
    assert abs(cert_cplx.certified_margin - cert_real.certified_margin) < 1e-4


def test_gpu_filtered_ccnr_and_gilbert_fw_oracle() -> None:
    sep4 = np.eye(16, dtype=np.complex128) / 16.0
    fc_sep, _, _, _, _ = filtered_ccnr_gpu(sep4, 4, steps=15, n_restarts=4)
    assert fc_sep <= 1.0 + 1e-6

    fw_sep, _, _ = gilbert_fw_separability_gpu(sep4, 4, max_iters=20, n_starts=64)
    assert fw_sep < 1e-5

    rho_pure = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    rho_pure[:3, :3, :3, :3] = _tiles_upb_3x3().reshape(3, 3, 3, 3)
    rho_pure = rho_pure.reshape(16, 16)
    fc_upb, _, _, _, _ = filtered_ccnr_gpu(rho_pure, 4, steps=25, n_restarts=4)
    assert fc_upb > 1.05
    fw_upb, _, _ = gilbert_fw_separability_gpu(rho_pure, 4, max_iters=35, n_starts=96)
    assert fw_upb > 0.01


def test_qit02_spec_backward_compat_and_new_certificates() -> None:
    spec = Tier1QIT02PPT2MinimalDim()
    rng = np.random.default_rng(123)
    w = spec.sample_random_valid(4, rng)
    res = spec.check_exact(w)
    assert res.is_valid_in_X
    assert np.isfinite(spec.fast_eval(w))

    # Composition of valid PPT channels evaluated through unified 4-tier oracle
    rep = evaluate_ppt2_pair(
        w.data["J1"],
        w.data["J2"],
        4,
        filter_steps=15,
        fw_iters=20,
        run_dps2=True,
        dps2_max_d=4,
    )
    assert rep.valid_j1 and rep.valid_j2
    assert rep.dps2_cert is not None
    # Verify Choi composition identity matches specs._compose_choi
    j12 = compose_choi_np(w.data["J1"], w.data["J2"], 4)
    ok12, _, _ = verify_ppt_channel_exact(j12, 4)
    assert ok12


def test_strict_spend_ledger_cap_persistence_and_non_completed_billing(tmp_path: Path) -> None:
    ledger_path = tmp_path / "spend.jsonl"
    stop_path = tmp_path / "stop.json"
    exhausted_events: list[dict[str, Any]] = []

    # Test 0.05x cached-input pricing delta on gemini-4-hydrogen ($1.50/$7.50/$0.075)
    hyd = GEMINI4_POLICIES["gemini-4-hydrogen"]
    cost = compute_gemini_cost_usd(
        hyd,
        input_tokens=1_000_000,
        billable_output_tokens=1_000_000,
        cached_tokens=500_000,
    )
    # 0.5M uncached ($0.75) + 0.5M cached ($0.0375) + 1M output ($7.50) = $8.2875
    assert abs(cost - 8.2875) < 1e-9

    ledger = StrictSpendLedger(
        max_usd=0.30,
        ledger_path=ledger_path,
        stop_signal_path=stop_path,
        on_exhausted=lambda s: exhausted_events.append(s),
    )

    # First call fits within $0.30 (reserve ~0.123 for hydrogen 16384 output)
    res1, err1 = ledger.reserve(hyd, prompt_chars=300, max_output_tokens=32_768)
    assert res1 is not None and err1 is None
    # Non-completed interaction MUST still debit billed tokens!
    ledger.commit(
        res1,
        hyd,
        status="incomplete",
        input_tokens=10_000,
        output_tokens=2_000,
        thought_tokens=20_000,
        cached_tokens=0,
        billable_output_tokens=22_000,
        thinking_level="xhigh",
    )
    snap1 = ledger.snapshot()
    # 10k * 1.5/1M + 22k * 7.5/1M = 0.015 + 0.165 = 0.180
    assert abs(snap1["spent_usd"] - 0.18) < 1e-6
    assert snap1["calls_non_completed_billed"] == 1
    assert snap1["calls_completed"] == 0

    # Reload ledger from disk (simulating process restart!) — MUST remember $0.18 spent!
    reloaded = StrictSpendLedger(
        max_usd=0.30,
        ledger_path=ledger_path,
        stop_signal_path=stop_path,
        on_exhausted=lambda s: exhausted_events.append(s),
    )
    assert abs(reloaded.snapshot()["spent_usd"] - 0.18) < 1e-6

    # Next reservation needs ~$0.124 -> $0.18 + $0.124 > $0.30 -> MUST REJECT BEFORE DISPATCH!
    res2, err2 = reloaded.reserve(hyd, prompt_chars=300, max_output_tokens=32_768)
    assert res2 is None and err2 is not None
    assert stop_path.exists()
    assert len(exhausted_events) == 1


def test_hard_capped_proxy_http_402_sanitization_and_partial_billing(tmp_path: Path) -> None:
    calls_seen: list[dict[str, Any]] = []

    class _FakeInteractions:
        def __init__(self) -> None:
            self.n = 0

        def create(self, **kwargs: Any) -> Any:
            calls_seen.append(kwargs)
            self.n += 1
            if self.n == 1:
                # Completed response with usage
                return types.SimpleNamespace(
                    id="int_1",
                    status="completed",
                    output_text="def f(): return 1",
                    usage={
                        "total_input_tokens": 2000,
                        "total_output_tokens": 500,
                        "total_thought_tokens": 3500,
                        "cached_content_token_count": 1000,
                        "total_tokens": 6000,
                    },
                )
            if self.n == 2:
                # Non-completed interaction (must debit usage AND return HTTP 502, NOT text!)
                return types.SimpleNamespace(
                    id="int_2",
                    status="incomplete",
                    output_text="BROKEN PARTIAL",
                    usage={
                        "total_input_tokens": 2000,
                        "total_output_tokens": 100,
                        "total_thought_tokens": 9900,
                        "total_tokens": 12000,
                    },
                )
            # Simulated httpx2 transport error carrying a partial_interaction with billed tokens
            class _PartialReadError(httpx2.ReadError):
                partial_interaction: Any = None

            err = _PartialReadError("stream cut")
            err.partial_interaction = types.SimpleNamespace(
                id="int_3",
                status="cancelled",
                usage={
                    "total_input_tokens": 2000,
                    "total_output_tokens": 0,
                    "total_thought_tokens": 10000,
                    "total_tokens": 12000,
                },
            )
            raise err

    fake_client = types.SimpleNamespace(interactions=_FakeInteractions(), close=lambda: None)
    # Full worst-case xhigh reservation for gemini-4-hydrogen (65,536 output) is ~$0.493;
    # max_usd=$0.62 allows Calls 1..3 ($0.032 + $0.078 + $0.078 = $0.188 spent) then rejects Call 4!
    ledger = StrictSpendLedger(
        max_usd=0.62,
        ledger_path=tmp_path / "proxy_ledger.jsonl",
        stop_signal_path=tmp_path / "proxy_stop.json",
    )
    engine = HardCappedGeminiEngine(ledger=ledger, client=fake_client)

    with HardCappedGeminiProxyServer(engine, host="127.0.0.1", port=0) as proxy:
        url = f"{proxy.base_url}/chat/completions"
        req_payload = {
            "model": "gemini-4-hydrogen",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "evolve"},
            ],
            "temperature": 0.9,
            "top_p": 0.95,
            "seed": 42,
            "reasoning_effort": "xhigh",
        }
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def _post(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=10) as resp:
                    return int(resp.status), json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return int(e.code), json.loads(e.read().decode("utf-8"))

        # Call 1: Completed -> 200 OK, deprecated params stripped, store=False, auto_cont=False!
        c1, b1 = _post(req_payload)
        assert c1 == 200
        assert b1["choices"][0]["message"]["content"] == "def f(): return 1"
        assert calls_seen[0]["store"] is False
        assert calls_seen[0]["automatic_continuation"] is False
        for bad in ("temperature", "top_p", "top_k", "seed"):
            assert bad not in calls_seen[0]["generation_config"]

        # Call 2: Incomplete -> 502 AND usage billed!
        c2, _ = _post(req_payload)
        assert c2 == 502
        assert ledger.snapshot()["calls_non_completed_billed"] == 1

        # Call 3: Transport error with partial_interaction -> 502 AND partial usage billed!
        c3, _ = _post(req_payload)
        assert c3 == 502
        assert ledger.snapshot()["calls_non_completed_billed"] == 2

        # Call 4: Remaining headroom now < conservative call reservation -> MUST fail-fast HTTP 402!
        c4, b4 = _post(req_payload)
        assert c4 == 402
        assert b4["error"]["code"] == 402
        assert len(calls_seen) == 3  # Never dispatched upstream!


def test_strict_genai_client_has_attempts_1_and_openevolve_cfg_zero_retries() -> None:
    c = build_strict_genai_client(api_key="DUMMY_NO_NET")
    try:
        opts = c._api_client._http_options
        assert opts.retry_options is not None
        assert opts.retry_options.attempts == 1
    finally:
        c.close()

    cfg = build_openevolve_config(proxy_base_url="http://127.0.0.1:9999/v1", max_iterations=10)
    assert cfg.llm.retries == 0
    assert cfg.evaluator.parallel_evaluations == 1
    assert len(cfg.llm.models) == 2
    assert all(m.retries == 0 for m in cfg.llm.models)


def test_anthropic_provider_billing_and_fatal_quota_402_halt(tmp_path: Path) -> None:
    seen_bodies: list[dict[str, Any]] = []
    stop_path = tmp_path / "anth_stop.json"

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeHttp:
        def __init__(self) -> None:
            self.n = 0

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            seen_bodies.append(json)
            self.n += 1
            if self.n == 1:
                return _FakeResp(
                    200,
                    {
                        "id": "msg_1",
                        "stop_reason": "end_turn",
                        "content": [
                            {"type": "thinking", "thinking": "deep quantum reasoning"},
                            {"type": "text", "text": "def evolved(): return 42"},
                        ],
                        "usage": {
                            "input_tokens": 1000,
                            "cache_creation_input_tokens": 2000,
                            "cache_read_input_tokens": 5000,
                            "output_tokens": 4000,
                        },
                    },
                )
            return _FakeResp(
                400,
                {"error": {"message": "Your credit balance is too low to access the Anthropic API."}},
            )

        def close(self) -> None:
            return

    ledger = StrictSpendLedger(
        max_usd=10.0,
        ledger_path=tmp_path / "anth_ledger.jsonl",
        stop_signal_path=stop_path,
    )
    engine = HardCappedGeminiEngine(
        ledger=ledger,
        anthropic_http_client=_FakeHttp(),
        anthropic_api_key="sk-ant-test",
    )

    c1, b1 = engine.handle_chat_completions(
        {
            "model": "claude-sonnet-5-5",
            "messages": [
                {"role": "system", "content": "Quantum theorist"},
                {"role": "user", "content": "Mutate ansatz"},
            ],
            "reasoning_effort": "xhigh",
        }
    )
    assert c1 == 200
    assert b1["choices"][0]["message"]["content"] == "def evolved(): return 42"
    assert seen_bodies[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert seen_bodies[0]["output_config"] == {"effort": "xhigh"}
    # Conservative cost check: (1000 + 5000*0.10 + 2000*1.25)/1e6 * $3 + 4000/1e6 * $15
    # = 4000/1e6 * 3 + 0.06 = 0.012 + 0.06 = $0.072
    assert abs(ledger.snapshot()["spent_usd"] - 0.072) < 1e-6

    # Fatal upstream quota error MUST immediately write stop_signal and return HTTP 402!
    c2, b2 = engine.handle_chat_completions(
        {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "Mutate again"}],
        }
    )
    assert c2 == 402
    assert b2["error"]["code"] == 402
    assert stop_path.exists()


def test_wall_clock_3h_default_and_approval_gate(tmp_path: Path) -> None:
    assert DEFAULT_MAX_HOURS == 3.0
    assert DEFAULT_ITERATIONS == 120
    assert validate_wall_clock_budget(3.0, approve_over_3h=False) == 10_800.0
    assert validate_wall_clock_budget(1.5, approve_over_3h=False) == 5_400.0

    with pytest.raises(ValueError, match="approve-over-3h"):
        validate_wall_clock_budget(3.1, approve_over_3h=False)

    with pytest.raises(ValueError, match="> 0"):
        validate_wall_clock_budget(0.0, approve_over_3h=True)

    assert validate_wall_clock_budget(6.0, approve_over_3h=True) == 21_600.0

    # Must fail closed before launching proxy or running evaluation
    with pytest.raises(ValueError, match="approve-over-3h"):
        run_alphaevolve_qit02(
            max_hours=4.0,
            approve_over_3h=False,
            out_dir=tmp_path,
            dry_run=True,
        )


def test_strict_genai_client_forces_vertexai_false_and_supports_aq_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "AQ.DummyTestKeyForUnitTestsOnly123456")

    c = build_strict_genai_client()
    try:
        assert c._api_client.vertexai is False
        assert "generativelanguage.googleapis.com" in str(c._api_client._http_options.base_url)
        assert c._api_client._http_options.retry_options is not None
        assert c._api_client._http_options.retry_options.attempts == 1
    finally:
        c.close()

    cfg = build_openevolve_config(proxy_base_url="http://127.0.0.1:9999/v1", max_iterations=10)
    assert [m.name for m in cfg.llm.models] == ["gemini-4-hydrogen", "gemini-4-neon"]
    assert all(m.timeout == 600 for m in cfg.llm.models)
    assert all(m.max_tokens == 65_536 for m in cfg.llm.models)
    assert cfg.llm.reasoning_effort == "high"


def test_proxy_redacts_api_keys_and_rejects_empty_completed_text(tmp_path: Path) -> None:
    fake_aq = "AQ.UnitTestSecretKeyShouldNeverLeak987654"
    assert fake_aq not in redact_secrets(f"failed with {fake_aq} and ?key={fake_aq}")

    seen_gen_cfgs: list[dict[str, Any]] = []

    class _FakeInteractions:
        def __init__(self) -> None:
            self.n = 0

        def create(self, **kwargs: Any) -> Any:
            seen_gen_cfgs.append(dict(kwargs.get("generation_config") or {}))
            self.n += 1
            if self.n == 1:
                raise RuntimeError(f"upstream rejected url https://host/?key={fake_aq} ({fake_aq})")
            return types.SimpleNamespace(
                id="int_empty",
                status="completed",
                output_text="   ",
                usage={
                    "total_input_tokens": 500,
                    "total_output_tokens": 0,
                    "total_thought_tokens": 1000,
                    "total_tokens": 1500,
                },
            )

    ledger_path = tmp_path / "redact_ledger.jsonl"
    ledger = StrictSpendLedger(max_usd=5.0, ledger_path=ledger_path)
    engine = HardCappedGeminiEngine(
        ledger=ledger,
        client=types.SimpleNamespace(interactions=_FakeInteractions(), close=lambda: None),
    )

    c1, b1 = engine.handle_chat_completions(
        {
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert c1 == 502
    assert fake_aq not in json.dumps(b1)
    assert fake_aq not in ledger_path.read_text(encoding="utf-8")

    c2, b2 = engine.handle_chat_completions(
        {
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert c2 == 502
    assert "empty text" in b2["error"]["message"].lower()
    assert ledger.snapshot()["spent_usd"] > 0.0
    assert seen_gen_cfgs[0]["max_output_tokens"] == 65_536


def test_sanitize_dead_local_proxy_env_clears_expired_loopback_and_missing_cert(
    tmp_path: Path,
) -> None:
    # Bind a live local listener and also pick an unbound port
    live_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    live_sock.bind(("127.0.0.1", 0))
    live_sock.listen(1)
    live_port = live_sock.getsockname()[1]

    dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    dead_sock.bind(("127.0.0.1", 0))
    dead_port = dead_sock.getsockname()[1]
    dead_sock.close()

    try:
        env = {
            "HTTP_PROXY": f"http://127.0.0.1:{dead_port}",
            "HTTPS_PROXY": f"http://127.0.0.1:{live_port}",
            "http_proxy": f"http://localhost:{dead_port}",
            "SSL_CERT_FILE": str(tmp_path / "missing_cert.pem"),
        }
        cleared = sanitize_dead_local_proxy_env(env)
        assert "HTTP_PROXY" in cleared
        assert "http_proxy" in cleared
        assert "SSL_CERT_FILE" in cleared
        assert "HTTPS_PROXY" not in cleared
        assert env["HTTPS_PROXY"] == f"http://127.0.0.1:{live_port}"
        assert env["NO_PROXY"] == "127.0.0.1,localhost"
        assert env["no_proxy"] == "127.0.0.1,localhost"
    finally:
        live_sock.close()


def test_ppt2_evaluator_error_result_includes_all_map_elites_feature_dims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ce_engine.evolve.ppt2_evaluator import evaluate

    monkeypatch.setenv("CE_QIT02_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("CE_QIT02_DIMS", "4")
    bad_prog = tmp_path / "broken_cand.py"
    bad_prog.write_text("def search_ppt2_channels(*a, **kw): raise RuntimeError('boom')\n", encoding="utf-8")

    res = evaluate(str(bad_prog))
    cfg = build_openevolve_config(proxy_base_url="http://127.0.0.1:9999/v1", max_iterations=1)
    for dim_key in cfg.database.feature_dimensions:
        assert dim_key in res.metrics, f"Missing MAP-Elites feature dim {dim_key!r} on error path"
    assert res.metrics["combined_score"] == 0.0
    hist_path = tmp_path / "eval_history.jsonl"
    assert hist_path.exists()
    hist_rec = json.loads(hist_path.read_text(encoding="utf-8").splitlines()[-1])
    assert "RuntimeError: boom" in hist_rec.get("error", "")


def test_reservation_guarantees_zero_overshoot_at_full_max_output_tokens(tmp_path: Path) -> None:
    neon = GEMINI4_POLICIES["gemini-4-neon"]
    # Worst-case 65,536 output on neon costs $0.98304 + input > $0.98 -> MUST reserve >= $0.983!
    est_usd, est_in, est_out = estimate_call_reservation_usd(
        neon, prompt_chars=36_000, max_output_tokens=65_536
    )
    assert est_out == 65_536
    assert est_in >= 19_024
    assert est_usd >= 0.983

    dispatched = 0

    class _NeverCall:
        def create(self, **kwargs: Any) -> Any:
            nonlocal dispatched
            dispatched += 1
            raise AssertionError("Should never dispatch when remaining_usd < worst-case call cost!")

    ledger = StrictSpendLedger(
        max_usd=0.50,
        ledger_path=tmp_path / "strict_cap.jsonl",
        stop_signal_path=tmp_path / "strict_stop.json",
    )
    engine = HardCappedGeminiEngine(
        ledger=ledger,
        client=types.SimpleNamespace(interactions=_NeverCall(), close=lambda: None),
    )
    code, body = engine.handle_chat_completions(
        {
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "x" * 1000}],
            "reasoning_effort": "high",
            "max_tokens": 65_536,
        }
    )
    assert code == 402
    assert body["error"]["code"] == 402
    assert dispatched == 0
    assert (tmp_path / "strict_stop.json").exists()


def test_seed_bound_entangled_ppt_channels_supports_d3_and_safe_eigh_handles_nans() -> None:
    rng = np.random.default_rng(77)
    bank3 = seed_bound_entangled_ppt_channels(3, rng=rng, n_random_boundary=2)
    assert len(bank3) >= 6
    names3 = {n for n, _ in bank3}
    assert "tiles_upb" in names3
    assert "checkerboard_4x4" not in names3
    for name, j3 in bank3:
        assert j3.shape == (9, 9)
        ok, viol, reason = verify_ppt_channel_exact(j3, 3)
        assert ok, f"d=3 seed {name} failed CPTP+PPT check: {reason} (viol={viol:.2e})"

    # Degenerate + NaN/Inf Hermitian batch MUST NOT raise LinAlgError
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bad_np = np.zeros((2, 4, 4), dtype=np.complex128)
    bad_np[0, 0, 0] = complex(float("nan"), 0.0)
    bad_np[0, 1, 2] = complex(float("inf"), -1.0)
    bad_np[1] = np.eye(4, dtype=np.complex128)
    bad = torch.as_tensor(bad_np, dtype=torch.complex128, device=dev)
    ev, vec = safe_eigh_hermitian_gpu(bad)
    assert torch.all(torch.isfinite(ev))
    assert torch.all(torch.isfinite(vec.real)) and torch.all(torch.isfinite(vec.imag))


def test_population_strategy_rejects_crashed_candidates_and_cache_friendly_config() -> None:
    from openevolve.population import PopulationSnapshot, ProgramState

    strat = make_qit02_population_strategy()
    assert strat.admit is not None
    snap = PopulationSnapshot(
        programs={},
        islands=(frozenset(), frozenset()),
        feature_maps=({}, {}),
        archive=frozenset(),
        best_program_id=None,
        population_limit=64,
        archive_limit=32,
        feature_dimensions=("best_sinkhorn_ccnr", "best_fw_dist"),
        generations=(0, 0),
        last_migration_generation=0,
        migration_interval=10,
        migration_rate=0.1,
        last_iteration=0,
    )
    crashed = ProgramState(
        id="c1",
        code="broken",
        metrics={"combined_score": 0.0, "n_valid_dims": 0.0},
        generation=1,
        parent_id="seed",
        metadata={},
    )
    valid = ProgramState(
        id="v1",
        code="ok",
        metrics={"combined_score": 1.75, "n_valid_dims": 6.0},
        generation=1,
        parent_id="seed",
        metadata={},
    )
    assert strat.admit(snap, crashed, 1) is False
    assert strat.admit(snap, valid, 1) is True

    cfg = build_openevolve_config(
        proxy_base_url="http://127.0.0.1:9999/v1",
        max_iterations=10,
        thinking_level="medium",
    )
    assert cfg.checkpoint_on_improvement is True
    assert cfg.enforce_evolve_blocks is True
    assert cfg.max_code_length >= 60_000
    assert cfg.database.num_islands == 2
    assert cfg.prompt.num_top_programs == 1
    assert cfg.prompt.num_diverse_programs == 1
    assert cfg.prompt.use_template_stochasticity is False
    assert (
        cfg.prompt.suggest_simplification_after_chars is not None
        and cfg.prompt.suggest_simplification_after_chars >= 100_000
    )
    assert all(m.max_tokens == 49_152 for m in cfg.llm.models)


def test_extract_interaction_text_dict_fallback_and_empty_diagnostics() -> None:
    dict_inter = {
        "status": "completed",
        "steps": [
            {"type": "thought", "summary": "thinking"},
            {"type": "model_output", "content": [{"type": "text", "text": "def ok(): return 1"}]},
        ],
    }
    assert extract_interaction_text(dict_inter) == "def ok(): return 1"

    empty_inter = types.SimpleNamespace(
        status="completed",
        output_text="",
        steps=[
            types.SimpleNamespace(type="thought"),
            types.SimpleNamespace(type="model_output", content=[], error="AQ.SecretKeyShouldRedact9999"),
        ],
        errors=None,
    )
    diag = describe_interaction_diagnostics(empty_inter)
    assert "thought" in diag and "model_output[]" in diag
    assert "AQ.SecretKeyShouldRedact9999" not in diag


def test_range_criterion_edge_oracle_positive_and_negative_controls() -> None:
    from ce_engine.qit.ppt2_oracle import (
        _gentiles2_upb,
        _tiles_upb_3x3,
        certify_fixed_witness_dps2,
        range_criterion_edge_gap_gpu,
    )

    # Positive controls: Tiles 3x3 and native GenTiles2 4x4 MUST exhibit strict edge gap + certified DPS-2!
    for d, rho in ((3, _tiles_upb_3x3()), (4, _gentiles2_upb(4))):
        gap, mu, h_op, mode = range_criterion_edge_gap_gpu(rho, d, n_starts=192, alt_iters=12)
        assert gap > 0.01, f"Expected strict positive edge gap at d={d}, got {gap} ({mode})"
        assert mu > 0.01
        cert = certify_fixed_witness_dps2(rho, h_op, d, check_both_sides=True)
        assert cert.is_certified_entangled, f"Fixed-H DPS-2 failed to certify d={d} UPB: {cert}"
        assert cert.certified_margin > 0.005

    # Negative controls: d=4 classical dephasing and random rank-4 separable state MUST NOT certify!
    deph4 = np.zeros((16, 16), dtype=np.complex128)
    for k in range(4):
        deph4[k * 4 + k, k * 4 + k] = 0.25
    rng = np.random.default_rng(2026)
    sep4 = np.zeros((16, 16), dtype=np.complex128)
    for _ in range(4):
        a = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        a /= np.linalg.norm(a)
        b = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        b /= np.linalg.norm(b)
        ab = np.kron(a, b)
        sep4 += 0.25 * np.outer(ab, ab.conj())

    for label, rho_neg in (("deph4", deph4), ("sep4", sep4)):
        gap_n, _, h_n, _ = range_criterion_edge_gap_gpu(rho_neg, 4, n_starts=192, alt_iters=12)
        assert gap_n <= 1e-5, f"Negative control {label} had spurious edge gap {gap_n}"
        cert_n = certify_fixed_witness_dps2(rho_neg, h_n, 4, check_both_sides=False)
        assert not cert_n.is_certified_entangled, f"Negative control {label} falsely certified!"
        assert cert_n.certified_margin <= 1e-9


def test_rectangular_bottleneck_ppt_embedding_exact_cptp_and_composition() -> None:
    import torch

    from ce_engine.qit.ppt2_oracle import (
        compose_choi_np,
        compose_rect_choi_gpu,
        embed_rectangular_ppt_pair_gpu,
        project_rect_ppt_cptp_gpu,
    )

    rng = np.random.default_rng(42)
    for d, k in ((6, 4), (8, 5)):
        r1 = rng.standard_normal((d * k, d * k)) + 1j * rng.standard_normal((d * k, d * k))
        r2 = rng.standard_normal((k * d, k * d)) + 1j * rng.standard_normal((k * d, k * d))
        j1_rect = project_rect_ppt_cptp_gpu(
            torch.as_tensor(r1 @ r1.conj().T, dtype=torch.complex128),
            d,
            k,
            iters=60,
            strict_depol_repair=True,
        )
        j2_rect = project_rect_ppt_cptp_gpu(
            torch.as_tensor(r2 @ r2.conj().T, dtype=torch.complex128),
            k,
            d,
            iters=60,
            strict_depol_repair=True,
        )
        j1_sq_t, j2_sq_t = embed_rectangular_ppt_pair_gpu(j1_rect, j2_rect, d, k)
        j1_sq = j1_sq_t.cpu().numpy()
        j2_sq = j2_sq_t.cpu().numpy()
        ok1, v1, r1_msg = verify_ppt_channel_exact(j1_sq, d)
        ok2, v2, r2_msg = verify_ppt_channel_exact(j2_sq, d)
        assert ok1, f"Embedded J1 invalid ({r1_msg}, v={v1})"
        assert ok2, f"Embedded J2 invalid ({r2_msg}, v={v2})"

        j12_rect = compose_rect_choi_gpu(j1_rect, j2_rect, d, k, d).cpu().numpy()
        j12_sq = compose_choi_np(j1_sq, j2_sq, d)
        assert float(np.max(np.abs(j12_rect - j12_sq))) < 1e-12


def test_ppt2_evaluator_non_eb_gate_blocks_classical_dephasing_reward_hacking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ce_engine.evolve.ppt2_evaluator import evaluate

    monkeypatch.setenv("CE_QIT02_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("CE_QIT02_DIMS", "4")
    monkeypatch.setenv("CE_QIT02_CAND_BUDGET_S", "5.0")

    eb_prog = tmp_path / "eb_dephasing_cand.py"
    eb_prog.write_text(
        """
import numpy as np
def search_ppt2_channels(dims=(4,), time_budget_s=5.0, device=None):
    out = {}
    for d in dims:
        j = np.zeros((d, d, d, d), dtype=np.complex128)
        for k in range(d):
            j[k, k, k, k] = 1.0
        j = j.reshape(d * d, d * d)
        out[int(d)] = {"J1": j, "J2": j}
    return out
""",
        encoding="utf-8",
    )
    non_eb_prog = tmp_path / "non_eb_gentiles_cand.py"
    non_eb_prog.write_text(
        """
from ce_engine.qit.ppt2_oracle import _gentiles2_upb, lift_ppt_state_to_channel
def search_ppt2_channels(dims=(4,), time_budget_s=5.0, device=None):
    out = {}
    for d in dims:
        j = lift_ppt_state_to_channel(_gentiles2_upb(int(d)), int(d), reg=1e-11)
        out[int(d)] = {"J1": j, "J2": j}
    return out
""",
        encoding="utf-8",
    )

    res_eb = evaluate(str(eb_prog))
    res_ok = evaluate(str(non_eb_prog))
    assert res_eb.metrics["n_valid_dims"] == 1.0
    assert res_eb.metrics["n_non_eb_pairs"] == 0.0
    assert res_eb.metrics["best_sinkhorn_ccnr"] == 0.0
    assert res_eb.metrics["combined_score"] <= 0.20
    assert "[EB-EXCLUDED]" in str((res_eb.artifacts or {}).get("diagnostics", ""))

    assert res_ok.metrics["n_non_eb_pairs"] == 1.0
    assert res_ok.metrics["combined_score"] > res_eb.metrics["combined_score"] + 0.80


def test_ces_witness_anti_cheat_controls_and_breuer_hall_exactness() -> None:
    import torch

    from ce_engine.qit.ppt2_oracle import (
        _gentiles2_upb,
        _max_product_eigenvalue_gpu,
        breuer_hall_witness_np,
        certify_fixed_witness_dps2,
        ces_witness_metrics_gpu,
    )

    d = 4
    gt4 = _gentiles2_upb(d)
    eye4 = np.eye(d * d, dtype=np.complex128) / float(d * d)
    deph4 = np.zeros((d * d, d * d), dtype=np.complex128)
    for k in range(d):
        deph4[k * d + k, k * d + k] = 1.0 / float(d)
    near_deph = 0.95 * deph4 + 0.05 * gt4
    rng = np.random.default_rng(2027)
    sep9 = np.zeros((d * d, d * d), dtype=np.complex128)
    for _ in range(9):
        a = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        a /= np.linalg.norm(a)
        b = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        b /= np.linalg.norm(b)
        ab = np.kron(a, b)
        sep9 += np.outer(ab, ab.conj()) / 9.0

    # Negative controls: I/d^2, dephasing, 95% near-dephasing, and random separable MUST score 0 progress!
    for label, rho_neg in (
        ("max_mixed", eye4),
        ("deph4", deph4),
        ("near_deph", near_deph),
        ("sep9", sep9),
    ):
        gap, mu, _tail, prog, _h, mode = ces_witness_metrics_gpu(rho_neg, d, n_starts=160, alt_iters=12)
        assert prog == 0.0, f"Negative control {label} got nonzero ces_progress={prog} (mu={mu}, gap={gap}, {mode})"
        assert gap <= 1e-5, f"Negative control {label} had spurious positive ces_gap={gap}"

    # Positive controls: BOTH exact GenTiles2 AND full-rank noisy GenTiles2 MUST trigger strict CES + DPS-2 cert!
    # Exact analytical gap for (1 - p) * gt4 + p * I/16 at p=0.04: mu(0.05944) - 2*9*(0.04/16) = +0.01444!
    noisy_fullrk_gt4 = 0.96 * gt4 + 0.04 * eye4
    for label, rho_pos in (("exact_gt4", gt4), ("noisy_fullrk_gt4", noisy_fullrk_gt4)):
        gap_p, mu_p, _tail_p, prog_p, h_p, mode_p = ces_witness_metrics_gpu(
            rho_pos, d, n_starts=192, alt_iters=12
        )
        assert gap_p > 0.01, f"Positive control {label} missed ces_gap ({gap_p}, {mode_p})"
        assert mu_p > 0.01 and prog_p > 1.0
        cert = certify_fixed_witness_dps2(rho_pos, h_p, d, check_both_sides=True)
        assert cert.is_certified_entangled, f"Failed zero-trust-gap DPS-2 cert on {label}: {cert}"

    # Exact Breuer-Hall non-decomposable witness check: mu_sep == 0 on ALL d in (4, 5, 6, 7)!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(99)
    for d_bh in (4, 5, 6, 7):
        w_bh = breuer_hall_witness_np(d_bh)
        w_neg = torch.as_tensor(-w_bh, dtype=torch.complex128, device=dev)
        vmax, _, _ = _max_product_eigenvalue_gpu(w_neg, d_bh, n_starts=192, alt_iters=12, gen=gen)
        mu_bh = -vmax
        assert mu_bh >= -1e-6, f"Breuer-Hall d={d_bh} violated block-positivity: mu_sep={mu_bh}"


def test_boundary_ray_gauge_positive_negative_controls_and_odd_breuer_hall() -> None:
    import cvxpy as cp

    from ce_engine.qit.ppt2_oracle import (
        _gentiles2_upb,
        boundary_ray_project_gpu,
        boundary_ray_project_np,
        boundary_ray_witness_gauge_gpu,
        breuer_hall_witness_np,
    )

    d = 4
    d2 = d * d
    gt4 = _gentiles2_upb(d)
    eye4 = np.eye(d2, dtype=np.complex128) / float(d2)
    deph4 = np.zeros((d2, d2), dtype=np.complex128)
    for k in range(d):
        deph4[k * d + k, k * d + k] = 1.0 / float(d)

    # Full-rank random separable negative control (64 atoms)
    rng = np.random.default_rng(2028)
    sep64 = np.zeros((d2, d2), dtype=np.complex128)
    w_dir = rng.dirichlet(np.ones(64))
    for i in range(64):
        a = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        b = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        ab = np.kron(a, b)
        sep64 += w_dir[i] * np.outer(ab, ab.conj())

    # Negative controls: I/16, Dephasing, noisy Dephasing, and full-rank RandSep64 MUST score exact 0!
    for label, rho_neg in (
        ("eye4", eye4),
        ("deph4", deph4),
        ("noisy_deph4", 0.5 * deph4 + 0.5 * eye4),
        ("sep64", sep64),
    ):
        g = boundary_ray_witness_gauge_gpu(rho_neg, d, bh_steps=12, bh_restarts=6, filter_steps=18)
        assert g["bdry_p_crit"] == 0.0, f"Negative control {label} leaked bdry_p_crit={g}"
        assert g["bdry_ray_ratio"] == 0.0, f"Negative control {label} leaked bdry_ray_ratio={g}"

    # Positive controls: ray invariance at 95%, 70%, and 4% white noise + strict monotonicity of ray_ratio!
    g95 = boundary_ray_witness_gauge_gpu(0.05 * gt4 + 0.95 * eye4, d, bh_steps=10, bh_restarts=4, filter_steps=20)
    g70 = boundary_ray_witness_gauge_gpu(0.30 * gt4 + 0.70 * eye4, d, bh_steps=10, bh_restarts=4, filter_steps=20)
    g04 = boundary_ray_witness_gauge_gpu(0.96 * gt4 + 0.04 * eye4, d, bh_steps=10, bh_restarts=4, filter_steps=20)
    assert abs(g95["w_noise"] - 0.95) < 1e-6
    assert abs(g70["w_noise"] - 0.70) < 1e-6
    assert abs(g04["w_noise"] - 0.04) < 1e-6
    assert g95["bdry_p_crit"] > 0.05 and g70["bdry_p_crit"] > 0.05 and g04["bdry_p_crit"] > 0.05
    assert 0.05 < g95["bdry_ray_ratio"] < g70["bdry_ray_ratio"] < 1.0 < g04["bdry_ray_ratio"]
    assert g04["best_W_val_12"] < -1e-4

    # Verify GPU boundary_ray_project_gpu matches NumPy boundary_ray_project_np to < 1e-12!
    import torch

    rb_np, wn_np, _ = boundary_ray_project_np(0.30 * gt4 + 0.70 * eye4, d)
    rb_g, wn_g = boundary_ray_project_gpu(
        torch.as_tensor(0.30 * gt4 + 0.70 * eye4, dtype=torch.complex128), d
    )
    assert float(np.max(np.abs(rb_np - rb_g.cpu().numpy()))) < 1e-12
    assert abs(wn_np - float(wn_g.item())) < 1e-12

    # Verify odd-dimension Breuer-Hall (d=5) is genuinely non-decomposable (min_PPT == -1/3)!
    w5 = np.real(breuer_hall_witness_np(5))
    rho5 = cp.Variable((25, 25), symmetric=True)
    perm5 = [
        (i * 5 + l_idx) * 25 + (k * 5 + j)
        for i in range(5)
        for j in range(5)
        for k in range(5)
        for l_idx in range(5)
    ]
    pt5 = cp.reshape(cp.vec(rho5, order="C")[perm5], (25, 25), order="C")
    prob5 = cp.Problem(cp.Minimize(cp.trace(w5 @ rho5)), [rho5 >> 0, pt5 >> 0, cp.trace(rho5) == 1.0])
    prob5.solve(solver=cp.CLARABEL)
    assert prob5.value is not None and float(prob5.value) < -0.33


def test_polar_nuclear_norm_and_realignment_norm_gpu_accuracy_and_backward() -> None:
    from ce_engine.qit.ppt2_oracle import (
        polar_nuclear_norm_gpu,
        realignment_norm_gpu,
        realignment_norm_np,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(202612)
    for d in (4, 5, 6, 7, 8):
        d2 = d * d
        batch = rng.standard_normal((4, d2, d2)) + 1j * rng.standard_normal((4, d2, d2))
        batch = batch @ batch.conj().transpose(0, 2, 1)
        batch /= np.trace(batch, axis1=-2, axis2=-1).real[:, None, None]
        # Include rank-deficient, maximally mixed, and identically zero states
        v_low = rng.standard_normal((d2, d)) + 1j * rng.standard_normal((d2, d))
        batch[1] = v_low @ v_low.conj().T
        batch[1] /= float(np.real(np.trace(batch[1])))
        batch[2] = np.eye(d2, dtype=np.complex128) / float(d2)
        batch[3] = 0.0

        ref = np.array([realignment_norm_np(batch[i], d) for i in range(4)])
        x_re = torch.tensor(batch.real, dtype=torch.float64, device=dev, requires_grad=True)
        x_im = torch.tensor(batch.imag, dtype=torch.float64, device=dev, requires_grad=True)
        vals = realignment_norm_gpu(torch.complex(x_re, x_im), d)
        vals.sum().backward()

        assert float(np.max(np.abs(vals.detach().cpu().numpy() - ref))) < 1e-6
        assert x_re.grad is not None and x_im.grad is not None
        assert bool(torch.all(torch.isfinite(x_re.grad)) and torch.all(torch.isfinite(x_im.grad)))

    # Also verify rectangular matrices (both m > n and m < n) used by M_d -> M_k -> M_d bottlenecks
    for m, n in ((64, 36), (36, 64)):
        mat_np = rng.standard_normal((3, m, n)) + 1j * rng.standard_normal((3, m, n))
        ref_rect = np.array([float(np.sum(np.linalg.svd(mat_np[i], compute_uv=False))) for i in range(3)])
        m_re = torch.tensor(mat_np.real, dtype=torch.float64, device=dev, requires_grad=True)
        m_im = torch.tensor(mat_np.imag, dtype=torch.float64, device=dev, requires_grad=True)
        v_rect = polar_nuclear_norm_gpu(torch.complex(m_re, m_im))
        v_rect.sum().backward()
        assert float(np.max(np.abs(v_rect.detach().cpu().numpy() - ref_rect))) < 1e-6
        assert m_re.grad is not None and m_im.grad is not None
        assert bool(torch.all(torch.isfinite(m_re.grad)) and torch.all(torch.isfinite(m_im.grad)))


def test_cs_choi_lam_channel_d4_exact_rank6_and_dps2_certified() -> None:
    from ce_engine.qit.ppt2_oracle import (
        _cs_choi_lam_channel_d4,
        ces_witness_metrics_gpu,
        partial_transpose_b_np,
    )

    bank4 = seed_bound_entangled_ppt_channels(4, rng=np.random.default_rng(1), n_random_boundary=0)
    names4 = {n for n, _ in bank4}
    assert "cs_choi_lam_rk6_d4" in names4

    j_cs = _cs_choi_lam_channel_d4()
    ok, viol, reason = verify_ppt_channel_exact(j_cs, 4)
    assert ok and viol < 1e-12, f"CS Choi-Lam failed exact CPTP+PPT check: {reason} ({viol:.2e})"
    assert float(np.max(np.abs(j_cs - partial_transpose_b_np(j_cs, 4)))) < 1e-14

    ev = np.linalg.eigvalsh(0.5 * (j_cs + j_cs.conj().T))
    nz = ev[ev > 1e-10]
    expected_nz = np.array([5.0 / 12.0, 5.0 / 12.0, 13.0 / 18.0, 13.0 / 18.0, 13.0 / 18.0, 1.0])
    assert len(nz) == 6
    assert float(np.max(np.abs(nz - expected_nz))) < 1e-12

    gap, mu, _tail, prog, _h, _mode = ces_witness_metrics_gpu(j_cs / 4.0, 4, n_starts=192, alt_iters=12)
    assert gap > 0.02 and mu > 0.02 and prog > 1.02

    cert = solve_dps2_witness_sdp(j_cs / 4.0, 4, check_both_sides=False)
    assert cert.is_certified_entangled
    assert cert.certified_margin > 0.005
    assert cert.dual_residual < 1e-9


def test_marginal_shifted_fixed_witness_dps2_beats_scalar_and_rejects_separable() -> None:
    from ce_engine.qit.ppt2_oracle import (
        _gentiles2_upb,
        certify_fixed_witness_dps2,
        ces_witness_metrics_gpu,
    )

    # 1. Real GenTiles2(5): marginal shift Y_A x I + I x Y_B strictly beats scalar mu*I by > 40%!
    rho5 = _gentiles2_upb(5)
    _, _, _, _, h5, _ = ces_witness_metrics_gpu(rho5, 5, n_starts=192, alt_iters=12)
    c_sc5 = certify_fixed_witness_dps2(rho5, h5, 5, check_both_sides=False, use_marginal_shift=False)
    c_mg5 = certify_fixed_witness_dps2(rho5, h5, 5, check_both_sides=False, use_marginal_shift=True)
    assert c_sc5.is_certified_entangled and c_mg5.is_certified_entangled
    assert c_mg5.status.startswith("fixed_h_marg:")
    assert c_mg5.dual_residual < 1e-10
    assert c_mg5.certified_margin > 0.048
    assert c_mg5.certified_margin > c_sc5.certified_margin * 1.40

    # 2. Complex locally unitarily rotated GenTiles2(4) stays strictly certified with machine residual!
    rng = np.random.default_rng(31415)
    u_a, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    u_b, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    uv = np.kron(u_a, u_b)
    rho4_c = uv @ _gentiles2_upb(4) @ uv.conj().T
    _, _, _, _, h4_c, _ = ces_witness_metrics_gpu(rho4_c, 4, n_starts=192, alt_iters=12)
    c_mg4_c = certify_fixed_witness_dps2(rho4_c, h4_c, 4, check_both_sides=False, use_marginal_shift=True)
    assert not c_mg4_c.is_real
    assert c_mg4_c.is_certified_entangled
    assert c_mg4_c.certified_margin > 0.059
    assert c_mg4_c.dual_residual < 1e-10

    # 3. Separable negative controls MUST NOT certify under marginal shift!
    eye4 = np.eye(16, dtype=np.complex128) / 16.0
    deph4 = np.zeros((16, 16), dtype=np.complex128)
    for k in range(4):
        deph4[k * 4 + k, k * 4 + k] = 0.25
    _, _, _, _, h4_r, _ = ces_witness_metrics_gpu(_gentiles2_upb(4), 4, n_starts=192, alt_iters=12)
    for label, rho_neg in (("eye4", eye4), ("deph4", deph4)):
        c_neg = certify_fixed_witness_dps2(rho_neg, h4_r, 4, check_both_sides=False, use_marginal_shift=True)
        assert not c_neg.is_certified_entangled, f"Negative control {label} falsely certified!"
        assert c_neg.certified_margin <= 1e-9


def test_half_codim_ces_and_zero_false_positive_separable_controls() -> None:
    from ce_engine.qit.ppt2_oracle import (
        certify_fixed_witness_dps2,
        ces_witness_metrics_gpu,
        partial_transpose_b_np,
    )

    rng = np.random.default_rng(202604)
    d = 4
    d2 = d * d
    # 1. Rank-1, rank-2, rank-4, rank-9 separable states MUST all score EXACT prog == 0.0!
    for k_rk in (1, 2, 4, 9):
        rho_s = np.zeros((d2, d2), dtype=np.complex128)
        for _ in range(k_rk):
            a = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            b = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            a /= np.linalg.norm(a)
            b /= np.linalg.norm(b)
            ab = np.kron(a, b)
            rho_s += np.outer(ab, ab.conj()) / float(k_rk)
        gap, _mu, _tail, prog, _h, mode = ces_witness_metrics_gpu(rho_s, d, n_starts=192, alt_iters=12)
        assert prog == 0.0, f"Separable rk={k_rk} leaked prog={prog} ({mode})"
        assert gap <= 1e-6, f"Separable rk={k_rk} leaked gap={gap} ({mode})"

    # 2. Full-rank random separable state MUST have strictly negative gap!
    sep64 = np.zeros((d2, d2), dtype=np.complex128)
    w_dir = rng.dirichlet(np.ones(64))
    for i in range(64):
        a = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        b = rng.standard_normal(d) + 1j * rng.standard_normal(d)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        ab = np.kron(a, b)
        sep64 += w_dir[i] * np.outer(ab, ab.conj())
    gap64, _mu64, _tail64, _prog64, _h64, _mode64 = ces_witness_metrics_gpu(
        sep64, d, n_starts=192, alt_iters=12
    )
    assert gap64 < -0.10

    # 3. Half-codimension 2-sided operator H = P_{c1} + P_{c2}^{T_B} at c1 = c2 = d = 3 (< 2d - 1 = 5)
    #    has strictly positive certified mu_sep > 0.005 via Bose-symmetric DPS-2!
    d3 = 3
    u1 = np.linalg.qr(rng.standard_normal((9, d3)))[0]
    u2 = np.linalg.qr(rng.standard_normal((9, d3)))[0]
    h_half = u1 @ u1.T + np.real(partial_transpose_b_np(u2 @ u2.T, d3))
    h_half = 0.5 * (h_half + h_half.T)
    # Build a state supported orthogonal to u1 with minimal H energy -> strictly certified by H_half!
    q1 = np.linalg.eigh(np.eye(9) - u1 @ u1.T)[1][:, d3:]
    _eh, vh = np.linalg.eigh(q1.T @ h_half @ q1)
    v_min = q1 @ vh[:, 0]
    rho_min = np.outer(v_min, v_min.conj())
    cert_half = certify_fixed_witness_dps2(
        rho_min, h_half, d3, check_both_sides=False, use_marginal_shift=False
    )
    assert cert_half.is_certified_entangled
    assert cert_half.certified_margin > 0.001
    assert cert_half.dual_residual < 1e-10


def test_breuer_hall_ppt_channel_closed_form_and_boundary_ray_penetration() -> None:
    from ce_engine.qit.ppt2_oracle import (
        boundary_ray_witness_gauge_gpu,
        breuer_hall_ppt_channel_np,
        breuer_hall_witness_np,
        certify_fixed_witness_dps2,
    )

    # 1. Exact CPTP + PPT feasibility across all open dims d = 4..9 and presence in seed bank
    for d in (4, 5, 6, 7, 8, 9):
        j_bh = breuer_hall_ppt_channel_np(d)
        ok, viol, reason = verify_ppt_channel_exact(j_bh, d)
        assert ok, f"J_BH({d}) failed CPTP+PPT: {reason} (viol={viol:.2e})"
        assert viol < 1e-14

    bank6 = dict(seed_bound_entangled_ppt_channels(6, rng=np.random.default_rng(7), n_random_boundary=0))
    assert "breuer_hall_ppt_d6" in bank6

    # 2. Exact zero-trust-gap Clarabel DPS-2 entanglement certification of J_BH(4) and J_BH(5)
    c4 = certify_fixed_witness_dps2(
        breuer_hall_ppt_channel_np(4) / 4.0,
        breuer_hall_witness_np(4, partial_transpose=True),
        4,
        check_both_sides=True,
    )
    assert c4.is_certified_entangled
    assert abs(c4.certified_margin - (1.0 / 12.0)) < 1e-4

    c5 = certify_fixed_witness_dps2(
        breuer_hall_ppt_channel_np(5) / 5.0,
        breuer_hall_witness_np(5, partial_transpose=True),
        5,
        check_both_sides=True,
    )
    assert c5.is_certified_entangled
    assert abs(c5.certified_margin - (1.0 / 35.0)) < 1e-4

    # 3. Exact self-composition Boundary-Ray theorem: ray_ratio = (d+2)/(2(d+1)) for even d,
    #    and safe execution of boundary_ray_witness_gauge_gpu inside torch.no_grad()!
    with torch.no_grad():
        for d in (4, 6):
            j_bh = breuer_hall_ppt_channel_np(d)
            j12 = compose_choi_np(j_bh, j_bh, d)
            rho12 = 0.5 * (j12 + j12.conj().T) / float(d)
            bi = boundary_ray_witness_gauge_gpu(rho12, d, bh_steps=10, bh_restarts=4, filter_steps=12)
            expected_wn = float(d) / float(d + 2)
            expected_pc = float(d) / float(2 * (d + 1))
            expected_ray = expected_pc / (expected_wn + 1e-4)
            assert abs(bi["w_noise"] - expected_wn) < 1e-6
            assert abs(bi["bdry_p_crit"] - expected_pc) < 1e-4
            assert abs(bi["bdry_ray_ratio"] - expected_ray) < 1e-3


def test_qit02_bh_entanglement_cert_and_covariant_plateau_demiraging() -> None:
    """Verify fc<1 BH channels are certified entangled (even & odd d), while static BH plateau has 0 excess."""
    from ce_engine.evolve.ppt2_evaluator import (
        _channel_cert_tag,
        _is_ccnr_non_eb_pair,
        _is_non_eb_pair,
        _ray_excess_over_bh_covariant,
    )
    from ce_engine.qit.ppt2_oracle import bh_covariant_ray_baseline, breuer_hall_ppt_channel_np

    # 1. Both even (d=4) and odd (d=5) J_BH(d) have fc < 1, yet strict exact BH entanglement certs
    for d, expected_bh_max in ((4, -0.33), (5, -0.22)):
        j_bh = breuer_hall_ppt_channel_np(d)
        rep = evaluate_ppt2_pair(
            j_bh,
            j_bh,
            d,
            allow_repair=False,
            run_filter_gpu=False,
            run_fw_gpu=False,
            run_dps2=False,
        )
        assert rep.filtered_ccnr_j1 < 1.005
        assert rep.bh_witness_j1 < expected_bh_max
        assert rep.bh_witness_j2 < expected_bh_max
        assert _is_non_eb_pair(rep) is True
        assert _is_ccnr_non_eb_pair(rep) is False
        assert "BH" in _channel_cert_tag(rep.filtered_ccnr_j1, rep.bh_witness_j1, rep.edge_gap_j1)
        # Static covariant J_BH o J_BH sits AT the baseline => zero excess above covariant plateau!
        assert bh_covariant_ray_baseline(d) > 0.20
        assert _ray_excess_over_bh_covariant(rep) < 1e-3

    # 2. Negative control: classical completely depolarizing EB channel is strictly rejected
    j_eb = np.eye(16, dtype=np.complex128) / 4.0
    rep_eb = evaluate_ppt2_pair(
        j_eb,
        j_eb,
        4,
        allow_repair=False,
        run_filter_gpu=False,
        run_fw_gpu=False,
        run_dps2=False,
    )
    assert _is_non_eb_pair(rep_eb) is False
    assert _channel_cert_tag(rep_eb.filtered_ccnr_j1, rep_eb.bh_witness_j1, rep_eb.edge_gap_j1) == "EB"


