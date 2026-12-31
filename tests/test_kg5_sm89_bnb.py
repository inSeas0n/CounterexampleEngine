"""CPU-safe NVRTC compilation, fail-closed overflow guards, and sm_89 exact BnB parity tests."""

from __future__ import annotations

import numpy as np
import pytest

from ce_engine.gpu.kg5_sm89_runner import (
    Kg5Sm89Session,
    certify_shifted_bnb_gpu,
    check_overflow_guard,
    compile_kg5_bnb_ptx,
)
from ce_engine.gpu.nvrtc_runner import _get_nvrtc_api


def _d4_24cell_matrix() -> np.ndarray:
    rows = []
    for i in range(4):
        for j in range(i + 1, 4):
            for s in (1.0, -1.0):
                v = np.zeros(4, dtype=np.float64)
                v[i] = 1.0
                v[j] = s
                rows.append(v / np.linalg.norm(v))
    c24 = np.asarray(rows, dtype=np.float64)
    return np.rint(128.0 * (c24 @ c24.T)).astype(np.int32)


def test_overflow_guards_fail_closed_cpu() -> None:
    """Host overflow guards must catch int16 (>32764) and int32 (>=2^29) overflow before GPU launch."""
    m24 = _d4_24cell_matrix()
    safe16, _, _, _ = check_overflow_guard(m24[1:], m24[:1], use_i16=True)
    assert safe16 is True

    bad16, _, _, _ = check_overflow_guard(m24[1:] * 100, m24[:1] * 100, use_i16=True)
    assert bad16 is False

    bad32, _, _, _ = check_overflow_guard(m24[1:] * 2_000_000, m24[:1] * 2_000_000, use_i16=False)
    assert bad32 is False


def test_sm89_nvrtc_compile_and_d4_dual_precision_parity() -> None:
    """When NVRTC 13.0 & nvcuda.dll are present, verify PTX build and exact D4 24-cell parity."""
    api = _get_nvrtc_api()
    if api is None or api.h_cuda is None:
        pytest.skip("NVRTC 13.0 / nvcuda.dll unavailable on CPU-only CI runner")

    comp = compile_kg5_bnb_ptx(arch="sm_89")
    assert comp.ok, f"NVRTC compile failed: {comp.error}\n{comp.log}"
    assert "gray_max_batch_i16_sm89" in comp.ptx
    assert "gray_max_batch_i32_sm89" in comp.ptx

    m24 = _d4_24cell_matrix()
    with Kg5Sm89Session(arch="sm_89") as sess:
        r16 = certify_shifted_bnb_gpu(
            sess,
            use_i16=True,
            m_free=m24[1:],
            row_parity=None,
            orbit_s=m24[:1],
            tail_beta=None,
            init_best=0,
            k_leaf=5,
            max_iters_root=8,
            timeout_sec=15.0,
            stop_on_exceed=False,
        )
        r32 = certify_shifted_bnb_gpu(
            sess,
            use_i16=False,
            m_free=m24[1:],
            row_parity=None,
            orbit_s=m24[:1],
            tail_beta=None,
            init_best=0,
            k_leaf=5,
            max_iters_root=8,
            timeout_sec=15.0,
            stop_on_exceed=False,
        )
        assert r16["ret"] == r32["ret"] == 3584
        assert not r16["timed_out"] and not r32["timed_out"]

        r_ok = certify_shifted_bnb_gpu(
            sess,
            use_i16=True,
            m_free=m24[1:],
            row_parity=None,
            orbit_s=m24[:1],
            tail_beta=None,
            init_best=3584,
            k_leaf=5,
            timeout_sec=15.0,
            stop_on_exceed=True,
        )
        r_neg = certify_shifted_bnb_gpu(
            sess,
            use_i16=True,
            m_free=m24[1:],
            row_parity=None,
            orbit_s=m24[:1],
            tail_beta=None,
            init_best=3583,
            k_leaf=5,
            timeout_sec=15.0,
            stop_on_exceed=True,
        )
        assert r_ok["certified_le_target"] is True
        assert r_neg["certified_le_target"] is False and r_neg["ret"] == 3584

        ov16 = certify_shifted_bnb_gpu(
            sess,
            use_i16=True,
            m_free=m24[1:] * 100,
            row_parity=None,
            orbit_s=m24[:1] * 100,
            tail_beta=None,
            init_best=0,
            k_leaf=5,
            timeout_sec=5.0,
            stop_on_exceed=False,
        )
        assert ov16["ret"] == -2
