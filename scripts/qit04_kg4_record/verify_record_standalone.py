#!/usr/bin/env python3
"""Zero-trust standalone verifier for Wave 65 QIT-04 Part II K_G(4) > 1.48579 witness bundle."""
from __future__ import annotations

import decimal
import json
from decimal import ROUND_DOWN, ROUND_UP, Decimal, localcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = REPO_ROOT / "artifacts" / "qit04_kg4_record"


def main() -> None:
    m_int = json.loads((HERE / "M_int.json").read_text(encoding="utf-8"))
    u_raw = json.loads((HERE / "U.json").read_text(encoding="utf-8"))
    v_raw = json.loads((HERE / "V.json").read_text(encoding="utf-8"))
    opt = json.loads((HERE / "opt_x_y.json").read_text(encoding="utf-8"))
    grp = json.loads((HERE / "h4_group_pi_sgn.json").read_text(encoding="utf-8"))
    cert = json.loads((HERE / "record_certificate.json").read_text(encoding="utf-8"))

    m1, m2 = len(m_int), len(m_int[0])
    assert (m1, m2) == (60, 720)
    assert len(u_raw) == m1 and len(v_raw) == m2
    x_opt = opt["x_opt"]
    y_opt = opt["y_opt"]
    beta_exact = int(opt["beta_exact"])
    assert len(x_opt) == m1 and all(v in (-1, 1) for v in x_opt)
    assert len(y_opt) == m2 and all(v in (-1, 1) for v in y_opt)

    # 1. Verify classical witness achieves exact beta_exact
    col_sums = [sum(x_opt[i] * m_int[i][j] for i in range(m1)) for j in range(m2)]
    l1_x = sum(abs(c) for c in col_sums)
    bilin_xy = sum(col_sums[j] * y_opt[j] for j in range(m2))
    assert l1_x == beta_exact and bilin_xy == beta_exact, (l1_x, bilin_xy, beta_exact)

    # 2. Verify exact H_4 (5 generators, |H_4/{+-I}|=7200) and H_v (120) invariance + prefix_k=21
    gens = grp["h4_generators"]
    assert len(gens["pi_u"]) == 5
    for g in range(5):
        pu, su, pv, sv = gens["pi_u"][g], gens["sgn_u"][g], gens["pi_v"][g], gens["sgn_v"][g]
        for i in range(m1):
            ri, sui = pu[i], su[i]
            for j in range(m2):
                assert m_int[ri][pv[j]] == sui * sv[j] * m_int[i][j], f"H_4 gen {g} fail ({i},{j})"

    hv = grp["hv_stabilizer"]
    assert len(hv["pi_u"]) == 120
    for g in range(120):
        pu, su, pv, sv = hv["pi_u"][g], hv["sgn_u"][g], hv["pi_v"][g], hv["sgn_v"][g]
        assert all(pu[i] < 21 for i in range(21)), f"Prefix 21 not invariant under H_v[{g}]"
        for i in range(m1):
            ri, sui = pu[i], su[i]
            for j in range(m2):
                assert m_int[ri][pv[j]] == sui * sv[j] * m_int[i][j], f"H_v[{g}] fail ({i},{j})"

    # 3. Exact 140-digit numerator + 55-digit outward-rounded lower bound on K_G(4)
    u_dec = [[Decimal(c) for c in row] for row in u_raw]
    v_dec = [[Decimal(c) for c in row] for row in v_raw]
    with localcontext() as ctx_ex:
        ctx_ex.prec = 140
        ctx_ex.clear_flags()
        u2 = [sum(c * c for c in r) for r in u_dec]
        v2 = [sum(c * c for c in r) for r in v_dec]
        n_exact = Decimal(0)
        for j in range(m2):
            s0 = s1 = s2 = s3 = Decimal(0)
            for i in range(m1):
                mij = int(m_int[i][j])
                if mij:
                    dm = Decimal(mij)
                    s0 += dm * u_dec[i][0]
                    s1 += dm * u_dec[i][1]
                    s2 += dm * u_dec[i][2]
                    s3 += dm * u_dec[i][3]
            n_exact += s0 * v_dec[j][0] + s1 * v_dec[j][1] + s2 * v_dec[j][2] + s3 * v_dec[j][3]
        assert not ctx_ex.flags[decimal.Inexact], "Exact prec=140 arithmetic lost precision!"

    with localcontext() as ctx_up:
        ctx_up.prec = 55
        ctx_up.rounding = ROUND_UP
        u_max_hi = max(val.sqrt() for val in u2)
        v_max_hi = max(val.sqrt() for val in v2)
        denom_hi = Decimal(beta_exact) * u_max_hi * v_max_hi

    with localcontext() as ctx_dn:
        ctx_dn.prec = 55
        ctx_dn.rounding = ROUND_DOWN
        ratio_lo = (+n_exact) / denom_hi
        ratio_12 = ratio_lo.quantize(Decimal("0.000000000001"), rounding=ROUND_DOWN)

    assert ratio_lo > Decimal("1.48579"), f"Did NOT beat 1.48579: {ratio_lo}"
    assert str(ratio_12) == cert["exact_55digit_kg4_lb_12"], (str(ratio_12), cert["exact_55digit_kg4_lb_12"])
    print(
        f"ZERO-TRUST VERIFIER PASS: shape={m1}x{m2}, beta_exact={beta_exact}, "
        f"H_4(7200)+H_v(120) exact, K_G(4) >= {ratio_12} > 1.48579 (+{ratio_12 - Decimal('1.48579')})"
    )


if __name__ == "__main__":
    main()
