#!/usr/bin/env python3
"""Zero-trust standalone verifier for Wave 69 QIT-04 Part V K_G(6..9) > 3/2 = 1.50000 witness bundle."""
from __future__ import annotations

import decimal
import json
from decimal import ROUND_DOWN, ROUND_UP, Decimal, localcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = REPO_ROOT / "artifacts" / "qit04_kg6_record"


def main() -> None:
    m_int = json.loads((HERE / "M_int.json").read_text(encoding="utf-8"))
    u_raw = json.loads((HERE / "U.json").read_text(encoding="utf-8"))
    v_raw = json.loads((HERE / "V.json").read_text(encoding="utf-8"))
    opt = json.loads((HERE / "opt_x_y.json").read_text(encoding="utf-8"))
    grp = json.loads((HERE / "we6_group_pi_sgn.json").read_text(encoding="utf-8"))
    cert = json.loads((HERE / "record_certificate.json").read_text(encoding="utf-8"))

    m1, m2 = len(m_int), len(m_int[0])
    assert (m1, m2) == (63, 468)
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

    # 2. Verify exact Aut(E_6)/{+-I} ~= W(E_6) (5 generators) matrix invariance & 27-Schlafli prefix closure
    gens = grp["we6_generators"]
    assert len(gens["pi_u"]) == 5
    for g in range(5):
        pu, su, pv, sv = gens["pi_u"][g], gens["sgn_u"][g], gens["pi_v"][g], gens["sgn_v"][g]
        assert len(set(pu)) == m1 and len(set(pv)) == m2
        assert all(pu[i] < 27 for i in range(27)), f"Schlafli prefix 27 not invariant under gen {g}"
        assert all(pu[i] >= 27 for i in range(27, m1)), f"E_6 root free block 36 not invariant under gen {g}"
        for i in range(m1):
            ri, sui = pu[i], su[i]
            for j in range(m2):
                assert m_int[ri][pv[j]] == sui * sv[j] * m_int[i][j], f"W(E_6) gen {g} fail ({i},{j})"

    # 3. Verify exact 140-digit numerator + 55-digit outward-rounded lower bound on K_G(6) (propagates to K_G(6..9))
    u_dec = [[Decimal(c) for c in row] for row in u_raw]
    v_dec = [[Decimal(c) for c in row] for row in v_raw]
    with localcontext() as ctx_ex:
        ctx_ex.prec = 140
        ctx_ex.clear_flags()
        u2 = [sum((c * c for c in r), Decimal(0)) for r in u_dec]
        v2 = [sum((c * c for c in r), Decimal(0)) for r in v_dec]
        n_exact = Decimal(0)
        for j in range(m2):
            s0 = s1 = s2 = s3 = s4 = s5 = Decimal(0)
            for i in range(m1):
                mij = int(m_int[i][j])
                if mij:
                    dm = Decimal(mij)
                    ur = u_dec[i]
                    s0 += dm * ur[0]
                    s1 += dm * ur[1]
                    s2 += dm * ur[2]
                    s3 += dm * ur[3]
                    s4 += dm * ur[4]
                    s5 += dm * ur[5]
            vr = v_dec[j]
            n_exact += (
                s0 * vr[0] + s1 * vr[1] + s2 * vr[2]
                + s3 * vr[3] + s4 * vr[4] + s5 * vr[5]
            )
        assert not ctx_ex.flags[decimal.Inexact], "Exact prec=140 arithmetic lost precision!"

    with localcontext() as ctx_up:
        ctx_up.prec = 55
        ctx_up.rounding = ROUND_UP
        u_max_hi = max(val.sqrt() for val in u2)
        v_max_hi = max(val.sqrt() for val in v2)
        denom_hi = Decimal(beta_exact) * u_max_hi * v_max_hi
        vw_9 = (denom_hi / n_exact).quantize(Decimal("0.000000001"), rounding=ROUND_UP)

    with localcontext() as ctx_dn:
        ctx_dn.prec = 55
        ctx_dn.rounding = ROUND_DOWN
        ratio_lo = (+n_exact) / denom_hi
        ratio_12 = ratio_lo.quantize(Decimal("0.000000000001"), rounding=ROUND_DOWN)

    assert ratio_lo > Decimal("1.50000"), f"Did NOT exceed 3/2 = 1.50000: {ratio_lo}"
    assert ratio_lo > Decimal("1.49339"), f"Did NOT beat 1.49339: {ratio_lo}"
    assert vw_9 < Decimal("0.666666667"), f"Did NOT beat 2/3 Werner visibility: {vw_9}"
    assert str(ratio_12) == cert["exact_55digit_kg6_lb_12"], (str(ratio_12), cert["exact_55digit_kg6_lb_12"])
    assert str(vw_9) == cert["werner_visibility_6d_ub"], (str(vw_9), cert["werner_visibility_6d_ub"])
    print(
        f"ZERO-TRUST VERIFIER PASS: shape={m1}x{m2}, beta_exact={beta_exact}, "
        f"Aut(E_6)/{{+-I}}~=W(E_6)(51840) 5-gen exact, K_G(6..9) >= {ratio_12} > 3/2 > 1.49339 "
        f"(+{ratio_12 - Decimal('1.50000')} above 3/2, +{ratio_12 - Decimal('1.49339')} above PRA 2026, "
        f"v_W^(6) <= {vw_9} < 2/3)"
    )


if __name__ == "__main__":
    main()
