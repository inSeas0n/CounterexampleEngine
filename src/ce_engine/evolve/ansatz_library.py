"""Domain-complete algebraic ansatz library & AST/grammar structural mutation/crossover engine.

Addresses the core AlphaEvolve principle: evolve compact 20-50 line low-dimensional
parameterizations ``F(n, theta)`` across ALL mathematical conjecture domains rather than
brute-forcing unstructured $N^2$ entries:
  - **Graphs**: Dihedral $D_m$ Cayley, Projective/Polarity incidence ($PG(2,q)$),
    Block-Circulant equitable lifts, Xu-style port-glued cubic/subcubic gadget grammars,
    Paley/cyclotomic hybrids, and multi-depth rooted tree blowup grammars.
  - **Quantum Channels / States**: Heisenberg-Weyl covariant PPT channel pairs,
    UPB-boundary / GenTiles-style low-rank PPT pairs, Werner/antisymmetric rank-2 states.
  - **Matrices / Graphons / Combinatorial**: Normal unitary-interlaced matrix pencils,
    subgroup-symmetric PSD Gram matrices, iterated recursive hypergraph palettes
    (respecting $K_4^{(3)}$-free / binary-link axioms), and spherical Grothendieck sign matrices.
  - **AST/Grammar Structural Mutator & Crossover**: Real AST transformations (numeric
    scaling, modular/stride mutation, operator flipping, cross-parent defect grafting)
    strictly validated by ``ast_sandbox.validate_generator_source``.
"""

from __future__ import annotations

import ast
import copy
from typing import Any

import numpy as np

from ce_engine.evolve.ast_sandbox import (
    EVOLVE_END_MARKER,
    EVOLVE_START_MARKER,
    extract_evolve_block,
    validate_generator_source,
)

# ---------------------------------------------------------------------------
# 1. Next-Gen Graph Algebraic Ansatz Templates (Quotients, Incidence, Xu Gadgets)
# ---------------------------------------------------------------------------

ADVANCED_GRAPH_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "dihedral_cayley_lift",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Non-Abelian Dihedral D_m Cayley / Generalized Petersen / Mobius-ladder ansatz
    m = max(3, n // 2)
    j1 = max(1, min(m // 2, int(round(1.0 + abs(float(theta[0])) * max(1, m // 2 - 1)))))
    j2 = max(1, min(m // 2, int(round(1.0 + abs(float(theta[1])) * max(1, m // 2 - 1)))))
    cross_mode = int(round(abs(float(theta[2])) * 3.0)) % 3
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(m):
        for u in ((i + j1) % m, (i - j1) % m):
            if u != i:
                adj[i, u] = adj[u, i] = 1
        for u in ((i + j2) % m, (i - j2) % m):
            if u != i and m + u < n and m + i < n:
                adj[m + i, m + u] = adj[m + u, m + i] = 1
        if cross_mode == 0:
            t = i
        elif cross_mode == 1:
            t = (-i) % m
        else:
            t = (i + j1) % m
        if m + t < n:
            adj[i, m + t] = adj[m + t, i] = 1
        if cross_mode == 2 and m + i < n:
            adj[i, m + i] = adj[m + i, i] = 1
    if 2 * m < n:
        adj[0, n - 1] = adj[n - 1, 0] = 1
        adj[m, n - 1] = adj[n - 1, m] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.15, 0.45, 0.35),
        "algebraic_quotient",
    ),
    (
        "projective_polarity_incidence",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Finite-field polarity / quadratic-residue incidence graph (C4-free / expander / Paley-like)
    # Builds projective-style dot-product orthogonality over Z_p with parametric residue threshold
    p = max(3, int(round(max(3.0, n ** 0.5))))
    while p < 23 and (p % 2 == 0 or (p > 3 and p % 3 == 0)):
        p += 1
    offset = int(round(abs(float(theta[0])) * p)) % p
    mode = int(round(abs(float(theta[1])) * 2.0)) % 3
    density_cap = max(0.15, min(0.85, abs(float(theta[2]))))
    pts = []
    for x in range(p):
        for y in range(p):
            pts.append((1, x, y))
    for y in range(p):
        pts.append((0, 1, y))
    pts.append((0, 0, 1))
    pts = pts[:n]
    adj = np.zeros((n, n), dtype=np.uint8)
    if len(pts) >= n:
        for i in range(n):
            a0, a1, a2 = pts[i]
            for j in range(i + 1, n):
                b0, b1, b2 = pts[j]
                dot = (a0 * b0 + a1 * b1 + a2 * b2) % p
                if mode == 0 and dot == offset:
                    adj[i, j] = adj[j, i] = 1
                elif mode == 1 and dot in (offset, (offset + 1) % p):
                    adj[i, j] = adj[j, i] = 1
                elif mode == 2 and (dot * dot) % p <= int(density_cap * p):
                    adj[i, j] = adj[j, i] = 1
    else:
        # Fallback to cyclotomic quadratic-residue graph on Z_n
        qrs = {{(x * x) % n for x in range(1, n)}}
        for i in range(n):
            for j in range(i + 1, n):
                if ((j - i) % n) in qrs or ((i - j) % n) in qrs:
                    adj[i, j] = adj[j, i] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.0, 0.1, 0.35),
        "algebraic_quotient",
    ),
    (
        "block_circulant_quotient",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # k-part equitable block-circulant lift (generalizes Ramanujan / Bilu-Linial / ELW-2 lifts)
    k = max(2, min(6, int(round(2.0 + abs(float(theta[0])) * 4.0))))
    k = min(k, max(2, n // 2))
    m = max(1, n // k)
    stride = max(1, int(round(1.0 + abs(float(theta[1])) * max(1, m - 1))))
    intra_flag = abs(float(theta[2])) > 0.55
    adj = np.zeros((n, n), dtype=np.uint8)
    for b1 in range(k):
        for b2 in range(b1, k):
            if b1 == b2 and not intra_flag:
                continue
            shift = ((b1 + 2 * b2 + 1) * stride) % m
            for i in range(m):
                u = b1 * m + i
                v = b2 * m + ((i + shift) % m)
                if u < n and v < n and u != v:
                    adj[u, v] = adj[v, u] = 1
                if b1 != b2:
                    v2 = b2 * m + ((i + shift + 1) % m)
                    if u < n and v2 < n and u != v2:
                        adj[u, v2] = adj[v2, u] = 1
    for rem in range(k * m, n):
        u = rem % max(1, k * m)
        adj[u, rem] = adj[rem, u] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.35, 0.25, 0.30),
        "algebraic_quotient",
    ),
    (
        "xu_port_glued_cubic_grammar",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Xu-style port-glued local gadget grammar for cubic / subcubic (Delta <= 3) extrema:
    # Alternates K4-e diamond gadgets, triangle-bridge gadgets, and subdivided prism cells.
    mix = max(0.0, min(1.0, abs(float(theta[0]))))
    ring_close = abs(float(theta[1])) > 0.2
    cross_skip = max(1, min(3, int(round(1.0 + abs(float(theta[2])) * 2.0))))
    adj = np.zeros((n, n), dtype=np.uint8)
    deg = [0] * n
    def add_e(u: int, v: int) -> None:
        if u != v and 0 <= u < n and 0 <= v < n and not adj[u, v] and deg[u] < 3 and deg[v] < 3:
            adj[u, v] = adj[v, u] = 1
            deg[u] += 1
            deg[v] += 1
    ports = []
    cur = 0
    g_idx = 0
    while cur + 3 <= n:
        use_diam = ((g_idx * 0.6180339) % 1.0) < mix and (cur + 4 <= n)
        if use_diam:
            add_e(cur, cur + 1)
            add_e(cur, cur + 2)
            add_e(cur + 1, cur + 2)
            add_e(cur + 1, cur + 3)
            add_e(cur + 2, cur + 3)
            ports.append((cur, cur + 3))
            cur += 4
        else:
            add_e(cur, cur + 1)
            add_e(cur + 1, cur + 2)
            add_e(cur + 2, cur)
            ports.append((cur, cur + 2))
            cur += 3
        g_idx += 1
    for i in range(len(ports) - 1):
        add_e(ports[i][1], ports[i + 1][0])
    if ring_close and len(ports) >= 2:
        add_e(ports[-1][1], ports[0][0])
    for i in range(len(ports)):
        j = (i + cross_skip) % len(ports)
        if i != j:
            add_e(ports[i][0], ports[j][1])
    while cur < n:
        for u in range(cur):
            if deg[u] < 3:
                add_e(u, cur)
                break
        cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.65, 0.55, 0.35),
        "gadget_grammar",
    ),
    (
        "depth3_star_of_brooms_tree",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Depth-3 high-branching Kadrawi-Levit / Galvin-Hilyard rooted tree ansatz (SGT-05R)
    adj = np.zeros((n, n), dtype=np.uint8)
    if n <= 2:
        if n == 2:
            adj[0, 1] = adj[1, 0] = 1
        return adj
    hubs = max(2, min(max(2, (n - 1) // 5), int(round(2.0 + abs(float(theta[0])) * 6.0))))
    root_leaves = max(0, min(n - 1 - hubs, int(round(abs(float(theta[1])) * 0.25 * n))))
    tuft_size = max(1, min(6, int(round(1.0 + abs(float(theta[2])) * 4.0))))
    cur = 1
    for _ in range(root_leaves):
        if cur >= n:
            break
        adj[0, cur] = adj[cur, 0] = 1
        cur += 1
    lvl1 = []
    for _ in range(hubs):
        if cur >= n:
            break
        adj[0, cur] = adj[cur, 0] = 1
        lvl1.append(cur)
        cur += 1
    lvl2 = []
    h_idx = 0
    while cur < n and lvl1:
        parent = lvl1[h_idx % len(lvl1)]
        stem = cur
        adj[parent, stem] = adj[stem, parent] = 1
        lvl2.append(stem)
        cur += 1
        for _ in range(tuft_size):
            if cur >= n:
                break
            adj[stem, cur] = adj[cur, stem] = 1
            cur += 1
        h_idx += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.17, 0.0, 0.0),
        "gadget_grammar",
    ),
    (
        "asymmetric_subdivided_spider_tree",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Asymmetric double-core spider/caterpillar tree maximizing dp_out vs dp_in mode separation (SGT-05R)
    adj = np.zeros((n, n), dtype=np.uint8)
    if n <= 2:
        if n == 2:
            adj[0, 1] = adj[1, 0] = 1
        return adj
    spine = max(2, min(max(2, n // 4), int(round(2.0 + abs(float(theta[0])) * 6.0))))
    arm_len = max(1, min(4, int(round(1.0 + abs(float(theta[1])) * 3.0))))
    heavy_frac = max(0.15, min(0.85, abs(float(theta[2]))))
    for i in range(spine - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    cur = spine
    rem = max(0, n - cur)
    heavy_budget = int(round(rem * heavy_frac))
    # Heavy side on vertex 0: subdivided arms ending in 2-leaf forks
    end_heavy = min(n, cur + heavy_budget)
    while cur < end_heavy:
        prev = 0
        for _ in range(arm_len):
            if cur >= end_heavy:
                break
            adj[prev, cur] = adj[cur, prev] = 1
            prev = cur
            cur += 1
        for _ in range(2):
            if cur >= end_heavy:
                break
            adj[prev, cur] = adj[cur, prev] = 1
            cur += 1
    # Light side on spine[-1]: dense star leaves
    while cur < n:
        adj[spine - 1, cur] = adj[cur, spine - 1] = 1
        cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.25, 0.45, 0.65),
        "gadget_grammar",
    ),
    (
        "dense_complement_clique_defect",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Dense irregular non-bipartite non-planar non-singular complement K_n - H (SGT-03R)
    adj = np.ones((n, n), dtype=np.uint8)
    for i in range(n):
        adj[i, i] = 0
    mode = int(round(abs(float(theta[0])) * 3.0)) % 4
    k_star = max(2, min(max(2, n - 2), int(round(2.0 + abs(float(theta[1])) * 4.0))))
    extra = max(0, min(max(0, n - 5), int(round(abs(float(theta[2])) * 3.0))))
    if mode == 0:
        # K_n minus t disjoint P_3 paths (K_6 - 2 P_3 hits exact margin 0.16176!)
        t_paths = max(1, min(n // 3, int(round(1.0 + abs(float(theta[1])) * 2.0))))
        for t in range(t_paths):
            u0 = 3 * t
            adj[u0, u0 + 1] = adj[u0 + 1, u0] = 0
            adj[u0, u0 + 2] = adj[u0 + 2, u0] = 0
    elif mode == 1:
        for j in range(1, min(n, k_star + 1)):
            adj[0, j] = adj[j, 0] = 0
    elif mode == 2:
        plen = min(n, max(4, k_star + 2))
        for i in range(plen - 1):
            adj[i, i + 1] = adj[i + 1, i] = 0
    else:
        if n >= 5:
            for i in range(5):
                u, v = i, (i + 1) % 5
                adj[u, v] = adj[v, u] = 0
    for e in range(extra):
        u = min(n - 2, 1 + e)
        v = min(n - 1, u + 2)
        if u != v and v < n:
            adj[u, v] = adj[v, u] = 0
    return adj
{EVOLVE_END_MARKER}
""",
        (0.10, 0.55, 0.05),
        "algebraic_quotient",
    ),
    (
        "k4free_imperfect_blowup",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # K_4-free / omega=3..4 imperfect blowup of C_5 + hub / C_7 / Mycielski-like base (SGT-01R)
    mode = int(round(abs(float(theta[0])) * 2.0)) % 3
    skew = max(0.25, min(1.8, 0.5 + abs(float(theta[1])) * 1.2))
    hub_w = max(0.2, min(2.0, 0.3 + abs(float(theta[2])) * 1.5))
    if mode == 0:
        # C_5 join K_1 (wheel W_6: omega=3, chi=4, triangle-rich imperfect!)
        k = 6
        h = np.zeros((k, k), dtype=np.uint8)
        for i in range(5):
            h[i, (i + 1) % 5] = h[(i + 1) % 5, i] = 1
            h[5, i] = h[i, 5] = 1
    elif mode == 1:
        # C_7 join K_1 (W_8: omega=3, chi=4)
        k = 8
        h = np.zeros((k, k), dtype=np.uint8)
        for i in range(7):
            h[i, (i + 1) % 7] = h[(i + 1) % 7, i] = 1
            h[7, i] = h[i, 7] = 1
    else:
        # C_5 join C_5 (10-part omega=4, chi=6)
        k = 10
        h = np.ones((k, k), dtype=np.uint8)
        for i in range(k):
            h[i, i] = 0
        for a in range(5):
            for b in range(5):
                is_e = 1 if (abs(a - b) in (1, 4)) else 0
                h[a, b] = is_e
                h[5 + a, 5 + b] = is_e
    if n < k:
        return h[:n, :n].copy()
    raw = [skew ** (i % 5) for i in range(k)]
    if mode in (0, 1):
        raw[k - 1] = hub_w
    tot = sum(raw)
    sizes = [1 + int(round((n - k) * w / max(1e-9, tot))) for w in raw]
    while sum(sizes) > n:
        idx = max(range(k), key=lambda i: sizes[i])
        sizes[idx] -= 1
    while sum(sizes) < n:
        sizes[0] += 1
    offs = []
    cur = 0
    for s in sizes:
        offs.append((cur, cur + s))
        cur += s
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(k):
        a0, a1 = offs[i]
        for j in range(i + 1, k):
            if h[i, j]:
                b0, b1 = offs[j]
                adj[a0:a1, b0:b1] = 1
                adj[b0:b1, a0:a1] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.15, 0.55, 0.60),
        "algebraic_quotient",
    ),
    (
        "ramanujan_circulant_lift_gadget",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Connected non-bipartite d-regular (d=3 or d=4) Ramanujan candidate (SGT-04R)
    mode = int(round(abs(float(theta[0])) * 2.0)) % 3
    adj = np.zeros((n, n), dtype=np.uint8)
    if mode == 0 and n % 2 == 0 and n >= 6:
        # Generalized Petersen GP(m, k) (3-regular)
        m = n // 2
        k = max(1, min(max(1, (m - 1) // 2), int(round(1.0 + abs(float(theta[1])) * max(1, m // 2 - 1)))))
        for i in range(m):
            for u, v in ((i, (i + 1) % m), (i, m + i), (m + i, m + (i + k) % m)):
                if u != v:
                    adj[u, v] = adj[v, u] = 1
    elif mode == 1 and n % 2 == 0 and n >= 6:
        # Mobius-chorded 3-regular circulant: jumps {{1, n//2}} + optional swap
        half = n // 2
        step = max(1, min(half - 1, int(round(1.0 + abs(float(theta[1])) * max(1, half - 2)))))
        if np.gcd(step, n) != 1:
            step = 1
        for i in range(n):
            for u in ((i + step) % n, (i - step) % n, (i + half) % n):
                if u != i:
                    adj[i, u] = adj[u, i] = 1
    else:
        # 4-regular circulant with jumps {{1, s}} (non-bipartite for odd cycle or s=2)
        s = max(2, min(max(2, n // 2 - 1), int(round(2.0 + abs(float(theta[2])) * max(1, n // 2 - 3)))))
        for i in range(n):
            for jump in (1, s):
                u = (i + jump) % n
                if u != i:
                    adj[i, u] = adj[u, i] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.10, 0.45, 0.35),
        "algebraic_quotient",
    ),
)

# ---------------------------------------------------------------------------
# 2. Domain-Specific Algebraic Ansatze for Quantum, Matrix, Graphon & Combinatorial Specs
# ---------------------------------------------------------------------------

QUANTUM_CHANNEL_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "weyl_covariant_ppt_pair",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Heisenberg-Weyl covariant PPT CPTP channel pair (J1, J2) on C^n (Tr_B(J)=I, J>=0, J^TB>=0)
    d = max(2, int(n))
    d2 = d * d
    omega = np.exp(2j * np.pi / float(d))
    x_op = np.roll(np.eye(d, dtype=np.complex128), 1, axis=0)
    z_op = np.diag([omega ** k for k in range(d)])
    alpha = max(0.05, min(0.95, abs(float(theta[0]))))
    beta = max(0.05, min(0.95, abs(float(theta[1]))))
    phase = float(theta[2]) * np.pi
    def _build_weyl(a_w: float, ph: float) -> np.ndarray:
        j = np.zeros((d2, d2), dtype=np.complex128)
        w_sum = 0.0
        for p in range(d):
            xp = np.linalg.matrix_power(x_op, p)
            for q in range(d):
                zq = np.linalg.matrix_power(z_op, q)
                ket = (xp @ zq).reshape(-1)
                w = float(np.exp(-a_w * ((p * p + q * q) / float(d))) * (1.0 + 0.3 * np.cos(ph + p - q)))
                w = max(1e-4, w)
                w_sum += w
                j += w * np.outer(ket, ket.conj())
        j = (float(d) / max(1e-12, w_sum)) * j
        # Project strictly into CPTP cap PPT cone: Tr_B(J) = I_d, J >= 0, J^TB >= 0
        eye_d = np.eye(d, dtype=np.complex128)
        for _ in range(12):
            ev, ec = np.linalg.eigh(0.5 * (j + j.conj().T))
            j = (ec * np.maximum(ev, 0.0)) @ ec.conj().T
            j_pt = j.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
            ev2, ec2 = np.linalg.eigh(0.5 * (j_pt + j_pt.conj().T))
            j_pt = (ec2 * np.maximum(ev2, 0.0)) @ ec2.conj().T
            j = j_pt.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
            t = j.reshape(d, d, d, d)
            tr_b = np.einsum("abcb->ac", t)
            diff = (tr_b - eye_d) / float(d)
            for b in range(d):
                t[:, b, :, b] -= diff
            j = 0.5 * (t.reshape(d2, d2) + t.reshape(d2, d2).conj().T)
        ev_a = float(np.linalg.eigvalsh(j)[0])
        j_pt = j.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
        ev_b = float(np.linalg.eigvalsh(0.5 * (j_pt + j_pt.conj().T))[0])
        neg = min(ev_a, ev_b)
        if neg < 0.0:
            eps = (-neg) / ((-neg) + 1.0 / float(d)) + 1e-4
            j = (1.0 - eps) * j + eps * (np.eye(d2, dtype=np.complex128) / float(d))
        return j
    j1 = _build_weyl(alpha * 2.5, phase)
    j2 = _build_weyl(beta * 2.5, -phase + 0.5)
    return {{"J1": j1, "J2": j2}}
{EVOLVE_END_MARKER}
""",
        (0.45, 0.55, 0.30),
        "algebraic_quotient",
    ),
    (
        "lowrank_syzygy_channel_pair",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Real-symmetric low-rank Kraus-syzygy PPT CPTP channel pair (Tr_B(J)=I, J>=0, J^TB>=0)
    d = max(2, int(n))
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    mix = max(0.05, min(0.95, abs(float(theta[2]))))
    d2 = d * d
    idx = np.arange(d2, dtype=np.float64)
    r = min(d2, max(d + 1, 2 * d))
    v1 = np.stack([np.cos((k + 1) * a * (idx / float(d2)) + k * b) for k in range(r)], axis=1)
    v2 = np.stack([np.sin((k + 1) * b * (idx / float(d2)) - k * a) for k in range(r)], axis=1)
    def _proj_ppt_cp(v: np.ndarray) -> np.ndarray:
        j = v @ v.T + mix * np.eye(d2)
        j = j * (float(d) / max(1e-12, float(np.trace(j))))
        eye_d = np.eye(d)
        for _ in range(14):
            ev, ec = np.linalg.eigh(0.5 * (j + j.T))
            j = (ec * np.maximum(ev, 0.0)) @ ec.T
            j_pt = j.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
            ev2, ec2 = np.linalg.eigh(0.5 * (j_pt + j_pt.T))
            j_pt = (ec2 * np.maximum(ev2, 0.0)) @ ec2.T
            j = j_pt.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
            t = j.reshape(d, d, d, d)
            tr_b = np.einsum("abcb->ac", t)
            diff = (tr_b - eye_d) / float(d)
            for p in range(d):
                t[:, p, :, p] -= diff
            j = 0.5 * (t.reshape(d2, d2) + t.reshape(d2, d2).T)
        ev_a = float(np.linalg.eigvalsh(j)[0])
        j_pt = j.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d2, d2)
        ev_b = float(np.linalg.eigvalsh(0.5 * (j_pt + j_pt.T))[0])
        neg = min(ev_a, ev_b)
        if neg < 0.0:
            eps = (-neg) / ((-neg) + 1.0 / float(d)) + 1e-4
            j = (1.0 - eps) * j + eps * (np.eye(d2) / float(d))
        return j.astype(np.complex128)
    return {{"J1": _proj_ppt_cp(v1), "J2": _proj_ppt_cp(v2)}}
{EVOLVE_END_MARKER}
""",
        (0.35, 0.65, 0.15),
        "gadget_grammar",
    ),
    (
        "stiefel_nonunital_kraus_pair",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Parametric non-unital Stiefel-isometry Kraus pair + entangled state for QIT-01R (d=2,3)
    d = max(2, min(3, int(n)))
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    c = max(0.15, min(0.95, abs(float(theta[2]))))
    def _kraus(ang: float, damp: float) -> list:
        m = np.zeros((2 * d, d), dtype=np.complex128)
        for i in range(d):
            m[i, i] = np.cos(ang + 0.4 * i) + 0.3j * np.sin(ang)
            m[d + i, (i + 1) % d] = damp * np.sin(ang + 0.7 * i) + 0.2j
            m[0, i] += 0.35 * damp * np.exp(1j * ang * (i + 1))
        q, _ = np.linalg.qr(m)
        return [q[:d, :], q[d : 2 * d, :]]
    psi = np.zeros(d * d, dtype=np.complex128)
    for i in range(d):
        psi[i * d + i] = np.cos(a + 0.3 * i) + 0.2j * np.sin(b * (i + 1))
    psi[1] += 0.25 * np.sin(c)
    psi /= max(1e-12, float(np.linalg.norm(psi)))
    return {{"K_phi": _kraus(a, c), "K_psi": _kraus(b, 1.0 - 0.5 * c), "psi_state": psi}}
{EVOLVE_END_MARKER}
""",
        (0.45, 0.65, 0.55),
        "algebraic_quotient",
    ),
    (
        "holevo_werner_qutrit_kraus_pair",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Rank-3 Holevo-Werner perturbed non-unital qutrit Kraus pair targeting QIT-01R (d=3)
    d = max(3, min(3, int(n)))
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    mix = max(0.05, min(0.95, abs(float(theta[2]))))
    def _rank3_kraus(ang: float, eps: float) -> list:
        blocks = np.zeros((3 * d, d), dtype=np.complex128)
        for k in range(3):
            for i in range(d):
                j = (i + k) % d
                blocks[k * d + i, j] = np.exp(1j * ang * (i + 1) * (k + 1) * 0.5)
                if k == 0:
                    blocks[i, (i + 1) % d] += eps * (1.0 + 0.5j)
                elif k == 1:
                    blocks[d + i, (i + 2) % d] -= eps * np.exp(-1j * ang)
        q, _ = np.linalg.qr(blocks, mode="reduced")
        return [q[k * d : (k + 1) * d, :] for k in range(3)]
    psi = np.zeros(d * d, dtype=np.complex128)
    for i in range(d):
        psi[i * d + i] = np.exp(1j * a * i * 0.3)
        psi[i * d + ((i + 1) % d)] += 0.25 * mix * np.exp(-1j * b * (i + 1))
    psi /= max(1e-12, float(np.linalg.norm(psi)))
    return {{"K_phi": _rank3_kraus(a, 0.4 * mix), "K_psi": _rank3_kraus(b, 0.4 * (1.0 - mix)), "psi_state": psi}}
{EVOLVE_END_MARKER}
""",
        (0.35, 0.72, 0.48),
        "algebraic_quotient",
    ),
)

QUANTUM_STATE_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "ppt_bound_entangled_state_ansatz",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Parametric symmetric / Horodecki-like low-rank PPT quantum state on C^n
    a = max(0.05, min(0.95, abs(float(theta[0]))))
    b = float(theta[1]) * 3.14159
    c = max(0.02, min(0.50, abs(float(theta[2]))))
    idx = np.arange(n, dtype=np.float64)
    r = max(2, min(n, 4))
    cols = [np.cos((k + 1) * a * idx + b * k) + 1j * np.sin((k + 1) * b * idx * 0.5) for k in range(r)]
    v = np.stack(cols, axis=1)
    rho = v @ v.conj().T + c * np.eye(n, dtype=np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    tr = float(np.real(np.trace(rho)))
    return rho / max(1e-12, tr)
{EVOLVE_END_MARKER}
""",
        (0.42, 0.75, 0.10),
        "algebraic_quotient",
    ),
    (
        "werner_schmidt2_pphh_ansatz",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Schmidt-rank-2 |psi> = |a1>|b1> + |a2>|b2> ansatz for 4-copy & 5-copy d=3 Werner state (QIT-03)
    k = 5 if (n >= 200 or float(theta[0]) > 0.65) else 4
    dim = 3 ** k
    # Stay strictly inside open window (-0.5, -79/160) for k=4 or (-0.5, -9/20) for k=5
    hi_a = -0.4942 if k == 4 else -0.455
    frac = max(0.02, min(0.95, abs(float(theta[0]))))
    alpha = -0.4995 + frac * (hi_a - (-0.4995))
    ang1 = float(theta[1]) * 3.14159265
    ang2 = float(theta[2]) * 3.14159265
    idx = np.arange(dim, dtype=np.float64)
    # Mix GHZ2-aligned basis states with PPHH-style cyclic/symmetric subspace perturbations
    a1 = np.zeros(dim, dtype=np.complex128)
    b1 = np.zeros(dim, dtype=np.complex128)
    a2 = np.zeros(dim, dtype=np.complex128)
    b2 = np.zeros(dim, dtype=np.complex128)
    a1[0] = 1.0
    b1[0] = 1.0
    mid = (dim - 1) // 2
    a2[mid] = np.exp(1j * ang1)
    b2[mid] = np.exp(-1j * ang1)
    # Perturb along Hamming-weight-1 and cyclic-shift Bell-like support
    eps = 0.08 + 0.35 * abs(np.sin(ang2))
    step = max(1, dim // 9)
    for t in range(1, min(dim, 9)):
        pos = (t * step) % dim
        ph = np.exp(1j * (ang1 * t + ang2))
        a1[pos] += eps * np.cos(ang2 + t) * ph
        b1[pos] += eps * np.sin(ang1 + t) * ph.conj()
        pos2 = (dim - 1 - pos) % dim
        a2[pos2] += eps * np.sin(ang2 - t) * ph.conj()
        b2[pos2] += eps * np.cos(ang1 - t) * ph
    return {{"k": k, "alpha": float(alpha), "a1": a1, "b1": b1, "a2": a2, "b2": b2}}
{EVOLVE_END_MARKER}
""",
        (0.25, 0.45, 0.30),
        "algebraic_quotient",
    ),
)

MATRIX_NORMAL_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "normal_interlaced_unitary_pencil",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Structured unitary-interlaced normal pair (U, alpha, beta) for Marcus-de Oliveira (MAT-02)
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    c = float(theta[2]) * 3.14159265
    idx = np.arange(n, dtype=np.float64)
    eig_a = (1.0 + 0.3 * np.cos(1.7 * idx + a)) * np.exp(1j * (2.0 * np.pi * idx / float(n) + 0.25 * np.sin(a * idx)))
    eig_b = (1.1 + 0.35 * np.sin(1.3 * idx + b)) * np.exp(1j * (2.0 * np.pi * idx / float(n) * 1.3 + 0.4 + 0.2 * np.cos(b * idx)))
    h = np.zeros((n, n), dtype=np.complex128)
    for i in range(n - 1):
        val = 0.5 * np.sin(c + i * 0.7) + 0.5j * np.cos(a - i * 0.5)
        h[i, i + 1] = val
        h[i + 1, i] = -val.conj()
    eye = np.eye(n, dtype=np.complex128)
    u = np.linalg.solve(eye + h, eye - h)
    return {{"U": u, "alpha": eig_a, "beta": eig_b}}
{EVOLVE_END_MARKER}
""",
        (0.35, 0.70, 0.50),
        "algebraic_quotient",
    ),
    (
        "fourier_hadamard_normal_pencil",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Non-permutation Fourier-Hadamard / geodesic unitary + asymmetric non-collinear spectra (MAT-02)
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    c = float(theta[2]) * 3.14159265
    idx = np.arange(n, dtype=np.float64)
    # Asymmetric L-shaped / triangular non-circular complex spectra (avoids collinear/Hermitian tight loci)
    eig_a = np.cos(a + 0.9 * idx) + 1j * (0.4 + 0.9 * np.sin(1.4 * idx + b) + 0.3 * (idx == 0))
    eig_b = 1.2 * np.sin(b + 1.1 * idx) + 1j * (0.3 + 0.8 * np.cos(1.7 * idx - a) - 0.4 * (idx == n - 1))
    # Start from complex DFT unitary and rotate via skew-Hermitian generator away from permutations
    j_grid = np.outer(idx, idx)
    dft = np.exp(2j * np.pi * j_grid / float(n)) / np.sqrt(float(n))
    diag_ph = np.diag(np.exp(1j * (c * idx + 0.5 * np.sin(a * idx))))
    h = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        j = (i + 1) % n
        val = 0.45 * np.exp(1j * (c + 0.6 * i))
        h[i, j] += val
        h[j, i] -= val.conj()
    eye = np.eye(n, dtype=np.complex128)
    u = dft @ diag_ph @ np.linalg.solve(eye + h, eye - h)
    return {{"U": u, "alpha": eig_a, "beta": eig_b}}
{EVOLVE_END_MARKER}
""",
        (0.42, 0.68, 0.27),
        "gadget_grammar",
    ),
)

STEP_GRAPHON_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "turan_k43_free_3uniform_palette",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # K_4^(3)-free generalized Turan / cyclic tournament 3-uniform palette for EXT-01
    k = max(3, min(9, int(n)))
    skew = max(0.35, min(1.8, 0.7 + abs(float(theta[0])) * 0.8))
    tilt = float(theta[1]) - 0.5
    use_rec = abs(float(theta[2])) > 0.6
    # Partition k classes into 3 cyclic Turan macro-groups (g = i % 3): guaranteed K_4^(3)-free!
    raw_w = np.array([max(0.05, (skew ** (i % 3)) + 0.15 * tilt * (i // 3)) for i in range(k)], dtype=np.float64)
    weights = (raw_w / raw_w.sum()).tolist()
    triples_111 = []
    for a in range(k):
        for b in range(a + 1, k):
            for c in range(b + 1, k):
                if len({{a % 3, b % 3, c % 3}}) == 3:
                    triples_111.append((a, b, c))
    pairs_21 = []
    for u in range(k):
        for v in range(k):
            if (v % 3) == ((u + 1) % 3):
                pairs_21.append((u, v))
    rec_parts = [0] if (use_rec and k == 3) else []
    return {{"weights": weights, "triples_111": triples_111, "pairs_21": pairs_21, "recursive_parts": rec_parts}}
{EVOLVE_END_MARKER}
""",
        (0.35, 0.50, 0.25),
        "algebraic_quotient",
    ),
    (
        "iterated_recursive_blowup_palette",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Parametric recursive weighted blowup step-graphon respecting binary-link guard (EXT-02)
    k = max(3, min(12, int(n)))
    skew = max(0.15, min(2.0, 0.4 + abs(float(theta[0])) * 1.4))
    w_dens = max(0.1, min(0.95, abs(float(theta[1]))))
    rec_frac = max(0.0, min(0.8, abs(float(theta[2]))))
    raw_p = np.array([skew ** i for i in range(k)], dtype=np.float64)
    p = raw_p / raw_p.sum()
    w_mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            if ((i + j) % 3) != 0:
                w_mat[i, j] = w_mat[j, i] = 1.0 if ((i + j) % 2 == 1) else w_dens
    n_rec = max(1, min(k - 1, int(round(rec_frac * k))))
    rec_parts = list(range(n_rec))
    for r in rec_parts:
        w_mat[r, r] = 0.0
        for j in range(k):
            if r != j:
                w_mat[r, j] = w_mat[j, r] = 1.0 if w_mat[r, j] >= 0.5 else 0.0
    return {{"weights": p.tolist(), "W": w_mat, "recursive_parts": rec_parts}}
{EVOLVE_END_MARKER}
""",
        (0.55, 0.70, 0.40),
        "gadget_grammar",
    ),
    (
        "self_complementary_iterated_blowup",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Self-complementary / Paley / extended-C5 iterated blowup with binary external links on R (EXT-02)
    mode = int(round(abs(float(theta[0])) * 2.0)) % 3
    skew = max(0.3, min(1.8, 0.6 + abs(float(theta[1])) * 0.9))
    diag_nr = max(0.0, min(1.0, abs(float(theta[2]))))
    if mode == 0:
        # Paley(17) (0.195440) or Paley(13) quadratic-residue self-complementary graph
        k = 17 if n >= 17 else (13 if n >= 13 else 5)
        qrs = {{(x * x) % k for x in range(1, k)}}
        w_mat = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                if ((j - i) % k) in qrs:
                    w_mat[i, j] = w_mat[j, i] = 1.0
        rec_parts = list(range(k))
    elif mode == 1:
        # 8-vertex self-complementary blowup seed
        k = 8
        w_mat = np.zeros((k, k), dtype=np.float64)
        edges = [(0,1),(1,2),(2,3),(0,4),(0,5),(1,4),(1,6),(2,5),(2,7),(3,6),(3,7),(4,6),(5,7),(4,7)]
        for u, v in edges:
            w_mat[u, v] = w_mat[v, u] = 1.0
        rec_parts = list(range(k))
    else:
        # Hybrid C_5 recursive core + non-recursive random-blob G(n, q) parts
        k = max(6, min(10, int(n)))
        w_mat = np.zeros((k, k), dtype=np.float64)
        for i in range(5):
            w_mat[i, (i + 1) % 5] = w_mat[(i + 1) % 5, i] = 1.0
        rec_parts = [0, 1, 2, 3, 4]
        for j in range(5, k):
            w_mat[j, j] = diag_nr
            for r in rec_parts:
                if (r + j) % 2 == 0:
                    w_mat[r, j] = w_mat[j, r] = 1.0
            for j2 in range(j + 1, k):
                w_mat[j, j2] = w_mat[j2, j] = diag_nr
    amp = min(0.45, abs(float(theta[1])))
    raw_p = np.array([1.0 + amp * np.cos(skew * i) for i in range(k)], dtype=np.float64)
    raw_p = np.maximum(raw_p, 0.05)
    p = raw_p / raw_p.sum()
    return {{"weights": p.tolist(), "W": w_mat, "recursive_parts": rec_parts}}
{EVOLVE_END_MARKER}
""",
        (0.10, 0.0, 0.50),
        "algebraic_quotient",
    ),
    (
        "c5_2lift_selfcomp_cone",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # 21-vertex self-complementary 2-lift cone H_21 = {{v*}} + C_5[Kbar_2] + C_5[K_2] (S = 1 - 2*I_5)
    # Achieves exact d_ind(P_4) = 0.20068859 (margin_hi = 0.000719 from 1173/5824) with binary links on R!
    apex_w = max(0.005, min(0.15, 0.015 + abs(float(theta[0])) * 0.06))
    tilt = max(-0.25, min(0.25, float(theta[1]) - 0.5))
    flip_idx = int(round(abs(float(theta[2])) * 10.0))
    r = 5
    n_ab = 2 * r
    k = 2 * n_ab + 1
    w_mat = np.zeros((k, k), dtype=np.float64)
    for i in range(r):
        j1 = (i + 1) % r
        w_mat[2 * i : 2 * i + 2, 2 * j1 : 2 * j1 + 2] = 1.0
        w_mat[2 * j1 : 2 * j1 + 2, 2 * i : 2 * i + 2] = 1.0
    for i in range(r):
        u0, u1 = n_ab + 2 * i, n_ab + 2 * i + 1
        w_mat[u0, u1] = w_mat[u1, u0] = 1.0
        j2 = (i + 2) % r
        w_mat[n_ab + 2 * i : n_ab + 2 * i + 2, n_ab + 2 * j2 : n_ab + 2 * j2 + 2] = 1.0
        w_mat[n_ab + 2 * j2 : n_ab + 2 * j2 + 2, n_ab + 2 * i : n_ab + 2 * i + 2] = 1.0
    for i in range(r):
        for j in range(r):
            if i == j:
                blk = np.array([[0.0, 1.0], [1.0, 0.0]])
            else:
                blk = np.array([[1.0, 0.0], [0.0, 1.0]])
            w_mat[2 * i : 2 * i + 2, n_ab + 2 * j : n_ab + 2 * j + 2] = blk
            w_mat[n_ab + 2 * j : n_ab + 2 * j + 2, 2 * i : 2 * i + 2] = blk.T
    w_mat[k - 1, :n_ab] = 1.0
    w_mat[:n_ab, k - 1] = 1.0
    if flip_idx >= 5:
        u = flip_idx % n_ab
        v = n_ab + ((flip_idx * 3) % n_ab)
        w_mat[u, v] = w_mat[v, u] = 1.0 - w_mat[u, v]
    p = np.full(k, (1.0 - apex_w) / float(2 * n_ab), dtype=np.float64)
    p[:n_ab] *= 1.0 + 0.1 * tilt
    p[n_ab : 2 * n_ab] *= 1.0 - 0.1 * tilt
    p[k - 1] = apex_w
    p = np.maximum(p, 1e-4)
    p /= float(p.sum())
    return {{"weights": p.tolist(), "W": w_mat, "recursive_parts": list(range(k))}}
{EVOLVE_END_MARKER}
""",
        (0.3736, 0.50, 0.05),
        "algebraic_quotient",
    ),
)

COMBINATORIAL_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "cyclotomic_grothendieck_matrix",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Spherical / cyclotomic-angle Grothendieck game (M, U, V) in Z^(m x m) x (S^2)^m for QIT-04
    m = max(4, min(128, int(n)))
    a = float(theta[0]) * 3.14159265
    b = float(theta[1]) * 3.14159265
    shift = float(theta[2]) * 1.5707963
    idx = np.arange(m, dtype=np.float64)
    u = np.stack([
        np.cos(a * idx + 0.1),
        np.sin(a * idx + 0.1) * np.cos(b * idx),
        np.sin(a * idx + 0.1) * np.sin(b * idx),
    ], axis=1)
    v = np.stack([
        np.cos(a * idx + shift),
        np.sin(a * idx + shift) * np.cos(b * idx + 0.3),
        np.sin(a * idx + shift) * np.sin(b * idx + 0.3),
    ], axis=1)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    m_int = np.rint(2.0 * (u @ v.T)).astype(np.int64)
    if int(np.abs(m_int).sum()) == 0:
        m_int[0, 0] = 1
    return {{"M": m_int, "U": u, "V": v}}
{EVOLVE_END_MARKER}
""",
        (0.618, 0.414, 0.25),
        "algebraic_quotient",
    ),
    (
        "fibonacci_polyhedron_grothendieck",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> dict:
    # Hemisphere Fibonacci spherical polyhedron + thresholded correlation matrix for QIT-04 (m <= 128)
    m = max(4, min(128, int(n)))
    gain = max(1.0, min(6.0, 1.5 + 4.0 * abs(float(theta[0]))))
    thresh = max(0.05, min(0.85, abs(float(theta[1]))))
    twist = float(theta[2]) * 0.75
    k = np.arange(m, dtype=np.float64)
    ga = 2.399963229728653
    z = 1.0 - (k + 0.5) / float(m)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    u = np.stack([r * np.cos(ga * k), r * np.sin(ga * k), z], axis=1)
    c_t, s_t = np.cos(twist), np.sin(twist)
    rot = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, 1.0]])
    v = u @ rot.T
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    gram = u @ v.T
    m_int = np.where(np.abs(gram) >= thresh, np.rint(gain * gram), 0.0).astype(np.int64)
    if int(np.abs(m_int).sum()) == 0:
        m_int = np.rint(2.0 * gram).astype(np.int64)
    if int(np.abs(m_int).sum()) == 0:
        m_int[0, 0] = 1
    return {{"M": m_int, "U": u, "V": v}}
{EVOLVE_END_MARKER}
""",
        (0.45, 0.35, 0.15),
        "algebraic_quotient",
    ),
)

MATRIX_PSD_ANSATZE: tuple[tuple[str, str, tuple[float, ...], str], ...] = (
    (
        "nonabelian_subgroup_gram_psd",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Phase-twisted Hermitian PSD Gram matrix aligned with non-abelian orbits (MAT-01, n=6,8)
    dim = max(3, min(10, int(n)))
    phase = float(theta[0]) * 3.14159265
    decay = max(0.15, min(0.95, abs(float(theta[1]))))
    ridge = max(0.01, min(0.50, abs(float(theta[2])) * 0.4))
    idx = np.arange(dim, dtype=np.float64)
    r_cols = max(2, min(dim, 4))
    cols = []
    for k in range(r_cols):
        parity = np.where(((np.arange(dim) ^ k) & 1) == 0, 1.0, -1.0)
        ang = phase * ((idx * (k + 1)) % dim) / float(dim)
        cols.append((decay ** k) * parity * np.exp(1j * ang))
    v = np.stack(cols, axis=1)
    a = v @ v.conj().T + ridge * np.eye(dim, dtype=np.complex128)
    a = 0.5 * (a + a.conj().T)
    return a * (float(dim) / max(1e-12, float(np.real(np.trace(a)))))
{EVOLVE_END_MARKER}
""",
        (0.55, 0.72, 0.12),
        "algebraic_quotient",
    ),
)


def get_domain_ansatze(domain_type: str) -> tuple[tuple[str, str, tuple[float, ...], str], ...]:
    """Return validated advanced ansatz seeds ``(name, source, init_theta, island)`` for ``domain_type``."""
    dt = domain_type.strip().lower()
    if dt in ("graph", "digraph"):
        return ADVANCED_GRAPH_ANSATZE
    if dt == "quantum_channel":
        return QUANTUM_CHANNEL_ANSATZE
    if dt == "quantum_state":
        return QUANTUM_STATE_ANSATZE
    if dt == "matrix_psd":
        return MATRIX_PSD_ANSATZE
    if dt == "matrix_normal":
        return MATRIX_NORMAL_ANSATZE
    if dt == "step_graphon":
        return STEP_GRAPHON_ANSATZE
    if dt == "combinatorial":
        return COMBINATORIAL_ANSATZE
    return ()


# ---------------------------------------------------------------------------
# 3. True AST/Grammar Structural Mutator & Cross-Parent Splicer
# ---------------------------------------------------------------------------


class _NumericConstPerturber(ast.NodeTransformer):
    """Mutates up to ``max_edits`` non-trivial numeric constants inside an AST safely."""

    def __init__(
        self,
        rng: np.random.Generator,
        max_edits: int = 3,
        bias_direction: float = 0.0,
    ) -> None:
        self.rng = rng
        self.max_edits = max_edits
        self.bias_direction = float(np.clip(bias_direction, -1.0, 1.0))
        self.edits = 0

    def visit_Constant(self, node: ast.Constant) -> Any:
        if self.edits >= self.max_edits:
            return node
        if isinstance(node.value, bool):
            return node
        if isinstance(node.value, float) and node.value not in (0.0, 1.0, -1.0):
            if float(self.rng.random()) < 0.45:
                self.edits += 1
                lo = max(0.65, 0.72 + 0.14 * self.bias_direction)
                hi = min(1.45, 1.32 + 0.14 * self.bias_direction)
                factor = float(self.rng.uniform(lo, hi))
                return ast.copy_location(ast.Constant(value=round(node.value * factor, 4)), node)
        elif isinstance(node.value, int) and 2 <= node.value <= 12 and float(self.rng.random()) < 0.25:
            self.edits += 1
            p_up = 0.5 + 0.25 * self.bias_direction
            delta = 1 if float(self.rng.random()) < p_up else -1
            return ast.copy_location(ast.Constant(value=max(2, node.value + delta)), node)
        return node


class _BinOpStrideMutator(ast.NodeTransformer):
    """Performs small algebraic operator flips (+ <-> -, * scaling) on safe index/weight expressions."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.done = False

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        self.generic_visit(node)
        if self.done:
            return node
        if (
            isinstance(node.op, ast.Add)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, float)
            and float(self.rng.random()) < 0.35
        ):
            self.done = True
            return ast.copy_location(
                ast.BinOp(left=node.left, op=ast.Sub(), right=node.right), node
            )
        return node


def _inject_graph_symmetry_defect(source: str, rng: np.random.Generator) -> str | None:
    """AST-level structural mutation: injects a parameterized symmetry-breaking defect before `return adj`."""
    try:
        inner = extract_evolve_block(source)
    except ValueError:
        inner = source
    if "return adj" not in inner or "_ce_defect_applied" in inner:
        return None
    defect_kind = int(rng.integers(0, 3))
    if defect_kind == 0:
        # Hub-pendant / apex break controlled by theta[-1]
        patch = (
            "    _ce_defect_applied = True\n"
            "    if n >= 5 and len(theta) >= 3 and abs(float(theta[-1])) > 0.42:\n"
            "        _u = int(round(abs(float(theta[-1])) * (n - 1))) % n\n"
            "        _v = (_u + 1) % n\n"
            "        adj[_u, _v] = adj[_v, _u] = 1 - adj[_u, _v]\n"
            "    return adj"
        )
    elif defect_kind == 1:
        # 2-edge switch preserving degree sequence (critical for regular/subcubic families!)
        patch = (
            "    _ce_defect_applied = True\n"
            "    if n >= 6 and len(theta) >= 3 and float(theta[-1]) > 0.30:\n"
            "        _es = list(zip(*np.nonzero(np.triu(adj, 1))))\n"
            "        if len(_es) >= 2:\n"
            "            _a, _b = _es[0]\n"
            "            _c, _d = _es[len(_es) // 2]\n"
            "            if len({_a, _b, _c, _d}) == 4 and not adj[_a, _c] and not adj[_b, _d]:\n"
            "                adj[_a, _b] = adj[_b, _a] = 0\n"
            "                adj[_c, _d] = adj[_d, _c] = 0\n"
            "                adj[_a, _c] = adj[_c, _a] = 1\n"
            "                adj[_b, _d] = adj[_d, _b] = 1\n"
            "    return adj"
        )
    else:
        # Local triangle-cut / twin-vertex contraction perturbation
        patch = (
            "    _ce_defect_applied = True\n"
            "    if n >= 6 and len(theta) >= 3 and float(theta[-1]) < 0.35:\n"
            "        _s = max(1, n // 4)\n"
            "        for _k in range(min(2, _s)):\n"
            "            _u = (_k * 2) % n\n"
            "            _v = (n - 1 - _k) % n\n"
            "            if _u != _v:\n"
            "                adj[_u, _v] = adj[_v, _u] = 1 - adj[_u, _v]\n"
            "    return adj"
        )
    candidate = f"{EVOLVE_START_MARKER}\n{inner.replace('    return adj', patch, 1).strip()}\n{EVOLVE_END_MARKER}\n"
    return candidate if validate_generator_source(candidate).ok else None


def structural_mutate_program(
    parent_source: str,
    operator_arm: str,
    rng: np.random.Generator,
    seed_pool: tuple[tuple[str, str, tuple[float, ...]], ...],
    *,
    motif_hint: str = "",
    domain_type: str = "graph",
    calibration_deltas: dict[str, float] | None = None,
) -> tuple[str, tuple[float, ...]]:
    """Perform genuine AST/grammar structural mutation with optional TAPE calibration steering."""
    cal_bias = 0.0
    if calibration_deltas:
        vals = [float(v) for v in calibration_deltas.values() if np.isfinite(float(v))]
        if vals:
            dom = max(vals, key=abs)
            cal_bias = float(np.clip(dom * 2.0, -1.0, 1.0))

    if operator_arm in ("duality_template_seed", "symmetry_lift_and_break") and seed_pool:
        idx = int(rng.integers(0, len(seed_pool)))
        _, tmpl_src, base_theta = seed_pool[idx]
        mut_src = tmpl_src
        if domain_type in ("graph", "digraph") and operator_arm == "symmetry_lift_and_break":
            injected = _inject_graph_symmetry_defect(tmpl_src, rng)
            if injected is not None:
                mut_src = injected
        mut_theta = tuple(
            round(float(t) + float(rng.normal(0.05 * cal_bias, 0.14)), 4) for t in base_theta
        )
        return mut_src, mut_theta

    if operator_arm == "spectral_defect_inject" and domain_type in ("graph", "digraph"):
        injected = _inject_graph_symmetry_defect(parent_source, rng)
        if injected is not None:
            th = tuple(round(float(rng.uniform(0.08, 0.92)), 4) for _ in range(3))
            return injected, th

    # AST-level constant + operator transformation on the parent's EVOLVE-BLOCK
    try:
        inner = extract_evolve_block(parent_source)
    except ValueError:
        inner = parent_source
    try:
        tree = ast.parse(inner)
        max_ed = 4 if (operator_arm == "param_scale_shift" and abs(cal_bias) >= 0.10) else 3
        tree = _NumericConstPerturber(rng, max_edits=max_ed, bias_direction=cal_bias).visit(
            copy.deepcopy(tree)
        )
        if operator_arm == "ast_structural_mutate":
            tree = _BinOpStrideMutator(rng).visit(tree)
        ast.fix_missing_locations(tree)
        rebuilt = ast.unparse(tree)
        comment = f"# motif: {motif_hint[:40]}\n" if motif_hint else ""
        wrapped = f"{EVOLVE_START_MARKER}\n{comment}{rebuilt}\n{EVOLVE_END_MARKER}\n"
        if validate_generator_source(wrapped).ok:
            if operator_arm == "param_scale_shift" and abs(cal_bias) >= 0.08:
                center = float(np.clip(0.50 + 0.18 * cal_bias, 0.18, 0.82))
                th = tuple(
                    round(float(np.clip(rng.normal(center, 0.16), 0.05, 0.95)), 4)
                    for _ in range(3)
                )
            else:
                th = tuple(round(float(rng.uniform(0.06, 0.94)), 4) for _ in range(3))
            return wrapped, th
    except Exception:
        pass

    # Safe fallback: jitter theta on parent source
    th = tuple(round(float(rng.uniform(0.06, 0.94)), 4) for _ in range(3))
    return parent_source, th


def crossover_graph_programs(
    parent_a_source: str,
    parent_b_source: str,
    rng: np.random.Generator,
) -> tuple[str, tuple[float, ...]] | None:
    """True structural crossover combining two graph generators via boolean/convex blend grammar."""
    try:
        inner_a = extract_evolve_block(parent_a_source)
        inner_b = extract_evolve_block(parent_b_source)
    except ValueError:
        return None
    if "def generate(" not in inner_a or "def generate(" not in inner_b:
        return None
    if "def _gen_a(" in inner_a or "def _gen_b(" in inner_a or "def _gen_a(" in inner_b or "def _gen_b(" in inner_b:
        return None

    # Rename inner functions cleanly inside one compact composite generator
    src_a = inner_a.replace("def generate(", "def _gen_a(", 1)
    src_b = inner_b.replace("def generate(", "def _gen_b(", 1)
    # Remove duplicate `import numpy as np` in second block
    src_b = "\n".join(line for line in src_b.splitlines() if line.strip() != "import numpy as np")
    blend_op = int(rng.integers(0, 3))
    if blend_op == 0:
        # Block-split amalgamation: prefix vertices from A, suffix vertices from B + bridge edges
        comb_body = (
            "def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:\n"
            "    split = max(2, min(n - 2, int(round(max(0.2, min(0.8, abs(float(theta[0])))) * n))))\n"
            "    ga = _gen_a(split, theta)\n"
            "    gb = _gen_b(n - split, theta)\n"
            "    adj = np.zeros((n, n), dtype=np.uint8)\n"
            "    adj[:split, :split] = ga\n"
            "    adj[split:, split:] = gb\n"
            "    bridges = max(1, min(3, int(round(1.0 + abs(float(theta[2])) * 2.0))))\n"
            "    for k in range(bridges):\n"
            "        u = k % split\n"
            "        v = split + (k % max(1, n - split))\n"
            "        adj[u, v] = adj[v, u] = 1\n"
            "    return adj\n"
        )
    elif blend_op == 1:
        # Symmetric difference / XOR superposition of two algebraic graphs
        comb_body = (
            "def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:\n"
            "    ga = _gen_a(n, theta)\n"
            "    gb = _gen_b(n, (theta[1], theta[2], theta[0]) if len(theta) >= 3 else theta)\n"
            "    adj = np.bitwise_xor(ga.astype(np.uint8), gb.astype(np.uint8))\n"
            "    np.fill_diagonal(adj, 0)\n"
            "    return np.maximum(adj, adj.T)\n"
        )
    else:
        # Intersection / union selector controlled by theta[2]
        comb_body = (
            "def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:\n"
            "    ga = _gen_a(n, theta)\n"
            "    gb = _gen_b(n, theta)\n"
            "    adj = np.bitwise_and(ga, gb) if float(theta[2]) < 0.5 else np.bitwise_or(ga, gb)\n"
            "    np.fill_diagonal(adj, 0)\n"
            "    return np.maximum(adj, adj.T)\n"
        )

    wrapped = f"{EVOLVE_START_MARKER}\n{src_a.strip()}\n\n{src_b.strip()}\n\n{comb_body}{EVOLVE_END_MARKER}\n"
    if not validate_generator_source(wrapped).ok:
        return None
    th = tuple(round(float(rng.uniform(0.15, 0.85)), 4) for _ in range(3))
    return wrapped, th


def crossover_domain_programs(
    parent_a_source: str,
    parent_b_source: str,
    domain_type: str,
    rng: np.random.Generator,
    *,
    fusion_hint: str = "",
) -> tuple[str, tuple[float, ...]] | None:
    """Manifold-preserving TAPE mechanism-level fusion across graph & continuous Tier-1 domains."""
    dt = domain_type.strip().lower()
    if dt in ("graph", "digraph"):
        return crossover_graph_programs(parent_a_source, parent_b_source, rng)

    try:
        inner_a = extract_evolve_block(parent_a_source)
        inner_b = extract_evolve_block(parent_b_source)
    except ValueError:
        return None
    if "def generate(" not in inner_a or "def generate(" not in inner_b:
        return None
    if (
        "def _gen_a(" in inner_a
        or "def _gen_b(" in inner_a
        or "def _gen_a(" in inner_b
        or "def _gen_b(" in inner_b
    ):
        return None

    src_a = inner_a.replace("def generate(", "def _gen_a(", 1)
    src_b = inner_b.replace("def generate(", "def _gen_b(", 1)
    src_b = "\n".join(line for line in src_b.splitlines() if line.strip() != "import numpy as np")

    if dt == "combinatorial":
        mode = int(rng.integers(0, 2))
        if mode == 0:
            comb_body = (
                "def generate(n, theta):\n"
                "    w = max(0.15, min(0.85, abs(float(theta[0]))))\n"
                "    tb = (theta[1], theta[2], theta[0]) if len(theta) >= 3 else theta\n"
                "    da, db = _gen_a(n, theta), _gen_b(n, tb)\n"
                "    u = w * da['U'] + (1.0 - w) * db['U']\n"
                "    v = w * da['V'] + (1.0 - w) * db['V']\n"
                "    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)\n"
                "    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)\n"
                "    m = np.rint(w * da['M'] + (1.0 - w) * db['M']).astype(np.int64)\n"
                "    if not np.any(m):\n"
                "        m = np.rint(2.0 * (u @ v.T)).astype(np.int64)\n"
                "    if not np.any(m):\n"
                "        m[0, 0] = 1\n"
                "    return {'M': m, 'U': u, 'V': v}\n"
            )
        else:
            comb_body = (
                "def generate(n, theta):\n"
                "    w = max(0.15, min(0.85, abs(float(theta[0]))))\n"
                "    th = max(0.08, min(0.80, abs(float(theta[1]))))\n"
                "    g = max(1.0, min(5.0, 1.5 + 3.0 * abs(float(theta[2]))))\n"
                "    da, db = _gen_a(n, theta), _gen_b(n, theta)\n"
                "    u = w * da['U'] + (1.0 - w) * db['U']\n"
                "    v = w * da['V'] + (1.0 - w) * db['V']\n"
                "    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)\n"
                "    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)\n"
                "    gr = u @ v.T\n"
                "    m = np.where(np.abs(gr) >= th, np.rint(g * gr), 0).astype(np.int64)\n"
                "    if not np.any(m):\n"
                "        m[0, 0] = 1\n"
                "    return {'M': m, 'U': u, 'V': v}\n"
            )
    elif dt == "matrix_psd":
        use_schur = int(rng.integers(0, 2)) == 1
        if use_schur:
            # Schur product of two Hermitian PSD matrices is strictly Hermitian PSD
            comb_body = (
                "def generate(n, theta):\n"
                "    w = max(0.15, min(0.85, abs(float(theta[0]))))\n"
                "    tb = (theta[1], theta[2], theta[0]) if len(theta) >= 3 else theta\n"
                "    a, b = _gen_a(n, theta), _gen_b(n, tb)\n"
                "    m = w * (a * b) + (1.0 - w) * (0.5 * a + 0.5 * b)\n"
                "    m = 0.5 * (m + m.conj().T)\n"
                "    return m * (m.shape[0] / max(1e-12, float(np.real(np.trace(m)))))\n"
            )
        else:
            comb_body = (
                "def generate(n, theta):\n"
                "    w = max(0.15, min(0.85, abs(float(theta[0]))))\n"
                "    tb = (theta[1], theta[2], theta[0]) if len(theta) >= 3 else theta\n"
                "    m = w * _gen_a(n, theta) + (1.0 - w) * _gen_b(n, tb)\n"
                "    m = 0.5 * (m + m.conj().T)\n"
                "    return m * (m.shape[0] / max(1e-12, float(np.real(np.trace(m)))))\n"
            )
    elif dt == "quantum_channel":
        if not (
            ("'K_phi'" in inner_a or '"K_phi"' in inner_a)
            and ("'K_phi'" in inner_b or '"K_phi"' in inner_b)
        ):
            return None
        comb_body = (
            "def generate(n, theta):\n"
            "    w = min(0.85, max(0.15, abs(theta[0])))\n"
            "    da, db = _gen_a(n, theta), _gen_b(n, theta[::-1])\n"
            "    def _fk(ka, kb):\n"
            "        a, b = np.vstack(ka), np.vstack(kb)\n"
            "        r, d = max(a.shape[0], b.shape[0]), a.shape[1]\n"
            "        blk = np.zeros((r, d), a.dtype)\n"
            "        blk[:a.shape[0]] += w * a\n"
            "        blk[:b.shape[0]] += (1 - w) * b\n"
            "        q, _ = np.linalg.qr(blk, mode='reduced')\n"
            "        return list(np.split(q, r // d))\n"
            "    p = w * da['psi_state'] + (1 - w) * db['psi_state']\n"
            "    return {'K_phi': _fk(da['K_phi'], db['K_phi']), 'K_psi': _fk(da['K_psi'], db['K_psi']), 'psi_state': p / max(1e-12, np.linalg.norm(p))}\n"
        )
    elif dt == "matrix_normal":
        if not (
            ("'U'" in inner_a or '"U"' in inner_a)
            and ("'U'" in inner_b or '"U"' in inner_b)
        ):
            return None
        comb_body = (
            "def generate(n, theta):\n"
            "    w = max(0.15, min(0.85, abs(float(theta[0]))))\n"
            "    tb = (theta[1], theta[2], theta[0]) if len(theta) >= 3 else theta\n"
            "    da, db = _gen_a(n, theta), _gen_b(n, tb)\n"
            "    pu, _, qh = np.linalg.svd(w * da['U'] + (1.0 - w) * db['U'])\n"
            "    return {'U': pu @ qh, 'alpha': w * da['alpha'] + (1.0 - w) * db['alpha'], 'beta': w * da['beta'] + (1.0 - w) * db['beta']}\n"
        )
    else:
        return None

    comment = f"# tape_fusion: {fusion_hint[:64]}\n" if fusion_hint else ""
    wrapped = (
        f"{EVOLVE_START_MARKER}\n{comment}{src_a.strip()}\n\n{src_b.strip()}\n\n{comb_body}{EVOLVE_END_MARKER}\n"
    )
    if not validate_generator_source(wrapped).ok:
        return None
    th = tuple(round(float(rng.uniform(0.18, 0.82)), 4) for _ in range(3))
    return wrapped, th


__all__ = [
    "ADVANCED_GRAPH_ANSATZE",
    "COMBINATORIAL_ANSATZE",
    "MATRIX_NORMAL_ANSATZE",
    "MATRIX_PSD_ANSATZE",
    "QUANTUM_CHANNEL_ANSATZE",
    "QUANTUM_STATE_ANSATZE",
    "STEP_GRAPHON_ANSATZE",
    "crossover_domain_programs",
    "crossover_graph_programs",
    "get_domain_ansatze",
    "structural_mutate_program",
]
