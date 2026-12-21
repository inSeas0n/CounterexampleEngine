"""Closed-loop bi-level ``G(N, theta)`` generator synthesizer with Extrapolative Leap.

Combines:
  - AST-sandboxed parametric generator programs (``# EVOLVE-BLOCK-START..END``),
  - Inner-loop continuous parameter optimization on ``theta`` (SciPy Nelder-Mead +
    coordinate polish using ``spec.fast_eval``) over ``N_train`` (>= 5 sizes)
    + held-out ``N_val``, bounded by an explicit ``time_budget_s`` deadline,
  - ``GeometricTelemetryPacket`` feedback (BIC slope, ``P_breach(<=512)``, ``n_breach_hat``,
    3-tier inverse blueprint),
  - **Extrapolative Leap** directly to ``N = 96, 128, 160, 203, 256, 320, 400`` whenever
    the scaling law predicts crossing in ``(max(N_train), min(512, n_max)]``,
  - Optional local ``llama-server`` (``http://127.0.0.1:8081/v1``, ``trust_env=False``,
    guarded by ``gpu_arbiter``) PLUS a deterministic offline AST/parametric mutation
    fallback when ``:8081`` is stopped.
"""

from __future__ import annotations

import contextlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
from scipy.optimize import minimize

from ce_engine.arbiter.gpu_arbiter import DEFAULT_ROUTER_URL, gpu_status
from ce_engine.evolve.ansatz_library import (
    crossover_domain_programs,
    get_domain_ansatze,
    structural_mutate_program,
)
from ce_engine.evolve.archive import (
    DEFAULT_ISLAND_ROLES,
    CVTArchiveEntry,
    CVTMapElitesArchive,
    MultiIslandCVTArchive,
    OperatorBandit,
    TightBasinQuarantine,
)
from ce_engine.evolve.ast_sandbox import (
    EVOLVE_END_MARKER,
    EVOLVE_START_MARKER,
    load_generator_callable,
    validate_generator_source,
)
from ce_engine.evolve.duality_seeder import Pillar2DualitySeeder
from ce_engine.evolve.pattern_boost import (
    PatternBoostConfig,
    PatternBoostEngine,
    PatternBoostResult,
)
from ce_engine.evolve.solver_coevolution import (
    SolverStrategy,
    get_seed_solver_strategies,
    mutate_solver_strategy,
)
from ce_engine.evolve.symbolic_lifter import distill_rich_structure, lift_witness_to_program
from ce_engine.evolve.tape import (
    PopulationAnalyzer,
    TapePopulationRecord,
    TapeRevisionBrief,
    TeacherDiagnostic,
    TeacherReferenceBank,
    compute_teacher_alignment,
)
from ce_engine.evolve.telemetry import GeometricTelemetryPacket, build_telemetry_packet
from ce_engine.gpu.gpu_solver import SolveConfig, solve_conjecture
from ce_engine.spec.spec import ConjectureSpec, ExactCheckResult, ExactWitness

if TYPE_CHECKING:
    from collections.abc import Callable

# ---------------------------------------------------------------------------
# General Mathematical Parametric Generator Pool (all AST-sandbox verified)
# ---------------------------------------------------------------------------

_SEED_GRAPH_GENERATORS: tuple[tuple[str, str, tuple[float, ...]], ...] = (
    (
        "constant_path_hub_star",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General constant-length path P_(L+1) (independent of n!) with all remaining
    # n - (L + 1) leaves attached at an interior hub (or symmetric pair of hubs).
    # Generalizes stars (L=0), 1-sided brooms (hub=0), and centered double-tailed comets (hub=L/2).
    path_l = max(2, min(n - 2, int(round(2.0 + max(0.0, min(1.5, float(theta[0]))) * 16.0))))
    hub = max(0, min(path_l, int(round(max(0.0, min(1.0, float(theta[1]))) * path_l))))
    split = max(0.0, min(0.5, float(theta[2]))) if len(theta) > 2 else 0.0
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(path_l):
        adj[i, i + 1] = adj[i + 1, i] = 1
    rem = max(0, n - (path_l + 1))
    n_second = int(round(rem * split)) if split > 0.05 else 0
    n_first = rem - n_second
    hub2 = path_l - hub
    cur = path_l + 1
    for _ in range(n_first):
        if cur >= n:
            break
        adj[hub, cur] = adj[cur, hub] = 1
        cur += 1
    for _ in range(n_second):
        if cur >= n:
            break
        adj[hub2, cur] = adj[cur, hub2] = 1
        cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.5, 0.45, 0.0),
    ),
    (
        "broom_kite_star",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General 1-sided or 2-sided broom / kite / clique-path-star:
    # a_frac in [0.05, 0.95], b_frac in [0.0, 0.50], optional end-clique k in [1..6].
    a_frac = max(0.05, min(0.95, float(theta[0])))
    b_frac = max(0.0, min(0.50, float(theta[1])))
    if a_frac + b_frac > 0.97:
        scale = 0.97 / (a_frac + b_frac)
        a_frac *= scale
        b_frac *= scale
    c_raw = abs(float(theta[2])) if len(theta) > 2 else 0.0
    clique_k = 1 if c_raw < 0.35 else max(2, min(6, int(round(1.0 + c_raw * 5.0))))
    a_leaves = max(0, int(round(n * a_frac)))
    b_leaves = max(0, int(round(n * b_frac)))
    rem_core = max(2, n - a_leaves - b_leaves)
    if clique_k > rem_core - 1:
        clique_k = max(1, rem_core - 1)
    while clique_k + (rem_core - clique_k) + a_leaves + b_leaves > n and a_leaves > 0:
        a_leaves -= 1
    while clique_k + (rem_core - clique_k) + a_leaves + b_leaves > n and b_leaves > 0:
        b_leaves -= 1
    path_nodes = max(2, n - a_leaves - b_leaves - max(0, clique_k - 1))
    adj = np.zeros((n, n), dtype=np.uint8)
    # Build end-clique on vertices 0..clique_k-1 (just vertex 0 when clique_k == 1)
    for u in range(clique_k):
        for v in range(u + 1, clique_k):
            adj[u, v] = adj[v, u] = 1
    # Attach path bridge starting from vertex clique_k - 1
    p_start = clique_k - 1
    cur = clique_k
    prev = p_start
    for _ in range(max(1, path_nodes - 1)):
        if cur >= n:
            break
        adj[prev, cur] = adj[cur, prev] = 1
        prev = cur
        cur += 1
    p_end = prev
    # Attach a_leaves on p_end (1-sided broom when b_leaves == 0, clique_k == 1)
    for _ in range(a_leaves):
        if cur >= n:
            break
        adj[p_end, cur] = adj[cur, p_end] = 1
        cur += 1
    # Attach b_leaves on p_start (or remaining vertices)
    while cur < n:
        adj[p_start, cur] = adj[cur, p_start] = 1
        cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.86, 0.0, 0.0),
    ),
    (
        "star_of_stars",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General depth-2 star-of-stars / subdivided-star tree:
    # (num_branches, branch_leaf_skew, hub_leaves)
    adj = np.zeros((n, n), dtype=np.uint8)
    if n <= 2:
        if n == 2:
            adj[0, 1] = adj[1, 0] = 1
        return adj
    hub_frac = max(0.0, min(0.45, float(theta[2])))
    hub_leaves = int(round(hub_frac * (n - 1)))
    rem = max(2, (n - 1) - hub_leaves)
    max_b = max(2, rem // 2)
    b_frac = max(0.0, min(1.0, float(theta[0])))
    num_b = max(2, min(max_b, int(round(2.0 + b_frac * max(0, max_b - 2)))))
    cur = 1
    for _ in range(hub_leaves):
        if cur >= n:
            break
        adj[0, cur] = adj[cur, 0] = 1
        cur += 1
    stems = []
    for _ in range(num_b):
        if cur >= n:
            break
        adj[0, cur] = adj[cur, 0] = 1
        stems.append(cur)
        cur += 1
    leftover = n - cur
    if stems and leftover > 0:
        skew = max(0.05, min(0.95, float(theta[1])))
        weights = [skew ** i for i in range(len(stems))]
        w_sum = sum(weights)
        alloc = [int(round(leftover * w / w_sum)) for w in weights]
        while sum(alloc) > leftover:
            idx = max(range(len(alloc)), key=lambda i: alloc[i])
            alloc[idx] -= 1
        while sum(alloc) < leftover:
            alloc[0] += 1
        for stem, cnt in zip(stems, alloc):
            for _ in range(cnt):
                if cur >= n:
                    break
                adj[stem, cur] = adj[cur, stem] = 1
                cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.25, 0.85, 0.0),
    ),
    (
        "clique_blowup",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General lexicographic product / clique-blowup of a small base graph H (k in [4..9])
    # Each module i is a clique (true twins) or independent set (false twins) with size w_i >= 1.
    k = max(4, min(9, int(round(4.0 + max(0.0, min(1.0, abs(float(theta[0])))) * 5.0))))
    k = min(k, n)
    base_sel = int(round(abs(float(theta[1])) * 4.0)) % 4
    skew = max(0.15, min(0.95, abs(float(theta[2]))))
    # Build base graph H on k vertices
    h = np.zeros((k, k), dtype=np.uint8)
    if base_sel == 0:
        # Path P_k
        for i in range(k - 1):
            h[i, i + 1] = h[i + 1, i] = 1
    elif base_sel == 1:
        # Cycle C_k
        for i in range(k):
            h[i, (i + 1) % k] = h[(i + 1) % k, i] = 1
    elif base_sel == 2:
        # Star S_k with hub 0
        for i in range(1, k):
            h[0, i] = h[i, 0] = 1
    else:
        # Wheel W_k with hub 0
        for i in range(1, k):
            h[0, i] = h[i, 0] = 1
            j = 1 + (i % (k - 1))
            if i != j:
                h[i, j] = h[j, i] = 1
    # Allocate positive integer weights summing to n
    raw_w = [1.0 + (skew ** i) * 4.0 for i in range(k)]
    raw_w[0] = 1.0  # keep hub compact to favor large neighborhood independence
    tot_w = sum(raw_w)
    rem = n - k
    sizes = [1 + int(round(rem * w / tot_w)) for w in raw_w]
    while sum(sizes) > n:
        idx = max(range(k), key=lambda i: sizes[i])
        sizes[idx] -= 1
    while sum(sizes) < n:
        sizes[k - 1] += 1
    offsets = []
    cur = 0
    for s in sizes:
        offsets.append((cur, cur + s))
        cur += s
    adj = np.zeros((n, n), dtype=np.uint8)
    # Fill internal clique on alternating modules (keeping last module independent if base_sel >= 2)
    for i in range(k):
        a0, a1 = offsets[i]
        make_clique = (i < k - 1) if base_sel >= 2 else (i % 2 == 0)
        if make_clique and (a1 - a0) > 1:
            adj[a0:a1, a0:a1] = 1
            for u in range(a0, a1):
                adj[u, u] = 0
        for j in range(i + 1, k):
            if h[i, j]:
                b0, b1 = offsets[j]
                adj[a0:a1, b0:b1] = 1
                adj[b0:b1, a0:a1] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.5, 0.55, 0.7),
    ),
    (
        "cubic_truncated_polyhedron",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General vertex-truncation (triangle-inflation) of small 3-regular polyhedra
    # (K4, Prism_6, K_{3,3}, Q_3, Petersen): preserves 3-regularity (Delta <= 3) cleanly!
    sel = int(round(abs(float(theta[0])) * 4.0)) % 5
    edges = []
    if sel == 0 or n < 6:
        v_cnt = 4
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    elif sel == 1 or n < 8:
        v_cnt = 6
        edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
    elif sel == 2:
        v_cnt = 6
        edges = [(i, 3 + j) for i in range(3) for j in range(3)]
    elif sel == 3 or n < 10:
        v_cnt = 8
        edges = [(u, u ^ (1 << b)) for u in range(8) for b in range(3) if u < (u ^ (1 << b))]
    else:
        v_cnt = 10
        edges = []
        for i in range(5):
            edges.append((i, (i + 1) % 5))
            edges.append((i, 5 + i))
            edges.append((5 + i, 5 + ((i + 2) % 5)))
    adj_sets = [set() for _ in range(v_cnt)]
    for u, v in edges:
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    # Iteratively truncate degree-3 vertices (each truncation adds +2 vertices as a K3)
    stride = max(1, int(round(1.0 + abs(float(theta[1])) * 5.0)))
    cursor = int(round(abs(float(theta[2])) * v_cnt))
    while len(adj_sets) + 2 <= n:
        cands = [u for u, nb in enumerate(adj_sets) if len(nb) == 3]
        if not cands:
            break
        u = cands[cursor % len(cands)]
        cursor += stride
        nbrs = sorted(adj_sets[u])
        if len(nbrs) != 3:
            break
        v1 = len(adj_sets)
        v2 = v1 + 1
        adj_sets.append(set())
        adj_sets.append(set())
        # Disconnect u from nbrs[1], nbrs[2] and rewire onto new triangle (u, v1, v2)
        for old_nb, new_v in ((nbrs[1], v1), (nbrs[2], v2)):
            adj_sets[u].discard(old_nb)
            adj_sets[old_nb].discard(u)
            adj_sets[new_v].add(old_nb)
            adj_sets[old_nb].add(new_v)
        for a, b in ((u, v1), (u, v2), (v1, v2)):
            adj_sets[a].add(b)
            adj_sets[b].add(a)

    # If odd n leaves 1 vertex remaining, subdivide one edge (strictly preserves Delta <= 3)
    if len(adj_sets) < n:
        for u, nb in enumerate(adj_sets):
            if nb:
                v = min(nb)
                w = len(adj_sets)
                adj_sets.append({{u, v}})
                adj_sets[u].discard(v)
                adj_sets[v].discard(u)
                adj_sets[u].add(w)
                adj_sets[v].add(w)
                break

    m = len(adj_sets)
    adj = np.zeros((n, n), dtype=np.uint8)
    for u in range(min(m, n)):
        for v in adj_sets[u]:
            if v < n and u != v:
                adj[u, v] = adj[v, u] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.0, 0.2, 0.0),
    ),
    (
        "general_double_star_comet",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Unclamped general double-star / double-tailed comet:
    # bridge length freely ranges down to 2 (pure double-star or short-bridge comet).
    bridge_len = max(2, min(n - 2, int(round(2.0 + max(0.0, float(theta[0])) * 20.0))))
    rem = max(0, n - bridge_len)
    t1_frac = max(0.02, min(0.98, float(theta[1])))
    t1 = max(0, min(rem, int(round(rem * t1_frac))))
    t2 = rem - t1
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(bridge_len - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    for i in range(t1):
        v = bridge_len + i
        adj[0, v] = adj[v, 0] = 1
    for j in range(t2):
        v = bridge_len + t1 + j
        adj[bridge_len - 1, v] = adj[v, bridge_len - 1] = 1
    # Optional extra inner-bridge leaf attachment if theta[2] > 0.5
    if bridge_len >= 3 and float(theta[2]) > 0.5 and t2 >= 2:
        v = n - 1
        adj[bridge_len - 1, v] = adj[v, bridge_len - 1] = 0
        mid = bridge_len // 2
        adj[mid, v] = adj[v, mid] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.15, 0.5, 0.0),
    ),
    (
        "fractional_double_comet",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # Fractional-bridge comet with a_frac, b_frac free across [0.02, 0.96]
    a_frac = max(0.02, min(0.96, abs(float(theta[0]))))
    b_frac = max(0.02, min(0.96, abs(float(theta[1]))))
    total_frac = a_frac + b_frac
    if total_frac > 0.98:
        scale = 0.98 / total_frac
        a_frac *= scale
        b_frac *= scale
    t1 = max(0, int(round(n * a_frac)))
    t2 = max(0, int(round(n * b_frac)))
    path_len = max(2, n - t1 - t2)
    while path_len + t1 + t2 > n and t1 > 0:
        t1 -= 1
    while path_len + t1 + t2 > n and t2 > 0:
        t2 -= 1
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(path_len - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    for i in range(t1):
        v = path_len + i
        if v < n:
            adj[0, v] = adj[v, 0] = 1
    for j in range(t2):
        v = path_len + t1 + j
        if v < n:
            adj[path_len - 1, v] = adj[v, path_len - 1] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.45, 0.45, 0.0),
    ),
    (
        "cayley_abelian",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General Abelian Cayley graph on Z_a x Z_b (factoring n smoothly via theta[0])
    divs = [d for d in range(1, int(n ** 0.5) + 1) if n % d == 0]
    pick = min(len(divs) - 1, max(0, int(round(abs(float(theta[0])) * len(divs)))))
    a = divs[pick]
    b = n // a
    density = max(0.15, min(0.85, abs(float(theta[1]))))
    phase = abs(float(theta[2]))
    adj = np.zeros((n, n), dtype=np.uint8)
    orbits = []
    seen = set()
    for x in range(a):
        for y in range(b):
            if x == 0 and y == 0:
                continue
            g = (x, y)
            inv = ((-x) % a, (-y) % b)
            key = g if g <= inv else inv
            if key not in seen:
                seen.add(key)
                orbits.append((g, inv))
    # Deterministic hash ordering controlled by phase + density
    scored = []
    for idx, pair in enumerate(orbits):
        val = ((idx + 1) * 0.61803398875 + phase * (pair[0][0] + 1) + 0.37 * pair[0][1]) % 1.0
        scored.append((val, pair))
    scored.sort(key=lambda item: item[0])
    keep = max(1, int(round(density * len(scored))))
    gens = set()
    for _, (g, inv) in scored[:keep]:
        gens.add(g)
        gens.add(inv)
    for x in range(a):
        for y in range(b):
            u = x * b + y
            for dx, dy in gens:
                v = ((x + dx) % a) * b + ((y + dy) % b)
                if u != v:
                    adj[u, v] = adj[v, u] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.6, 0.5, 0.25),
    ),
    (
        "subcubic_chain",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    # General subcubic (Delta <= 3) gadget necklace / ladder with optional pendant leaves
    adj = np.zeros((n, n), dtype=np.uint8)
    deg = [0] * n
    def add_e(u: int, v: int) -> bool:
        if u == v or u < 0 or v < 0 or u >= n or v >= n:
            return False
        if adj[u, v] or deg[u] >= 3 or deg[v] >= 3:
            return False
        adj[u, v] = adj[v, u] = 1
        deg[u] += 1
        deg[v] += 1
        return True

    g_size = 3 if abs(float(theta[0])) < 0.5 else 4
    n_gadgets = max(1, (n - max(0, int(round(abs(float(theta[2])) * n * 0.3)))) // g_size)
    prev_out = -1
    cur = 0
    for _ in range(n_gadgets):
        if cur + g_size > n:
            break
        for i in range(g_size):
            add_e(cur + i, cur + ((i + 1) % g_size))
        if g_size == 4 and abs(float(theta[1])) > 0.4:
            add_e(cur, cur + 2)
        if prev_out >= 0:
            add_e(prev_out, cur)
        prev_out = cur + (g_size - 1)
        cur += g_size
    if prev_out >= 0 and n_gadgets >= 2 and abs(float(theta[1])) > 0.2:
        add_e(prev_out, 0)
    # Attach remaining vertices as pendants/paths keeping Delta <= 3
    anchor = 0
    while cur < n:
        placed = False
        for k in range(cur):
            cand = (anchor + k) % cur
            if deg[cand] < 3:
                add_e(cand, cur)
                anchor = cand + 1
                placed = True
                break
        if not placed:
            break
        cur += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.3, 0.5, 0.1),
    ),
    (
        "cactus_triangles",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    max_t = max(1, (n - 1) // 2)
    num_t = max(1, min(max_t, int(round(max(0.05, min(1.0, abs(float(theta[0])))) * max_t))))
    chain_frac = max(0.0, min(1.0, abs(float(theta[1]))))
    n_chain = int(round(num_t * chain_frac))
    cur = 0
    nxt = 1
    for idx in range(num_t):
        if nxt + 1 >= n:
            break
        u, v = nxt, nxt + 1
        hub = cur if idx < n_chain else 0
        adj[hub, u] = adj[u, hub] = 1
        adj[hub, v] = adj[v, hub] = 1
        adj[u, v] = adj[v, u] = 1
        if idx < n_chain:
            cur = v
        nxt += 2
    while nxt < n:
        attach = nxt % max(1, nxt - 1) if float(theta[2]) > 0.5 else 0
        adj[attach, nxt] = adj[nxt, attach] = 1
        nxt += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.75, 0.5, 0.3),
    ),
    (
        "spider_caterpillar",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    spine = max(1, min(n - 1, int(round(max(0.05, min(0.75, abs(float(theta[0])))) * n))))
    for i in range(spine - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    branch_len = max(1, min(4, int(round(1.0 + abs(float(theta[1])) * 3.0))))
    nxt = spine
    hub_idx = 0
    while nxt < n:
        hub = hub_idx % spine
        prev = hub
        for _ in range(branch_len):
            if nxt >= n:
                break
            adj[prev, nxt] = adj[nxt, prev] = 1
            prev = nxt
            nxt += 1
        hub_idx += 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.25, 0.4, 0.2),
    ),
    (
        "wheel_chordal",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    rim = max(3, n - 1)
    for i in range(rim):
        u = 1 + i
        v = 1 + ((i + 1) % rim)
        adj[u, v] = adj[v, u] = 1
    spoke_stride = max(1, int(round(1 + abs(float(theta[0])) * 2)))
    for i in range(0, rim, spoke_stride):
        adj[0, 1 + i] = adj[1 + i, 0] = 1
    chord = max(2, int(round(2 + abs(float(theta[1])) * max(1, rim // 3))))
    chord_count = max(0, int(round(abs(float(theta[2])) * rim)))
    for i in range(min(rim, chord_count)):
        u = 1 + i
        v = 1 + ((i + chord) % rim)
        if u != v:
            adj[u, v] = adj[v, u] = 1
    return adj
{EVOLVE_END_MARKER}
""",
        (0.2, 0.35, 0.4),
    ),
    (
        "unbalanced_c5_blowup",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    raw = [max(0.05, abs(float(theta[i % len(theta)])) + 0.1 * (i + 1)) for i in range(5)]
    tot = sum(raw)
    sizes = [max(1, int(round(n * w / tot))) for w in raw]
    diff = n - sum(sizes)
    sizes[0] = max(1, sizes[0] + diff)
    while sum(sizes) > n:
        idx = max(range(5), key=lambda k: sizes[k])
        sizes[idx] -= 1
    while sum(sizes) < n:
        sizes[0] += 1
    offsets = []
    cur = 0
    for s in sizes:
        offsets.append((cur, cur + s))
        cur += s
    adj = np.zeros((n, n), dtype=np.uint8)
    for k in range(5):
        a0, a1 = offsets[k]
        b0, b1 = offsets[(k + 1) % 5]
        adj[a0:a1, b0:b1] = 1
        adj[b0:b1, a0:a1] = 1
    np.fill_diagonal(adj, 0)
    return adj
{EVOLVE_END_MARKER}
""",
        (0.4, 0.15, 0.3),
    ),
)

_SEED_CONTINUOUS_GENERATORS: tuple[tuple[str, str, tuple[float, ...]], ...] = (
    (
        "hermitian_gram_lowrank",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    alpha = float(theta[0])
    beta = float(theta[1])
    gamma = float(theta[2])
    idx = np.arange(n, dtype=np.float64)
    z_re = np.stack([np.cos(alpha * idx + 0.1), np.sin(beta * idx + 0.2), np.ones(n) * 0.5], axis=1)
    z_im = np.stack([np.sin(gamma * idx), np.cos(alpha * idx * 0.7), np.zeros(n)], axis=1)
    z = z_re + 1j * z_im
    gram = z @ z.conj().T
    diag = np.sqrt(np.maximum(np.real(np.diag(gram)), 1e-12))
    return gram / np.outer(diag, diag)
{EVOLVE_END_MARKER}
""",
        (0.7, 1.3, 0.9),
    ),
    (
        "toeplitz_phase",
        f"""{EVOLVE_START_MARKER}
import numpy as np

def generate(n: int, theta: tuple[float, ...]) -> np.ndarray:
    rho = max(0.05, min(0.95, abs(float(theta[0]))))
    omega = float(theta[1])
    idx = np.arange(n, dtype=np.float64)
    diff = np.abs(idx[:, None] - idx[None, :])
    mat = (rho ** diff) * np.cos(omega * diff)
    return 0.5 * (mat + mat.T)
{EVOLVE_END_MARKER}
""",
        (0.65, 0.8, 0.1),
    ),
)


@dataclass(slots=True)
class BiLevelConfig:
    """Configuration for closed-loop bi-level ``(F, S)`` synthesis + PatternBoost++."""

    n_train: tuple[int, ...] = (12, 18, 26, 38, 54)
    n_val: int = 72
    leap_sizes: tuple[int, ...] = (96, 128, 160, 203, 256, 320, 400)
    generations: int = 6
    population_per_gen: int = 4
    inner_theta_steps: int = 20
    time_budget_s: float = 20.0
    leap_p_breach_threshold: float = 0.45
    llm_base_url: str = f"{DEFAULT_ROUTER_URL}/v1"
    llm_model: str = "worker-qwen35-9b"
    use_local_llm: bool = False
    use_frontier_llm: bool = False
    llm_timeout_s: float = 20.0
    use_multi_island: bool = True
    migration_interval: int = 6
    co_evolve_solver: bool = True
    enable_pattern_boost: bool = False
    pattern_boost_rounds: int = 2
    pattern_boost_budget_frac: float = 0.30
    pattern_boost_device: str = "auto"
    enable_tape: bool = True
    tape_teacher_budget_frac: float = 0.16
    seed: int = 42


@dataclass(slots=True)
class GeneratorCandidate:
    """Evaluated parametric generator program ``G(N, theta)``."""

    candidate_id: str
    ast_hash: str
    source_code: str
    theta: tuple[float, ...]
    operator_arm: str
    telemetry: GeometricTelemetryPacket | None = None
    best_witness: ExactWitness | None = None
    best_exact: ExactCheckResult | None = None
    fitness: float = -math.inf
    leaped_results: list[tuple[int, float]] = field(default_factory=list)
    quarantined: bool = False
    island: str = "algebraic_quotient"
    solver_strategy_id: str = ""
    teacher_alignment: float = 0.0
    eval_runtime_s: float = 0.0
    teacher_diagnostic: TeacherDiagnostic | None = None


@dataclass(slots=True)
class BiLevelResult:
    """Summary returned by :meth:`BiLevelSynthesizer.run`."""

    found_counterexample: bool
    counterexample_witness: ExactWitness | None
    counterexample_exact: ExactCheckResult | None
    best_candidate: GeneratorCandidate | None
    all_candidates: list[GeneratorCandidate]
    archive_coverage: float
    operator_summary: dict[str, dict[str, float | int]]
    llm_calls_used: int
    leaps_triggered: int
    wall_sec: float
    island_stats: dict[str, dict[str, float | int]] = field(default_factory=dict)
    migrations_performed: int = 0
    best_solver_strategy_id: str = ""
    pattern_boost_result: PatternBoostResult | None = None
    lifted_programs_count: int = 0
    tape_summary: dict[str, Any] = field(default_factory=dict)


def _coerce_witness(raw: Any, spec: ConjectureSpec, n: int, gen_id: str) -> ExactWitness:
    if isinstance(raw, ExactWitness):
        return raw
    dtype = spec.meta.domain_type
    kind = "graph_adj" if dtype == "graph" else ("digraph_adj" if dtype == "digraph" else dtype)
    return ExactWitness(
        kind=kind,
        n=int(n),
        data=raw,
        metadata={"family_id": f"evolved_{gen_id}_n{n}", "domain_type": dtype},
    )


def _fast_score_spec(spec: ConjectureSpec, witness: ExactWitness) -> float:
    fast_fn = getattr(spec, "fast_eval", None)
    if callable(fast_fn):
        try:
            return float(fast_fn(witness))
        except Exception:
            pass
    res = spec.check_exact(witness)
    return float(res.margin_hi) if res.is_valid_in_X else math.inf


def _offline_mutate_source(
    parent_source: str,
    operator_arm: str,
    rng: np.random.Generator,
    seed_pool: tuple[tuple[str, str, tuple[float, ...]], ...],
    motif_hint: str = "",
    domain_type: str = "graph",
    calibration_deltas: dict[str, float] | None = None,
) -> tuple[str, tuple[float, ...]]:
    """AST-level structural/grammar mutator when no external LLM is active."""
    return structural_mutate_program(
        parent_source,
        operator_arm,
        rng,
        seed_pool,
        motif_hint=motif_hint,
        domain_type=domain_type,
        calibration_deltas=calibration_deltas,
    )


def _island_for_arm(operator_arm: str) -> str:
    if operator_arm in ("duality_template_seed", "symmetry_lift_and_break"):
        return "algebraic_quotient"
    if operator_arm in ("ast_structural_mutate", "crossover_pareto_merge", "spectral_defect_inject"):
        return "gadget_grammar"
    if operator_arm == "solver_objective_mutate":
        return "solver_coevolution"
    if operator_arm == "patternboost_symbolic_lift":
        return "patternboost_hybrid"
    return "algebraic_quotient"


def _extract_python_code(text: str) -> str | None:
    fence = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else text.strip()
    if "def generate" not in candidate:
        return None
    if EVOLVE_START_MARKER not in candidate:
        candidate = f"{EVOLVE_START_MARKER}\n{candidate}\n{EVOLVE_END_MARKER}\n"
    return candidate


class BiLevelSynthesizer:
    """Bi-level evolutionary generator synthesizer with telemetry feedback & Extrapolative Leap."""

    def __init__(
        self,
        spec: ConjectureSpec,
        *,
        config: BiLevelConfig | None = None,
        seed_generators: tuple[tuple[str, str, tuple[float, ...]], ...] | None = None,
        duality_seeder: Pillar2DualitySeeder | None = None,
        llm_mutate_fn: Callable[[str, str], str | None] | None = None,
        teacher_bank: TeacherReferenceBank | None = None,
    ) -> None:
        self.spec = spec
        self.config = config or BiLevelConfig()
        self.effective_n_train, self.effective_n_val, self.effective_leap_sizes = (
            self._adapt_sizes_to_spec(self.config, spec.meta.n_range, spec.meta.domain_type)
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.duality_seeder = duality_seeder or Pillar2DualitySeeder()
        self.llm_mutate_fn = llm_mutate_fn
        self.teacher_bank: TeacherReferenceBank = (
            teacher_bank if teacher_bank is not None else TeacherReferenceBank(max_refs=24)
        )
        self.population_analyzer = PopulationAnalyzer()
        self.archive: CVTMapElitesArchive | MultiIslandCVTArchive
        if self.config.use_multi_island:
            self.archive = MultiIslandCVTArchive(
                island_names=DEFAULT_ISLAND_ROLES,
                n_cells_per_island=32,
                bd_dim=4,
                migration_interval=self.config.migration_interval,
                seed=self.config.seed,
            )
        else:
            self.archive = CVTMapElitesArchive(n_cells=64, bd_dim=4, seed=self.config.seed)
        self.bandit = OperatorBandit()
        self.quarantine = TightBasinQuarantine(
            known_tight_families=frozenset(spec.meta.provenance.known_tight_families)
        )
        self._seed_islands: dict[str, str] = {}
        if seed_generators is not None:
            self.seed_pool = seed_generators
        else:
            self.seed_pool, self._seed_islands = self._build_domain_seed_pool(spec)

        self.solver_strategies: list[SolverStrategy] = (
            get_seed_solver_strategies(spec.meta.domain_type) if self.config.co_evolve_solver else []
        )
        self.solver_scores: dict[str, float] = {
            s.strategy_id: 0.0 for s in self.solver_strategies
        }

    @classmethod
    def _build_domain_seed_pool(
        cls,
        spec: ConjectureSpec,
    ) -> tuple[tuple[tuple[str, str, tuple[float, ...]], ...], dict[str, str]]:
        """Combine prioritized domain seeds with advanced algebraic/quantum/gadget ansatze."""
        dtype = spec.meta.domain_type
        hyp = f"{spec.meta.provenance.title} {spec.meta.provenance.exact_hypotheses_math}".lower()
        islands: dict[str, str] = {}
        out: list[tuple[str, str, tuple[float, ...]]] = []
        seen: set[str] = set()

        def _push(name: str, src: str, th: tuple[float, ...], isl: str) -> None:
            if name not in seen:
                seen.add(name)
                out.append((name, src, th))
                islands[name] = isl

        adv = get_domain_ansatze(dtype)
        cid = spec.meta.conjecture_id.upper()
        if dtype in ("graph", "digraph"):
            is_tree_only = (
                ("tree" in hyp)
                and ("induced tree" not in hyp)
                and ("spanning tree" not in hyp)
                and ("tree(" not in hyp)
            )
            if is_tree_only:
                for name, src, th, isl in adv:
                    if name.endswith("_tree"):
                        _push(name, src, th, isl)
            else:
                # Prioritize conjecture-matched structural ansatze ahead of generic templates
                cid_priority = {
                    "SGT-01R": ("k4free_imperfect_blowup",),
                    "SGT-03R": ("dense_complement_clique_defect",),
                    "SGT-04R": ("ramanujan_circulant_lift_gadget", "dihedral_cayley_lift"),
                }.get(cid, ())
                for name, src, th, isl in adv:
                    if name in cid_priority:
                        _push(name, src, th, isl)
            base_seeds = cls._prioritize_graph_seeds(spec)
            for name, src, th in base_seeds:
                isl = "gadget_grammar" if ("cubic" in name or "tree" in name or "star" in name or "broom" in name) else "algebraic_quotient"
                _push(name, src, th, isl)
            if not is_tree_only:
                is_cubic_hyp = "subcubic" in hyp or "cubic" in hyp
                for name, src, th, isl in adv:
                    if name.endswith("_tree"):
                        continue
                    if (is_cubic_hyp and "xu_" in name) or (not is_cubic_hyp and "xu_" not in name):
                        _push(name, src, th, isl)
            return tuple(out[:8]), islands

        # Continuous / quantum / graphon / combinatorial domains: match exact schema contract!
        for name, src, th, isl in adv:
            if cid == "QIT-01R" and "kraus" not in name:
                continue
            if cid == "QIT-02" and "kraus" in name:
                continue
            if cid == "QIT-03" and "werner" not in name:
                continue
            if cid != "QIT-03" and "werner" in name:
                continue
            if cid == "EXT-01" and "k43" not in name:
                continue
            if cid == "EXT-02" and "k43" in name:
                continue
            _push(name, src, th, isl)
        if not out or (dtype in ("matrix_psd", "quantum_state", "spherical") and cid != "QIT-03"):
            for name, src, th in _SEED_CONTINUOUS_GENERATORS:
                _push(name, src, th, "algebraic_quotient")
        return tuple(out[:8]), islands

    @staticmethod
    def _prioritize_graph_seeds(
        spec: ConjectureSpec,
    ) -> tuple[tuple[str, str, tuple[float, ...]], ...]:
        """Order general parametric graph templates by structural hypothesis compatibility."""
        hyp = f"{spec.meta.provenance.title} {spec.meta.provenance.exact_hypotheses_math}".lower()
        manifolds = " ".join(spec.meta.preferred_manifolds).lower()
        by_name = {name: item for item in _SEED_GRAPH_GENERATORS for name in (item[0],)}
        order: list[str] = []
        is_tree_domain = (
            ("tree" in hyp)
            and ("induced tree" not in hyp)
            and ("spanning tree" not in hyp)
            and ("tree(" not in hyp)
        )
        if is_tree_domain:
            order = [
                "star_of_stars",
                "constant_path_hub_star",
                "general_double_star_comet",
                "broom_kite_star",
                "spider_caterpillar",
            ]
        elif "subcubic" in hyp or "cubic" in hyp:
            order = ["cubic_truncated_polyhedron", "subcubic_chain", "cayley_abelian"]
        elif spec.meta.lane == "symmetry_quotient_gpu" or "cayley" in manifolds:
            order = ["cayley_abelian", "unbalanced_c5_blowup", "clique_blowup", "wheel_chordal"]
        elif int(spec.meta.n_range[1]) >= 80:
            order = [
                "constant_path_hub_star",
                "broom_kite_star",
                "general_double_star_comet",
                "clique_blowup",
                "cayley_abelian",
                "unbalanced_c5_blowup",
            ]
        else:
            order = [
                "clique_blowup",
                "constant_path_hub_star",
                "cactus_triangles",
                "star_of_stars",
                "wheel_chordal",
                "broom_kite_star",
            ]
        return tuple(by_name[k] for k in order if k in by_name)

    @staticmethod
    def _adapt_sizes_to_spec(
        cfg: BiLevelConfig,
        n_range: tuple[int, int],
        domain_type: str = "graph",
    ) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
        lo, hi = int(n_range[0]), int(n_range[1])
        # Keep train ladder tractable for expensive exact continuous/combinatorial oracles
        # (e.g. d^2 x d^2 Choi matrices for quantum_channel, n! hull for matrix_normal, 2^m for QIT-04),
        # while reserving larger orders for held-out N_val and Extrapolative Leap!
        if domain_type == "quantum_channel":
            if hi <= 3:
                return tuple(range(lo, hi + 1)), 0, ()
            cap = min(hi, 8)
            n_train = tuple(x for x in (4, 5, 6, 8) if lo <= x <= cap) or (lo,)
            n_val = min(hi, 10) if hi > max(n_train) else 0
            leap_sizes = tuple(x for x in (10, 12, 16, 20) if max(n_train) < x <= hi)
            return n_train, n_val, leap_sizes
        if domain_type == "matrix_normal":
            cap = min(hi, 6)
            n_train = tuple(range(lo, cap + 1)) or (lo,)
            n_val = min(hi, 7) if hi > max(n_train) else 0
            return n_train, n_val, ()
        if domain_type == "matrix_psd" and hi <= 12:
            n_train = tuple(x for x in (6, 8) if lo <= x <= hi) or (lo,)
            n_val = min(hi, 8) if (hi >= 8 and 8 not in n_train) else 0
            leap_sizes = tuple(x for x in (9, 10) if max(n_train) < x <= hi)
            return n_train, n_val, leap_sizes
        if domain_type == "combinatorial":
            if hi >= 24:
                # Vectorized exact enumeration handles m <= 18 in < 15 ms; CP-SAT unlocks m <= 128.
                n_train = tuple(x for x in (6, 10, 14, 18) if lo <= x <= hi) or (lo,)
                n_val = min(hi, 24) if hi > max(n_train) else 0
                leap_sizes = tuple(x for x in (24, 32, 48, 64, 97) if max(n_train) < x <= hi)
                return n_train, n_val, leap_sizes
            cap = min(hi, 10)
            n_train = tuple(x for x in (4, 6, 8, 10) if lo <= x <= cap) or (lo,)
            n_val = min(hi, 12) if hi > max(n_train) else 0
            leap_sizes = tuple(x for x in (12, 14, 16) if max(n_train) < x <= hi)
            return n_train, n_val, leap_sizes
        if domain_type == "step_graphon":
            cap = min(hi, 9)
            n_train = tuple(x for x in (3, 5, 6, 8) if lo <= x <= cap) or (lo,)
            n_val = min(hi, 12) if hi > max(n_train) else 0
            leap_sizes = tuple(x for x in (12, 16, 20) if max(n_train) < x <= hi)
            return n_train, n_val, leap_sizes

        # When n_range allows scaling past 80, evaluate train ladder starting at N>=20 so
        # constant-length paths (L ~ 8..16) are never clamped by tiny N=12.
        lo_eff = max(lo, 20) if hi >= 120 else lo
        in_range = tuple(n for n in cfg.n_train if lo_eff <= n <= hi)
        if len(in_range) >= 4 or (hi - lo) < 3:
            n_train = in_range if in_range else (lo,)
        else:
            train_hi = min(hi, max(lo_eff + 4, 60)) if hi >= 120 else min(hi, max(lo_eff + 4, 72))
            pts = np.unique(
                np.round(np.geomspace(max(2, lo_eff), train_hi, num=5)).astype(int)
            )
            n_train = tuple(int(max(lo, min(hi, x))) for x in pts)
        n_val = cfg.n_val if max(n_train) < cfg.n_val <= hi else (hi if hi > max(n_train) else 0)
        leap_sizes = tuple(n for n in cfg.leap_sizes if max(n_train) < n <= hi)
        if not leap_sizes and hi > max(n_train):
            leap_sizes = tuple(
                sorted(
                    {
                        round(max(n_train) + 0.5 * (hi - max(n_train))),
                        hi,
                    }
                )
            )
        return n_train, n_val, leap_sizes

    def _query_local_llm(self, prompt: str) -> str | None:
        if self.llm_mutate_fn is not None:
            return self.llm_mutate_fn(prompt, self.config.llm_model)
        if not self.config.use_local_llm and not self.config.use_frontier_llm:
            return None
        if self.config.use_local_llm and not self.config.use_frontier_llm:
            try:
                st = gpu_status()
                if not st.get("ollama", {}).get("zero_vram", True):
                    return None
            except Exception:
                pass
        base = self.config.llm_base_url.rstrip("/")
        try:
            with httpx.Client(trust_env=False, timeout=self.config.llm_timeout_s) as client:
                resp = client.post(
                    f"{base}/chat/completions",
                    json={
                        "model": self.config.llm_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You evolve compact 20-50 line Python structural generators `generate(n, theta)` "
                                    "inside # EVOLVE-BLOCK-START .. # EVOLVE-BLOCK-END. "
                                    "Mutate mathematical symmetry quotients, algebraic incidence/Cayley families, "
                                    "glued local gadgets, or covariant channel/matrix manifolds. "
                                    "NEVER hardcode size lookup tables (>2 `if n ==` branches or >32 literal numbers)."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.6,
                        "max_tokens": 1200,
                    },
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return None
                return str((choices[0].get("message") or {}).get("content") or "")
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    def _best_solver_strategy(self) -> SolverStrategy | None:
        if not self.solver_strategies:
            return None
        return max(
            self.solver_strategies,
            key=lambda s: float(self.solver_scores.get(s.strategy_id, 0.0)),
        )

    def _co_evolve_solver_probe(
        self,
        *,
        n_probe: int,
        seed_witnesses: list[ExactWitness],
        budget_s: float,
    ) -> tuple[SolverStrategy | None, ExactWitness | None, ExactCheckResult | None]:
        """Mutate active ``SolverStrategy``, run a bounded exact-graded probe, and score it."""
        parent_strat = self._best_solver_strategy()
        if parent_strat is None or budget_s < 0.35:
            return None, None, None
        child_strat = mutate_solver_strategy(
            parent_strat, self.rng, domain_type=self.spec.meta.domain_type
        )
        self.solver_strategies.append(child_strat)
        scfg = SolveConfig(
            n_values=(int(n_probe),),
            batch_size=32,
            steps=40,
            time_budget_s=max(0.35, min(2.0, budget_s)),
            device=self.config.pattern_boost_device,
            seed=int(self.rng.integers(1, 2**31 - 1)),
            max_candidates=16,
        )
        sres = solve_conjecture(
            self.spec,
            config=scfg,
            seed_witnesses=seed_witnesses[:8],
            solver_strategy=child_strat,
        )
        if sres.best_exact is not None and sres.best_exact.is_valid_in_X:
            if sres.best_exact.is_counterexample:
                self.solver_scores[child_strat.strategy_id] = 100.0 - float(sres.best_exact.margin_hi)
            else:
                self.solver_scores[child_strat.strategy_id] = -float(sres.best_exact.margin_hi)
            return child_strat, sres.best_witness, sres.best_exact
        self.solver_scores[child_strat.strategy_id] = -1e3
        return child_strat, None, None

    @staticmethod
    def _asymptotic_inv_n_forecast(
        ladder: list[tuple[int, float, float, float]],
        max_open_n: int,
    ) -> tuple[float, float] | None:
        """Fit ``m(N) ~ c_inf + a / N`` on a descending ladder; return ``(m_hat(max_open_n), R2)``."""
        pts = sorted((int(n), float(m)) for n, m, _, _ in ladder if math.isfinite(m) and n > 0)
        if len(pts) < 4 or max_open_n <= pts[-1][0]:
            return None
        if pts[-1][1] >= pts[0][1] - 1e-4:
            return None
        ns = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        xs = 1.0 / ns
        design = np.column_stack([np.ones_like(xs), xs])
        coef, _, _, _ = np.linalg.lstsq(design, ys, rcond=None)
        c_inf, slope = float(coef[0]), float(coef[1])
        if slope <= 0.0:
            return None
        pred = design @ coef
        ss_res = float(np.sum((ys - pred) ** 2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        if r2 < 0.90:
            return None
        m_hat = c_inf + slope / float(max_open_n)
        return (float(m_hat), float(r2))

    def _optimize_theta_inner(
        self,
        gen_fn: Any,
        init_theta: tuple[float, ...],
        gen_id: str,
        deadline: float,
    ) -> tuple[
        tuple[float, ...],
        list[tuple[int, float, float, float]],
        tuple[int, float] | None,
        ExactWitness | None,
        ExactCheckResult | None,
    ]:
        """Nelder-Mead + coordinate polish on ``theta`` using fast ``spec.fast_eval``."""
        x0 = np.asarray(init_theta, dtype=np.float64)
        if x0.size == 0:
            x0 = np.array([0.25, 0.5, 0.1], dtype=np.float64)

        best_fast_score = math.inf
        best_theta = x0.copy()
        best_fast_ladder: list[tuple[int, float, float, float]] = []
        best_fast_witness: ExactWitness | None = None
        breach_witness: ExactWitness | None = None
        breach_exact: ExactCheckResult | None = None

        def _eval_fast_theta(th: np.ndarray) -> float:
            nonlocal best_fast_score, best_theta, best_fast_ladder
            nonlocal best_fast_witness, breach_witness, breach_exact
            if time.perf_counter() >= deadline:
                return best_fast_score
            ladder: list[tuple[int, float, float, float]] = []
            local_best_w: ExactWitness | None = None
            local_best_m = math.inf
            total = 0.0
            valid_count = 0
            th_tuple = tuple(float(x) for x in th)

            for n_val in self.effective_n_train:
                if valid_count > 0 and time.perf_counter() >= deadline:
                    break
                try:
                    raw = gen_fn(int(n_val), th_tuple)
                    wit = _coerce_witness(raw, self.spec, int(n_val), gen_id)
                    score = _fast_score_spec(self.spec, wit)
                except Exception:
                    return 1e6
                if not math.isfinite(score):
                    total += 100.0
                    ladder.append((int(n_val), 100.0, 100.0, 0.0))
                    continue
                valid_count += 1
                total += score
                ladder.append((int(n_val), score, score, 0.0))
                if score < local_best_m:
                    local_best_m = score
                    local_best_w = wit
                if score < -1e-9:
                    # Verify candidate breach immediately with exact check!
                    ex = self.spec.check_exact(wit)
                    if ex.is_counterexample:
                        breach_witness = wit
                        breach_exact = ex
                        best_theta = np.asarray(th, dtype=np.float64).copy()
                        best_fast_ladder = ladder
                        best_fast_witness = wit
                        best_fast_score = float(ex.margin_hi)
                        return float(ex.margin_hi)

            if valid_count == 0:
                return 1e6
            # Objective blends finite-N margins with 1/N asymptotic extrapolation when a
            # descending ladder follows m(N) ~ c_inf + a/N cleanly (R^2 >= 0.90), preventing
            # small-N finite-size transients from masking asymptotic counterexample cores.
            mean_val = total / float(max(1, len(ladder)))
            base_obj = 0.5 * mean_val + 0.5 * local_best_m
            max_open_n = min(512, int(self.spec.meta.n_range[1]))
            inv_n_fit = self._asymptotic_inv_n_forecast(ladder, max_open_n)
            obj = min(base_obj, inv_n_fit[0]) if inv_n_fit is not None else base_obj
            if obj < best_fast_score - 1e-12:
                best_fast_score = obj
                best_theta = np.asarray(th, dtype=np.float64).copy()
                best_fast_ladder = ladder
                best_fast_witness = local_best_w
            return float(obj)

        # Initial probe + SciPy Nelder-Mead simplex polish bounded by inner_theta_steps & deadline.
        # Use an explicit 0.15-step simplex so integer-rounded & zero-initialized parameters move cleanly.
        _eval_fast_theta(x0)
        max_fev = max(6, min(32, int(self.config.inner_theta_steps)))
        if breach_exact is None and time.perf_counter() < deadline:
            nm_opts: dict[str, Any] = {"maxfev": max_fev, "xatol": 1e-2, "fatol": 1e-3}
            if 1 <= x0.size <= 4:
                simplex = np.tile(x0, (x0.size + 1, 1))
                for d_idx in range(x0.size):
                    simplex[d_idx + 1, d_idx] += 0.15
                nm_opts["initial_simplex"] = simplex
            with contextlib.suppress(Exception):
                minimize(
                    _eval_fast_theta,
                    x0,
                    method="Nelder-Mead",
                    options=nm_opts,
                )

        # Discrete-step-aware 1D coordinate polish around Nelder-Mead winner (up to 2 passes)
        if breach_exact is None and time.perf_counter() < deadline:
            for _pass in range(2):
                improved_pass = False
                for dim_idx in range(min(3, best_theta.size)):
                    if time.perf_counter() >= deadline or breach_exact is not None:
                        break
                    anchor = best_theta.copy()
                    prev_score = best_fast_score
                    for delta in (-0.24, -0.12, -0.06, 0.06, 0.12, 0.24):
                        if time.perf_counter() >= deadline or breach_exact is not None:
                            break
                        probe = anchor.copy()
                        probe[dim_idx] += delta
                        _eval_fast_theta(probe)
                    if best_fast_score < prev_score - 1e-12:
                        improved_pass = True
                if not improved_pass:
                    break

        if breach_witness is not None and breach_exact is not None:
            return (
                tuple(round(float(x), 6) for x in best_theta),
                best_fast_ladder,
                None,
                breach_witness,
                breach_exact,
            )

        best_res: ExactCheckResult | None = None
        if best_fast_witness is not None:
            best_res = self.spec.check_exact(best_fast_witness)
            if not best_res.is_valid_in_X:
                best_res = None

        # Held-out N_val evaluation (fast_eval first, exact check only if improving/breaching)
        n_val_res: tuple[int, float] | None = None
        if self.effective_n_val > 0 and best_fast_ladder and time.perf_counter() < deadline:
            try:
                raw_v = gen_fn(int(self.effective_n_val), tuple(float(x) for x in best_theta))
                wit_v = _coerce_witness(raw_v, self.spec, int(self.effective_n_val), gen_id)
                sc_v = _fast_score_spec(self.spec, wit_v)
                if math.isfinite(sc_v):
                    n_val_res = (int(self.effective_n_val), float(sc_v))
                    if sc_v < -1e-9 or best_res is None or sc_v < best_res.margin_hi:
                        res_v = self.spec.check_exact(wit_v)
                        if res_v.is_valid_in_X:
                            n_val_res = (int(self.effective_n_val), float(res_v.margin_hi))
                            if best_res is None or res_v.margin_hi < best_res.margin_hi:
                                best_res = res_v
                                best_fast_witness = wit_v
            except Exception:
                n_val_res = None

        return (
            tuple(round(float(x), 6) for x in best_theta),
            best_fast_ladder,
            n_val_res,
            best_fast_witness,
            best_res,
        )

    def _evaluate_candidate(
        self,
        cand_id: str,
        source: str,
        init_theta: tuple[float, ...],
        operator_arm: str,
        deadline: float,
    ) -> tuple[GeneratorCandidate | None, int]:
        """Validate AST, optimize ``theta``, compute telemetry, and run Extrapolative Leap."""
        eval_t0 = time.perf_counter()
        if eval_t0 >= deadline:
            return None, 0
        report = validate_generator_source(source)
        if not report.ok:
            return None, 0
        try:
            gen_fn, _ = load_generator_callable(source, entry_name="generate")
        except Exception:
            return None, 0

        opt_theta, ladder, n_val_res, best_w, best_res = self._optimize_theta_inner(
            gen_fn, init_theta, cand_id, deadline
        )
        if not ladder or best_w is None or best_res is None:
            return None, 0

        telemetry = build_telemetry_packet(
            generator_id=cand_id,
            ladder_results=ladder,
            n_val_result=n_val_res,
            best_witness=best_w,
            seed=self.config.seed,
        )

        leaped_results: list[tuple[int, float]] = []
        leaps_used = 0
        max_train_n = max(self.effective_n_train)
        max_open_n = min(512, int(self.spec.meta.n_range[1]))
        inv_n_fit = self._asymptotic_inv_n_forecast(ladder, max_open_n)
        should_leap = (
            not best_res.is_counterexample
            and time.perf_counter() < deadline
            and max_open_n > max_train_n
            and "heldout_n_val_overfit" not in telemetry.pathology_flags
            and (
                (
                    telemetry.n_breach_hat is not None
                    and max_train_n < telemetry.n_breach_hat <= float(max_open_n)
                )
                or (
                    telemetry.p_breach_512 >= self.config.leap_p_breach_threshold
                    and telemetry.bic_slope < -1e-4
                )
                or (telemetry.bic_slope < -1e-3 and best_res.margin_hi < 2.5)
                or (inv_n_fit is not None and inv_n_fit[0] < 0.15)
            )
        )
        if should_leap:
            leaps_used = 1
            probe_ns = list(self.effective_leap_sizes)
            if telemetry.n_breach_hat is not None:
                hat_n = round(telemetry.n_breach_hat)
                if max_train_n < hat_n <= max_open_n and hat_n not in probe_ns:
                    probe_ns.append(hat_n)
            for n_leap in sorted(set(probe_ns)):
                if time.perf_counter() >= deadline:
                    break
                try:
                    raw_l = gen_fn(int(n_leap), opt_theta)
                    wit_l = _coerce_witness(raw_l, self.spec, int(n_leap), f"{cand_id}_leap")
                    sc_l = _fast_score_spec(self.spec, wit_l)
                except Exception:
                    continue
                if not math.isfinite(sc_l):
                    continue
                leaped_results.append((int(n_leap), float(sc_l)))
                if sc_l < -1e-9 or sc_l < best_res.margin_hi:
                    res_l = self.spec.check_exact(wit_l)
                    if res_l.is_valid_in_X:
                        if res_l.margin_hi < best_res.margin_hi:
                            best_res = res_l
                            best_w = wit_l
                        if res_l.is_counterexample:
                            break

        # Surgical tight-basin quarantine check (always runs 1-shot escape first!)
        quarantined = False
        if time.perf_counter() < deadline:
            quarantined, esc = self.quarantine.evaluate_and_maybe_quarantine(
                self.spec,
                best_w,
                best_res,
                lineage_id=cand_id,
                rng=self.rng,
            )
            if (
                esc is not None
                and esc.escaped
                and esc.best_witness is not None
                and esc.best_exact is not None
            ):
                best_w = esc.best_witness
                best_res = esc.best_exact
                quarantined = False

        # Fitness prioritizes genuine breaches, then P_breach + negative BIC slope + scale-invariant fast_eval
        best_fast_val = _fast_score_spec(self.spec, best_w)
        if not math.isfinite(best_fast_val):
            best_fast_val = float(best_res.margin_hi)
        if best_res.is_counterexample:
            fitness = 100.0 - float(best_res.margin_hi)
        elif quarantined:
            fitness = -10.0
        else:
            overfit_pen = 1.5 if "heldout_n_val_overfit" in telemetry.pathology_flags else 0.0
            fitness = (
                2.0 * telemetry.p_breach_512
                + max(0.0, -telemetry.bic_slope)
                - 0.25 * max(0.0, best_fast_val)
                - overfit_pen
            )

        eval_runtime_s = round(max(1e-6, time.perf_counter() - eval_t0), 6)
        teacher_diag: TeacherDiagnostic | None = None
        if self.config.enable_tape and len(self.teacher_bank) > 0:
            bd_w = self.spec.behavioral_descriptor(best_w)
            teacher_diag = compute_teacher_alignment(
                best_w,
                bd_w,
                float(best_res.margin_hi),
                self.teacher_bank,
            )

        cand = GeneratorCandidate(
            candidate_id=cand_id,
            ast_hash=report.ast_hash,
            source_code=source,
            theta=opt_theta,
            operator_arm=operator_arm,
            telemetry=telemetry,
            best_witness=best_w,
            best_exact=best_res,
            fitness=round(float(fitness), 6),
            leaped_results=leaped_results,
            quarantined=quarantined,
            teacher_alignment=teacher_diag.align_score if teacher_diag is not None else 0.0,
            eval_runtime_s=eval_runtime_s,
            teacher_diagnostic=teacher_diag,
        )
        return cand, leaps_used

    def run(self) -> BiLevelResult:
        """Execute unified ``(F, S)`` multi-island evolution + optional PatternBoost++ & symbolic lifting."""
        t0 = time.perf_counter()
        total_budget = max(0.25, float(self.config.time_budget_s))
        deadline = t0 + total_budget
        # Reserve slice for PatternBoost++ + upward symbolic lifting when enabled
        pb_reserve_s = (
            min(total_budget * float(self.config.pattern_boost_budget_frac), max(2.0, total_budget * 0.45))
            if self.config.enable_pattern_boost and total_budget >= 3.0
            else 0.0
        )
        evo_deadline = deadline - pb_reserve_s

        all_candidates: list[GeneratorCandidate] = []
        llm_calls = 0
        leaps_triggered = 0
        lifted_programs_count = 0
        best_cand: GeneratorCandidate | None = None
        pb_result: PatternBoostResult | None = None
        stagnation = 0
        counter = 0
        adds_since_mig = 0
        early_teacher_elites = 0
        tape_fusion_count = 0
        latest_tape_brief: TapeRevisionBrief | None = None

        def _archive_island_stats() -> dict[str, dict[str, float | int]]:
            if isinstance(self.archive, MultiIslandCVTArchive):
                return self.archive.island_stats()
            return {}

        def _migrations_count() -> int:
            if isinstance(self.archive, MultiIslandCVTArchive):
                return self.archive.migrations_performed
            return 0

        def _best_strat_id() -> str:
            bs = self._best_solver_strategy()
            return bs.strategy_id if bs is not None else ""

        def _refresh_alignments_from_teacher() -> None:
            if not self.config.enable_tape or len(self.teacher_bank) == 0:
                return
            align_by_id: dict[str, float] = {}
            for c_item in all_candidates:
                if c_item.best_witness is None or c_item.best_exact is None:
                    continue
                bd_c = self.spec.behavioral_descriptor(c_item.best_witness)
                diag_c = compute_teacher_alignment(
                    c_item.best_witness,
                    bd_c,
                    float(c_item.best_exact.margin_hi),
                    self.teacher_bank,
                )
                c_item.teacher_diagnostic = diag_c
                c_item.teacher_alignment = diag_c.align_score
                align_by_id[c_item.candidate_id] = diag_c.align_score
            if isinstance(self.archive, MultiIslandCVTArchive):
                for isl_arch in self.archive.islands.values():
                    for ent in isl_arch.cells.values():
                        base_id = ent.candidate_id.split("__mig_", 1)[0]
                        if base_id in align_by_id:
                            ent.teacher_alignment = align_by_id[base_id]
            else:
                for ent in self.archive.cells.values():
                    if ent.candidate_id in align_by_id:
                        ent.teacher_alignment = align_by_id[ent.candidate_id]

        def _build_tape_summary() -> dict[str, Any]:
            if not self.config.enable_tape:
                return {"enabled": False}
            pareto_entries = self.archive.pareto_frontier(max_keep=12)
            return {
                "enabled": True,
                "teacher_bank_size": len(self.teacher_bank),
                "early_teacher_elites": early_teacher_elites,
                "tape_fusions_generated": tape_fusion_count,
                "pareto_frontier_size": len(pareto_entries),
                "latest_brief": latest_tape_brief.to_dict() if latest_tape_brief is not None else {},
            }

        def _make_result(
            found_ce: bool,
            ce_w: ExactWitness | None,
            ce_ex: ExactCheckResult | None,
            bc: GeneratorCandidate | None,
        ) -> BiLevelResult:
            return BiLevelResult(
                found_counterexample=found_ce,
                counterexample_witness=ce_w,
                counterexample_exact=ce_ex,
                best_candidate=bc,
                all_candidates=all_candidates,
                archive_coverage=self.archive.coverage,
                operator_summary=self.bandit.summary(),
                llm_calls_used=llm_calls,
                leaps_triggered=leaps_triggered,
                wall_sec=round(time.perf_counter() - t0, 4),
                island_stats=_archive_island_stats(),
                migrations_performed=_migrations_count(),
                best_solver_strategy_id=_best_strat_id(),
                pattern_boost_result=pb_result,
                lifted_programs_count=lifted_programs_count,
                tape_summary=_build_tape_summary(),
            )

        def _register(cand: GeneratorCandidate, *, island: str | None = None) -> bool:
            nonlocal best_cand, stagnation, adds_since_mig
            target_island = island or cand.island or _island_for_arm(cand.operator_arm)
            cand.island = target_island
            all_candidates.append(cand)
            if cand.best_witness is not None:
                bd = self.spec.behavioral_descriptor(cand.best_witness)
            else:
                bd = (0.0, 0.0, 0.0, 0.0)
            entry = CVTArchiveEntry(
                candidate_id=cand.candidate_id,
                ast_hash=cand.ast_hash,
                fitness=cand.fitness,
                descriptor=bd,
                source_code=cand.source_code,
                island=target_island,
                quarantined=cand.quarantined,
                teacher_alignment=cand.teacher_alignment,
                eval_runtime_s=cand.eval_runtime_s,
                metadata={
                    "theta": list(cand.theta),
                    "operator_arm": cand.operator_arm,
                    "solver_strategy_id": cand.solver_strategy_id,
                },
            )
            if isinstance(self.archive, MultiIslandCVTArchive):
                self.archive.add(entry, island=target_island, dedup_ast=True)
                adds_since_mig += 1
                if adds_since_mig >= max(2, int(self.config.migration_interval)):
                    self.archive.migrate(top_k=2)
                    adds_since_mig = 0
            else:
                self.archive.add(entry, dedup_ast=True)
            if (
                self.config.enable_tape
                and cand.best_witness is not None
                and cand.best_exact is not None
                and cand.best_exact.is_valid_in_X
            ):
                self.teacher_bank.add(
                    cand.best_witness,
                    float(cand.best_exact.margin_hi),
                    bd,
                    source_tag=cand.operator_arm,
                )
            improved = best_cand is None or cand.fitness > best_cand.fitness + 1e-6
            if improved:
                best_cand = cand
                stagnation = 0
            else:
                stagnation += 1
            return bool(cand.best_exact is not None and cand.best_exact.is_counterexample)

        # 1. Evaluate domain-matched seed pool (splitting up to 55% of evo budget across seeds)
        n_seeds = max(1, len(self.seed_pool))
        evo_budget = max(0.25, evo_deadline - t0)
        for s_idx, (name, src, init_th) in enumerate(self.seed_pool):
            rem = evo_deadline - time.perf_counter()
            if rem <= 0.05:
                break
            seed_cap = time.perf_counter() + max(0.25, min(rem, 0.60 * evo_budget / n_seeds))
            counter += 1
            cand, lp = self._evaluate_candidate(
                f"seed_{counter}_{name}", src, init_th, "seed", min(evo_deadline, seed_cap)
            )
            leaps_triggered += lp
            seed_isl = self._seed_islands.get(name, DEFAULT_ISLAND_ROLES[s_idx % len(DEFAULT_ISLAND_ROLES)])
            if cand is not None and _register(cand, island=seed_isl):
                return _make_result(True, cand.best_witness, cand.best_exact, cand)

        # 1.5 Interleaved early TAPE Behavioral Teacher probe (only when budget leaves room
        # for >= 2 post-probe candidate evaluations; otherwise fall back to Phase-1 elites)
        rem_for_probe = evo_deadline - time.perf_counter()
        avg_seed_eval_s = (
            float(np.mean([c.eval_runtime_s for c in all_candidates])) if all_candidates else 0.25
        )
        if (
            self.config.enable_tape
            and self.config.enable_pattern_boost
            and total_budget >= 4.0
            and rem_for_probe >= max(1.6, 2.2 * avg_seed_eval_s)
        ):
            probe_n = (
                int(best_cand.best_witness.n)
                if best_cand is not None and best_cand.best_witness is not None
                else int(self.effective_n_train[min(1, len(self.effective_n_train) - 1)])
            )
            if self.spec.meta.domain_type in ("graph", "digraph") and probe_n > 36:
                small_ns = [n_v for n_v in self.effective_n_train if n_v <= 36]
                probe_n = int(small_ns[-1]) if small_ns else min(24, int(self.spec.meta.n_range[1]))
            probe_seeds = [
                c.best_witness
                for c in sorted(all_candidates, key=lambda item: -item.fitness)[:6]
                if c.best_witness is not None and c.best_witness.n == probe_n
            ]
            probe_budget = min(
                2.0,
                max(0.65, total_budget * float(self.config.tape_teacher_budget_frac)),
                rem_for_probe * 0.36,
            )
            probe_cfg = PatternBoostConfig(
                rounds=1,
                time_budget_s=probe_budget,
                samples_per_round=16,
                train_epochs=18,
                device=self.config.pattern_boost_device,
                seed=int(self.config.seed + 313),
            )
            probe_engine = PatternBoostEngine(
                self.spec,
                config=probe_cfg,
                solver_strategy=self._best_solver_strategy(),
            )
            probe_res = probe_engine.run(probe_n, initial_seeds=probe_seeds)
            if (
                probe_res.found_counterexample
                and probe_res.best_witness is not None
                and probe_res.best_exact is not None
            ):
                return _make_result(True, probe_res.best_witness, probe_res.best_exact, best_cand)
            for rec in probe_res.top_elites[:12]:
                if self.teacher_bank.add(
                    rec.witness,
                    float(rec.margin),
                    rec.descriptor,
                    source_tag="early_pb_teacher",
                ):
                    early_teacher_elites += 1
            if (
                probe_res.best_witness is not None
                and probe_res.best_exact is not None
                and probe_res.best_exact.is_valid_in_X
                and best_cand is not None
                and best_cand.best_exact is not None
                and float(probe_res.best_exact.margin_hi) < float(best_cand.best_exact.margin_hi) - 1e-9
            ):
                best_cand.best_witness = probe_res.best_witness
                best_cand.best_exact = probe_res.best_exact
            _refresh_alignments_from_teacher()
        elif self.config.enable_tape and len(self.teacher_bank) > 0:
            _refresh_alignments_from_teacher()

        # 2. Multi-island evolutionary generations with TAPE Population Analyzer, UCB1 bandit,
        #    dual-pool domain fusion, solver co-evolution & symbolic lifting
        for gen_idx in range(1, int(self.config.generations) + 1):
            if time.perf_counter() >= evo_deadline:
                break
            if self.config.enable_tape:
                pop_recs: list[TapePopulationRecord] = []
                for c_item in all_candidates:
                    if c_item.quarantined or c_item.best_exact is None:
                        continue
                    diag_c = c_item.teacher_diagnostic
                    pop_recs.append(
                        TapePopulationRecord(
                            candidate_id=c_item.candidate_id,
                            fitness=c_item.fitness,
                            margin=float(c_item.best_exact.margin_hi),
                            teacher_alignment=c_item.teacher_alignment,
                            eval_runtime_s=c_item.eval_runtime_s,
                            candidate_family=(
                                diag_c.candidate_family if diag_c is not None else "generic"
                            ),
                            disagreements=diag_c.disagreements if diag_c is not None else (),
                            invariant_deltas=dict(diag_c.invariant_deltas) if diag_c is not None else {},
                        )
                    )
                latest_tape_brief = self.population_analyzer.analyze(
                    pop_recs,
                    self.teacher_bank,
                    generation=gen_idx,
                )

            baseline_fit = best_cand.fitness if best_cand is not None else 0.0
            for pop_idx in range(int(self.config.population_per_gen)):
                if time.perf_counter() >= evo_deadline:
                    break
                arm = self.bandit.select_arm()
                target_island = _island_for_arm(arm)
                if isinstance(self.archive, MultiIslandCVTArchive):
                    parent = self.archive.sample_parent(
                        island=target_island,
                        seed=self.config.seed + counter * 17,
                    )
                else:
                    parent = self.archive.sample_parent(seed=self.config.seed + counter * 17)
                parent_src = parent.source_code if parent is not None else self.seed_pool[0][1]

                motifs = self.duality_seeder.suggest_explorer_seeds(
                    domain=self.spec.meta.provenance.domain,
                    pathology_flags=(
                        best_cand.telemetry.pathology_flags
                        if best_cand is not None and best_cand.telemetry is not None
                        else ()
                    ),
                    stagnation_rounds=stagnation,
                    limit=2,
                )
                motif_hint = motifs[0].construction_family if motifs else ""

                mut_src: str | None = None
                mut_theta: tuple[float, ...] = (0.25, 0.5, 0.15)
                used_strat_id = _best_strat_id()

                # Branch A: Co-evolve solver/objective micro-program S(theta)
                if (
                    arm == "solver_objective_mutate"
                    and self.config.co_evolve_solver
                    and self.solver_strategies
                    and (evo_deadline - time.perf_counter()) > 1.2
                    and (self.config.enable_pattern_boost or total_budget >= 4.0)
                ):
                    n_probe = (
                        int(best_cand.best_witness.n)
                        if best_cand is not None and best_cand.best_witness is not None
                        else int(self.effective_n_train[min(1, len(self.effective_n_train) - 1)])
                    )
                    probe_seeds = [
                        c.best_witness
                        for c in all_candidates[-6:]
                        if c.best_witness is not None and c.best_witness.n == n_probe
                    ]
                    probe_budget = min(1.5, 0.25 * max(0.0, evo_deadline - time.perf_counter()))
                    c_strat, p_wit, p_ex = self._co_evolve_solver_probe(
                        n_probe=n_probe,
                        seed_witnesses=probe_seeds,
                        budget_s=probe_budget,
                    )
                    if c_strat is not None:
                        used_strat_id = c_strat.strategy_id
                    if p_ex is not None and p_ex.is_counterexample and p_wit is not None:
                        return _make_result(True, p_wit, p_ex, best_cand)
                    if p_wit is not None:
                        if self.config.enable_tape and p_ex is not None and p_ex.is_valid_in_X:
                            self.teacher_bank.add(
                                p_wit,
                                float(p_ex.margin_hi),
                                self.spec.behavioral_descriptor(p_wit),
                                source_tag="solver_probe",
                            )
                        lifted = lift_witness_to_program(p_wit, self.spec)
                        if lifted is not None:
                            mut_src = lifted.source_code
                            mut_theta = lifted.init_theta
                            lifted_programs_count += 1

                # Branch B: Upward symbolic distillation from teacher bank or incumbent witness
                want_tape_family_lift = (
                    self.config.enable_tape
                    and latest_tape_brief is not None
                    and latest_tape_brief.teacher_trust_weight >= 0.35
                    and latest_tape_brief.structural_rewrite_directive.startswith("adopt_teacher_family:")
                    and arm in ("ast_structural_mutate", "spectral_defect_inject")
                )
                if mut_src is None and (arm == "patternboost_symbolic_lift" or want_tape_family_lift):
                    seen_hashes = {c.ast_hash for c in all_candidates if c.ast_hash}
                    lift_candidates: list[ExactWitness] = []
                    if self.config.enable_tape:
                        lift_candidates.extend(r.witness for r in self.teacher_bank.top_references(limit=4))
                    if best_cand is not None and best_cand.best_witness is not None:
                        lift_candidates.append(best_cand.best_witness)
                    for cand_w in lift_candidates:
                        lifted = lift_witness_to_program(cand_w, self.spec)
                        if lifted is None:
                            continue
                        lifted_rep = validate_generator_source(lifted.source_code)
                        if lifted_rep.ok and (
                            lifted_rep.ast_hash not in seen_hashes or arm == "patternboost_symbolic_lift"
                        ):
                            mut_src = lifted.source_code
                            mut_theta = lifted.init_theta
                            lifted_programs_count += 1
                            break

                # Branch C: Optional local or compact frontier LLM micro-program mutation
                if mut_src is None and (
                    self.config.use_local_llm
                    or self.config.use_frontier_llm
                    or self.llm_mutate_fn is not None
                ):
                    diag = (
                        best_cand.telemetry.to_prompt_summary()
                        if best_cand is not None and best_cand.telemetry is not None
                        else ""
                    )
                    struct_hint = ""
                    if best_cand is not None and best_cand.best_witness is not None:
                        rs = distill_rich_structure(best_cand.best_witness)
                        struct_hint = f"RichDistill: {rs.get('prompt_summary', rs.get('family', ''))}"
                    tape_block = ""
                    if self.config.enable_tape and latest_tape_brief is not None:
                        tape_block = f"{latest_tape_brief.to_prompt_summary()}\n"
                    prompt = (
                        f"Conjecture: {self.spec.meta.conjecture_id} ({self.spec.meta.provenance.title})\n"
                        f"Hypotheses: {self.spec.meta.provenance.exact_hypotheses_math}\n"
                        f"Island: {target_island} | Operator: {arm} | Duality motif: {motif_hint}\n"
                        f"{struct_hint}\n"
                        f"{tape_block}"
                        f"Telemetry:\n{diag}\n\nParent code:\n```python\n{parent_src}\n```\n"
                        "Return improved compact Python generator inside ```python ... ```."
                    )
                    llm_calls += 1
                    raw_reply = self._query_local_llm(prompt)
                    if raw_reply:
                        mut_src = _extract_python_code(raw_reply)

                # Branch D: TAPE dual-pool mechanism-level fusion (objective parent + alignment parent)
                # across BOTH graph and continuous/combinatorial Tier-1 domains
                if mut_src is None and arm == "crossover_pareto_merge":
                    parent_hash = parent.ast_hash if parent is not None else ""
                    if self.config.enable_tape:
                        if isinstance(self.archive, MultiIslandCVTArchive):
                            parent2 = self.archive.sample_alignment_parent(
                                seed=self.config.seed + counter * 31 + 7,
                                exclude_ast_hash=parent_hash,
                            )
                        else:
                            parent2 = self.archive.sample_alignment_parent(
                                seed=self.config.seed + counter * 31 + 7,
                            )
                    else:
                        other_isl = DEFAULT_ISLAND_ROLES[
                            (DEFAULT_ISLAND_ROLES.index(target_island) + 1) % len(DEFAULT_ISLAND_ROLES)
                        ]
                        if isinstance(self.archive, MultiIslandCVTArchive):
                            parent2 = self.archive.sample_parent(
                                island=other_isl,
                                seed=self.config.seed + counter * 31 + 7,
                            )
                        else:
                            parent2 = self.archive.sample_parent(
                                seed=self.config.seed + counter * 31 + 7,
                            )
                    if parent2 is not None and parent2.source_code != parent_src:
                        crossed = crossover_domain_programs(
                            parent_src,
                            parent2.source_code,
                            self.spec.meta.domain_type,
                            self.rng,
                            fusion_hint=(
                                latest_tape_brief.fusion_focus
                                if latest_tape_brief is not None
                                else ""
                            ),
                        )
                        if crossed is not None:
                            mut_src, mut_theta = crossed
                            tape_fusion_count += 1

                # Branch E: Genuine AST/grammar structural mutation with TAPE calibration guidance
                if mut_src is None:
                    cal_deltas = (
                        latest_tape_brief.calibration_deltas
                        if (
                            self.config.enable_tape
                            and latest_tape_brief is not None
                            and latest_tape_brief.teacher_trust_weight >= 0.20
                            and arm in ("param_scale_shift", "ast_structural_mutate")
                        )
                        else None
                    )
                    mut_src, mut_theta = _offline_mutate_source(
                        parent_src,
                        arm,
                        self.rng,
                        self.seed_pool,
                        motif_hint=motif_hint,
                        domain_type=self.spec.meta.domain_type,
                        calibration_deltas=cal_deltas,
                    )

                counter += 1
                cand, lp = self._evaluate_candidate(
                    f"g{gen_idx}_p{pop_idx}_{counter}", mut_src, mut_theta, arm, evo_deadline
                )
                leaps_triggered += lp
                if cand is None:
                    self.bandit.update(arm, baseline_fit - 0.5, baseline_fit)
                    continue
                cand.solver_strategy_id = used_strat_id
                self.bandit.update(arm, cand.fitness, baseline_fit)
                if _register(cand, island=target_island):
                    return _make_result(True, cand.best_witness, cand.best_exact, cand)

        # 3. Closed-loop GPU PatternBoost++ + Upward Symbolic Lifting -> Extrapolative Leap
        rem_pb = deadline - time.perf_counter()
        if self.config.enable_pattern_boost and rem_pb >= 1.2:
            pb_n = (
                int(best_cand.best_witness.n)
                if best_cand is not None and best_cand.best_witness is not None
                else int(self.effective_n_train[min(1, len(self.effective_n_train) - 1)])
            )
            # Clamp pb_n to tractable PatternBoost order (<= 48 for O(n^2) autoregressive Transformer)
            if self.spec.meta.domain_type in ("graph", "digraph") and pb_n > 48:
                small_ns = [n_v for n_v in self.effective_n_train if n_v <= 48]
                pb_n = int(small_ns[-1]) if small_ns else min(32, int(self.spec.meta.n_range[1]))

            # Harvest initial seeds from top evolved archive programs at size pb_n
            init_pb_seeds: list[ExactWitness] = []
            for cand_item in sorted(all_candidates, key=lambda c: -c.fitness)[:8]:
                if cand_item.best_witness is not None and cand_item.best_witness.n == pb_n:
                    init_pb_seeds.append(cand_item.best_witness)
                else:
                    try:
                        gfn, _ = load_generator_callable(cand_item.source_code, entry_name="generate")
                        raw_s = gfn(pb_n, cand_item.theta)
                        init_pb_seeds.append(_coerce_witness(raw_s, self.spec, pb_n, cand_item.candidate_id))
                    except Exception:
                        continue

            # Reserve last 20% of rem_pb for upward symbolic lifting & Extrapolative Leap
            pb_run_budget = max(1.0, rem_pb * 0.78)
            pb_cfg = PatternBoostConfig(
                rounds=max(1, int(self.config.pattern_boost_rounds)),
                time_budget_s=pb_run_budget,
                device=self.config.pattern_boost_device,
                seed=int(self.config.seed + 777),
            )
            pb_engine = PatternBoostEngine(
                self.spec,
                config=pb_cfg,
                solver_strategy=self._best_solver_strategy(),
            )
            pb_result = pb_engine.run(pb_n, initial_seeds=init_pb_seeds)
            if (
                pb_result.found_counterexample
                and pb_result.best_witness is not None
                and pb_result.best_exact is not None
            ):
                return _make_result(True, pb_result.best_witness, pb_result.best_exact, best_cand)

            # Monotonic safety: if PatternBoost found a strictly tighter valid witness than best_cand,
            # preserve it directly on best_cand so unified (F, S)+PB+Lift never regresses below PB alone!
            if (
                pb_result.best_witness is not None
                and pb_result.best_exact is not None
                and pb_result.best_exact.is_valid_in_X
            ):
                cur_m = (
                    float(best_cand.best_exact.margin_hi)
                    if best_cand is not None and best_cand.best_exact is not None
                    else math.inf
                )
                pb_m = float(pb_result.best_exact.margin_hi)
                if pb_m < cur_m - 1e-9:
                    if best_cand is not None:
                        best_cand.best_witness = pb_result.best_witness
                        best_cand.best_exact = pb_result.best_exact
                    else:
                        best_cand = GeneratorCandidate(
                            candidate_id="pb_direct_incumbent",
                            ast_hash="",
                            source_code=self.seed_pool[0][1] if self.seed_pool else "",
                            theta=self.seed_pool[0][2] if self.seed_pool else (0.5,),
                            operator_arm="patternboost_direct",
                            best_witness=pb_result.best_witness,
                            best_exact=pb_result.best_exact,
                            fitness=-pb_m,
                            island="patternboost_hybrid",
                            solver_strategy_id=_best_strat_id(),
                        )

            # Upward Symbolic Lift: distill top PatternBoost elites -> compact generate(n, theta) -> Leap!
            if self.config.enable_tape:
                for rec_pb in pb_result.top_elites[:8]:
                    self.teacher_bank.add(
                        rec_pb.witness,
                        float(rec_pb.margin),
                        rec_pb.descriptor,
                        source_tag="final_pb_teacher",
                    )
            for idx, elite_rec in enumerate(pb_result.top_elites[:4]):
                if time.perf_counter() >= deadline - 0.15:
                    break
                lifted = lift_witness_to_program(elite_rec.witness, self.spec)
                if lifted is None:
                    continue
                lifted_programs_count += 1
                counter += 1
                cand, lp = self._evaluate_candidate(
                    f"pb_lift_{idx}_{counter}_{lifted.name}",
                    lifted.source_code,
                    lifted.init_theta,
                    "patternboost_symbolic_lift",
                    deadline,
                )
                leaps_triggered += lp
                if cand is not None:
                    cand.solver_strategy_id = _best_strat_id()
                    if _register(cand, island="patternboost_hybrid"):
                        return _make_result(True, cand.best_witness, cand.best_exact, cand)

        return _make_result(False, None, None, best_cand)
