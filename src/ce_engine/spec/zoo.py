"""Deterministic canonical extremal witness zoo (~200 objects) for fuzzing & tight-locus detection.

Every witness is tagged with ``metadata["family_id"]`` and ``metadata["domain_type"]``
so Stage-1 screening and tight-basin quarantine can immediately spot equality families
(``K_n``, ``K_{a,b}``, stars, Paley graphs, odd cycles, Hanner polytopes, normal matrices,
Turán 3-partite blow-ups, etc.) and catch missing hypotheses via small-N fuzzing.
"""

from __future__ import annotations

import math

import numpy as np

from ce_engine.spec.spec import ExactWitness


def _adj_from_edges(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    for u, v in edges:
        if u != v and 0 <= u < n and 0 <= v < n:
            adj[u, v] = 1
            adj[v, u] = 1
    return adj


def _graph_witness(
    family_id: str,
    adj: np.ndarray,
    *,
    description: str = "",
    tight_tags: tuple[str, ...] = (),
) -> ExactWitness:
    arr = np.asarray(adj, dtype=np.uint8)
    n = int(arr.shape[0])
    if arr.shape != (n, n):
        msg = f"{family_id}: expected square adjacency matrix, got {arr.shape}"
        raise ValueError(msg)
    np.fill_diagonal(arr, 0)
    arr = np.maximum(arr, arr.T)
    edges_count = int(arr.sum()) // 2
    return ExactWitness(
        kind="graph_adj",
        n=n,
        data=arr,
        metadata={
            "family_id": family_id,
            "domain_type": "graph",
            "edges": edges_count,
            "tight_tags": list(tight_tags),
            "description": description or family_id,
        },
    )


def _complete_graph(n: int) -> np.ndarray:
    adj = np.ones((n, n), dtype=np.uint8)
    np.fill_diagonal(adj, 0)
    return adj


def _empty_graph(n: int) -> np.ndarray:
    return np.zeros((n, n), dtype=np.uint8)


def _complete_bipartite(a: int, b: int) -> np.ndarray:
    n = a + b
    adj = np.zeros((n, n), dtype=np.uint8)
    adj[:a, a:] = 1
    adj[a:, :a] = 1
    return adj


def _path_graph(n: int) -> np.ndarray:
    return _adj_from_edges(n, [(i, i + 1) for i in range(n - 1)])


def _cycle_graph(n: int) -> np.ndarray:
    return _adj_from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def _wheel_graph(n: int) -> np.ndarray:
    # Hub 0 connected to rim 1..n-1 forming C_{n-1}
    rim = n - 1
    edges = [(0, i + 1) for i in range(rim)]
    edges.extend((i + 1, ((i + 1) % rim) + 1) for i in range(rim))
    return _adj_from_edges(n, edges)


def _fan_graph(n: int) -> np.ndarray:
    # Hub 0 connected to path 1..n-1
    edges = [(0, i) for i in range(1, n)]
    edges.extend((i, i + 1) for i in range(1, n - 1))
    return _adj_from_edges(n, edges)


def _windmill_graph(clique_size: int, copies: int) -> np.ndarray:
    # `copies` cliques of size `clique_size` sharing vertex 0
    step = clique_size - 1
    n = 1 + copies * step
    edges: list[tuple[int, int]] = []
    for c in range(copies):
        verts = [0, *[1 + c * step + j for j in range(step)]]
        for idx_i, u in enumerate(verts):
            edges.extend((u, v) for v in verts[idx_i + 1 :])
    return _adj_from_edges(n, edges)


def _generalized_petersen(m: int, k: int) -> np.ndarray:
    n = 2 * m
    edges: list[tuple[int, int]] = []
    for i in range(m):
        edges.append((i, (i + 1) % m))
        edges.append((i, m + i))
        edges.append((m + i, m + ((i + k) % m)))
    return _adj_from_edges(n, edges)


def _circulant_graph(n: int, jumps: tuple[int, ...]) -> np.ndarray:
    edges: list[tuple[int, int]] = [
        (i, (i + j) % n) for i in range(n) for j in jumps
    ]
    return _adj_from_edges(n, edges)


def _paley_graph(q: int) -> np.ndarray:
    # Prime q == 1 (mod 4)
    qr = {(x * x) % q for x in range(1, q)}
    edges = [(i, j) for i in range(q) for j in range(i + 1, q) if (j - i) % q in qr]
    return _adj_from_edges(q, edges)


def _hypercube_graph(dim: int) -> np.ndarray:
    n = 1 << dim
    edges = [
        (u, u ^ (1 << b))
        for u in range(n)
        for b in range(dim)
        if u < (u ^ (1 << b))
    ]
    return _adj_from_edges(n, edges)


def _double_star(a: int, b: int) -> np.ndarray:
    # Two hubs (0, 1) joined by an edge with `a` leaves on 0 and `b` leaves on 1
    n = 2 + a + b
    edges = [(0, 1)]
    edges.extend((0, 2 + i) for i in range(a))
    edges.extend((1, 2 + a + j) for j in range(b))
    return _adj_from_edges(n, edges)


def _double_tailed_comet(core: int, t1: int, t2: int, bridge_len: int = 2) -> np.ndarray:
    # Two stars of leaf counts t1, t2 linked by a path of `bridge_len` vertices + `core` extra path
    path_len = max(2, core + bridge_len)
    n = path_len + t1 + t2
    edges = [(i, i + 1) for i in range(path_len - 1)]
    edges.extend((0, path_len + i) for i in range(t1))
    edges.extend((path_len - 1, path_len + t1 + j) for j in range(t2))
    return _adj_from_edges(n, edges)


def _spider_tree(leg_lengths: tuple[int, ...]) -> np.ndarray:
    n = 1 + sum(leg_lengths)
    edges: list[tuple[int, int]] = []
    nxt = 1
    for length in leg_lengths:
        prev = 0
        for _ in range(length):
            edges.append((prev, nxt))
            prev = nxt
            nxt += 1
    return _adj_from_edges(n, edges)


def _split_graph(clique_k: int, indep_i: int, stride: int = 2) -> np.ndarray:
    n = clique_k + indep_i
    edges = [(u, v) for u in range(clique_k) for v in range(u + 1, clique_k)]
    for j in range(indep_i):
        edges.extend((u, clique_k + j) for u in range(clique_k) if (u + j) % stride == 0)
    return _adj_from_edges(n, edges)


def _turan_graph(n: int, r: int) -> np.ndarray:
    parts = [i % r for i in range(n)]
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if parts[u] != parts[v]]
    return _adj_from_edges(n, edges)


def _cactus_triangle_chain(num_triangles: int) -> np.ndarray:
    # Chain of triangles sharing articulation vertices (2*k + 1 vertices)
    n = 2 * num_triangles + 1
    edges: list[tuple[int, int]] = []
    for t in range(num_triangles):
        a = 2 * t
        b = 2 * t + 1
        c = 2 * t + 2
        edges.extend([(a, b), (b, c), (a, c)])
    return _adj_from_edges(n, edges)


def _cactus_star_of_triangles(num_triangles: int, pendant_leaves: int = 0) -> np.ndarray:
    n = 1 + 2 * num_triangles + pendant_leaves
    edges: list[tuple[int, int]] = []
    for t in range(num_triangles):
        u = 1 + 2 * t
        v = 2 + 2 * t
        edges.extend([(0, u), (0, v), (u, v)])
    base = 1 + 2 * num_triangles
    edges.extend((0, base + j) for j in range(pendant_leaves))
    return _adj_from_edges(n, edges)


def _mycielski(adj: np.ndarray) -> np.ndarray:
    n = int(adj.shape[0])
    out = np.zeros((2 * n + 1, 2 * n + 1), dtype=np.uint8)
    out[:n, :n] = adj
    for u in range(n):
        for v in range(n):
            if adj[u, v]:
                out[u, n + v] = 1
                out[n + v, u] = 1
    apex = 2 * n
    for v in range(n):
        out[n + v, apex] = 1
        out[apex, n + v] = 1
    return out


def _blowup_graph(base_adj: np.ndarray, weights: tuple[int, ...]) -> np.ndarray:
    k = int(base_adj.shape[0])
    if len(weights) != k:
        raise ValueError("weights length must match base_adj order")
    offsets: list[tuple[int, int]] = []
    cur = 0
    for w in weights:
        offsets.append((cur, cur + w))
        cur += w
    out = np.zeros((cur, cur), dtype=np.uint8)
    for i in range(k):
        a0, a1 = offsets[i]
        for j in range(i + 1, k):
            if base_adj[i, j]:
                b0, b1 = offsets[j]
                out[a0:a1, b0:b1] = 1
                out[b0:b1, a0:a1] = 1
    return out


def _shrikhande_graph() -> np.ndarray:
    # Cayley graph on Z_4 x Z_4 with S = {(+/-1,0), (0,+/-1), (1,1), (-1,-1)}
    diffs = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)]
    edges: list[tuple[int, int]] = []
    for x in range(4):
        for y in range(4):
            u = 4 * x + y
            for dx, dy in diffs:
                v = 4 * ((x + dx) % 4) + ((y + dy) % 4)
                if u < v:
                    edges.append((u, v))
    return _adj_from_edges(16, edges)


def _clebsch_graph() -> np.ndarray:
    # Folded 5-cube: Q_4 + antipodal edges (16 vertices, 5-regular, triangle-free!)
    adj = _hypercube_graph(4)
    for u in range(16):
        v = u ^ 15
        adj[u, v] = 1
    return adj


def _heawood_graph() -> np.ndarray:
    # LCF [5, -5]^7 on 14 vertices (3-regular bipartite cage)
    edges = [(i, (i + 1) % 14) for i in range(14)]
    for i in range(14):
        step = 5 if i % 2 == 0 else -5
        edges.append((i, (i + step) % 14))
    return _adj_from_edges(14, edges)


def _mobius_kantor_graph() -> np.ndarray:
    # Generalized Petersen GP(8, 3) is Mobius-Kantor (16 vertices, 3-regular)
    return _generalized_petersen(8, 3)


def _pappus_graph() -> np.ndarray:
    # LCF [5, 7, -7, 7, -7, -5]^3 on 18 vertices
    pattern = [5, 7, -7, 7, -7, -5]
    edges = [(i, (i + 1) % 18) for i in range(18)]
    edges.extend((i, (i + pattern[i % 6]) % 18) for i in range(18))
    return _adj_from_edges(18, edges)


def _tutte_coxeter_graph() -> np.ndarray:
    # LCF [-13, -9, 7, -7, 9, 13]^5 on 30 vertices (3-regular girth-8 cage)
    pattern = [-13, -9, 7, -7, 9, 13]
    edges = [(i, (i + 1) % 30) for i in range(30)]
    edges.extend((i, (i + pattern[i % 6]) % 30) for i in range(30))
    return _adj_from_edges(30, edges)


def _chvatal_graph() -> np.ndarray:
    # 12-vertex 4-regular triangle-free 4-chromatic graph
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0),
        (0, 8), (2, 8), (4, 8), (6, 8),
        (1, 9), (3, 9), (5, 9), (7, 9),
        (0, 10), (3, 10), (5, 10), (6, 10),
        (1, 11), (2, 11), (4, 11), (7, 11),
    ]
    # Note: classic Chvatal 12-vertex 4-regular triangle-free explicit edge list:
    chvatal_edges = [
        (0, 1), (0, 4), (0, 6), (0, 9),
        (1, 2), (1, 5), (1, 7),
        (2, 3), (2, 6), (2, 8),
        (3, 4), (3, 7), (3, 9),
        (4, 5), (4, 8),
        (5, 10), (5, 11),
        (6, 10), (6, 11),
        (7, 8), (7, 10),
        (8, 11),
        (9, 10), (9, 11),
    ]
    _ = edges
    return _adj_from_edges(12, chvatal_edges)


def _hoffman_singleton_graph() -> np.ndarray:
    # 50-vertex 7-regular Moore graph (girth 5, triangle-free):
    # 5 pentagons P_h (h=0..4, j=0..4) + 5 pentagrams Q_i (i=0..4, k=0..4)
    # Edge between P_{h,j} and Q_{i,k} iff k == (h*i + j) mod 5.
    edges: list[tuple[int, int]] = []
    for h in range(5):
        for j in range(5):
            u = 5 * h + j
            v = 5 * h + ((j + 1) % 5)
            edges.append((u, v))
    for i in range(5):
        for k in range(5):
            u = 25 + 5 * i + k
            v = 25 + 5 * i + ((k + 2) % 5)
            edges.append((u, v))
    for h in range(5):
        for j in range(5):
            u = 5 * h + j
            for i in range(5):
                k = (h * i + j) % 5
                v = 25 + 5 * i + k
                edges.append((u, v))
    return _adj_from_edges(50, edges)


def _hadamard_sylvester(order: int) -> np.ndarray:
    h = np.array([[1]], dtype=np.int64)
    while h.shape[0] < order:
        h = np.block([[h, h], [h, -h]])
    return h


def _hadamard_12() -> np.ndarray:
    # Paley construction for H_12 from quadratic residues mod 11
    qr = {(x * x) % 11 for x in range(1, 11)}
    q_mat = np.zeros((11, 11), dtype=np.int64)
    for i in range(11):
        for j in range(11):
            if i == j:
                q_mat[i, j] = -1
            elif (j - i) % 11 in qr:
                q_mat[i, j] = 1
            else:
                q_mat[i, j] = -1
    h = np.ones((12, 12), dtype=np.int64)
    h[1:, 1:] = q_mat
    return h


def _d_root_system(dim: int) -> np.ndarray:
    pts: list[list[float]] = []
    scale = 1.0 / math.sqrt(2.0)
    for i in range(dim):
        for j in range(i + 1, dim):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    v = [0.0] * dim
                    v[i] = s1 * scale
                    v[j] = s2 * scale
                    pts.append(v)
    return np.asarray(pts, dtype=np.float64)


def _e8_root_system() -> np.ndarray:
    pts = list(_d_root_system(8))
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            v = [(-0.5 if (mask >> b) & 1 else 0.5) for b in range(8)]
            pts.append(np.asarray(v, dtype=np.float64))
    return np.asarray(pts, dtype=np.float64)


def _hanner_polytope_vertices(dim: int, mode: str) -> np.ndarray:
    # Centrally symmetric Hanner polytopes in R^d hitting Kalai's 3^d = 243 (d=5) bound
    if mode == "cross":
        verts = []
        for i in range(dim):
            for s in (-1.0, 1.0):
                v = [0.0] * dim
                v[i] = s
                verts.append(v)
        return np.asarray(verts, dtype=np.float64)
    if mode == "cube":
        verts = []
        for mask in range(1 << dim):
            verts.append([-1.0 if (mask >> b) & 1 else 1.0 for b in range(dim)])
        return np.asarray(verts, dtype=np.float64)
    # Product of cross-polytope in first 2 dims and cube in remaining dim-2 dims
    verts = []
    c2 = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
    rem = dim - 2
    for x, y in c2:
        for mask in range(1 << rem):
            tail = [-1.0 if (mask >> b) & 1 else 1.0 for b in range(rem)]
            verts.append([x, y, *tail])
    return np.asarray(verts, dtype=np.float64)


def _circulant_digraph(n: int, out_deg: int) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for s in range(1, out_deg + 1):
            adj[i, (i + s) % n] = 1
    return adj


def build_extremal_zoo() -> list[ExactWitness]:
    """Build deterministic ~200-object canonical extremal zoo across all major domains."""
    zoo: list[ExactWitness] = []

    # 1. Complete, Empty, Stars, Complete Bipartite (~40 graphs)
    zoo.extend(
        _graph_witness(
            f"complete_K{n}",
            _complete_graph(n),
            description=f"Complete graph K_{n}",
            tight_tags=("complete", "regular", "srg", "weakly_perfect"),
        )
        for n in (3, 4, 5, 6, 8, 10, 12, 16, 20)
    )
    zoo.extend(
        _graph_witness(
            f"empty_E{n}",
            _empty_graph(n),
            description=f"Empty graph E_{n}",
            tight_tags=("empty", "bipartite", "triangle_free"),
        )
        for n in (4, 6, 10, 16)
    )
    zoo.extend(
        _graph_witness(
            f"star_S{n}",
            _complete_bipartite(1, n - 1),
            description=f"Star tree S_{n} = K_{{1,{n - 1}}}",
            tight_tags=("star", "tree", "bipartite", "triangle_free"),
        )
        for n in (4, 5, 6, 8, 10, 12, 16, 20, 24)
    )
    zoo.extend(
        _graph_witness(
            f"complete_bipartite_K{a}_{b}",
            _complete_bipartite(a, b),
            description=f"Complete bipartite K_{{{a},{b}}}",
            tight_tags=("complete_bipartite", "bipartite", "triangle_free"),
        )
        for a, b in (
            (2, 2), (2, 4), (2, 8), (3, 3), (3, 5), (3, 9),
            (4, 4), (4, 8), (5, 5), (6, 6), (6, 12), (8, 8), (10, 10),
        )
    )

    # 2. Paths, Cycles, Wheels, Fans, Windmills (~40 graphs)
    zoo.extend(
        _graph_witness(
            f"path_P{n}",
            _path_graph(n),
            description=f"Path P_{n}",
            tight_tags=("path", "tree", "bipartite", "triangle_free"),
        )
        for n in (4, 6, 8, 10, 14, 20, 24)
    )
    for n in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 20, 25):
        tags = ("cycle", "regular", "odd_cycle" if n % 2 == 1 else "even_cycle")
        if n >= 4:
            tags = (*tags, "triangle_free")
        zoo.append(_graph_witness(f"cycle_C{n}", _cycle_graph(n), description=f"Cycle C_{n}", tight_tags=tags))
    for n in (5, 6, 8, 10, 14, 18):
        w = _wheel_graph(n)
        zoo.append(_graph_witness(f"wheel_W{n}", w, description=f"Wheel W_{n}", tight_tags=("wheel", "planar")))
    for n in (6, 10, 14):
        # Vertex-deleted wheel variants (relevant to T0-9 inertia calibration)
        w = _wheel_graph(n + 1)
        sub = w[1:, 1:].copy()
        sub[0, 2] = sub[2, 0] = 1
        zoo.append(
            _graph_witness(
                f"wheel_perturbed_n{n}",
                sub,
                description=f"Perturbed rim graph on {n} vertices",
                tight_tags=("wheel_variant",),
            )
        )
    zoo.extend(
        _graph_witness(f"fan_F{n}", _fan_graph(n), description=f"Fan graph F_{n}", tight_tags=("fan", "planar"))
        for n in (5, 8, 12)
    )
    zoo.extend(
        _graph_witness(
            f"windmill_Wd{k}_{m}",
            _windmill_graph(k, m),
            description=f"Windmill Wd({k},{m})",
            tight_tags=("windmill", "cactus" if k == 3 else "clique_star"),
        )
        for k, m in ((3, 3), (3, 5), (3, 7), (4, 3), (4, 5))
    )

    # 3. Named Algebraic, Petersen, Cage, SRG & Triangle-Free Extremizers (~25 graphs)
    named_graphs: list[tuple[str, np.ndarray, str, tuple[str, ...]]] = [
        ("petersen_10", _generalized_petersen(5, 2), "Petersen graph (10v, 3-reg, srg)", ("petersen", "cubic", "triangle_free", "srg")),
        ("gen_petersen_7_2", _generalized_petersen(7, 2), "Generalized Petersen GP(7,2)", ("cubic", "triangle_free")),
        ("gen_petersen_8_3_mobius_kantor", _mobius_kantor_graph(), "Mobius-Kantor GP(8,3)", ("cubic", "bipartite", "triangle_free")),
        ("gen_petersen_9_2", _generalized_petersen(9, 2), "Generalized Petersen GP(9,2)", ("cubic", "triangle_free")),
        ("gen_petersen_10_3_desargues", _generalized_petersen(10, 3), "Desargues graph GP(10,3)", ("cubic", "bipartite", "triangle_free")),
        ("gen_petersen_10_2_dodecahedron", _generalized_petersen(10, 2), "Dodecahedral graph GP(10,2)", ("cubic", "planar", "triangle_free")),
        ("gen_petersen_12_5", _generalized_petersen(12, 5), "Generalized Petersen GP(12,5)", ("cubic", "triangle_free")),
        ("heawood_14", _heawood_graph(), "Heawood cage (14v, 3-reg, girth 6)", ("cage", "cubic", "bipartite", "triangle_free")),
        ("pappus_18", _pappus_graph(), "Pappus graph (18v, 3-reg, girth 6)", ("cubic", "bipartite", "triangle_free")),
        ("tutte_coxeter_30", _tutte_coxeter_graph(), "Tutte-Coxeter 8-cage (30v, 3-reg)", ("cage", "cubic", "bipartite", "triangle_free")),
        ("shrikhande_16", _shrikhande_graph(), "Shrikhande srg(16,6,2,2)", ("srg", "regular", "cayley")),
        ("clebsch_16", _clebsch_graph(), "Clebsch graph (16v, 5-reg, triangle-free)", ("srg", "regular", "triangle_free")),
        ("chvatal_12", _chvatal_graph(), "Chvatal graph (12v, 4-reg, triangle-free, chi=4)", ("regular", "triangle_free", "high_chi")),
        ("hoffman_singleton_50", _hoffman_singleton_graph(), "Hoffman-Singleton Moore graph (50v, 7-reg, girth 5)", ("srg", "moore", "regular", "triangle_free", "ramanujan")),
    ]
    zoo.extend(_graph_witness(fid, adj, description=desc, tight_tags=tags) for fid, adj, desc, tags in named_graphs)

    # Mycielskian triangle-free high-chromatic graphs (M3=C5, M4=Grotzsch 11v, M5=23v)
    m3 = _cycle_graph(5)
    m4 = _mycielski(m3)
    m5 = _mycielski(m4)
    zoo.append(_graph_witness("mycielski_M4_grotzsch_11", m4, description="Grotzsch graph M4 (11v, triangle-free, chi=4)", tight_tags=("mycielski", "triangle_free", "high_chi")))
    zoo.append(_graph_witness("mycielski_M5_23", m5, description="Mycielskian M5 (23v, triangle-free, chi=5)", tight_tags=("mycielski", "triangle_free", "high_chi")))

    # Balanced and unbalanced C5 blowups (Brandt SGT-02R non-regular triangle-free probes)
    c5 = _cycle_graph(5)
    for w_tuple in ((2, 2, 2, 2, 2), (3, 3, 3, 3, 3), (4, 2, 4, 2, 3), (6, 2, 5, 2, 5), (8, 3, 6, 3, 5)):
        lbl = "_".join(str(x) for x in w_tuple)
        zoo.append(
            _graph_witness(
                f"c5_blowup_{lbl}",
                _blowup_graph(c5, w_tuple),
                description=f"C5 blowup with part sizes {w_tuple}",
                tight_tags=("c5_blowup", "triangle_free"),
            )
        )

    # 4. Paley, Circulants, Hypercubes (~22 graphs)
    zoo.extend(
        _graph_witness(
            f"paley_P{q}",
            _paley_graph(q),
            description=f"Paley conference graph Paley({q})",
            tight_tags=("paley", "conference", "srg", "cayley", "regular", "ramanujan"),
        )
        for q in (5, 13, 17, 29, 37, 41, 53)
    )
    for n, jumps in (
        (10, (1, 3)),
        (12, (1, 5)),
        (14, (1, 4)),
        (16, (1, 5)),
        (18, (1, 5, 7)),
        (20, (1, 4, 7)),
        (24, (1, 5, 9)),
        (26, (1, 5, 8)),
        (30, (1, 7, 11)),
    ):
        j_str = "_".join(str(x) for x in jumps)
        zoo.append(
            _graph_witness(
                f"circulant_C{n}_j{j_str}",
                _circulant_graph(n, jumps),
                description=f"Circulant graph Circ({n}, {jumps})",
                tight_tags=("circulant", "cayley", "regular"),
            )
        )
    zoo.extend(
        _graph_witness(
            f"hypercube_Q{dim}",
            _hypercube_graph(dim),
            description=f"Hypercube Q_{dim}",
            tight_tags=("hypercube", "regular", "bipartite", "triangle_free"),
        )
        for dim in (3, 4, 5)
    )

    # 5. Trees, Double-Stars, Comets, Spiders, Split, Turan, Cacti (~34 graphs)
    zoo.extend(
        _graph_witness(
            f"double_star_DS{a}_{b}",
            _double_star(a, b),
            description=f"Double-star tree DS({a},{b})",
            tight_tags=("double_star", "tree", "bipartite", "triangle_free"),
        )
        for a, b in ((3, 3), (4, 6), (6, 6), (8, 9), (10, 10), (12, 16))
    )
    zoo.extend(
        _graph_witness(
            f"double_comet_c{core}_t{t1}_{t2}",
            _double_tailed_comet(core, t1, t2),
            description=f"Double-tailed comet (core={core}, tails={t1},{t2})",
            tight_tags=("comet", "tree", "bipartite", "triangle_free"),
        )
        for core, t1, t2 in ((2, 4, 4), (4, 6, 6), (6, 10, 10), (10, 14, 14), (16, 20, 20))
    )
    for legs in ((2, 2, 2, 2), (3, 3, 2, 2, 1), (4, 3, 3, 2, 2, 1), (5, 4, 3, 2, 2, 2, 2)):
        lbl = "_".join(str(x) for x in legs)
        zoo.append(
            _graph_witness(
                f"spider_{lbl}",
                _spider_tree(legs),
                description=f"Spider tree with leg lengths {legs}",
                tight_tags=("spider", "tree", "bipartite", "triangle_free"),
            )
        )
    zoo.extend(
        _graph_witness(
            f"split_K{k}_I{indep}",
            _split_graph(k, indep),
            description=f"Split graph K_{k} + I_{indep}",
            tight_tags=("split", "chordal", "weakly_perfect"),
        )
        for k, indep in ((4, 4), (5, 7), (6, 10), (8, 12))
    )
    zoo.extend(
        _graph_witness(
            f"turan_T{n}_{r}",
            _turan_graph(n, r),
            description=f"Turan graph T({n},{r})",
            tight_tags=("turan", "complete_multipartite", "weakly_perfect"),
        )
        for n, r in ((9, 3), (12, 3), (12, 4), (15, 3), (16, 4), (20, 4), (20, 5))
    )
    zoo.extend(
        _graph_witness(
            f"cactus_chain_t{k}",
            _cactus_triangle_chain(k),
            description=f"Triangle-chain cactus ({k} triangles)",
            tight_tags=("cactus", "planar"),
        )
        for k in (3, 5, 7)
    )
    zoo.extend(
        _graph_witness(
            f"cactus_star_t{k}_p{p}",
            _cactus_star_of_triangles(k, p),
            description=f"Star cactus ({k} triangles, {p} pendant leaves)",
            tight_tags=("cactus", "planar"),
        )
        for k, p in ((4, 5), (5, 3), (6, 1))
    )

    # 6. Canonical Matrices: PSD, Normal, CP, Hadamard, Fourier, Hilbert (~26 matrices)
    zoo.extend(
        ExactWitness(
            kind="matrix_psd",
            n=n,
            data=np.eye(n, dtype=np.float64),
            metadata={
                "family_id": f"matrix_identity_I{n}",
                "domain_type": "matrix_psd",
                "tight_tags": ["identity", "diagonal", "normal", "psd"],
                "description": f"Identity matrix I_{n}",
            },
        )
        for n in (3, 4, 6, 7, 8)
    )
    for n in (4, 6, 7, 8):
        v = np.arange(1, n + 1, dtype=np.float64)
        v = v / np.linalg.norm(v)
        zoo.append(
            ExactWitness(
                kind="matrix_psd",
                n=n,
                data=np.outer(v, v),
                metadata={
                    "family_id": f"matrix_rank1_psd_{n}",
                    "domain_type": "matrix_psd",
                    "tight_tags": ["rank1", "psd", "cp"],
                    "description": f"Unit rank-1 PSD matrix ({n}x{n})",
                },
            )
        )
    for n, rho in ((4, 0.5), (6, 0.7), (7, 0.6), (8, 0.8)):
        idx = np.arange(n)
        toep = rho ** np.abs(idx[:, None] - idx[None, :])
        zoo.append(
            ExactWitness(
                kind="matrix_psd",
                n=n,
                data=toep.astype(np.float64),
                metadata={
                    "family_id": f"matrix_toeplitz_psd_n{n}_r{int(rho * 10)}",
                    "domain_type": "matrix_psd",
                    "tight_tags": ["toeplitz", "psd", "positive_entry"],
                    "description": f"Kac-Murdock-Szego Toeplitz PSD ({n}x{n}, rho={rho})",
                },
            )
        )
    for n in (4, 6, 8):
        hilb = 1.0 / (np.arange(1, n + 1)[:, None] + np.arange(1, n + 1)[None, :] - 1.0)
        zoo.append(
            ExactWitness(
                kind="matrix_psd",
                n=n,
                data=hilb.astype(np.float64),
                metadata={
                    "family_id": f"matrix_hilbert_H{n}",
                    "domain_type": "matrix_psd",
                    "tight_tags": ["hilbert", "ill_conditioned", "psd"],
                    "description": f"Hilbert PSD matrix H_{n}",
                },
            )
        )
    for order in (2, 4, 8, 12, 16):
        h_mat = _hadamard_12() if order == 12 else _hadamard_sylvester(order)
        zoo.append(
            ExactWitness(
                kind="matrix_normal",
                n=order,
                data=h_mat.astype(np.float64) / math.sqrt(order),
                metadata={
                    "family_id": f"matrix_hadamard_H{order}",
                    "domain_type": "matrix_normal",
                    "tight_tags": ["hadamard", "orthogonal", "normal"],
                    "description": f"Normalized Hadamard orthogonal matrix H_{order}",
                },
            )
        )
    for n in (4, 6, 8):
        j_idx = np.arange(n)
        dft = np.exp(-2j * np.pi * np.outer(j_idx, j_idx) / n) / math.sqrt(n)
        zoo.append(
            ExactWitness(
                kind="matrix_normal",
                n=n,
                data=dft,
                metadata={
                    "family_id": f"matrix_fourier_DFT{n}",
                    "domain_type": "matrix_normal",
                    "tight_tags": ["dft", "unitary", "normal", "circulant"],
                    "description": f"Normalized DFT unitary matrix F_{n}",
                },
            )
        )
    for n in (5, 6, 7):
        # Cyclic-support completely positive factorization M = V V^T
        v_mat = np.zeros((n, n + 2), dtype=np.float64)
        for i in range(n):
            v_mat[i, i] = 1.0
            v_mat[(i + 1) % n, i] = 1.0
        v_mat[:, n] = np.linspace(0.5, 1.5, n)
        v_mat[:, n + 1] = np.linspace(1.5, 0.5, n)
        zoo.append(
            ExactWitness(
                kind="matrix_cp",
                n=n,
                data=v_mat @ v_mat.T,
                metadata={
                    "family_id": f"matrix_cp_cyclic_n{n}",
                    "domain_type": "matrix_cp",
                    "tight_tags": ["cp", "cyclic_support"],
                    "description": f"Completely positive cyclic-support matrix ({n}x{n})",
                },
            )
        )

    # 7. Spherical Codes, Polytopes, Blow-Up Palettes & Digraphs (~19 objects)
    for d in (3, 4, 5, 6, 8):
        # Regular simplex in R^d (d+1 unit vectors, mutual dot = -1/d)
        e = np.eye(d + 1, dtype=np.float64) - 1.0 / (d + 1)
        u, _, _ = np.linalg.svd(e, full_matrices=False)
        pts = u[:, :d]
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        zoo.append(
            ExactWitness(
                kind="spherical",
                n=d + 1,
                data=pts,
                metadata={
                    "family_id": f"spherical_simplex_d{d}",
                    "domain_type": "spherical",
                    "dimension": d,
                    "tight_tags": ["simplex", "equiangular", "sharp_code"],
                    "description": f"Regular simplex spherical code in R^{d}",
                },
            )
        )
    for d in (4, 5, 8):
        roots = _e8_root_system() if d == 8 else _d_root_system(d)
        name = "E8" if d == 8 else f"D{d}"
        zoo.append(
            ExactWitness(
                kind="spherical",
                n=int(roots.shape[0]),
                data=roots,
                metadata={
                    "family_id": f"spherical_roots_{name}",
                    "domain_type": "spherical",
                    "dimension": d,
                    "tight_tags": ["root_system", "kissing_tight", "lattice"],
                    "description": f"{name} root system ({roots.shape[0]} unit vectors in R^{d})",
                },
            )
        )
    for d in (3, 4, 5):
        for mode in ("cross", "cube", "mixed"):
            verts = _hanner_polytope_vertices(d, mode)
            zoo.append(
                ExactWitness(
                    kind="polytope",
                    n=int(verts.shape[0]),
                    data=verts,
                    metadata={
                        "family_id": f"polytope_hanner_d{d}_{mode}",
                        "domain_type": "polytope",
                        "dimension": d,
                        "tight_tags": ["hanner", "centrally_symmetric", "kalai_3d_tight"],
                        "description": f"Hanner centrally symmetric {d}-polytope ({mode})",
                    },
                )
            )

    # Turan 3-partite K4^(3)-free palette hitting exact 5/9 (recursive_parts=[] satisfies all 4 axioms)
    zoo.append(
        ExactWitness(
            kind="step_graphon",
            n=3,
            data={
                "weights": [1 / 3, 1 / 3, 1 / 3],
                "triples_111": [(0, 1, 2)],
                "pairs_21": [(0, 1), (1, 2), (2, 0)],
                "recursive_parts": [],
            },
            metadata={
                "family_id": "turan_k4_3_exact_5_over_9",
                "domain_type": "step_graphon",
                "tight_tags": ["turan_3partite", "k4_3_tight"],
                "description": "Turan 3-partite K4^(3)-free palette hitting exact 5/9 for pi(K_4^(3))",
            },
        )
    )
    # Even-Zohar-Linial style C5 step-graphon seed for P4 inducibility
    w_c5 = _cycle_graph(5).astype(np.float64)
    zoo.append(
        ExactWitness(
            kind="step_graphon",
            n=5,
            data={"weights": [0.2] * 5, "W": w_c5, "recursive_parts": [0, 1, 2, 3, 4]},
            metadata={
                "family_id": "step_graphon_c5_iterated_p4",
                "domain_type": "step_graphon",
                "tight_tags": ["c5_iterated", "p4_inducibility"],
                "description": "Iterated C5 blowup seed for P4 inducibility",
            },
        )
    )
    # Caccetta-Haggkvist circulant digraphs (out-degree = ceil(n/3))
    for n in (9, 12, 15, 18, 21):
        out_deg = (n + 2) // 3
        zoo.append(
            ExactWitness(
                kind="digraph_adj",
                n=n,
                data=_circulant_digraph(n, out_deg),
                metadata={
                    "family_id": f"digraph_circulant_n{n}_d{out_deg}",
                    "domain_type": "digraph",
                    "out_degree": out_deg,
                    "tight_tags": ["circulant_digraph", "caccetta_haggkvist"],
                    "description": f"Circulant digraph C_{n}^+ with out-degree {out_deg}",
                },
            )
        )

    return zoo


def filter_zoo(
    zoo: list[ExactWitness] | None = None,
    *,
    domain_type: str | None = None,
    min_n: int | None = None,
    max_n: int | None = None,
    family_prefix: str | None = None,
    tight_tag: str | None = None,
) -> list[ExactWitness]:
    """Filter the canonical extremal zoo by domain, order range, family prefix, or tight tag."""
    items = build_extremal_zoo() if zoo is None else zoo
    out: list[ExactWitness] = []
    for w in items:
        if domain_type is not None and w.metadata.get("domain_type") != domain_type:
            continue
        if min_n is not None and w.n < min_n:
            continue
        if max_n is not None and w.n > max_n:
            continue
        fid = str(w.metadata.get("family_id") or "")
        if family_prefix is not None and not fid.startswith(family_prefix):
            continue
        tags = w.metadata.get("tight_tags") or ()
        if tight_tag is not None and tight_tag not in tags:
            continue
        out.append(w)
    return out


def list_family_ids(zoo: list[ExactWitness] | None = None) -> tuple[str, ...]:
    """Return all unique canonical ``family_id`` strings in deterministic order."""
    items = build_extremal_zoo() if zoo is None else zoo
    return tuple(str(w.metadata["family_id"]) for w in items)
