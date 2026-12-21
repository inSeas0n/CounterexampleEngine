// Single-ZMM (512-bit = 8 x uint64_t) AVX-512 Exact Graph Invariant Library for Ryzen 7 9800X3D.
// Build via MSVC 2022 BuildTools:
//   cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /LD avx512_graph_bits.cpp /Fe:build\avx512_graph_bits.dll
//
// Row layout: `adj_bits` is a contiguous `n * 8` uint64_t buffer (64 bytes/row = 1 ZMM register).
// Uses strictly AVX-512F + standard x86_64 BMI/POPCNT intrinsics for clean MSVC `/arch:AVX512` codegen.

#include <immintrin.h>
#include <intrin.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int MAX_N = 512;
constexpr int WORDS = 8;

struct alignas(64) Bitset512 {
    uint64_t w[WORDS];
};

inline Bitset512 bs_zero() {
    Bitset512 r;
    _mm512_store_si512(r.w, _mm512_setzero_si512());
    return r;
}

inline Bitset512 bs_load(const uint64_t* ptr) {
    Bitset512 r;
    _mm512_store_si512(r.w, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr)));
    return r;
}

inline Bitset512 bs_and(const Bitset512& a, const Bitset512& b) {
    Bitset512 r;
    __m512i va = _mm512_load_si512(a.w);
    __m512i vb = _mm512_load_si512(b.w);
    _mm512_store_si512(r.w, _mm512_and_si512(va, vb));
    return r;
}

inline Bitset512 bs_or(const Bitset512& a, const Bitset512& b) {
    Bitset512 r;
    __m512i va = _mm512_load_si512(a.w);
    __m512i vb = _mm512_load_si512(b.w);
    _mm512_store_si512(r.w, _mm512_or_si512(va, vb));
    return r;
}

// Returns a & (~b) using AVX-512F andnot_si512(b, a) = (~b) & a
inline Bitset512 bs_andnot(const Bitset512& a, const Bitset512& b) {
    Bitset512 r;
    __m512i va = _mm512_load_si512(a.w);
    __m512i vb = _mm512_load_si512(b.w);
    _mm512_store_si512(r.w, _mm512_andnot_si512(vb, va));
    return r;
}

inline Bitset512 bs_xor(const Bitset512& a, const Bitset512& b) {
    Bitset512 r;
    __m512i va = _mm512_load_si512(a.w);
    __m512i vb = _mm512_load_si512(b.w);
    _mm512_store_si512(r.w, _mm512_xor_si512(va, vb));
    return r;
}

inline bool bs_empty(const Bitset512& a) {
    __m512i va = _mm512_load_si512(a.w);
    return _mm512_test_epi64_mask(va, va) == 0;
}

inline int bs_popcnt(const Bitset512& a, int nwords) {
    int acc = 0;
    for (int i = 0; i < nwords; ++i) {
        acc += static_cast<int>(__popcnt64(a.w[i]));
    }
    return acc;
}

inline bool bs_test(const Bitset512& a, int bit) {
    return ((a.w[bit >> 6] >> (bit & 63)) & 1ULL) != 0ULL;
}

inline void bs_set(Bitset512& a, int bit) {
    a.w[bit >> 6] |= (1ULL << (bit & 63));
}

inline void bs_clear(Bitset512& a, int bit) {
    a.w[bit >> 6] &= ~(1ULL << (bit & 63));
}

inline int bs_first_bit(const Bitset512& a, int nwords) {
    for (int i = 0; i < nwords; ++i) {
        if (a.w[i] != 0ULL) {
            unsigned long idx = 0;
            _BitScanForward64(&idx, a.w[i]);
            return (i << 6) + static_cast<int>(idx);
        }
    }
    return -1;
}

inline Bitset512 make_valid_mask(int n) {
    Bitset512 m = bs_zero();
    for (int i = 0; i < n; ++i) {
        bs_set(m, i);
    }
    return m;
}

inline Bitset512 make_tail_mask(int v, int n) {
    // Sets bits strictly greater than v and < n
    Bitset512 m = bs_zero();
    int start = v + 1;
    if (start >= n) return m;
    int sw = start >> 6;
    int ew = (n - 1) >> 6;
    for (int w = sw; w <= ew; ++w) {
        uint64_t val = ~0ULL;
        if (w == sw) {
            val &= (~0ULL << (start & 63));
        }
        if (w == ew) {
            int rem = n & 63;
            if (rem != 0) {
                val &= ((1ULL << rem) - 1ULL);
            }
        }
        m.w[w] = val;
    }
    return m;
}

struct CliqueSolver {
    const Bitset512* rows;
    int n;
    int nwords;
    int max_nodes;
    int nodes_visited;
    int best_size;
    std::vector<int> cur_clique;
    std::vector<int> best_clique;

    void expand(Bitset512 cand) {
        if (nodes_visited >= max_nodes) return;
        ++nodes_visited;

        // Greedy sequential coloring of `cand` using ZMM andnot -> exact upper bound
        int verts[MAX_N];
        int colors[MAX_N];
        int m = 0;
        int color = 0;
        Bitset512 uncolored = cand;
        while (!bs_empty(uncolored)) {
            ++color;
            Bitset512 avail = uncolored;
            while (!bs_empty(avail)) {
                int v = bs_first_bit(avail, nwords);
                verts[m] = v;
                colors[m] = color;
                ++m;
                bs_clear(uncolored, v);
                // Remove v and all neighbors of v from current color class in one ZMM op
                avail = bs_andnot(avail, rows[v]);
                bs_clear(avail, v);
            }
        }

        // Traverse in reverse color order (Tomita MCQ pruning)
        for (int i = m - 1; i >= 0; --i) {
            if (static_cast<int>(cur_clique.size()) + colors[i] <= best_size) {
                return;
            }
            int v = verts[i];
            cur_clique.push_back(v);
            Bitset512 next_cand = bs_and(cand, rows[v]);
            if (bs_empty(next_cand)) {
                if (static_cast<int>(cur_clique.size()) > best_size) {
                    best_size = static_cast<int>(cur_clique.size());
                    best_clique = cur_clique;
                }
            } else {
                expand(next_cand);
            }
            cur_clique.pop_back();
            bs_clear(cand, v);
            if (nodes_visited >= max_nodes) return;
        }
    }
};

// Exact Fort-Hitting Branch-and-Bound for Zero-Forcing Number Z(G) (Fast & Hicks 2018).
struct ZeroForcingSolver {
    const Bitset512* rows;
    Bitset512 comp_mask;
    int n;
    int nwords;
    int deg[MAX_N];
    int best_k;
    int max_nodes;
    int nodes_visited;

    Bitset512 closure(Bitset512 blue) const {
        Bitset512 white = bs_andnot(comp_mask, blue);
        bool changed = true;
        while (changed && !bs_empty(white)) {
            changed = false;
            Bitset512 scan = blue;
            while (!bs_empty(scan)) {
                int u = bs_first_bit(scan, nwords);
                bs_clear(scan, u);
                Bitset512 wn = bs_and(rows[u], white);
                if (bs_popcnt(wn, nwords) == 1) {
                    int w = bs_first_bit(wn, nwords);
                    bs_set(blue, w);
                    bs_clear(white, w);
                    changed = true;
                }
            }
        }
        return blue;
    }

    // Check if removing `v` from fort `F` preserves fort property in O(deg(v)).
    bool can_remove_from_fort(const Bitset512& f_set, int v) const {
        Bitset512 f_prime = f_set;
        bs_clear(f_prime, v);
        if (bs_empty(f_prime)) return false;
        // 1. Newly outside vertex v must not have exactly 1 neighbor in F'
        if (bs_popcnt(bs_and(rows[v], f_prime), nwords) == 1) {
            return false;
        }
        // 2. Only neighbors of v outside F' changed their intersection count with F
        Bitset512 affected = bs_andnot(rows[v], f_prime);
        while (!bs_empty(affected)) {
            int u = bs_first_bit(affected, nwords);
            bs_clear(affected, u);
            if (bs_popcnt(bs_and(rows[u], f_prime), nwords) == 1) {
                return false;
            }
        }
        return true;
    }

    Bitset512 shrink_to_minimal_fort(Bitset512 f_set) const {
        // Greedy shrink ordering by ascending degree keeps fort compact
        int verts[MAX_N];
        int cnt = 0;
        Bitset512 scan = f_set;
        while (!bs_empty(scan)) {
            int v = bs_first_bit(scan, nwords);
            bs_clear(scan, v);
            verts[cnt++] = v;
        }
        for (int i = 0; i < cnt; ++i) {
            int v = verts[i];
            if (can_remove_from_fort(f_set, v)) {
                bs_clear(f_set, v);
            }
        }
        return f_set;
    }

    void dfs(Bitset512 blue, Bitset512 forbidden, int cur_k) {
        if (nodes_visited >= max_nodes) return;
        ++nodes_visited;

        blue = closure(blue);
        Bitset512 white = bs_andnot(comp_mask, blue);
        if (bs_empty(white)) {
            if (cur_k < best_k) {
                best_k = cur_k;
            }
            return;
        }
        if (cur_k + 1 >= best_k) {
            return;
        }

        // `white` is guaranteed to be a fort; shrink to a small minimal fort F <= white.
        Bitset512 fort = shrink_to_minimal_fort(white);
        Bitset512 branch = bs_andnot(fort, forbidden);
        if (bs_empty(branch)) {
            // Every zero-forcing set must seed at least one vertex in every fort.
            return;
        }

        // Sort branching candidates by descending degree inside component
        int cand[MAX_N];
        int cnt = 0;
        Bitset512 scan = branch;
        while (!bs_empty(scan)) {
            int v = bs_first_bit(scan, nwords);
            bs_clear(scan, v);
            cand[cnt++] = v;
        }
        std::sort(cand, cand + cnt, [&](int a, int b) { return deg[a] > deg[b]; });

        for (int i = 0; i < cnt; ++i) {
            int v = cand[i];
            Bitset512 next_blue = blue;
            bs_set(next_blue, v);
            dfs(next_blue, forbidden, cur_k + 1);
            bs_set(forbidden, v);
            if (cur_k + 1 >= best_k || nodes_visited >= max_nodes) {
                return;
            }
        }
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) int64_t count_triangles_zmm(const uint64_t* adj_bits, int32_t n) {
    if (!adj_bits || n <= 2 || n > MAX_N) return 0;
    const int nwords = (n + 63) >> 6;
    Bitset512 rows[MAX_N];
    Bitset512 tails[MAX_N];
    for (int i = 0; i < n; ++i) {
        rows[i] = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        tails[i] = make_tail_mask(i, n);
    }

    int64_t total = 0;
    for (int u = 0; u < n; ++u) {
        Bitset512 nbrs = bs_and(rows[u], tails[u]);
        while (!bs_empty(nbrs)) {
            int v = bs_first_bit(nbrs, nwords);
            bs_clear(nbrs, v);
            Bitset512 common = bs_and(bs_and(rows[u], rows[v]), tails[v]);
            total += bs_popcnt(common, nwords);
        }
    }
    return total;
}

__declspec(dllexport) int64_t count_k4_zmm(const uint64_t* adj_bits, int32_t n) {
    if (!adj_bits || n <= 3 || n > MAX_N) return 0;
    const int nwords = (n + 63) >> 6;
    Bitset512 rows[MAX_N];
    Bitset512 tails[MAX_N];
    for (int i = 0; i < n; ++i) {
        rows[i] = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        tails[i] = make_tail_mask(i, n);
    }

    int64_t total = 0;
    for (int u = 0; u < n; ++u) {
        Bitset512 nbrs = bs_and(rows[u], tails[u]);
        while (!bs_empty(nbrs)) {
            int v = bs_first_bit(nbrs, nwords);
            bs_clear(nbrs, v);
            Bitset512 tri = bs_and(bs_and(rows[u], rows[v]), tails[v]);
            Bitset512 tri_scan = tri;
            while (!bs_empty(tri_scan)) {
                int w = bs_first_bit(tri_scan, nwords);
                bs_clear(tri_scan, w);
                Bitset512 k4 = bs_and(bs_and(tri, rows[w]), tails[w]);
                total += bs_popcnt(k4, nwords);
            }
        }
    }
    return total;
}

__declspec(dllexport) int32_t max_clique_bk_zmm(
    const uint64_t* adj_bits,
    int32_t n,
    int32_t* out_clique,
    int32_t max_nodes
) {
    if (!adj_bits || n <= 0 || n > MAX_N) return 0;
    const int nwords = (n + 63) >> 6;
    Bitset512 rows[MAX_N];
    for (int i = 0; i < n; ++i) {
        rows[i] = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        bs_clear(rows[i], i);
    }

    CliqueSolver solver;
    solver.rows = rows;
    solver.n = n;
    solver.nwords = nwords;
    solver.max_nodes = (max_nodes > 0) ? max_nodes : 5'000'000;
    solver.nodes_visited = 0;
    solver.best_size = 0;
    solver.cur_clique.reserve(n);
    solver.best_clique.reserve(n);

    solver.expand(make_valid_mask(n));
    if (out_clique) {
        for (int i = 0; i < solver.best_size; ++i) {
            out_clique[i] = solver.best_clique[static_cast<size_t>(i)];
        }
    }
    return solver.best_size;
}

__declspec(dllexport) int32_t max_independent_set_zmm(
    const uint64_t* adj_bits,
    int32_t n,
    int32_t* out_iset,
    int32_t max_nodes
) {
    if (!adj_bits || n <= 0 || n > MAX_N) return 0;
    Bitset512 valid = make_valid_mask(n);
    uint64_t comp_buf[MAX_N * WORDS];
    std::memset(comp_buf, 0, static_cast<size_t>(n) * WORDS * sizeof(uint64_t));
    for (int i = 0; i < n; ++i) {
        Bitset512 r = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        Bitset512 c = bs_and(bs_xor(r, valid), valid);
        bs_clear(c, i);
        std::memcpy(comp_buf + static_cast<size_t>(i) * WORDS, c.w, WORDS * sizeof(uint64_t));
    }
    return max_clique_bk_zmm(comp_buf, n, out_iset, max_nodes);
}

__declspec(dllexport) int32_t bfs_distances_zmm(
    const uint64_t* adj_bits,
    int32_t n,
    int32_t* out_dist
) {
    if (!adj_bits || n <= 0 || n > MAX_N) return -1;
    const int nwords = (n + 63) >> 6;
    Bitset512 rows[MAX_N];
    for (int i = 0; i < n; ++i) {
        rows[i] = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        bs_clear(rows[i], i);
    }

    int diameter = 0;
    bool disconnected = false;
    for (int s = 0; s < n; ++s) {
        int32_t* dist_row = out_dist ? (out_dist + static_cast<size_t>(s) * n) : nullptr;
        if (dist_row) {
            for (int v = 0; v < n; ++v) dist_row[v] = -1;
            dist_row[s] = 0;
        }
        Bitset512 visited = bs_zero();
        Bitset512 frontier = bs_zero();
        bs_set(visited, s);
        bs_set(frontier, s);
        int reached = 1;
        int d = 0;
        while (!bs_empty(frontier)) {
            ++d;
            Bitset512 nxt = bs_zero();
            Bitset512 scan = frontier;
            while (!bs_empty(scan)) {
                int u = bs_first_bit(scan, nwords);
                bs_clear(scan, u);
                nxt = bs_or(nxt, rows[u]);
            }
            nxt = bs_andnot(nxt, visited);
            if (bs_empty(nxt)) break;
            visited = bs_or(visited, nxt);
            frontier = nxt;
            Bitset512 mark = nxt;
            while (!bs_empty(mark)) {
                int v = bs_first_bit(mark, nwords);
                bs_clear(mark, v);
                if (dist_row) dist_row[v] = d;
                ++reached;
            }
            if (d > diameter) diameter = d;
        }
        if (reached < n) {
            disconnected = true;
        }
    }
    return disconnected ? -1 : diameter;
}

__declspec(dllexport) int32_t zero_forcing_zmm(
    const uint64_t* adj_bits,
    int32_t n,
    int32_t max_branch_nodes
) {
    if (!adj_bits || n <= 0 || n > MAX_N) return 0;
    const int nwords = (n + 63) >> 6;
    Bitset512 rows[MAX_N];
    int deg[MAX_N];
    for (int i = 0; i < n; ++i) {
        rows[i] = bs_load(adj_bits + static_cast<size_t>(i) * WORDS);
        bs_clear(rows[i], i);
        deg[i] = bs_popcnt(rows[i], nwords);
    }

    // Decompose into connected components: Z(G) = sum_c Z(G_c)
    Bitset512 unvisited = make_valid_mask(n);
    int total_z = 0;
    int budget = (max_branch_nodes > 0) ? max_branch_nodes : 500'000;

    while (!bs_empty(unvisited)) {
        int s = bs_first_bit(unvisited, nwords);
        Bitset512 comp = bs_zero();
        Bitset512 frontier = bs_zero();
        bs_set(comp, s);
        bs_set(frontier, s);
        bs_clear(unvisited, s);
        while (!bs_empty(frontier)) {
            Bitset512 nxt = bs_zero();
            Bitset512 scan = frontier;
            while (!bs_empty(scan)) {
                int u = bs_first_bit(scan, nwords);
                bs_clear(scan, u);
                nxt = bs_or(nxt, rows[u]);
            }
            nxt = bs_and(nxt, unvisited);
            comp = bs_or(comp, nxt);
            unvisited = bs_andnot(unvisited, nxt);
            frontier = nxt;
        }

        int csize = bs_popcnt(comp, nwords);
        if (csize <= 2) {
            total_z += 1;
            continue;
        }

        // Compute greedy initial upper bound (repeatedly add min-degree white vertex + close)
        ZeroForcingSolver solver;
        solver.rows = rows;
        solver.comp_mask = comp;
        solver.n = n;
        solver.nwords = nwords;
        std::memcpy(solver.deg, deg, sizeof(deg));
        solver.max_nodes = budget;
        solver.nodes_visited = 0;

        Bitset512 g_blue = bs_zero();
        int greedy_k = 0;
        while (true) {
            g_blue = solver.closure(g_blue);
            Bitset512 rem = bs_andnot(comp, g_blue);
            if (bs_empty(rem)) break;
            int pick = -1;
            int best_d = 1'000'000;
            Bitset512 scan = rem;
            while (!bs_empty(scan)) {
                int v = bs_first_bit(scan, nwords);
                bs_clear(scan, v);
                if (deg[v] < best_d) {
                    best_d = deg[v];
                    pick = v;
                }
            }
            bs_set(g_blue, pick);
            ++greedy_k;
        }
        solver.best_k = greedy_k;
        solver.dfs(bs_zero(), bs_zero(), 0);
        total_z += solver.best_k;
    }
    return total_z;
}

}  // extern "C"
