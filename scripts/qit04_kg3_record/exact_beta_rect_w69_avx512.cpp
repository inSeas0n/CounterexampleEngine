#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>
#include <io.h>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int32_t MAX_M2_PAD = 2048;
constexpr int32_t MAX_NVEC = MAX_M2_PAD >> 4; // 128

constexpr int32_t MAX_M2_PAD_I16 = 512;
constexpr int32_t MAX_NVEC16 = MAX_M2_PAD_I16 >> 5; // 16

constexpr int32_t HARD_MAX_THREADS = 12;

static inline int32_t clamp_threads(int32_t n_threads) {
    if (n_threads < 1) return 1;
    if (n_threads > HARD_MAX_THREADS) return HARD_MAX_THREADS;
    return n_threads;
}

static inline bool stop_file_exists(const char* path) {
    if (!path || path[0] == '\0') return false;
    return _access(path, 0) == 0;
}

// ===========================================================================
// int32 AVX-512 helpers (m2_pad <= 2048)
// ===========================================================================

static inline int32_t sum_abs_avx512(const int32_t* s, int32_t nvec) {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec; v += 2) {
        __m512i x0 = _mm512_load_si512((const void*)(s + (v << 4)));
        __m512i x1 = _mm512_load_si512((const void*)(s + ((v + 1) << 4)));
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(x0));
        acc1 = _mm512_add_epi32(acc1, _mm512_abs_epi32(x1));
    }
    if (v < nvec) {
        __m512i x0 = _mm512_load_si512((const void*)(s + (v << 4)));
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(x0));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

static inline int32_t add_and_sum_abs_avx512(
    const int32_t* s, const int32_t* row, int32_t* out, int32_t nvec
) {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec; v += 2) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 4)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 4)));
        __m512i nv0 = _mm512_add_epi32(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 4)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(nv0));

        __m512i sv1 = _mm512_load_si512((const void*)(s + ((v + 1) << 4)));
        __m512i rv1 = _mm512_load_si512((const void*)(row + ((v + 1) << 4)));
        __m512i nv1 = _mm512_add_epi32(sv1, rv1);
        _mm512_store_si512((void*)(out + ((v + 1) << 4)), nv1);
        acc1 = _mm512_add_epi32(acc1, _mm512_abs_epi32(nv1));
    }
    if (v < nvec) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 4)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 4)));
        __m512i nv0 = _mm512_add_epi32(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 4)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(nv0));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

static inline int32_t sub_and_sum_abs_avx512(
    const int32_t* s, const int32_t* row, int32_t* out, int32_t nvec
) {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec; v += 2) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 4)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 4)));
        __m512i nv0 = _mm512_sub_epi32(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 4)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(nv0));

        __m512i sv1 = _mm512_load_si512((const void*)(s + ((v + 1) << 4)));
        __m512i rv1 = _mm512_load_si512((const void*)(row + ((v + 1) << 4)));
        __m512i nv1 = _mm512_sub_epi32(sv1, rv1);
        _mm512_store_si512((void*)(out + ((v + 1) << 4)), nv1);
        acc1 = _mm512_add_epi32(acc1, _mm512_abs_epi32(nv1));
    }
    if (v < nvec) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 4)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 4)));
        __m512i nv0 = _mm512_sub_epi32(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 4)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(nv0));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

// ===========================================================================
// int16 AVX-512 helpers (32 lanes/ZMM, exact int32 reduction via madd_epi16)
// Preconditions enforced at entry: |s_j| <= 32766, |delta| <= 32764, nvec16 <= 16
// ===========================================================================

static inline int32_t sum_abs_i16_avx512(const int16_t* s, int32_t nvec16) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec16; v += 2) {
        __m512i x0 = _mm512_load_si512((const void*)(s + (v << 5)));
        __m512i x1 = _mm512_load_si512((const void*)(s + ((v + 1) << 5)));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(x0), ones));
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_abs_epi16(x1), ones));
    }
    if (v < nvec16) {
        __m512i x0 = _mm512_load_si512((const void*)(s + (v << 5)));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(x0), ones));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

static inline int32_t add_and_sum_abs_i16_avx512(
    const int16_t* s, const int16_t* row, int16_t* out, int32_t nvec16
) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec16; v += 2) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 5)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 5)));
        __m512i nv0 = _mm512_add_epi16(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 5)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(nv0), ones));

        __m512i sv1 = _mm512_load_si512((const void*)(s + ((v + 1) << 5)));
        __m512i rv1 = _mm512_load_si512((const void*)(row + ((v + 1) << 5)));
        __m512i nv1 = _mm512_add_epi16(sv1, rv1);
        _mm512_store_si512((void*)(out + ((v + 1) << 5)), nv1);
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_abs_epi16(nv1), ones));
    }
    if (v < nvec16) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 5)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 5)));
        __m512i nv0 = _mm512_add_epi16(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 5)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(nv0), ones));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

static inline int32_t sub_and_sum_abs_i16_avx512(
    const int16_t* s, const int16_t* row, int16_t* out, int32_t nvec16
) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int32_t v = 0;
    for (; v + 1 < nvec16; v += 2) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 5)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 5)));
        __m512i nv0 = _mm512_sub_epi16(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 5)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(nv0), ones));

        __m512i sv1 = _mm512_load_si512((const void*)(s + ((v + 1) << 5)));
        __m512i rv1 = _mm512_load_si512((const void*)(row + ((v + 1) << 5)));
        __m512i nv1 = _mm512_sub_epi16(sv1, rv1);
        _mm512_store_si512((void*)(out + ((v + 1) << 5)), nv1);
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_abs_epi16(nv1), ones));
    }
    if (v < nvec16) {
        __m512i sv0 = _mm512_load_si512((const void*)(s + (v << 5)));
        __m512i rv0 = _mm512_load_si512((const void*)(row + (v << 5)));
        __m512i nv0 = _mm512_sub_epi16(sv0, rv0);
        _mm512_store_si512((void*)(out + (v << 5)), nv0);
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(nv0), ones));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

struct Mask128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    inline Mask128 with_bit(int32_t bit) const {
        Mask128 r = *this;
        if (bit < 64) {
            r.lo |= (1ULL << bit);
        } else {
            r.hi |= (1ULL << (bit - 64));
        }
        return r;
    }

    inline Mask128 or_shifted(uint64_t leaf_gray, int32_t shift) const {
        Mask128 r = *this;
        if (shift == 0) {
            r.lo |= leaf_gray;
        } else if (shift < 64) {
            r.lo |= (leaf_gray << shift);
            r.hi |= (leaf_gray >> (64 - shift));
        } else {
            r.hi |= (leaf_gray << (shift - 64));
        }
        return r;
    }
};

template <typename T>
static inline T* alloc_aligned64(size_t count, std::vector<T>& backing) {
    backing.assign(count + 32, T{});
    uintptr_t p = (uintptr_t)backing.data();
    return (T*)((p + 63ULL) & ~63ULL);
}

// ===========================================================================
// int32 BnB Context (m2_pad <= 2048)
// ===========================================================================

struct BnBTask {
    int32_t orbit_idx;
    int32_t depth;
    Mask128 mask;
    int32_t cur_abs;
    alignas(64) int32_t s[MAX_M2_PAD];
};

struct BnBContext {
    int32_t k_free = 0;
    int32_t m2 = 0;
    int32_t m2_pad = 0;
    int32_t nvec = 0;
    int32_t k_leaf = 8;

    int32_t* rows = nullptr;
    int32_t* delta_rows = nullptr;
    int32_t* rem_abs = nullptr;
    int32_t* suffix_sum = nullptr;
    const int64_t* tail_beta = nullptr;

    std::atomic<int64_t> global_best{0};
    std::mutex best_mtx;
    int32_t best_orbit = -1;
    Mask128 best_mask{};

    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline;
    const char* stop_path = nullptr;
    std::atomic<bool> timed_out{false};

    inline void update_best(int64_t val, int32_t orbit_idx, Mask128 mask) {
        if (val <= global_best.load(std::memory_order_relaxed)) return;
        std::lock_guard<std::mutex> lk(best_mtx);
        if (val > global_best.load(std::memory_order_relaxed)) {
            global_best.store(val, std::memory_order_relaxed);
            best_orbit = orbit_idx;
            best_mask = mask;
        }
    }

    inline int check_bounds(
        int32_t depth,
        const int32_t* s,
        int32_t cur_abs,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int64_t& cur_best_cache
    ) {
        cur_best_cache = global_best.load(std::memory_order_relaxed);
        if ((int64_t)cur_abs + tail_beta[depth] <= cur_best_cache) {
            return 1;
        }
        const int32_t* ra = rem_abs + (size_t)depth * (size_t)m2_pad;
        const __m512i zero = _mm512_setzero_si512();

        __mmask16 pos_m[MAX_NVEC];
        __mmask16 neg_m[MAX_NVEC];
        __m512i rem_unlk_acc = _mm512_setzero_si512();
        uint32_t any_locked = 0;

        for (int32_t v = 0; v < nvec; ++v) {
            __m512i sv = _mm512_load_si512((const void*)(s + (v << 4)));
            __m512i av = _mm512_abs_epi32(sv);
            __m512i rv = _mm512_load_si512((const void*)(ra + (v << 4)));
            __mmask16 lock_m = _mm512_cmpge_epi32_mask(av, rv);
            __mmask16 unlk_m = (__mmask16)(~lock_m);
            rem_unlk_acc = _mm512_mask_add_epi32(rem_unlk_acc, unlk_m, rem_unlk_acc, rv);
            pos_m[v] = (__mmask16)(lock_m & _mm512_cmpgt_epi32_mask(sv, zero));
            neg_m[v] = (__mmask16)(lock_m & _mm512_cmplt_epi32_mask(sv, zero));
            any_locked |= (uint32_t)(pos_m[v] | neg_m[v]);
        }
        int64_t rem_unlocked = (int64_t)_mm512_reduce_add_epi32(rem_unlk_acc);

        if (rem_unlocked == 0) {
            int64_t sum_abs_c = 0;
            Mask128 full_mask = prefix_mask;
            for (int32_t r = depth; r < k_free; ++r) {
                const int32_t* mr = rows + (size_t)r * (size_t)m2_pad;
                __m512i acc = _mm512_setzero_si512();
                for (int32_t v = 0; v < nvec; ++v) {
                    __m512i mv = _mm512_load_si512((const void*)(mr + (v << 4)));
                    acc = _mm512_mask_add_epi32(acc, pos_m[v], acc, mv);
                    acc = _mm512_mask_sub_epi32(acc, neg_m[v], acc, mv);
                }
                int64_t cr = (int64_t)_mm512_reduce_add_epi32(acc);
                if (cr >= 0) {
                    sum_abs_c += cr;
                } else {
                    sum_abs_c -= cr;
                    full_mask = full_mask.with_bit(r);
                }
            }
            int64_t exact_val = (int64_t)cur_abs + sum_abs_c;
            if (exact_val > cur_best_cache) {
                update_best(exact_val, orbit_idx, full_mask);
                cur_best_cache = global_best.load(std::memory_order_relaxed);
            }
            return 3;
        }

        if (any_locked == 0 || (int64_t)cur_abs + rem_unlocked > cur_best_cache) {
            return 0;
        }

        int64_t ub_lock = (int64_t)cur_abs + rem_unlocked;
        for (int32_t r = depth; r < k_free; ++r) {
            const int32_t* mr = rows + (size_t)r * (size_t)m2_pad;
            __m512i acc = _mm512_setzero_si512();
            for (int32_t v = 0; v < nvec; ++v) {
                __m512i mv = _mm512_load_si512((const void*)(mr + (v << 4)));
                acc = _mm512_mask_add_epi32(acc, pos_m[v], acc, mv);
                acc = _mm512_mask_sub_epi32(acc, neg_m[v], acc, mv);
            }
            int64_t cr = (int64_t)_mm512_reduce_add_epi32(acc);
            ub_lock += (cr >= 0 ? cr : -cr);
            if (ub_lock > cur_best_cache) {
                return 0;
            }
        }
        return 2;
    }

    inline void eval_gray_leaf(
        int32_t depth,
        const int32_t* s_prefix,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int32_t* leaf_s,
        int64_t& leaves_eval
    ) {
        const int32_t k_rem = k_free - depth;
        if (k_rem == 0) {
            int64_t v0 = (int64_t)sum_abs_avx512(s_prefix, nvec);
            leaves_eval += 1;
            if (v0 > global_best.load(std::memory_order_relaxed)) {
                update_best(v0, orbit_idx, prefix_mask);
            }
            return;
        }

        const int32_t* ssum = suffix_sum + (size_t)depth * (size_t)m2_pad;
        __m512i acc0 = _mm512_setzero_si512();
        for (int32_t v = 0; v < nvec; ++v) {
            __m512i sv = _mm512_load_si512((const void*)(s_prefix + (v << 4)));
            __m512i ss = _mm512_load_si512((const void*)(ssum + (v << 4)));
            __m512i cur = _mm512_add_epi32(sv, ss);
            _mm512_store_si512((void*)(leaf_s + (v << 4)), cur);
            acc0 = _mm512_add_epi32(acc0, _mm512_abs_epi32(cur));
        }
        int64_t local_best = global_best.load(std::memory_order_relaxed);
        int64_t v0 = (int64_t)_mm512_reduce_add_epi32(acc0);
        if (v0 > local_best) {
            update_best(v0, orbit_idx, prefix_mask);
            local_best = global_best.load(std::memory_order_relaxed);
        }

        const uint64_t steps = 1ULL << k_rem;
        leaves_eval += (int64_t)steps;
        uint64_t cur_gray = 0ULL;
        const int32_t* base_delta = delta_rows + (size_t)depth * (size_t)m2_pad;

        for (uint64_t step = 1ULL; step < steps; ++step) {
            unsigned long bit_ul = 0;
            _BitScanForward64(&bit_ul, step);
            const int32_t bit = (int32_t)bit_ul;
            const uint64_t bit_flag = 1ULL << bit;
            const bool becoming_neg = ((cur_gray & bit_flag) == 0ULL);
            cur_gray ^= bit_flag;

            const int32_t* dr = base_delta + (size_t)bit * (size_t)m2_pad;
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            int32_t v = 0;
            if (becoming_neg) {
                for (; v + 1 < nvec; v += 2) {
                    __m512i sv0 = _mm512_load_si512((const void*)(leaf_s + (v << 4)));
                    __m512i dv0 = _mm512_load_si512((const void*)(dr + (v << 4)));
                    sv0 = _mm512_sub_epi32(sv0, dv0);
                    _mm512_store_si512((void*)(leaf_s + (v << 4)), sv0);
                    a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));

                    __m512i sv1 = _mm512_load_si512((const void*)(leaf_s + ((v + 1) << 4)));
                    __m512i dv1 = _mm512_load_si512((const void*)(dr + ((v + 1) << 4)));
                    sv1 = _mm512_sub_epi32(sv1, dv1);
                    _mm512_store_si512((void*)(leaf_s + ((v + 1) << 4)), sv1);
                    a1 = _mm512_add_epi32(a1, _mm512_abs_epi32(sv1));
                }
                if (v < nvec) {
                    __m512i sv0 = _mm512_load_si512((const void*)(leaf_s + (v << 4)));
                    __m512i dv0 = _mm512_load_si512((const void*)(dr + (v << 4)));
                    sv0 = _mm512_sub_epi32(sv0, dv0);
                    _mm512_store_si512((void*)(leaf_s + (v << 4)), sv0);
                    a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                }
            } else {
                for (; v + 1 < nvec; v += 2) {
                    __m512i sv0 = _mm512_load_si512((const void*)(leaf_s + (v << 4)));
                    __m512i dv0 = _mm512_load_si512((const void*)(dr + (v << 4)));
                    sv0 = _mm512_add_epi32(sv0, dv0);
                    _mm512_store_si512((void*)(leaf_s + (v << 4)), sv0);
                    a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));

                    __m512i sv1 = _mm512_load_si512((const void*)(leaf_s + ((v + 1) << 4)));
                    __m512i dv1 = _mm512_load_si512((const void*)(dr + ((v + 1) << 4)));
                    sv1 = _mm512_add_epi32(sv1, dv1);
                    _mm512_store_si512((void*)(leaf_s + ((v + 1) << 4)), sv1);
                    a1 = _mm512_add_epi32(a1, _mm512_abs_epi32(sv1));
                }
                if (v < nvec) {
                    __m512i sv0 = _mm512_load_si512((const void*)(leaf_s + (v << 4)));
                    __m512i dv0 = _mm512_load_si512((const void*)(dr + (v << 4)));
                    sv0 = _mm512_add_epi32(sv0, dv0);
                    _mm512_store_si512((void*)(leaf_s + (v << 4)), sv0);
                    a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                }
            }
            int64_t val = (int64_t)_mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
            if (val > local_best) {
                update_best(val, orbit_idx, prefix_mask.or_shifted(cur_gray, depth));
                local_best = global_best.load(std::memory_order_relaxed);
            }
        }
    }

    void dfs(
        int32_t depth,
        const int32_t* s,
        int32_t cur_abs,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int32_t* arena,
        int32_t* leaf_s,
        int32_t tid,
        int64_t& nodes_visited,
        int64_t& pruned_beta,
        int64_t& pruned_lock,
        int64_t& exact_lock,
        int64_t& leaves_eval
    ) {
        nodes_visited += 1;
        if ((nodes_visited & 2047LL) == 0LL) {
            if (timed_out.load(std::memory_order_relaxed)) return;
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                timed_out.store(true, std::memory_order_relaxed);
                return;
            }
            if (tid == 0 && stop_path != nullptr && (nodes_visited & 65535LL) == 0LL) {
                if (stop_file_exists(stop_path)) {
                    timed_out.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }

        int64_t cur_best = 0;
        int chk = check_bounds(depth, s, cur_abs, orbit_idx, prefix_mask, cur_best);
        if (chk == 1) { pruned_beta += 1; return; }
        if (chk == 2) { pruned_lock += 1; return; }
        if (chk == 3) { exact_lock += 1; return; }

        const int32_t k_rem = k_free - depth;
        if (k_rem <= k_leaf) {
            eval_gray_leaf(depth, s, orbit_idx, prefix_mask, leaf_s, leaves_eval);
            return;
        }

        int32_t* s_pos = arena + (size_t)depth * (size_t)(2 * m2_pad);
        int32_t* s_neg = s_pos + (size_t)m2_pad;
        const int32_t* row = rows + (size_t)depth * (size_t)m2_pad;
        int32_t abs_pos = add_and_sum_abs_avx512(s, row, s_pos, nvec);
        int32_t abs_neg = sub_and_sum_abs_avx512(s, row, s_neg, nvec);

        const int64_t next_tb = tail_beta[depth + 1];
        cur_best = global_best.load(std::memory_order_relaxed);
        const bool ok_pos = ((int64_t)abs_pos + next_tb > cur_best);
        const bool ok_neg = ((int64_t)abs_neg + next_tb > cur_best);

        if (!ok_pos) pruned_beta += 1;
        if (!ok_neg) pruned_beta += 1;

        if (ok_pos && ok_neg) {
            if (abs_pos >= abs_neg) {
                dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                    nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                if (timed_out.load(std::memory_order_relaxed)) return;
                if ((int64_t)abs_neg + next_tb > global_best.load(std::memory_order_relaxed)) {
                    dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                        nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                } else {
                    pruned_beta += 1;
                }
            } else {
                dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                    nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                if (timed_out.load(std::memory_order_relaxed)) return;
                if ((int64_t)abs_pos + next_tb > global_best.load(std::memory_order_relaxed)) {
                    dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                        nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                } else {
                    pruned_beta += 1;
                }
            }
        } else if (ok_pos) {
            dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
        } else if (ok_neg) {
            dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
        }
    }
};

// ===========================================================================
// int16 Register-Pinned AVX-512 BnB Context (m2_pad16 <= 512, 32 cols / ZMM)
// ===========================================================================

struct BnBTask16 {
    int32_t orbit_idx;
    int32_t depth;
    Mask128 mask;
    int32_t cur_abs;
    alignas(64) int16_t s[MAX_M2_PAD_I16];
};

struct BnBContext16 {
    int32_t k_free = 0;
    int32_t m2 = 0;
    int32_t m2_pad16 = 0;
    int32_t nvec16 = 0;
    int32_t k_leaf = 9;

    int16_t* rows = nullptr;
    int16_t* delta_rows = nullptr;
    int16_t* rem_abs = nullptr;
    int16_t* suffix_sum = nullptr;
    const int64_t* tail_beta = nullptr;

    std::atomic<int64_t> global_best{0};
    std::mutex best_mtx;
    int32_t best_orbit = -1;
    Mask128 best_mask{};

    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline;
    const char* stop_path = nullptr;
    bool stop_on_exceed = false;
    std::atomic<bool> timed_out{false};
    std::atomic<bool> exceeded_early{false};

    inline void update_best(int64_t val, int32_t orbit_idx, Mask128 mask) {
        if (val <= global_best.load(std::memory_order_relaxed)) return;
        std::lock_guard<std::mutex> lk(best_mtx);
        if (val > global_best.load(std::memory_order_relaxed)) {
            global_best.store(val, std::memory_order_relaxed);
            best_orbit = orbit_idx;
            best_mask = mask;
            if (stop_on_exceed) {
                exceeded_early.store(true, std::memory_order_relaxed);
            }
        }
    }

    inline int check_bounds(
        int32_t depth,
        const int16_t* s,
        int32_t cur_abs,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int64_t& cur_best_cache
    ) {
        cur_best_cache = global_best.load(std::memory_order_relaxed);
        if ((int64_t)cur_abs + tail_beta[depth] <= cur_best_cache) {
            return 1;
        }
        const int16_t* ra = rem_abs + (size_t)depth * (size_t)m2_pad16;
        const __m512i zero = _mm512_setzero_si512();
        const __m512i ones = _mm512_set1_epi16(1);

        __mmask32 pos_m[MAX_NVEC16];
        __mmask32 neg_m[MAX_NVEC16];
        __m512i rem_unlk_acc = _mm512_setzero_si512();
        uint32_t any_locked = 0;

        for (int32_t v = 0; v < nvec16; ++v) {
            __m512i sv = _mm512_load_si512((const void*)(s + (v << 5)));
            __m512i av = _mm512_abs_epi16(sv);
            __m512i rv = _mm512_load_si512((const void*)(ra + (v << 5)));
            __mmask32 lock_m = _mm512_cmpge_epi16_mask(av, rv);
            __mmask32 unlk_m = (__mmask32)(~lock_m);
            __m512i urv = _mm512_maskz_mov_epi16(unlk_m, rv);
            rem_unlk_acc = _mm512_add_epi32(rem_unlk_acc, _mm512_madd_epi16(urv, ones));
            pos_m[v] = (__mmask32)(lock_m & _mm512_cmpgt_epi16_mask(sv, zero));
            neg_m[v] = (__mmask32)(lock_m & _mm512_cmplt_epi16_mask(sv, zero));
            any_locked |= (uint32_t)(pos_m[v] | neg_m[v]);
        }
        int64_t rem_unlocked = (int64_t)_mm512_reduce_add_epi32(rem_unlk_acc);

        if (rem_unlocked == 0) {
            int64_t sum_abs_c = 0;
            Mask128 full_mask = prefix_mask;
            for (int32_t r = depth; r < k_free; ++r) {
                const int16_t* mr = rows + (size_t)r * (size_t)m2_pad16;
                __m512i p_acc = _mm512_setzero_si512();
                __m512i n_acc = _mm512_setzero_si512();
                for (int32_t v = 0; v < nvec16; ++v) {
                    __m512i mv = _mm512_load_si512((const void*)(mr + (v << 5)));
                    p_acc = _mm512_add_epi32(p_acc, _mm512_madd_epi16(_mm512_maskz_mov_epi16(pos_m[v], mv), ones));
                    n_acc = _mm512_add_epi32(n_acc, _mm512_madd_epi16(_mm512_maskz_mov_epi16(neg_m[v], mv), ones));
                }
                int64_t cr = (int64_t)_mm512_reduce_add_epi32(_mm512_sub_epi32(p_acc, n_acc));
                if (cr >= 0) {
                    sum_abs_c += cr;
                } else {
                    sum_abs_c -= cr;
                    full_mask = full_mask.with_bit(r);
                }
            }
            int64_t exact_val = (int64_t)cur_abs + sum_abs_c;
            if (exact_val > cur_best_cache) {
                update_best(exact_val, orbit_idx, full_mask);
                cur_best_cache = global_best.load(std::memory_order_relaxed);
            }
            return 3;
        }

        if (any_locked == 0 || (int64_t)cur_abs + rem_unlocked > cur_best_cache) {
            return 0;
        }

        int64_t ub_lock = (int64_t)cur_abs + rem_unlocked;
        for (int32_t r = depth; r < k_free; ++r) {
            const int16_t* mr = rows + (size_t)r * (size_t)m2_pad16;
            __m512i p_acc = _mm512_setzero_si512();
            __m512i n_acc = _mm512_setzero_si512();
            for (int32_t v = 0; v < nvec16; ++v) {
                __m512i mv = _mm512_load_si512((const void*)(mr + (v << 5)));
                p_acc = _mm512_add_epi32(p_acc, _mm512_madd_epi16(_mm512_maskz_mov_epi16(pos_m[v], mv), ones));
                n_acc = _mm512_add_epi32(n_acc, _mm512_madd_epi16(_mm512_maskz_mov_epi16(neg_m[v], mv), ones));
            }
            int64_t cr = (int64_t)_mm512_reduce_add_epi32(_mm512_sub_epi32(p_acc, n_acc));
            ub_lock += (cr >= 0 ? cr : -cr);
            if (ub_lock > cur_best_cache) {
                return 0;
            }
        }
        return 2;
    }

    template <int32_t NV>
    inline void eval_gray_leaf_pinned(
        int32_t depth,
        const int16_t* s_prefix,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int64_t& leaves_eval
    ) {
        const int32_t k_rem = k_free - depth;
        const __m512i ones = _mm512_set1_epi16(1);
        const int16_t* ssum = suffix_sum + (size_t)depth * (size_t)m2_pad16;

        __m512i reg[NV];
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        for (int32_t v = 0; v < NV; ++v) {
            __m512i sv = _mm512_load_si512((const void*)(s_prefix + (v << 5)));
            __m512i ss = _mm512_load_si512((const void*)(ssum + (v << 5)));
            reg[v] = _mm512_add_epi16(sv, ss);
            __m512i p = _mm512_madd_epi16(_mm512_abs_epi16(reg[v]), ones);
            if (v & 1) acc1 = _mm512_add_epi32(acc1, p);
            else acc0 = _mm512_add_epi32(acc0, p);
        }
        int64_t local_best = global_best.load(std::memory_order_relaxed);
        int64_t v0 = (int64_t)_mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
        if (v0 > local_best) {
            update_best(v0, orbit_idx, prefix_mask);
            local_best = global_best.load(std::memory_order_relaxed);
        }

        const uint64_t steps = 1ULL << k_rem;
        leaves_eval += (int64_t)steps;
        uint64_t cur_gray = 0ULL;
        const int16_t* base_delta = delta_rows + (size_t)depth * (size_t)m2_pad16;

        for (uint64_t step = 1ULL; step < steps; ++step) {
            unsigned long bit_ul = 0;
            _BitScanForward64(&bit_ul, step);
            const int32_t bit = (int32_t)bit_ul;
            const uint64_t bit_flag = 1ULL << bit;
            const bool becoming_neg = ((cur_gray & bit_flag) == 0ULL);
            cur_gray ^= bit_flag;

            const int16_t* dr = base_delta + (size_t)bit * (size_t)m2_pad16;
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            if (becoming_neg) {
                for (int32_t v = 0; v < NV; ++v) {
                    __m512i dv = _mm512_load_si512((const void*)(dr + (v << 5)));
                    reg[v] = _mm512_sub_epi16(reg[v], dv);
                    __m512i p = _mm512_madd_epi16(_mm512_abs_epi16(reg[v]), ones);
                    if (v & 1) a1 = _mm512_add_epi32(a1, p);
                    else a0 = _mm512_add_epi32(a0, p);
                }
            } else {
                for (int32_t v = 0; v < NV; ++v) {
                    __m512i dv = _mm512_load_si512((const void*)(dr + (v << 5)));
                    reg[v] = _mm512_add_epi16(reg[v], dv);
                    __m512i p = _mm512_madd_epi16(_mm512_abs_epi16(reg[v]), ones);
                    if (v & 1) a1 = _mm512_add_epi32(a1, p);
                    else a0 = _mm512_add_epi32(a0, p);
                }
            }
            int64_t val = (int64_t)_mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
            if (val > local_best) {
                update_best(val, orbit_idx, prefix_mask.or_shifted(cur_gray, depth));
                local_best = global_best.load(std::memory_order_relaxed);
                if (stop_on_exceed && exceeded_early.load(std::memory_order_relaxed)) return;
            }
        }
    }

    inline void eval_gray_leaf(
        int32_t depth,
        const int16_t* s_prefix,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int16_t* leaf_s,
        int64_t& leaves_eval
    ) {
        const int32_t k_rem = k_free - depth;
        if (k_rem == 0) {
            int64_t v0 = (int64_t)sum_abs_i16_avx512(s_prefix, nvec16);
            leaves_eval += 1;
            if (v0 > global_best.load(std::memory_order_relaxed)) {
                update_best(v0, orbit_idx, prefix_mask);
            }
            return;
        }
        switch (nvec16) {
            case 1:  eval_gray_leaf_pinned<1>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 2:  eval_gray_leaf_pinned<2>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 4:  eval_gray_leaf_pinned<4>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 6:  eval_gray_leaf_pinned<6>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 8:  eval_gray_leaf_pinned<8>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 10: eval_gray_leaf_pinned<10>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 12: eval_gray_leaf_pinned<12>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            case 16: eval_gray_leaf_pinned<16>(depth, s_prefix, orbit_idx, prefix_mask, leaves_eval); return;
            default: break;
        }
        const __m512i ones = _mm512_set1_epi16(1);
        const int16_t* ssum = suffix_sum + (size_t)depth * (size_t)m2_pad16;
        __m512i acc0 = _mm512_setzero_si512();
        for (int32_t v = 0; v < nvec16; ++v) {
            __m512i sv = _mm512_load_si512((const void*)(s_prefix + (v << 5)));
            __m512i ss = _mm512_load_si512((const void*)(ssum + (v << 5)));
            __m512i cur = _mm512_add_epi16(sv, ss);
            _mm512_store_si512((void*)(leaf_s + (v << 5)), cur);
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_abs_epi16(cur), ones));
        }
        int64_t local_best = global_best.load(std::memory_order_relaxed);
        int64_t v0 = (int64_t)_mm512_reduce_add_epi32(acc0);
        if (v0 > local_best) {
            update_best(v0, orbit_idx, prefix_mask);
            local_best = global_best.load(std::memory_order_relaxed);
        }
        const uint64_t steps = 1ULL << k_rem;
        leaves_eval += (int64_t)steps;
        uint64_t cur_gray = 0ULL;
        const int16_t* base_delta = delta_rows + (size_t)depth * (size_t)m2_pad16;
        for (uint64_t step = 1ULL; step < steps; ++step) {
            unsigned long bit_ul = 0;
            _BitScanForward64(&bit_ul, step);
            const int32_t bit = (int32_t)bit_ul;
            const uint64_t bit_flag = 1ULL << bit;
            const bool becoming_neg = ((cur_gray & bit_flag) == 0ULL);
            cur_gray ^= bit_flag;
            const int16_t* dr = base_delta + (size_t)bit * (size_t)m2_pad16;
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            for (int32_t v = 0; v < nvec16; ++v) {
                __m512i sv = _mm512_load_si512((const void*)(leaf_s + (v << 5)));
                __m512i dv = _mm512_load_si512((const void*)(dr + (v << 5)));
                sv = becoming_neg ? _mm512_sub_epi16(sv, dv) : _mm512_add_epi16(sv, dv);
                _mm512_store_si512((void*)(leaf_s + (v << 5)), sv);
                __m512i p = _mm512_madd_epi16(_mm512_abs_epi16(sv), ones);
                if (v & 1) a1 = _mm512_add_epi32(a1, p);
                else a0 = _mm512_add_epi32(a0, p);
            }
            int64_t val = (int64_t)_mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
            if (val > local_best) {
                update_best(val, orbit_idx, prefix_mask.or_shifted(cur_gray, depth));
                local_best = global_best.load(std::memory_order_relaxed);
                if (stop_on_exceed && exceeded_early.load(std::memory_order_relaxed)) return;
            }
        }
    }

    void dfs(
        int32_t depth,
        const int16_t* s,
        int32_t cur_abs,
        int32_t orbit_idx,
        Mask128 prefix_mask,
        int16_t* arena,
        int16_t* leaf_s,
        int32_t tid,
        int64_t& nodes_visited,
        int64_t& pruned_beta,
        int64_t& pruned_lock,
        int64_t& exact_lock,
        int64_t& leaves_eval
    ) {
        nodes_visited += 1;
        if ((nodes_visited & 2047LL) == 0LL) {
            if (timed_out.load(std::memory_order_relaxed) || exceeded_early.load(std::memory_order_relaxed)) return;
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                timed_out.store(true, std::memory_order_relaxed);
                return;
            }
            if (tid == 0 && stop_path != nullptr && (nodes_visited & 65535LL) == 0LL) {
                if (stop_file_exists(stop_path)) {
                    timed_out.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }

        int64_t cur_best = 0;
        int chk = check_bounds(depth, s, cur_abs, orbit_idx, prefix_mask, cur_best);
        if (chk == 1) { pruned_beta += 1; return; }
        if (chk == 2) { pruned_lock += 1; return; }
        if (chk == 3) { exact_lock += 1; return; }

        const int32_t k_rem = k_free - depth;
        if (k_rem <= k_leaf) {
            eval_gray_leaf(depth, s, orbit_idx, prefix_mask, leaf_s, leaves_eval);
            return;
        }

        int16_t* s_pos = arena + (size_t)depth * (size_t)(2 * m2_pad16);
        int16_t* s_neg = s_pos + (size_t)m2_pad16;
        const int16_t* row = rows + (size_t)depth * (size_t)m2_pad16;
        int32_t abs_pos = add_and_sum_abs_i16_avx512(s, row, s_pos, nvec16);
        int32_t abs_neg = sub_and_sum_abs_i16_avx512(s, row, s_neg, nvec16);

        const int64_t next_tb = tail_beta[depth + 1];
        cur_best = global_best.load(std::memory_order_relaxed);
        const bool ok_pos = ((int64_t)abs_pos + next_tb > cur_best);
        const bool ok_neg = ((int64_t)abs_neg + next_tb > cur_best);

        if (!ok_pos) pruned_beta += 1;
        if (!ok_neg) pruned_beta += 1;

        if (ok_pos && ok_neg) {
            if (abs_pos >= abs_neg) {
                dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                    nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                if (timed_out.load(std::memory_order_relaxed) || exceeded_early.load(std::memory_order_relaxed)) return;
                if ((int64_t)abs_neg + next_tb > global_best.load(std::memory_order_relaxed)) {
                    dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                        nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                } else {
                    pruned_beta += 1;
                }
            } else {
                dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                    nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                if (timed_out.load(std::memory_order_relaxed) || exceeded_early.load(std::memory_order_relaxed)) return;
                if ((int64_t)abs_pos + next_tb > global_best.load(std::memory_order_relaxed)) {
                    dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                        nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
                } else {
                    pruned_beta += 1;
                }
            }
        } else if (ok_pos) {
            dfs(depth + 1, s_pos, abs_pos, orbit_idx, prefix_mask, arena, leaf_s, tid,
                nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
        } else if (ok_neg) {
            dfs(depth + 1, s_neg, abs_neg, orbit_idx, prefix_mask.with_bit(depth), arena, leaf_s, tid,
                nodes_visited, pruned_beta, pruned_lock, exact_lock, leaves_eval);
        }
    }
};

// ===========================================================================
// Fast float32 AVX-512 helpers for LMO (m2 <= 2048)
// ===========================================================================

static inline uint64_t xorshift64star(uint64_t& x) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
}

static inline float sum_abs_ps_avx512(const float* s, int32_t nvec) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    int32_t v = 0;
    for (; v + 1 < nvec; v += 2) {
        __m512 x0 = _mm512_load_ps(s + (v << 4));
        __m512 x1 = _mm512_load_ps(s + ((v + 1) << 4));
        a0 = _mm512_add_ps(a0, _mm512_andnot_ps(sign_mask, x0));
        a1 = _mm512_add_ps(a1, _mm512_andnot_ps(sign_mask, x1));
    }
    if (v < nvec) {
        __m512 x0 = _mm512_load_ps(s + (v << 4));
        a0 = _mm512_add_ps(a0, _mm512_andnot_ps(sign_mask, x0));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

static inline float flip_eval_ps_avx512(const float* s, const float* row2, float coef, int32_t nvec) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 cv = _mm512_set1_ps(coef);
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    int32_t v = 0;
    for (; v + 1 < nvec; v += 2) {
        __m512 x0 = _mm512_fmadd_ps(cv, _mm512_load_ps(row2 + (v << 4)), _mm512_load_ps(s + (v << 4)));
        __m512 x1 = _mm512_fmadd_ps(cv, _mm512_load_ps(row2 + ((v + 1) << 4)), _mm512_load_ps(s + ((v + 1) << 4)));
        a0 = _mm512_add_ps(a0, _mm512_andnot_ps(sign_mask, x0));
        a1 = _mm512_add_ps(a1, _mm512_andnot_ps(sign_mask, x1));
    }
    if (v < nvec) {
        __m512 x0 = _mm512_fmadd_ps(cv, _mm512_load_ps(row2 + (v << 4)), _mm512_load_ps(s + (v << 4)));
        a0 = _mm512_add_ps(a0, _mm512_andnot_ps(sign_mask, x0));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

static inline void vec_add_ps_avx512(float* dst, const float* src, int32_t nvec) {
    for (int32_t v = 0; v < nvec; ++v) {
        __m512 d = _mm512_load_ps(dst + (v << 4));
        __m512 r = _mm512_load_ps(src + (v << 4));
        _mm512_store_ps(dst + (v << 4), _mm512_add_ps(d, r));
    }
}

static inline void vec_sub_ps_avx512(float* dst, const float* src, int32_t nvec) {
    for (int32_t v = 0; v < nvec; ++v) {
        __m512 d = _mm512_load_ps(dst + (v << 4));
        __m512 r = _mm512_load_ps(src + (v << 4));
        _mm512_store_ps(dst + (v << 4), _mm512_sub_ps(d, r));
    }
}

static inline void vec_fmadd_store_ps_avx512(
    const float* s, const float* row2, float coef, float* out, int32_t nvec
) {
    const __m512 cv = _mm512_set1_ps(coef);
    for (int32_t v = 0; v < nvec; ++v) {
        __m512 sv = _mm512_load_ps(s + (v << 4));
        __m512 rv = _mm512_load_ps(row2 + (v << 4));
        _mm512_store_ps(out + (v << 4), _mm512_fmadd_ps(cv, rv, sv));
    }
}

struct SpinCand {
    float score = 0.0f;
    std::vector<int8_t> x;
};

struct ExactCand {
    double score = 0.0;
    std::vector<int8_t> x;
    std::vector<int8_t> y;
};

} // namespace

// ===========================================================================
// 1. Standalone AVX-512 Gray-Code Exhaustive Kernel (m2_pad <= 2048, k_free <= 30)
// ===========================================================================
extern "C" __declspec(dllexport)
int64_t exact_beta_gray_batch(
    const int32_t* M_pad,
    int32_t m1,
    int32_t m2_pad,
    const int32_t* init_s,
    const int32_t* free_rows,
    int32_t k_free,
    int32_t n_threads,
    uint64_t* best_gray_out
) {
    if (k_free < 0 || k_free > 30 || m1 <= 0 || m2_pad <= 0 || m2_pad > MAX_M2_PAD || (m2_pad & 15) != 0) {
        return -1;
    }
    n_threads = clamp_threads(n_threads);
    const int32_t nvec = m2_pad >> 4;

    std::vector<int64_t> free_sum((size_t)m2_pad, 0);
    std::vector<int64_t> free_l1((size_t)m2_pad, 0);
    int64_t max_abs_entry = 0;
    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t row_idx = free_rows[r];
        if (row_idx < 0 || row_idx >= m1) return -3;
        const int32_t* src = M_pad + (size_t)row_idx * (size_t)m2_pad;
        for (int32_t j = 0; j < m2_pad; ++j) {
            int64_t v = (int64_t)src[j];
            int64_t av = std::llabs(v);
            if (av > max_abs_entry) max_abs_entry = av;
            free_sum[(size_t)j] += v;
            free_l1[(size_t)j] += av;
        }
    }
    int64_t max_col_l1 = 0;
    int64_t total_l1 = 0;
    for (int32_t j = 0; j < m2_pad; ++j) {
        int64_t pref_j = (int64_t)init_s[j] - free_sum[(size_t)j];
        int64_t col_b = std::llabs(pref_j) + free_l1[(size_t)j];
        if (col_b > max_col_l1) max_col_l1 = col_b;
        total_l1 += col_b;
    }
    if (max_col_l1 >= (1LL << 30) || total_l1 >= (1LL << 30) || max_abs_entry >= (1LL << 29)) {
        return -2;
    }

    if (k_free == 0) {
        alignas(64) int32_t s[MAX_M2_PAD];
        std::memcpy(s, init_s, sizeof(int32_t) * (size_t)m2_pad);
        if (best_gray_out) *best_gray_out = 0ULL;
        return (int64_t)sum_abs_avx512(s, nvec);
    }

    std::vector<int32_t> delta_buf;
    int32_t* delta_rows = alloc_aligned64((size_t)k_free * (size_t)m2_pad, delta_buf);
    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t row_idx = free_rows[r];
        const int32_t* src = M_pad + (size_t)row_idx * (size_t)m2_pad;
        int32_t* dst = delta_rows + (size_t)r * (size_t)m2_pad;
        for (int32_t j = 0; j < m2_pad; ++j) dst[j] = src[j] * 2;
    }

    int32_t p_split = 0;
    if (n_threads > 1 && k_free >= 12) p_split = std::min(k_free - 10, 8);
    const uint64_t n_chunks = 1ULL << p_split;
    const int32_t k_inner = k_free - p_split;
    const uint64_t inner_steps = 1ULL << k_inner;
    const int32_t used_threads = (n_chunks == 1) ? 1 : std::min<int32_t>(n_threads, (int32_t)n_chunks);

    std::vector<int64_t> t_best_val((size_t)used_threads, -1);
    std::vector<uint64_t> t_best_mask((size_t)used_threads, 0ULL);

    auto worker = [&](int32_t tid) {
        int64_t local_best = -1;
        uint64_t local_best_mask = 0ULL;
        std::vector<int32_t> s_buf;
        int32_t* s = alloc_aligned64((size_t)m2_pad, s_buf);

        for (uint64_t chunk = (uint64_t)tid; chunk < n_chunks; chunk += (uint64_t)used_threads) {
            std::memcpy(s, init_s, sizeof(int32_t) * (size_t)m2_pad);
            uint64_t high_mask = chunk << k_inner;
            for (int32_t b = 0; b < p_split; ++b) {
                if ((chunk >> b) & 1ULL) {
                    const int32_t* dr = delta_rows + (size_t)(k_inner + b) * (size_t)m2_pad;
                    for (int32_t v = 0; v < nvec; ++v) {
                        __m512i sv = _mm512_load_si512((const void*)(s + (v << 4)));
                        __m512i dv = _mm512_load_si512((const void*)(dr + (v << 4)));
                        _mm512_store_si512((void*)(s + (v << 4)), _mm512_sub_epi32(sv, dv));
                    }
                }
            }
            int64_t v0 = (int64_t)sum_abs_avx512(s, nvec);
            if (v0 > local_best) { local_best = v0; local_best_mask = high_mask; }

            uint64_t cur_gray = 0ULL;
            for (uint64_t step = 1ULL; step < inner_steps; ++step) {
                unsigned long bit_ul = 0;
                _BitScanForward64(&bit_ul, step);
                const int32_t bit = (int32_t)bit_ul;
                const uint64_t bit_flag = 1ULL << bit;
                const bool becoming_neg = ((cur_gray & bit_flag) == 0ULL);
                cur_gray ^= bit_flag;
                const int32_t* dr = delta_rows + (size_t)bit * (size_t)m2_pad;
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                int32_t v = 0;
                if (becoming_neg) {
                    for (; v + 1 < nvec; v += 2) {
                        __m512i sv0 = _mm512_sub_epi32(_mm512_load_si512((const void*)(s + (v << 4))), _mm512_load_si512((const void*)(dr + (v << 4))));
                        _mm512_store_si512((void*)(s + (v << 4)), sv0);
                        a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                        __m512i sv1 = _mm512_sub_epi32(_mm512_load_si512((const void*)(s + ((v + 1) << 4))), _mm512_load_si512((const void*)(dr + ((v + 1) << 4))));
                        _mm512_store_si512((void*)(s + ((v + 1) << 4)), sv1);
                        a1 = _mm512_add_epi32(a1, _mm512_abs_epi32(sv1));
                    }
                    if (v < nvec) {
                        __m512i sv0 = _mm512_sub_epi32(_mm512_load_si512((const void*)(s + (v << 4))), _mm512_load_si512((const void*)(dr + (v << 4))));
                        _mm512_store_si512((void*)(s + (v << 4)), sv0);
                        a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                    }
                } else {
                    for (; v + 1 < nvec; v += 2) {
                        __m512i sv0 = _mm512_add_epi32(_mm512_load_si512((const void*)(s + (v << 4))), _mm512_load_si512((const void*)(dr + (v << 4))));
                        _mm512_store_si512((void*)(s + (v << 4)), sv0);
                        a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                        __m512i sv1 = _mm512_add_epi32(_mm512_load_si512((const void*)(s + ((v + 1) << 4))), _mm512_load_si512((const void*)(dr + ((v + 1) << 4))));
                        _mm512_store_si512((void*)(s + ((v + 1) << 4)), sv1);
                        a1 = _mm512_add_epi32(a1, _mm512_abs_epi32(sv1));
                    }
                    if (v < nvec) {
                        __m512i sv0 = _mm512_add_epi32(_mm512_load_si512((const void*)(s + (v << 4))), _mm512_load_si512((const void*)(dr + (v << 4))));
                        _mm512_store_si512((void*)(s + (v << 4)), sv0);
                        a0 = _mm512_add_epi32(a0, _mm512_abs_epi32(sv0));
                    }
                }
                int64_t val = (int64_t)_mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
                if (val > local_best) {
                    local_best = val;
                    local_best_mask = high_mask | cur_gray;
                }
            }
        }
        t_best_val[(size_t)tid] = local_best;
        t_best_mask[(size_t)tid] = local_best_mask;
    };

    if (used_threads == 1) worker(0);
    else {
        std::vector<std::thread> threads;
        threads.reserve((size_t)used_threads);
        for (int32_t t = 0; t < used_threads; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    int64_t best_val = -1;
    uint64_t best_mask = 0ULL;
    for (int32_t t = 0; t < used_threads; ++t) {
        if (t_best_val[(size_t)t] > best_val) {
            best_val = t_best_val[(size_t)t];
            best_mask = t_best_mask[(size_t)t];
        }
    }
    if (best_gray_out) *best_gray_out = best_mask;
    return best_val;
}

// ===========================================================================
// 2. Rectangular AVX-512 Exact Branch-and-Bound int32 (m2_pad <= 2048, k_free <= 120)
// ===========================================================================
extern "C" __declspec(dllexport)
int64_t exact_beta_bnb_rect(
    const int32_t* M_free_pad,
    int32_t k_free,
    int32_t m2,
    int32_t m2_pad,
    const int32_t* orbit_init_s,
    int32_t n_orbits,
    const int64_t* tail_beta,
    int64_t init_best,
    int32_t k_leaf,
    int32_t p_split,
    int32_t n_threads,
    double timeout_sec,
    int32_t pure_triangle_mode,
    const char* stop_file_path,
    int32_t* best_orbit_out,
    uint64_t* best_free_mask128_out,
    int64_t* stats_out
) {
    if (k_free < 0 || k_free > 120 || m2 <= 0 || m2 > m2_pad || m2_pad > MAX_M2_PAD ||
        (m2_pad & 15) != 0 || n_orbits <= 0) {
        return -1;
    }
    if (pure_triangle_mode == 0 && tail_beta == nullptr) return -1;
    if (k_leaf < 0) k_leaf = 0;
    if (k_leaf > 20) k_leaf = 20;
    if (p_split < 0) p_split = 0;
    if (p_split > 8) p_split = 8;
    if (p_split > k_free) p_split = k_free;
    n_threads = clamp_threads(n_threads);

    std::vector<int64_t> free_col_l1((size_t)m2, 0);
    int64_t total_free_l1 = 0;
    int64_t max_abs_entry = 0;
    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t* src = M_free_pad + (size_t)r * (size_t)m2_pad;
        for (int32_t j = 0; j < m2; ++j) {
            int64_t av = std::llabs((int64_t)src[j]);
            if (av > max_abs_entry) max_abs_entry = av;
            free_col_l1[(size_t)j] += av;
            total_free_l1 += av;
        }
    }
    std::vector<int64_t> pref_col_max((size_t)m2, 0);
    int64_t max_orbit_l1 = 0;
    for (int32_t o = 0; o < n_orbits; ++o) {
        const int32_t* os = orbit_init_s + (size_t)o * (size_t)m2_pad;
        int64_t ol1 = 0;
        for (int32_t j = 0; j < m2; ++j) {
            int64_t av = std::llabs((int64_t)os[j]);
            if (av > pref_col_max[(size_t)j]) pref_col_max[(size_t)j] = av;
            ol1 += av;
        }
        if (ol1 > max_orbit_l1) max_orbit_l1 = ol1;
    }
    int64_t max_col_l1 = 0;
    for (int32_t j = 0; j < m2; ++j) {
        int64_t cb = pref_col_max[(size_t)j] + free_col_l1[(size_t)j];
        if (cb > max_col_l1) max_col_l1 = cb;
    }
    if (max_col_l1 >= (1LL << 30) || (max_orbit_l1 + total_free_l1) >= (1LL << 30) ||
        max_abs_entry >= (1LL << 29)) {
        return -2;
    }

    std::vector<int32_t> rows_buf, delta_buf, rem_buf, ssum_buf;
    int32_t* rows = alloc_aligned64((size_t)std::max(1, k_free) * (size_t)m2_pad, rows_buf);
    int32_t* delta_rows = alloc_aligned64((size_t)std::max(1, k_free) * (size_t)m2_pad, delta_buf);
    int32_t* rem_abs = alloc_aligned64((size_t)(k_free + 1) * (size_t)m2_pad, rem_buf);
    int32_t* suffix_sum = alloc_aligned64((size_t)(k_free + 1) * (size_t)m2_pad, ssum_buf);

    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t* src = M_free_pad + (size_t)r * (size_t)m2_pad;
        int32_t* dst = rows + (size_t)r * (size_t)m2_pad;
        int32_t* d2 = delta_rows + (size_t)r * (size_t)m2_pad;
        for (int32_t j = 0; j < m2; ++j) { dst[j] = src[j]; d2[j] = src[j] * 2; }
        for (int32_t j = m2; j < m2_pad; ++j) { dst[j] = 0; d2[j] = 0; }
    }
    for (int32_t j = 0; j < m2_pad; ++j) {
        rem_abs[(size_t)k_free * (size_t)m2_pad + (size_t)j] = 0;
        suffix_sum[(size_t)k_free * (size_t)m2_pad + (size_t)j] = 0;
    }
    for (int32_t d = k_free - 1; d >= 0; --d) {
        const int32_t* mr = rows + (size_t)d * (size_t)m2_pad;
        const int32_t* ra_next = rem_abs + (size_t)(d + 1) * (size_t)m2_pad;
        const int32_t* ss_next = suffix_sum + (size_t)(d + 1) * (size_t)m2_pad;
        int32_t* ra_cur = rem_abs + (size_t)d * (size_t)m2_pad;
        int32_t* ss_cur = suffix_sum + (size_t)d * (size_t)m2_pad;
        for (int32_t j = 0; j < m2; ++j) {
            ra_cur[j] = ra_next[j] + std::abs(mr[j]);
            ss_cur[j] = ss_next[j] + mr[j];
        }
    }

    std::vector<int64_t> tri_tb;
    const int64_t* active_tb = tail_beta;
    if (pure_triangle_mode != 0) {
        tri_tb.assign((size_t)(k_free + 1), 0);
        for (int32_t d = 0; d <= k_free; ++d) {
            int64_t s_l1 = 0;
            const int32_t* ra = rem_abs + (size_t)d * (size_t)m2_pad;
            for (int32_t j = 0; j < m2; ++j) s_l1 += (int64_t)ra[j];
            tri_tb[(size_t)d] = s_l1;
        }
        active_tb = tri_tb.data();
    }

    BnBContext ctx;
    ctx.k_free = k_free;
    ctx.m2 = m2;
    ctx.m2_pad = m2_pad;
    ctx.nvec = m2_pad >> 4;
    ctx.k_leaf = k_leaf;
    ctx.rows = rows;
    ctx.delta_rows = delta_rows;
    ctx.rem_abs = rem_abs;
    ctx.suffix_sum = suffix_sum;
    ctx.tail_beta = active_tb;
    ctx.stop_path = (stop_file_path && stop_file_path[0] != '\0') ? stop_file_path : nullptr;
    ctx.global_best.store(init_best, std::memory_order_relaxed);
    if (timeout_sec > 0.0) {
        ctx.has_deadline = true;
        ctx.deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double>(timeout_sec)
                       );
    }

    const int32_t target_split = std::min(p_split, std::max(0, k_free - k_leaf));
    std::vector<BnBTask> tasks;
    tasks.reserve(std::min<size_t>((size_t)n_orbits << target_split, (size_t)16384));

    int64_t prep_nodes = 0, prep_pbeta = 0, prep_plock = 0, prep_elock = 0, prep_leaves = 0;
    std::vector<int32_t> prep_arena_buf;
    int32_t* prep_arena = alloc_aligned64((size_t)(target_split + 2) * (size_t)(2 * m2_pad), prep_arena_buf);

    auto expand_tasks = [&](auto&& self, int32_t depth, const int32_t* s, int32_t cur_abs,
                            int32_t orbit_idx, Mask128 mask) -> void {
        prep_nodes += 1;
        int64_t cb = 0;
        int chk = ctx.check_bounds(depth, s, cur_abs, orbit_idx, mask, cb);
        if (chk == 1) { prep_pbeta += 1; return; }
        if (chk == 2) { prep_plock += 1; return; }
        if (chk == 3) { prep_elock += 1; return; }

        if (depth >= target_split || (k_free - depth) <= k_leaf) {
            BnBTask t;
            t.orbit_idx = orbit_idx;
            t.depth = depth;
            t.mask = mask;
            t.cur_abs = cur_abs;
            std::memcpy(t.s, s, sizeof(int32_t) * (size_t)m2_pad);
            tasks.push_back(t);
            return;
        }
        int32_t* s_pos = prep_arena + (size_t)depth * (size_t)(2 * m2_pad);
        int32_t* s_neg = s_pos + (size_t)m2_pad;
        const int32_t* row = rows + (size_t)depth * (size_t)m2_pad;
        int32_t abs_pos = add_and_sum_abs_avx512(s, row, s_pos, ctx.nvec);
        int32_t abs_neg = sub_and_sum_abs_avx512(s, row, s_neg, ctx.nvec);
        if (abs_pos >= abs_neg) {
            self(self, depth + 1, s_pos, abs_pos, orbit_idx, mask);
            self(self, depth + 1, s_neg, abs_neg, orbit_idx, mask.with_bit(depth));
        } else {
            self(self, depth + 1, s_neg, abs_neg, orbit_idx, mask.with_bit(depth));
            self(self, depth + 1, s_pos, abs_pos, orbit_idx, mask);
        }
    };

    std::vector<int32_t> s0_buf;
    int32_t* s0 = alloc_aligned64((size_t)m2_pad, s0_buf);
    for (int32_t o = 0; o < n_orbits; ++o) {
        const int32_t* src = orbit_init_s + (size_t)o * (size_t)m2_pad;
        for (int32_t j = 0; j < m2; ++j) s0[j] = src[j];
        for (int32_t j = m2; j < m2_pad; ++j) s0[j] = 0;
        int32_t a0 = sum_abs_avx512(s0, ctx.nvec);
        expand_tasks(expand_tasks, 0, s0, a0, o, Mask128{});
    }

    std::sort(tasks.begin(), tasks.end(), [](const BnBTask& a, const BnBTask& b) {
        return a.cur_abs > b.cur_abs;
    });

    const int32_t used_threads = std::min<int32_t>(n_threads, std::max<int32_t>(1, (int32_t)tasks.size()));
    std::atomic<size_t> next_idx{0};
    std::vector<int64_t> t_nodes((size_t)used_threads, 0);
    std::vector<int64_t> t_pbeta((size_t)used_threads, 0);
    std::vector<int64_t> t_plock((size_t)used_threads, 0);
    std::vector<int64_t> t_elock((size_t)used_threads, 0);
    std::vector<int64_t> t_leaves((size_t)used_threads, 0);

    auto worker = [&](int32_t tid) {
        int64_t nv = 0, pb = 0, pl = 0, el = 0, le = 0;
        std::vector<int32_t> arena_buf, leaf_buf;
        int32_t* arena = alloc_aligned64((size_t)(k_free + 2) * (size_t)(2 * m2_pad), arena_buf);
        int32_t* leaf_s = alloc_aligned64((size_t)m2_pad, leaf_buf);

        while (!ctx.timed_out.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            const BnBTask& t = tasks[idx];
            if ((k_free - t.depth) <= k_leaf) {
                int64_t cb = 0;
                int chk = ctx.check_bounds(t.depth, t.s, t.cur_abs, t.orbit_idx, t.mask, cb);
                if (chk == 1) { pb += 1; continue; }
                if (chk == 2) { pl += 1; continue; }
                if (chk == 3) { el += 1; continue; }
                ctx.eval_gray_leaf(t.depth, t.s, t.orbit_idx, t.mask, leaf_s, le);
            } else {
                ctx.dfs(t.depth, t.s, t.cur_abs, t.orbit_idx, t.mask, arena, leaf_s, tid, nv, pb, pl, el, le);
            }
        }
        t_nodes[(size_t)tid] = nv;
        t_pbeta[(size_t)tid] = pb;
        t_plock[(size_t)tid] = pl;
        t_elock[(size_t)tid] = el;
        t_leaves[(size_t)tid] = le;
    };

    if (!tasks.empty()) {
        if (used_threads == 1) worker(0);
        else {
            std::vector<std::thread> threads;
            threads.reserve((size_t)used_threads);
            for (int32_t t = 0; t < used_threads; ++t) threads.emplace_back(worker, t);
            for (auto& th : threads) th.join();
        }
    }

    int64_t tot_nodes = prep_nodes, tot_pb = prep_pbeta, tot_pl = prep_plock;
    int64_t tot_el = prep_elock, tot_le = prep_leaves;
    for (int32_t t = 0; t < used_threads; ++t) {
        tot_nodes += t_nodes[(size_t)t];
        tot_pb += t_pbeta[(size_t)t];
        tot_pl += t_plock[(size_t)t];
        tot_el += t_elock[(size_t)t];
        tot_le += t_leaves[(size_t)t];
    }

    if (best_orbit_out) *best_orbit_out = ctx.best_orbit;
    if (best_free_mask128_out) {
        best_free_mask128_out[0] = ctx.best_mask.lo;
        best_free_mask128_out[1] = ctx.best_mask.hi;
    }
    if (stats_out) {
        stats_out[0] = tot_nodes;
        stats_out[1] = tot_pb;
        stats_out[2] = tot_pl;
        stats_out[3] = tot_el;
        stats_out[4] = tot_le;
        stats_out[5] = ctx.timed_out.load(std::memory_order_relaxed) ? 1LL : 0LL;
    }
    return ctx.global_best.load(std::memory_order_relaxed);
}

// ===========================================================================
// 2b. Register-Pinned int16 AVX-512 Exact BnB (m2_pad16 <= 512, 32 cols/ZMM)
// ===========================================================================
extern "C" __declspec(dllexport)
int64_t exact_beta_bnb_rect_i16(
    const int32_t* M_free_pad,
    int32_t k_free,
    int32_t m2,
    int32_t m2_pad_in,
    const int32_t* orbit_init_s,
    int32_t n_orbits,
    const int64_t* tail_beta,
    int64_t init_best,
    int32_t k_leaf,
    int32_t p_split,
    int32_t n_threads,
    double timeout_sec,
    int32_t pure_triangle_mode,
    int32_t stop_on_exceed,
    const char* stop_file_path,
    int32_t* best_orbit_out,
    uint64_t* best_free_mask128_out,
    int64_t* stats_out
) {
    if (k_free < 0 || k_free > 120 || m2 <= 0 || m2 > m2_pad_in || m2 > MAX_M2_PAD_I16 || n_orbits <= 0) {
        return -1;
    }
    if (pure_triangle_mode == 0 && tail_beta == nullptr) return -1;
    if (k_leaf < 0) k_leaf = 0;
    if (k_leaf > 20) k_leaf = 20;
    if (p_split < 0) p_split = 0;
    if (p_split > 8) p_split = 8;
    if (p_split > k_free) p_split = k_free;
    n_threads = clamp_threads(n_threads);

    const int32_t m2_pad16 = (m2 + 31) & ~31;
    if (m2_pad16 > MAX_M2_PAD_I16) return -1;

    // Strict fail-closed int16 overflow proof:
    //   1) max_col_l1 <= 32766 (prevents INT16_MIN = -32768 wrap in _mm512_abs_epi16)
    //   2) max_abs_entry <= 16382 (delta = 2 * entry fits in [-32764, 32764])
    //   3) max_orbit_l1 + total_free_l1 < 2^30 (prevents int32 reduction overflow)
    std::vector<int64_t> free_col_l1((size_t)m2, 0);
    int64_t total_free_l1 = 0;
    int64_t max_abs_entry = 0;
    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t* src = M_free_pad + (size_t)r * (size_t)m2_pad_in;
        for (int32_t j = 0; j < m2; ++j) {
            int64_t av = std::llabs((int64_t)src[j]);
            if (av > max_abs_entry) max_abs_entry = av;
            free_col_l1[(size_t)j] += av;
            total_free_l1 += av;
        }
    }
    std::vector<int64_t> pref_col_max((size_t)m2, 0);
    int64_t max_orbit_l1 = 0;
    for (int32_t o = 0; o < n_orbits; ++o) {
        const int32_t* os = orbit_init_s + (size_t)o * (size_t)m2_pad_in;
        int64_t ol1 = 0;
        for (int32_t j = 0; j < m2; ++j) {
            int64_t av = std::llabs((int64_t)os[j]);
            if (av > pref_col_max[(size_t)j]) pref_col_max[(size_t)j] = av;
            ol1 += av;
        }
        if (ol1 > max_orbit_l1) max_orbit_l1 = ol1;
    }
    int64_t max_col_l1 = 0;
    for (int32_t j = 0; j < m2; ++j) {
        int64_t cb = pref_col_max[(size_t)j] + free_col_l1[(size_t)j];
        if (cb > max_col_l1) max_col_l1 = cb;
    }
    if (max_col_l1 > 32766LL || max_abs_entry > 16382LL || (max_orbit_l1 + total_free_l1) >= (1LL << 30)) {
        return -2;
    }

    std::vector<int16_t> rows_buf, delta_buf, rem_buf, ssum_buf;
    int16_t* rows = alloc_aligned64((size_t)std::max(1, k_free) * (size_t)m2_pad16, rows_buf);
    int16_t* delta_rows = alloc_aligned64((size_t)std::max(1, k_free) * (size_t)m2_pad16, delta_buf);
    int16_t* rem_abs = alloc_aligned64((size_t)(k_free + 1) * (size_t)m2_pad16, rem_buf);
    int16_t* suffix_sum = alloc_aligned64((size_t)(k_free + 1) * (size_t)m2_pad16, ssum_buf);

    for (int32_t r = 0; r < k_free; ++r) {
        const int32_t* src = M_free_pad + (size_t)r * (size_t)m2_pad_in;
        int16_t* dst = rows + (size_t)r * (size_t)m2_pad16;
        int16_t* d2 = delta_rows + (size_t)r * (size_t)m2_pad16;
        for (int32_t j = 0; j < m2; ++j) {
            dst[j] = (int16_t)src[j];
            d2[j] = (int16_t)(src[j] * 2);
        }
        for (int32_t j = m2; j < m2_pad16; ++j) { dst[j] = 0; d2[j] = 0; }
    }
    for (int32_t j = 0; j < m2_pad16; ++j) {
        rem_abs[(size_t)k_free * (size_t)m2_pad16 + (size_t)j] = 0;
        suffix_sum[(size_t)k_free * (size_t)m2_pad16 + (size_t)j] = 0;
    }
    for (int32_t d = k_free - 1; d >= 0; --d) {
        const int16_t* mr = rows + (size_t)d * (size_t)m2_pad16;
        const int16_t* ra_next = rem_abs + (size_t)(d + 1) * (size_t)m2_pad16;
        const int16_t* ss_next = suffix_sum + (size_t)(d + 1) * (size_t)m2_pad16;
        int16_t* ra_cur = rem_abs + (size_t)d * (size_t)m2_pad16;
        int16_t* ss_cur = suffix_sum + (size_t)d * (size_t)m2_pad16;
        for (int32_t j = 0; j < m2; ++j) {
            ra_cur[j] = (int16_t)(ra_next[j] + (mr[j] >= 0 ? mr[j] : -mr[j]));
            ss_cur[j] = (int16_t)(ss_next[j] + mr[j]);
        }
    }

    std::vector<int64_t> tri_tb;
    const int64_t* active_tb = tail_beta;
    if (pure_triangle_mode != 0) {
        tri_tb.assign((size_t)(k_free + 1), 0);
        for (int32_t d = 0; d <= k_free; ++d) {
            int64_t s_l1 = 0;
            const int16_t* ra = rem_abs + (size_t)d * (size_t)m2_pad16;
            for (int32_t j = 0; j < m2; ++j) s_l1 += (int64_t)ra[j];
            tri_tb[(size_t)d] = s_l1;
        }
        active_tb = tri_tb.data();
    }

    BnBContext16 ctx;
    ctx.k_free = k_free;
    ctx.m2 = m2;
    ctx.m2_pad16 = m2_pad16;
    ctx.nvec16 = m2_pad16 >> 5;
    ctx.k_leaf = k_leaf;
    ctx.rows = rows;
    ctx.delta_rows = delta_rows;
    ctx.rem_abs = rem_abs;
    ctx.suffix_sum = suffix_sum;
    ctx.tail_beta = active_tb;
    ctx.stop_on_exceed = (stop_on_exceed != 0);
    ctx.stop_path = (stop_file_path && stop_file_path[0] != '\0') ? stop_file_path : nullptr;
    ctx.global_best.store(init_best, std::memory_order_relaxed);
    if (timeout_sec > 0.0) {
        ctx.has_deadline = true;
        ctx.deadline = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double>(timeout_sec)
                       );
    }

    const int32_t target_split = std::min(p_split, std::max(0, k_free - k_leaf));
    std::vector<BnBTask16> tasks;
    tasks.reserve(std::min<size_t>((size_t)n_orbits << target_split, (size_t)65536));

    int64_t prep_nodes = 0, prep_pbeta = 0, prep_plock = 0, prep_elock = 0, prep_leaves = 0;
    std::vector<int16_t> prep_arena_buf;
    int16_t* prep_arena = alloc_aligned64((size_t)(target_split + 2) * (size_t)(2 * m2_pad16), prep_arena_buf);

    auto expand_tasks = [&](auto&& self, int32_t depth, const int16_t* s, int32_t cur_abs,
                            int32_t orbit_idx, Mask128 mask) -> void {
        if (ctx.stop_on_exceed && ctx.exceeded_early.load(std::memory_order_relaxed)) return;
        prep_nodes += 1;
        int64_t cb = 0;
        int chk = ctx.check_bounds(depth, s, cur_abs, orbit_idx, mask, cb);
        if (chk == 1) { prep_pbeta += 1; return; }
        if (chk == 2) { prep_plock += 1; return; }
        if (chk == 3) { prep_elock += 1; return; }

        if (depth >= target_split || (k_free - depth) <= k_leaf) {
            BnBTask16 t;
            t.orbit_idx = orbit_idx;
            t.depth = depth;
            t.mask = mask;
            t.cur_abs = cur_abs;
            std::memcpy(t.s, s, sizeof(int16_t) * (size_t)m2_pad16);
            tasks.push_back(t);
            return;
        }
        int16_t* s_pos = prep_arena + (size_t)depth * (size_t)(2 * m2_pad16);
        int16_t* s_neg = s_pos + (size_t)m2_pad16;
        const int16_t* row = rows + (size_t)depth * (size_t)m2_pad16;
        int32_t abs_pos = add_and_sum_abs_i16_avx512(s, row, s_pos, ctx.nvec16);
        int32_t abs_neg = sub_and_sum_abs_i16_avx512(s, row, s_neg, ctx.nvec16);
        if (abs_pos >= abs_neg) {
            self(self, depth + 1, s_pos, abs_pos, orbit_idx, mask);
            self(self, depth + 1, s_neg, abs_neg, orbit_idx, mask.with_bit(depth));
        } else {
            self(self, depth + 1, s_neg, abs_neg, orbit_idx, mask.with_bit(depth));
            self(self, depth + 1, s_pos, abs_pos, orbit_idx, mask);
        }
    };

    alignas(64) int16_t s0[MAX_M2_PAD_I16];
    for (int32_t o = 0; o < n_orbits; ++o) {
        if (ctx.stop_on_exceed && ctx.exceeded_early.load(std::memory_order_relaxed)) break;
        const int32_t* src = orbit_init_s + (size_t)o * (size_t)m2_pad_in;
        for (int32_t j = 0; j < m2; ++j) s0[j] = (int16_t)src[j];
        for (int32_t j = m2; j < m2_pad16; ++j) s0[j] = 0;
        int32_t a0 = sum_abs_i16_avx512(s0, ctx.nvec16);
        expand_tasks(expand_tasks, 0, s0, a0, o, Mask128{});
    }

    std::sort(tasks.begin(), tasks.end(), [](const BnBTask16& a, const BnBTask16& b) {
        return a.cur_abs > b.cur_abs;
    });

    const int32_t used_threads = std::min<int32_t>(n_threads, std::max<int32_t>(1, (int32_t)tasks.size()));
    std::atomic<size_t> next_idx{0};
    std::vector<int64_t> t_nodes((size_t)used_threads, 0);
    std::vector<int64_t> t_pbeta((size_t)used_threads, 0);
    std::vector<int64_t> t_plock((size_t)used_threads, 0);
    std::vector<int64_t> t_elock((size_t)used_threads, 0);
    std::vector<int64_t> t_leaves((size_t)used_threads, 0);

    auto worker = [&](int32_t tid) {
        int64_t nv = 0, pb = 0, pl = 0, el = 0, le = 0;
        std::vector<int16_t> arena_buf, leaf_buf;
        int16_t* arena = alloc_aligned64((size_t)(k_free + 2) * (size_t)(2 * m2_pad16), arena_buf);
        int16_t* leaf_s = alloc_aligned64((size_t)m2_pad16, leaf_buf);

        while (!ctx.timed_out.load(std::memory_order_relaxed) && !ctx.exceeded_early.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            const BnBTask16& t = tasks[idx];
            if ((k_free - t.depth) <= k_leaf) {
                int64_t cb = 0;
                int chk = ctx.check_bounds(t.depth, t.s, t.cur_abs, t.orbit_idx, t.mask, cb);
                if (chk == 1) { pb += 1; continue; }
                if (chk == 2) { pl += 1; continue; }
                if (chk == 3) { el += 1; continue; }
                ctx.eval_gray_leaf(t.depth, t.s, t.orbit_idx, t.mask, leaf_s, le);
            } else {
                ctx.dfs(t.depth, t.s, t.cur_abs, t.orbit_idx, t.mask, arena, leaf_s, tid, nv, pb, pl, el, le);
            }
        }
        t_nodes[(size_t)tid] = nv;
        t_pbeta[(size_t)tid] = pb;
        t_plock[(size_t)tid] = pl;
        t_elock[(size_t)tid] = el;
        t_leaves[(size_t)tid] = le;
    };

    if (!tasks.empty() && !ctx.exceeded_early.load(std::memory_order_relaxed)) {
        if (used_threads == 1) worker(0);
        else {
            std::vector<std::thread> threads;
            threads.reserve((size_t)used_threads);
            for (int32_t t = 0; t < used_threads; ++t) threads.emplace_back(worker, t);
            for (auto& th : threads) th.join();
        }
    }

    int64_t tot_nodes = prep_nodes, tot_pb = prep_pbeta, tot_pl = prep_plock;
    int64_t tot_el = prep_elock, tot_le = prep_leaves;
    for (int32_t t = 0; t < used_threads; ++t) {
        tot_nodes += t_nodes[(size_t)t];
        tot_pb += t_pbeta[(size_t)t];
        tot_pl += t_plock[(size_t)t];
        tot_el += t_elock[(size_t)t];
        tot_le += t_leaves[(size_t)t];
    }

    if (best_orbit_out) *best_orbit_out = ctx.best_orbit;
    if (best_free_mask128_out) {
        best_free_mask128_out[0] = ctx.best_mask.lo;
        best_free_mask128_out[1] = ctx.best_mask.hi;
    }
    if (stats_out) {
        stats_out[0] = tot_nodes;
        stats_out[1] = tot_pb;
        stats_out[2] = tot_pl;
        stats_out[3] = tot_el;
        stats_out[4] = tot_le;
        stats_out[5] = ctx.timed_out.load(std::memory_order_relaxed) ? 1LL : 0LL;
    }
    return ctx.global_best.load(std::memory_order_relaxed);
}

// ===========================================================================
// 3. Fast 12-Thread AVX-512 Rectangular LMO (m2 <= 2048, 0 B GPU)
// ===========================================================================
extern "C" __declspec(dllexport)
int32_t fast_lmo_avx512(
    const double* M_f64,
    int32_t m1,
    int32_t m2,
    const int8_t* init_x,
    int32_t n_init,
    int32_t n_starts,
    int32_t n_alt,
    int32_t n_1flip_pool,
    int32_t n_1flip_rounds,
    int32_t do_2flip,
    int32_t top_k,
    int32_t n_threads,
    uint64_t seed,
    int8_t* out_x,
    int8_t* out_y,
    double* out_vals
) {
    if (!M_f64 || m1 <= 0 || m2 <= 0 || m1 > 512 || m2 > MAX_M2_PAD || top_k <= 0 || n_starts <= 0) {
        return -1;
    }
    if (n_init < 0) n_init = 0;
    if (n_init > n_starts) n_starts = n_init;
    if (n_alt < 1) n_alt = 1;
    if (n_1flip_pool < top_k) n_1flip_pool = top_k;
    if (n_1flip_pool > n_starts) n_1flip_pool = n_starts;
    n_threads = clamp_threads(n_threads);

    const int32_t m1_pad = (m1 + 15) & ~15;
    const int32_t m2_pad = (m2 + 15) & ~15;
    const int32_t nvec1 = m1_pad >> 4;
    const int32_t nvec2 = m2_pad >> 4;

    std::vector<float> mr_buf, mr2_buf, mc_buf, mc2_buf;
    float* M_row = alloc_aligned64((size_t)m1 * (size_t)m2_pad, mr_buf);
    float* M_row2 = alloc_aligned64((size_t)m1 * (size_t)m2_pad, mr2_buf);
    float* M_col = alloc_aligned64((size_t)m2 * (size_t)m1_pad, mc_buf);
    float* M_col2 = alloc_aligned64((size_t)m2 * (size_t)m1_pad, mc2_buf);

    for (int32_t i = 0; i < m1; ++i) {
        const double* src = M_f64 + (size_t)i * (size_t)m2;
        float* dr = M_row + (size_t)i * (size_t)m2_pad;
        float* dr2 = M_row2 + (size_t)i * (size_t)m2_pad;
        for (int32_t j = 0; j < m2; ++j) {
            float fv = (float)src[j];
            dr[j] = fv;
            dr2[j] = 2.0f * fv;
            M_col[(size_t)j * (size_t)m1_pad + (size_t)i] = fv;
            M_col2[(size_t)j * (size_t)m1_pad + (size_t)i] = 2.0f * fv;
        }
        for (int32_t j = m2; j < m2_pad; ++j) { dr[j] = 0.0f; dr2[j] = 0.0f; }
    }

    const int32_t used_threads = std::min<int32_t>(n_threads, std::max<int32_t>(1, n_starts));
    const int32_t per_t_keep = std::max<int32_t>(16, (n_1flip_pool + used_threads - 1) / used_threads * 2);
    std::vector<std::vector<SpinCand>> t_pools((size_t)used_threads);

    auto run_alt_worker = [&](int32_t tid) {
        std::vector<float> s_buf, r_buf;
        float* s = alloc_aligned64((size_t)m2_pad, s_buf);
        float* r = alloc_aligned64((size_t)m1_pad, r_buf);
        std::vector<int8_t> x((size_t)m1), x_new((size_t)m1);
        std::vector<int8_t> y((size_t)m2), y_new((size_t)m2);
        std::vector<SpinCand>& pool = t_pools[(size_t)tid];
        pool.reserve((size_t)per_t_keep + 1);
        float min_in_pool = -1.0f;
        size_t min_pos = 0;

        for (int32_t idx = tid; idx < n_starts; idx += used_threads) {
            if (idx < n_init && init_x != nullptr) {
                const int8_t* src = init_x + (size_t)idx * (size_t)m1;
                for (int32_t i = 0; i < m1; ++i) x[(size_t)i] = (src[i] >= 0) ? (int8_t)1 : (int8_t)-1;
            } else {
                uint64_t rng_s = seed ^ ((uint64_t)(idx + 1) * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
                if (rng_s == 0ULL) rng_s = 1ULL;
                uint64_t bits = 0ULL;
                for (int32_t i = 0; i < m1; ++i) {
                    if ((i & 63) == 0) bits = xorshift64star(rng_s);
                    x[(size_t)i] = ((bits >> (i & 63)) & 1ULL) ? (int8_t)1 : (int8_t)-1;
                }
            }
            std::memset(s, 0, sizeof(float) * (size_t)m2_pad);
            for (int32_t i = 0; i < m1; ++i) {
                const float* mr = M_row + (size_t)i * (size_t)m2_pad;
                if (x[(size_t)i] > 0) vec_add_ps_avx512(s, mr, nvec2);
                else vec_sub_ps_avx512(s, mr, nvec2);
            }
            for (int32_t j = 0; j < m2; ++j) y[(size_t)j] = (s[j] >= 0.0f) ? (int8_t)1 : (int8_t)-1;
            std::memset(r, 0, sizeof(float) * (size_t)m1_pad);
            for (int32_t j = 0; j < m2; ++j) {
                const float* mc = M_col + (size_t)j * (size_t)m1_pad;
                if (y[(size_t)j] > 0) vec_add_ps_avx512(r, mc, nvec1);
                else vec_sub_ps_avx512(r, mc, nvec1);
            }
            for (int32_t it = 1; it < n_alt; ++it) {
                int32_t x_flips = 0;
                for (int32_t i = 0; i < m1; ++i) {
                    int8_t nx = (r[i] >= 0.0f) ? (int8_t)1 : (int8_t)-1;
                    x_new[(size_t)i] = nx;
                    if (nx != x[(size_t)i]) x_flips += 1;
                }
                if (x_flips == 0) break;
                if (x_flips * 3 < m1) {
                    for (int32_t i = 0; i < m1; ++i) {
                        if (x_new[(size_t)i] != x[(size_t)i]) {
                            const float* mr2 = M_row2 + (size_t)i * (size_t)m2_pad;
                            if (x_new[(size_t)i] > 0) vec_add_ps_avx512(s, mr2, nvec2);
                            else vec_sub_ps_avx512(s, mr2, nvec2);
                        }
                    }
                } else {
                    std::memset(s, 0, sizeof(float) * (size_t)m2_pad);
                    for (int32_t i = 0; i < m1; ++i) {
                        const float* mr = M_row + (size_t)i * (size_t)m2_pad;
                        if (x_new[(size_t)i] > 0) vec_add_ps_avx512(s, mr, nvec2);
                        else vec_sub_ps_avx512(s, mr, nvec2);
                    }
                }
                x.swap(x_new);
                int32_t y_flips = 0;
                for (int32_t j = 0; j < m2; ++j) {
                    int8_t ny = (s[j] >= 0.0f) ? (int8_t)1 : (int8_t)-1;
                    y_new[(size_t)j] = ny;
                    if (ny != y[(size_t)j]) y_flips += 1;
                }
                if (y_flips == 0) break;
                if (y_flips * 3 < m2) {
                    for (int32_t j = 0; j < m2; ++j) {
                        if (y_new[(size_t)j] != y[(size_t)j]) {
                            const float* mc2 = M_col2 + (size_t)j * (size_t)m1_pad;
                            if (y_new[(size_t)j] > 0) vec_add_ps_avx512(r, mc2, nvec1);
                            else vec_sub_ps_avx512(r, mc2, nvec1);
                        }
                    }
                } else {
                    std::memset(r, 0, sizeof(float) * (size_t)m1_pad);
                    for (int32_t j = 0; j < m2; ++j) {
                        const float* mc = M_col + (size_t)j * (size_t)m1_pad;
                        if (y_new[(size_t)j] > 0) vec_add_ps_avx512(r, mc, nvec1);
                        else vec_sub_ps_avx512(r, mc, nvec1);
                    }
                }
                y.swap(y_new);
            }
            float val = sum_abs_ps_avx512(s, nvec2);
            if ((int32_t)pool.size() < per_t_keep) {
                if (x[0] < 0) for (int32_t i = 0; i < m1; ++i) x[(size_t)i] = (int8_t)(-x[(size_t)i]);
                pool.push_back(SpinCand{val, x});
                if ((int32_t)pool.size() == per_t_keep) {
                    min_in_pool = pool[0].score; min_pos = 0;
                    for (size_t p = 1; p < pool.size(); ++p) {
                        if (pool[p].score < min_in_pool) { min_in_pool = pool[p].score; min_pos = p; }
                    }
                }
            } else if (val > min_in_pool) {
                if (x[0] < 0) for (int32_t i = 0; i < m1; ++i) x[(size_t)i] = (int8_t)(-x[(size_t)i]);
                pool[min_pos] = SpinCand{val, x};
                min_in_pool = pool[0].score; min_pos = 0;
                for (size_t p = 1; p < pool.size(); ++p) {
                    if (pool[p].score < min_in_pool) { min_in_pool = pool[p].score; min_pos = p; }
                }
            }
        }
    };

    if (used_threads == 1) run_alt_worker(0);
    else {
        std::vector<std::thread> threads;
        threads.reserve((size_t)used_threads);
        for (int32_t t = 0; t < used_threads; ++t) threads.emplace_back(run_alt_worker, t);
        for (auto& th : threads) th.join();
    }

    std::vector<SpinCand> merged;
    for (auto& p : t_pools) for (auto& c : p) merged.push_back(std::move(c));
    std::sort(merged.begin(), merged.end(), [](const SpinCand& a, const SpinCand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.x < b.x;
    });

    std::vector<SpinCand> pol_pool;
    pol_pool.reserve((size_t)n_1flip_pool);
    for (auto& c : merged) {
        bool dup = false;
        for (const auto& prev : pol_pool) if (prev.x == c.x) { dup = true; break; }
        if (!dup) {
            pol_pool.push_back(std::move(c));
            if ((int32_t)pol_pool.size() >= n_1flip_pool) break;
        }
    }

    if (n_1flip_rounds > 0 && !pol_pool.empty()) {
        const int32_t pol_threads = std::min<int32_t>(used_threads, (int32_t)pol_pool.size());
        auto flip1_worker = [&](int32_t tid) {
            std::vector<float> s_buf;
            float* s = alloc_aligned64((size_t)m2_pad, s_buf);
            for (size_t idx = (size_t)tid; idx < pol_pool.size(); idx += (size_t)pol_threads) {
                auto& cand = pol_pool[idx];
                std::memset(s, 0, sizeof(float) * (size_t)m2_pad);
                for (int32_t i = 0; i < m1; ++i) {
                    const float* mr = M_row + (size_t)i * (size_t)m2_pad;
                    if (cand.x[(size_t)i] > 0) vec_add_ps_avx512(s, mr, nvec2);
                    else vec_sub_ps_avx512(s, mr, nvec2);
                }
                float cur_v = sum_abs_ps_avx512(s, nvec2);
                for (int32_t rd = 0; rd < n_1flip_rounds; ++rd) {
                    float best_v = cur_v;
                    int32_t best_i = -1;
                    for (int32_t i = 0; i < m1; ++i) {
                        float coef = (cand.x[(size_t)i] > 0) ? -1.0f : 1.0f;
                        float v_try = flip_eval_ps_avx512(s, M_row2 + (size_t)i * (size_t)m2_pad, coef, nvec2);
                        if (v_try > best_v) { best_v = v_try; best_i = i; }
                    }
                    if (best_i >= 0 && best_v > cur_v + 1e-4f * std::max(1.0f, cur_v * 1e-3f)) {
                        float coef = (cand.x[(size_t)best_i] > 0) ? -1.0f : 1.0f;
                        vec_fmadd_store_ps_avx512(s, M_row2 + (size_t)best_i * (size_t)m2_pad, coef, s, nvec2);
                        cand.x[(size_t)best_i] = (int8_t)(-cand.x[(size_t)best_i]);
                        cur_v = best_v;
                    } else break;
                }
                if (cand.x[0] < 0) for (int32_t i = 0; i < m1; ++i) cand.x[(size_t)i] = (int8_t)(-cand.x[(size_t)i]);
                cand.score = cur_v;
            }
        };
        if (pol_threads == 1) flip1_worker(0);
        else {
            std::vector<std::thread> threads;
            threads.reserve((size_t)pol_threads);
            for (int32_t t = 0; t < pol_threads; ++t) threads.emplace_back(flip1_worker, t);
            for (auto& th : threads) th.join();
        }
    }

    if (do_2flip != 0 && m1 <= 180 && !pol_pool.empty()) {
        std::sort(pol_pool.begin(), pol_pool.end(), [](const SpinCand& a, const SpinCand& b) { return a.score > b.score; });
        std::vector<SpinCand> pool2;
        for (const auto& c : pol_pool) {
            bool dup = false;
            for (const auto& prev : pool2) if (prev.x == c.x) { dup = true; break; }
            if (!dup) { pool2.push_back(c); if (pool2.size() >= 24) break; }
        }
        const int32_t p2_threads = std::min<int32_t>(used_threads, (int32_t)pool2.size());
        auto flip2_worker = [&](int32_t tid) {
            std::vector<float> s_buf, si_buf;
            float* s = alloc_aligned64((size_t)m2_pad, s_buf);
            float* si = alloc_aligned64((size_t)m2_pad, si_buf);
            for (size_t idx = (size_t)tid; idx < pool2.size(); idx += (size_t)p2_threads) {
                auto& cand = pool2[idx];
                std::memset(s, 0, sizeof(float) * (size_t)m2_pad);
                for (int32_t i = 0; i < m1; ++i) {
                    const float* mr = M_row + (size_t)i * (size_t)m2_pad;
                    if (cand.x[(size_t)i] > 0) vec_add_ps_avx512(s, mr, nvec2);
                    else vec_sub_ps_avx512(s, mr, nvec2);
                }
                float cur_v = sum_abs_ps_avx512(s, nvec2);
                for (int32_t rd = 0; rd < 3; ++rd) {
                    bool any_imp = false;
                    for (int32_t i = 0; i < m1 - 1; ++i) {
                        float ci = (cand.x[(size_t)i] > 0) ? -1.0f : 1.0f;
                        vec_fmadd_store_ps_avx512(s, M_row2 + (size_t)i * (size_t)m2_pad, ci, si, nvec2);
                        float best_v = cur_v;
                        int32_t best_j = -1;
                        for (int32_t j = i + 1; j < m1; ++j) {
                            float cj = (cand.x[(size_t)j] > 0) ? -1.0f : 1.0f;
                            float vp = flip_eval_ps_avx512(si, M_row2 + (size_t)j * (size_t)m2_pad, cj, nvec2);
                            if (vp > best_v) { best_v = vp; best_j = j; }
                        }
                        if (best_j >= 0 && best_v > cur_v + 1e-4f * std::max(1.0f, cur_v * 1e-3f)) {
                            float cj = (cand.x[(size_t)best_j] > 0) ? -1.0f : 1.0f;
                            vec_fmadd_store_ps_avx512(si, M_row2 + (size_t)best_j * (size_t)m2_pad, cj, s, nvec2);
                            cand.x[(size_t)i] = (int8_t)(-cand.x[(size_t)i]);
                            cand.x[(size_t)best_j] = (int8_t)(-cand.x[(size_t)best_j]);
                            cur_v = best_v;
                            any_imp = true;
                        }
                    }
                    if (!any_imp) break;
                }
                if (cand.x[0] < 0) for (int32_t i = 0; i < m1; ++i) cand.x[(size_t)i] = (int8_t)(-cand.x[(size_t)i]);
                cand.score = cur_v;
            }
        };
        if (p2_threads == 1) flip2_worker(0);
        else {
            std::vector<std::thread> threads;
            threads.reserve((size_t)p2_threads);
            for (int32_t t = 0; t < p2_threads; ++t) threads.emplace_back(flip2_worker, t);
            for (auto& th : threads) th.join();
        }
        for (auto& c : pool2) pol_pool.push_back(std::move(c));
    }

    std::sort(pol_pool.begin(), pol_pool.end(), [](const SpinCand& a, const SpinCand& b) { return a.score > b.score; });
    const size_t n_eval = std::min<size_t>(pol_pool.size(), (size_t)std::max(top_k * 8, 128));
    std::vector<ExactCand> exact_list;
    exact_list.reserve(n_eval);
    std::vector<double> sd((size_t)m2, 0.0);

    for (size_t k = 0; k < n_eval; ++k) {
        std::vector<int8_t> xc = pol_pool[k].x;
        if (xc[0] < 0) for (int32_t i = 0; i < m1; ++i) xc[(size_t)i] = (int8_t)(-xc[(size_t)i]);
        std::fill(sd.begin(), sd.end(), 0.0);
        for (int32_t i = 0; i < m1; ++i) {
            const double xi = (double)xc[(size_t)i];
            const double* mr = M_f64 + (size_t)i * (size_t)m2;
            for (int32_t j = 0; j < m2; ++j) sd[(size_t)j] += xi * mr[j];
        }
        std::vector<int8_t> yc((size_t)m2);
        double val = 0.0;
        for (int32_t j = 0; j < m2; ++j) {
            yc[(size_t)j] = (sd[(size_t)j] >= 0.0) ? (int8_t)1 : (int8_t)-1;
            val += std::fabs(sd[(size_t)j]);
        }
        bool dup = false;
        for (auto& prev : exact_list) {
            if (prev.x == xc && prev.y == yc) {
                if (val > prev.score) prev.score = val;
                dup = true;
                break;
            }
        }
        if (!dup) exact_list.push_back(ExactCand{val, std::move(xc), std::move(yc)});
    }
    std::sort(exact_list.begin(), exact_list.end(), [](const ExactCand& a, const ExactCand& b) { return a.score > b.score; });
    const int32_t out_n = std::min<int32_t>(top_k, (int32_t)exact_list.size());
    for (int32_t k = 0; k < out_n; ++k) {
        std::memcpy(out_x + (size_t)k * (size_t)m1, exact_list[(size_t)k].x.data(), (size_t)m1);
        std::memcpy(out_y + (size_t)k * (size_t)m2, exact_list[(size_t)k].y.data(), (size_t)m2);
        out_vals[k] = exact_list[(size_t)k].score;
    }
    return out_n;
}
