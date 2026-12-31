// Zero-toolkit NVRTC 13.0 (compute_89 / sm_89) Dual-Precision (int16 + Independent int32)
// Exact Shifted 2-Way Gray-Code Split & Column-Locked Branch-and-Bound Kernels for QIT-04.
//
// Mathematical Soundness:
//   For any BnB node (depth d, prefix sum s in Z^{m2}) and remaining rows A[d..k_free-1]:
//     1. Exact tail & sign-locked column bound (fast_prune_batch_sm89):
//          max_x ||s + A_rem^T x||_1 <= min(
//              ||s||_1 + tail_beta[d],
//              ||s||_1 + sum_{j in U} rem_abs[d,j] + sum_{i>=d} |sum_{j in L} sgn(s_j) A[i,j]|
//          )
//        where L = {j : |s_j| >= rem_abs[d,j]} cannot change sign.
//     2. Exact Shifted 2-Way Gray-Code Split (gray_max_batch_{i16,i32}_sm89):
//          Partitioning remaining rows into disjoint halves (A1, A2) and any shift t in Z^{m2},
//          max_x ||s + A_rem^T x||_1 <= max_{x1} ||t + A1^T x1||_1 + max_{x2} ||(s-t) + A2^T x2||_1.
//        Each half is evaluated exhaustively over all 2^k sign masks by splitting upper k_outer
//        bits across G = 2^{k_outer} blocks and sweeping lower k_inner bits via exact Gray code.
//        Full bitmask = (chunk_id << k_inner) | cur_gray visits {0, ..., 2^k - 1} bijectively.
//     3. Exact Subgradient Shift Update & Free Primal Witness Check (shift_update_batch_sm89):
//        Reconstructs exact residuals r1, r2 in int32, checks primal ||r1 + r2||_1 > target,
//        and clamps updated shift t into the overflow-safe box [max(-B_j, s_j - B_j), min(B_j, s_j + B_j)].
//     4. Independent dual-precision verification: `gray_max_batch_i16_sm89` uses 16-bit column
//        registers (fail-closed guarded by host max_col_bound <= 32764), while
//        `gray_max_batch_i32_sm89` independently uses 32-bit column registers (< 2^29).

typedef signed char        i8;
typedef short              i16;
typedef int                i32;
typedef unsigned int       u32;
typedef long long          i64;
typedef unsigned long long u64;

#define THREADS_PER_BLOCK 128
#define COLS_PER_THREAD   6
#define M2_MAX_PAD        768  // 128 * 6 = 768 >= 641

__device__ __forceinline__ i32 i32_abs(i32 x) {
    return x >= 0 ? x : -x;
}

__device__ __forceinline__ i32 block_reduce_sum_128(i32 val, i32* smem_warps) {
    // 4 warps per 128-thread block
    const u32 mask = 0xffffffffu;
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);

    const i32 lane = threadIdx.x & 31;
    const i32 warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();

    i32 total = 0;
    if (warp == 0) {
        total = (lane < 4) ? smem_warps[lane] : 0;
        total += __shfl_down_sync(mask, total, 2);
        total += __shfl_down_sync(mask, total, 1);
    }
    return total;
}

// ============================================================================
// 1. Batched Fast Prune: Exact O(m2) tail_beta + O(k_rem * m2) sign-locked cols
//    Launch: grid = (M_nodes, 1, 1), block = (128, 1, 1)
// ============================================================================
extern "C" __global__ void fast_prune_batch_sm89(
    const i32* __restrict__ s_batch,       // [M, m2_pad]
    const i32* __restrict__ rem_abs_row,   // [m2_pad] for current depth d
    const i32* __restrict__ rows_rem,      // [k_rem, m2_pad] rows A[d..k_free-1]
    i32 m2,
    i32 m2_pad,
    i32 k_rem,
    i64 tail_beta_d,
    i64 cur_best,
    i32* __restrict__ pruned_out           // [M]: 1 iff certified pruned
) {
    const i32 node = (i32)blockIdx.x;
    const i32 tid = (i32)threadIdx.x;
    const i32* s = s_batch + (size_t)node * (size_t)m2_pad;

    __shared__ i32 smem_w[4];
    __shared__ i8  smem_sgn[M2_MAX_PAD];
    __shared__ i32 smem_flags[4]; // [0]=cur_l1, [1]=unlk_rem, [2]=locked_cnt, [3]=early_exit

    i32 loc_l1 = 0;
    i32 loc_unlk = 0;
    i32 loc_locked = 0;

    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            const i32 sj = s[col];
            const i32 aj = i32_abs(sj);
            const i32 rj = rem_abs_row[col];
            loc_l1 += aj;
            if (aj >= rj) {
                smem_sgn[col] = (sj >= 0) ? (i8)1 : (i8)(-1);
                loc_locked += 1;
            } else {
                smem_sgn[col] = (i8)0;
                loc_unlk += rj;
            }
        } else if (col < M2_MAX_PAD) {
            smem_sgn[col] = (i8)0;
        }
    }

    const i32 tot_l1 = block_reduce_sum_128(loc_l1, smem_w);
    const i32 tot_unlk = block_reduce_sum_128(loc_unlk, smem_w);
    const i32 tot_locked = block_reduce_sum_128(loc_locked, smem_w);

    if (tid == 0) {
        smem_flags[0] = tot_l1;
        smem_flags[1] = tot_unlk;
        smem_flags[2] = tot_locked;
        if ((i64)tot_l1 + tail_beta_d <= cur_best) {
            pruned_out[node] = 1;
            smem_flags[3] = 1;
        } else if ((i64)tot_l1 + (i64)tot_unlk > cur_best) {
            pruned_out[node] = 0;
            smem_flags[3] = 1;
        } else if (tot_locked == 0) {
            pruned_out[node] = (((i64)tot_l1 + (i64)tot_unlk) <= cur_best) ? 1 : 0;
            smem_flags[3] = 1;
        } else {
            smem_flags[3] = 0;
        }
    }
    __syncthreads();
    if (smem_flags[3] != 0) return;

    i64 locked_bound = 0;
    const i64 base_l1_unlk = (i64)smem_flags[0] + (i64)smem_flags[1];
    for (i32 r = 0; r < k_rem; ++r) {
        const i32* row = rows_rem + (size_t)r * (size_t)m2_pad;
        i32 loc_dot = 0;
        #pragma unroll
        for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
            const i32 col = tid + c * THREADS_PER_BLOCK;
            if (col < m2) {
                loc_dot += (i32)smem_sgn[col] * row[col];
            }
        }
        const i32 dot = block_reduce_sum_128(loc_dot, smem_w);
        if (tid == 0) {
            locked_bound += (i64)i32_abs(dot);
            if (base_l1_unlk + locked_bound > cur_best) {
                pruned_out[node] = 0;
                smem_flags[3] = 1;
            }
        }
        __syncthreads();
        if (smem_flags[3] != 0) return;
    }

    if (tid == 0) {
        pruned_out[node] = ((base_l1_unlk + locked_bound) <= cur_best) ? 1 : 0;
    }
}

// ============================================================================
// 2. Primary int16 Batched Exhaustive Gray-Code Maximizer (sm_89)
//    Evaluates max_{x in {+-1}^k} ||base[node] + sum_{b=0}^{k-1} x_b * A[b]||_1
//    Note: init_s_batch[node] already equals base[node] + sum_{b=0}^{k-1} A[b] (all x_b = +1).
//    delta_rows[b] = 2 * A[b] in int16.
//    Launch: grid = (M_nodes * (1 << k_outer), 1, 1), block = (128, 1, 1)
// ============================================================================
extern "C" __global__ void gray_max_batch_i16_sm89(
    const i16* __restrict__ init_s_batch,  // [M, m2_pad]
    const i16* __restrict__ delta_rows,    // [k, m2_pad]
    i32 m2,
    i32 m2_pad,
    i32 k_inner,
    i32 k_outer,
    u64* __restrict__ best_packed_out      // [M]: atomicMax((val << 32) | full_mask)
) {
    const u32 n_chunks = 1u << k_outer;
    const u32 bid = (u32)blockIdx.x;
    const u32 node = bid / n_chunks;
    const u32 chunk_id = bid - node * n_chunks;
    const i32 tid = (i32)threadIdx.x;

    const i16* init_s = init_s_batch + (size_t)node * (size_t)m2_pad;

    i16 r[COLS_PER_THREAD];
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        r[c] = (col < m2) ? init_s[col] : (i16)0;
    }

    // Apply upper chunk_id bits (rows k_inner .. k_inner + k_outer - 1)
    for (i32 u = 0; u < k_outer; ++u) {
        if ((chunk_id >> u) & 1u) {
            const i16* dr = delta_rows + (size_t)(k_inner + u) * (size_t)m2_pad;
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    r[c] = (i16)(r[c] - dr[col]);
                }
            }
        }
    }

    __shared__ i32 smem_w[4];
    i32 loc_sum = 0;
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        loc_sum += i32_abs((i32)r[c]);
    }
    i32 best_val = block_reduce_sum_128(loc_sum, smem_w);
    u32 best_gray = 0u;

    const u32 total_steps = 1u << k_inner;
    u32 cur_gray = 0u;
    for (u32 step = 1u; step < total_steps; ++step) {
        const i32 bit = __ffs((i32)step) - 1;
        const u32 flag = 1u << bit;
        const bool becoming_neg = ((cur_gray & flag) == 0u);
        cur_gray ^= flag;

        const i16* dr = delta_rows + (size_t)bit * (size_t)m2_pad;
        i32 s_loc = 0;
        if (becoming_neg) {
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    const i16 nv = (i16)(r[c] - dr[col]);
                    r[c] = nv;
                    s_loc += i32_abs((i32)nv);
                }
            }
        } else {
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    const i16 nv = (i16)(r[c] + dr[col]);
                    r[c] = nv;
                    s_loc += i32_abs((i32)nv);
                }
            }
        }
        const i32 val = block_reduce_sum_128(s_loc, smem_w);
        if (tid == 0 && val > best_val) {
            best_val = val;
            best_gray = cur_gray;
        }
    }

    if (tid == 0) {
        const u32 full_mask = (chunk_id << k_inner) | best_gray;
        const u64 packed = ((u64)(u32)best_val << 32) | (u64)full_mask;
        atomicMax(&best_packed_out[node], packed);
    }
}

// ============================================================================
// 3. Independent int32 Batched Exhaustive Gray-Code Maximizer (sm_89)
//    Strictly independent 32-bit register arithmetic (no int16 narrowing).
//    Launch: grid = (M_nodes * (1 << k_outer), 1, 1), block = (128, 1, 1)
// ============================================================================
extern "C" __global__ void gray_max_batch_i32_sm89(
    const i32* __restrict__ init_s_batch,  // [M, m2_pad]
    const i32* __restrict__ delta_rows,    // [k, m2_pad]
    i32 m2,
    i32 m2_pad,
    i32 k_inner,
    i32 k_outer,
    u64* __restrict__ best_packed_out      // [M]: atomicMax((val << 32) | full_mask)
) {
    const u32 n_chunks = 1u << k_outer;
    const u32 bid = (u32)blockIdx.x;
    const u32 node = bid / n_chunks;
    const u32 chunk_id = bid - node * n_chunks;
    const i32 tid = (i32)threadIdx.x;

    const i32* init_s = init_s_batch + (size_t)node * (size_t)m2_pad;

    i32 r[COLS_PER_THREAD];
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        r[c] = (col < m2) ? init_s[col] : 0;
    }

    for (i32 u = 0; u < k_outer; ++u) {
        if ((chunk_id >> u) & 1u) {
            const i32* dr = delta_rows + (size_t)(k_inner + u) * (size_t)m2_pad;
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    r[c] -= dr[col];
                }
            }
        }
    }

    __shared__ i32 smem_w[4];
    i32 loc_sum = 0;
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        loc_sum += i32_abs(r[c]);
    }
    i32 best_val = block_reduce_sum_128(loc_sum, smem_w);
    u32 best_gray = 0u;

    const u32 total_steps = 1u << k_inner;
    u32 cur_gray = 0u;
    for (u32 step = 1u; step < total_steps; ++step) {
        const i32 bit = __ffs((i32)step) - 1;
        const u32 flag = 1u << bit;
        const bool becoming_neg = ((cur_gray & flag) == 0u);
        cur_gray ^= flag;

        const i32* dr = delta_rows + (size_t)bit * (size_t)m2_pad;
        i32 s_loc = 0;
        if (becoming_neg) {
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    const i32 nv = r[c] - dr[col];
                    r[c] = nv;
                    s_loc += i32_abs(nv);
                }
            }
        } else {
            #pragma unroll
            for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
                const i32 col = tid + c * THREADS_PER_BLOCK;
                if (col < m2) {
                    const i32 nv = r[c] + dr[col];
                    r[c] = nv;
                    s_loc += i32_abs(nv);
                }
            }
        }
        const i32 val = block_reduce_sum_128(s_loc, smem_w);
        if (tid == 0 && val > best_val) {
            best_val = val;
            best_gray = cur_gray;
        }
    }

    if (tid == 0) {
        const u32 full_mask = (chunk_id << k_inner) | best_gray;
        const u64 packed = ((u64)(u32)best_val << 32) | (u64)full_mask;
        atomicMax(&best_packed_out[node], packed);
    }
}

// ============================================================================
// 4. Prepare Half-Split init_s Buffers on GPU (avoids HtoD traffic across iters!)
//    Launch: grid = (M_nodes, 1, 1), block = (128, 1, 1)
// ============================================================================
extern "C" __global__ void prep_split_inits_i16_sm89(
    const i32* __restrict__ s_batch,       // [M, m2_pad]
    const i32* __restrict__ t_cur_batch,   // [M, m2_pad]
    const i32* __restrict__ sum1,          // [m2_pad]
    const i32* __restrict__ sum2,          // [m2_pad]
    i32 m2,
    i32 m2_pad,
    i16* __restrict__ init1_out,           // [M, m2_pad]
    i16* __restrict__ init2_out            // [M, m2_pad]
) {
    const i32 node = (i32)blockIdx.x;
    const i32 tid = (i32)threadIdx.x;
    const size_t off = (size_t)node * (size_t)m2_pad;

    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            const i32 tc = t_cur_batch[off + (size_t)col];
            const i32 sc = s_batch[off + (size_t)col];
            init1_out[off + (size_t)col] = (i16)(tc + sum1[col]);
            init2_out[off + (size_t)col] = (i16)((sc - tc) + sum2[col]);
        } else if (col < m2_pad) {
            init1_out[off + (size_t)col] = (i16)0;
            init2_out[off + (size_t)col] = (i16)0;
        }
    }
}

extern "C" __global__ void prep_split_inits_i32_sm89(
    const i32* __restrict__ s_batch,
    const i32* __restrict__ t_cur_batch,
    const i32* __restrict__ sum1,
    const i32* __restrict__ sum2,
    i32 m2,
    i32 m2_pad,
    i32* __restrict__ init1_out,
    i32* __restrict__ init2_out
) {
    const i32 node = (i32)blockIdx.x;
    const i32 tid = (i32)threadIdx.x;
    const size_t off = (size_t)node * (size_t)m2_pad;

    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            const i32 tc = t_cur_batch[off + (size_t)col];
            const i32 sc = s_batch[off + (size_t)col];
            init1_out[off + (size_t)col] = tc + sum1[col];
            init2_out[off + (size_t)col] = (sc - tc) + sum2[col];
        } else if (col < m2_pad) {
            init1_out[off + (size_t)col] = 0;
            init2_out[off + (size_t)col] = 0;
        }
    }
}

// ============================================================================
// 5. Batched Subgradient Shift Update + Free Primal Witness Check (sm_89)
//    Launch: grid = (M_nodes, 1, 1), block = (128, 1, 1)
// ============================================================================
extern "C" __global__ void shift_update_batch_sm89(
    const i32* __restrict__ s_batch,       // [M, m2_pad]
    i32* __restrict__ t_cur_batch,         // [M, m2_pad] (updated in-place)
    i32* __restrict__ best_t_batch,        // [M, m2_pad] (updated on best_ub improvement)
    i64* __restrict__ best_ub_batch,       // [M]
    i64* __restrict__ prev_ub_batch,       // [M]
    i32* __restrict__ status_batch,        // [M]: 0=active, 1=pruned, 2=early_branch
    const u64* __restrict__ packed1,       // [M]
    const u64* __restrict__ packed2,       // [M]
    const i32* __restrict__ rows1,         // [k1, m2_pad]
    const i32* __restrict__ rows2,         // [k2, m2_pad]
    const i32* __restrict__ rem_abs_row,   // [m2_pad]
    i32 m2,
    i32 m2_pad,
    i32 k1,
    i32 k2,
    i32 iter_idx,
    i32 max_iters,
    i32 bound_cap,
    i64 cur_best,
    i64 gap_abort,
    i64 min_improv,
    i32 stop_on_exceed,
    i32* __restrict__ primal_val_out,      // [M]: exact ||r1 + r2||_1
    u64* __restrict__ witness_flag_out     // [1]: atomicMax((primal << 32) | node) if > cur_best
) {
    const i32 node = (i32)blockIdx.x;
    const i32 tid = (i32)threadIdx.x;
    if (status_batch[node] != 0) return;

    const u64 p1 = packed1[node];
    const u64 p2 = packed2[node];
    const i64 v1 = (i64)(u32)(p1 >> 32);
    const i64 v2 = (i64)(u32)(p2 >> 32);
    const u32 g1 = (u32)(p1 & 0xffffffffULL);
    const u32 g2 = (u32)(p2 & 0xffffffffULL);
    const i64 ub = v1 + v2;

    const size_t off = (size_t)node * (size_t)m2_pad;
    const bool improved = (ub < best_ub_batch[node]);
    const i64 new_best_ub = improved ? ub : best_ub_batch[node];

    if (improved) {
        #pragma unroll
        for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
            const i32 col = tid + c * THREADS_PER_BLOCK;
            if (col < m2) {
                best_t_batch[off + (size_t)col] = t_cur_batch[off + (size_t)col];
            }
        }
    }
    if (tid == 0) {
        best_ub_batch[node] = new_best_ub;
    }

    if (new_best_ub <= cur_best) {
        if (tid == 0) {
            status_batch[node] = 1; // certified pruned!
            primal_val_out[node] = 0;
        }
        return;
    }

    // Reconstruct exact residuals r1, r2 in registers
    i32 r1[COLS_PER_THREAD];
    i32 r2[COLS_PER_THREAD];
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            const i32 tc = t_cur_batch[off + (size_t)col];
            r1[c] = tc;
            r2[c] = s_batch[off + (size_t)col] - tc;
        } else {
            r1[c] = 0;
            r2[c] = 0;
        }
    }

    for (i32 b = 0; b < k1; ++b) {
        const i32* row = rows1 + (size_t)b * (size_t)m2_pad;
        const bool neg = ((g1 >> b) & 1u) != 0u;
        #pragma unroll
        for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
            const i32 col = tid + c * THREADS_PER_BLOCK;
            if (col < m2) {
                r1[c] = neg ? (r1[c] - row[col]) : (r1[c] + row[col]);
            }
        }
    }
    for (i32 b = 0; b < k2; ++b) {
        const i32* row = rows2 + (size_t)b * (size_t)m2_pad;
        const bool neg = ((g2 >> b) & 1u) != 0u;
        #pragma unroll
        for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
            const i32 col = tid + c * THREADS_PER_BLOCK;
            if (col < m2) {
                r2[c] = neg ? (r2[c] - row[col]) : (r2[c] + row[col]);
            }
        }
    }

    __shared__ i32 smem_w[4];
    i32 loc_primal = 0;
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            loc_primal += i32_abs(r1[c] + r2[c]);
        }
    }
    const i32 primal_val = block_reduce_sum_128(loc_primal, smem_w);

    __shared__ i32 smem_done;
    if (tid == 0) {
        primal_val_out[node] = primal_val;
        smem_done = 0;
        if ((i64)primal_val > cur_best) {
            const u64 wpack = ((u64)(u32)primal_val << 32) | (u64)(u32)node;
            atomicMax(witness_flag_out, wpack);
            if (stop_on_exceed != 0) {
                status_batch[node] = 2;
                smem_done = 1;
            }
        }
        if (smem_done == 0) {
            if (iter_idx + 1 >= max_iters) {
                status_batch[node] = 2;
                smem_done = 1;
            } else if (stop_on_exceed != 0 && cur_best > 0) {
                const i64 prev = prev_ub_batch[node];
                if (iter_idx == 0 && (ub - cur_best) > gap_abort) {
                    status_batch[node] = 2;
                    smem_done = 1;
                } else if (iter_idx >= 2 && (prev - ub) < min_improv && (new_best_ub - cur_best) > (gap_abort / 4)) {
                    status_batch[node] = 2;
                    smem_done = 1;
                }
            }
            prev_ub_batch[node] = ub;
        }
    }
    __syncthreads();
    if (smem_done != 0) return;

    // Clamped midpoint subgradient update into overflow-safe box
    const double alpha = 0.65 / (1.0 + 0.30 * (double)iter_idx);
    i32 loc_moved = 0;
    #pragma unroll
    for (i32 c = 0; c < COLS_PER_THREAD; ++c) {
        const i32 col = tid + c * THREADS_PER_BLOCK;
        if (col < m2) {
            const i32 a = r1[c];
            const i32 b = r2[c];
            const i32 s1 = (a > 0) ? 1 : (a < 0 ? -1 : 0);
            const i32 s2 = (b > 0) ? 1 : (b < 0 ? -1 : 0);
            const i32 dg = s1 - s2;
            if (dg != 0) {
                i32 step_i = 0;
                if (s1 * s2 < 0) {
                    step_i = (i32)llrint(alpha * 0.5 * (double)(b - a));
                    if (step_i == 0) step_i = (dg > 0) ? -1 : 1;
                } else {
                    i32 mag = (i32)llrint(2.0 * alpha);
                    if (mag < 1) mag = 1;
                    step_i = (dg > 0) ? -mag : mag;
                }
                const i32 sj = s_batch[off + (size_t)col];
                const i32 bj = bound_cap - rem_abs_row[col];
                const i32 lo = (-bj > (sj - bj)) ? -bj : (sj - bj);
                const i32 hi = (bj < (sj + bj)) ? bj : (sj + bj);
                const i32 old_t = t_cur_batch[off + (size_t)col];
                i32 nt = old_t + step_i;
                if (nt < lo) nt = lo;
                if (nt > hi) nt = hi;
                if (nt != old_t) {
                    t_cur_batch[off + (size_t)col] = nt;
                    loc_moved = 1;
                }
            }
        }
    }
    const i32 any_moved = block_reduce_sum_128(loc_moved, smem_w);
    if (tid == 0 && any_moved == 0) {
        status_batch[node] = 2;
    }
}
