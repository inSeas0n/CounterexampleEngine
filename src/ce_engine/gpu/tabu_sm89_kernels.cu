// Tier-A Persistent SMEM Bit-Packed Tabu & Rank-1 Edge Screening Kernels for Ada sm_89.
// Compiled standalone via Ollama NVRTC 13.0 (`--gpu-architecture=sm_89`, NO `-O3`).
//
// Strict SMEM & stack invariants:
//   - N <= 512 (<= 8 uint64 words/row -> <= 32 KiB adjacency)
//   - K <= 8 extreme eigenpairs only (<= 16 KiB eigvecs; ZERO dense Q in SMEM!)
//   - Total dynamic SMEM at (N=512, K=8) = 51,744 B <= 52,224 B (51 KiB)
//   - Purely iterative __device__ helpers (stays well inside 1024 B default stack)
//   - Double-barrier __syncthreads() around all shared-memory reductions

typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ int bit_test_row(const u64* row, int j) {
    return (int)((row[j >> 6] >> (j & 63)) & 1ULL);
}

__device__ __forceinline__ void bit_flip_sym(u64* adj, int words, int u, int v) {
    adj[u * words + (v >> 6)] ^= (1ULL << (v & 63));
    adj[v * words + (u >> 6)] ^= (1ULL << (u & 63));
}

__device__ __forceinline__ int common_neighbors_popc(
    const u64* adj,
    int words,
    int u,
    int v
) {
    const u64* ru = adj + u * words;
    const u64* rv = adj + v * words;
    int acc = 0;
    for (int w = 0; w < words; ++w) {
        acc += __popcll(ru[w] & rv[w]);
    }
    return acc;
}

__device__ __forceinline__ u32 xorshift32(u32& state) {
    u32 x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

__device__ __forceinline__ float block_sum_f32(
    float val,
    float* warp_buf,
    int tid,
    int nthreads
) {
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(mask, val, off);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (nthreads + 31) >> 5;
    __syncthreads();
    if (lane == 0) {
        warp_buf[wid] = val;
    }
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        float v = (lane < nwarps) ? warp_buf[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(mask, v, off);
        }
        if (lane == 0) {
            warp_buf[0] = v;
        }
    }
    __syncthreads();
    out = warp_buf[0];
    __syncthreads();
    return out;
}

// 2-step warm bit-masked SpMV + Modified Gram-Schmidt for top-K eigenpairs (K <= 8).
// Uses ONLY SMEM bit-packed adj + eigvecs[K*N] (no dense N x N FP32 matrix).
__device__ void warm_spmv_refresh_topk(
    const u64* adj,
    float* eigvecs,
    float* eigvals,
    float* warp_buf,
    int n,
    int words,
    int k,
    int n_sweeps,
    int tid,
    int nthreads
) {
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        for (int c = 0; c < k; ++c) {
            float* vc = eigvecs + c * n;
            // Compute w_i = (A * vc)_i in-register per thread slice, then store to
            // a temporary register-chunked pass via small chunk buffer? Since n <= 512
            // and nthreads >= 128, each thread owns <= 4 rows -> store in local array[4]!
            float w_loc[4];
            int idx_loc[4];
            int cnt = 0;
            for (int i = tid; i < n && cnt < 4; i += nthreads) {
                const u64* ri = adj + i * words;
                float acc = 0.0f;
                for (int w = 0; w < words; ++w) {
                    u64 bits = ri[w];
                    int base = w << 6;
                    while (bits != 0ULL) {
                        int b = __ffsll((long long)bits) - 1;
                        acc += vc[base + b];
                        bits &= (bits - 1ULL);
                    }
                }
                w_loc[cnt] = acc;
                idx_loc[cnt] = i;
                ++cnt;
            }

            // Rayleigh quotient lambda_c = vc^T (A vc)
            float rq_part = 0.0f;
            for (int t = 0; t < cnt; ++t) {
                rq_part += vc[idx_loc[t]] * w_loc[t];
            }
            float rq = block_sum_f32(rq_part, warp_buf, tid, nthreads);
            if (tid == 0) {
                eigvals[c] = rq;
            }
            __syncthreads();

            // Write A*vc back into vc (shifted by +0.5*vc for damped convergence)
            for (int t = 0; t < cnt; ++t) {
                vc[idx_loc[t]] = w_loc[t] + 0.25f * vc[idx_loc[t]];
            }
            __syncthreads();

            // Orthogonalize vc against previous vectors 0 .. c-1
            for (int p = 0; p < c; ++p) {
                const float* vp = eigvecs + p * n;
                float dot_part = 0.0f;
                for (int t = 0; t < cnt; ++t) {
                    int i = idx_loc[t];
                    dot_part += vc[i] * vp[i];
                }
                float dot_val = block_sum_f32(dot_part, warp_buf, tid, nthreads);
                for (int t = 0; t < cnt; ++t) {
                    int i = idx_loc[t];
                    vc[i] -= dot_val * vp[i];
                }
                __syncthreads();
            }

            // Normalize vc
            float norm_part = 0.0f;
            for (int t = 0; t < cnt; ++t) {
                float val = vc[idx_loc[t]];
                norm_part += val * val;
            }
            float norm2 = block_sum_f32(norm_part, warp_buf, tid, nthreads);
            float inv_n = (norm2 > 1e-20f) ? rsqrtf(norm2) : (1.0f / sqrtf((float)n));
            for (int t = 0; t < cnt; ++t) {
                vc[idx_loc[t]] *= inv_n;
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void tabu_spectral_screen_sm89(
    u64* __restrict__ g_adj,           // [B, N * words] bit-packed symmetric graphs
    float* __restrict__ g_eigvecs,     // [B, K * N] warm-start/output top-K eigenvectors
    float* __restrict__ g_best_scores, // [B] best surrogate score per chain
    float* __restrict__ g_best_lam1,   // [B] best top eigenvalue estimate per chain
    int n,
    int words,
    int k,
    int num_iters,
    float w_lam1,
    float w_deg,
    float w_tri,
    int forbid_triangles,
    u32 base_seed
) {
    if (n <= 2 || n > 512 || words <= 0 || words > 8 || k <= 0 || k > 8) {
        return;
    }

    extern __shared__ unsigned char smem_raw[];
    // Exact byte-aligned SMEM layout (<= 51,744 B at N=512, K=8):
    //   [adj: N*words*8] [eigvecs: K*N*4] [deg: N*4] [tabu: 64*4]
    //   [warp_val: 32*4] [warp_idx: 32*4] [eigvals: 8*4]
    size_t off = 0;
    u64* adj = (u64*)(smem_raw + off);
    off += (size_t)n * (size_t)words * sizeof(u64);
    float* eigvecs = (float*)(smem_raw + off);
    off += (size_t)k * (size_t)n * sizeof(float);
    int* deg = (int*)(smem_raw + off);
    off += (size_t)n * sizeof(int);
    int* tabu_ring = (int*)(smem_raw + off);
    off += 64u * sizeof(int);
    float* warp_val = (float*)(smem_raw + off);
    off += 32u * sizeof(float);
    int* warp_idx = (int*)(smem_raw + off);
    off += 32u * sizeof(int);
    float* eigvals = (float*)(smem_raw + off);

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;

    // Load chain adjacency and initial vectors into SMEM
    u64* my_adj = g_adj + (size_t)bid * (size_t)n * (size_t)words;
    float* my_eigs = g_eigvecs + (size_t)bid * (size_t)k * (size_t)n;
    for (int idx = tid; idx < n * words; idx += nthreads) {
        adj[idx] = my_adj[idx];
    }
    for (int idx = tid; idx < k * n; idx += nthreads) {
        eigvecs[idx] = my_eigs[idx];
    }
    if (tid < 64) {
        tabu_ring[tid] = -1;
    }
    __syncthreads();

    // Compute exact vertex degrees via __popcll
    for (int i = tid; i < n; i += nthreads) {
        int d = 0;
        const u64* ri = adj + i * words;
        for (int w = 0; w < words; ++w) {
            d += __popcll(ri[w]);
        }
        deg[i] = d;
    }
    __syncthreads();

    // Initial warm SpMV refresh (4 sweeps)
    warm_spmv_refresh_topk(adj, eigvecs, eigvals, warp_val, n, words, k, 4, tid, nthreads);

    float total_deg_part = 0.0f;
    for (int i = tid; i < n; i += nthreads) {
        total_deg_part += (float)deg[i];
    }
    float total_deg = block_sum_f32(total_deg_part, warp_val, tid, nthreads);

    float cur_score = w_lam1 * eigvals[0] + w_deg * (total_deg / (float)n);
    float best_score = cur_score;
    float best_lam1 = eigvals[0];
    int tabu_head = 0;
    u32 rng = base_seed ^ (u32)(bid * 2654435761u + tid * 2246822519u + 1u);

    const int total_pairs = (n * (n - 1)) >> 1;
    const int stride_pairs = (total_pairs > 2048) ? ((total_pairs + 2047) / 2048) : 1;

    for (int iter = 0; iter < num_iters; ++iter) {
        float local_best = 1e30f;
        int local_best_pair = -1;

        int start_offset = (stride_pairs > 1) ? (int)(xorshift32(rng) % (u32)stride_pairs) : 0;
        const float* v0 = eigvecs;

        // Pass 1: Parallel rank-1 Rayleigh + __popcll triangle screen over candidate edges
        for (int p = tid * stride_pairs + start_offset; p < total_pairs; p += nthreads * stride_pairs) {
            // Map linear pair index p -> (u, v) with 0 <= u < v < n
            // Solve v*(v-1)/2 <= p iteratively via float sqrtf estimate
            int v = (int)(0.5f * (1.0f + sqrtf(1.0f + 8.0f * (float)p)));
            while (((v * (v - 1)) >> 1) > p) --v;
            while ((((v + 1) * v) >> 1) <= p) ++v;
            int u = p - ((v * (v - 1)) >> 1);
            if (u < 0 || u >= v || v >= n) continue;

            int packed = (u << 16) | v;
            int is_tabu = 0;
            for (int t = 0; t < 64; ++t) {
                if (tabu_ring[t] == packed) {
                    is_tabu = 1;
                    break;
                }
            }
            if (is_tabu) continue;

            int has_e = bit_test_row(adj + u * words, v);
            float sign = has_e ? -1.0f : 1.0f;
            int cn = common_neighbors_popc(adj, words, u, v);
            if (forbid_triangles && !has_e && cn > 0) {
                continue;
            }
            // 1st-order Rayleigh perturbation delta lambda_1 = 2 * s * v0[u] * v0[v]
            float d_lam = 2.0f * sign * v0[u] * v0[v];
            float d_deg = (2.0f * sign) / (float)n;
            float d_tri = sign * (float)cn;
            float d_obj = w_lam1 * d_lam + w_deg * d_deg + w_tri * d_tri;
            if (d_obj < local_best) {
                local_best = d_obj;
                local_best_pair = packed;
            }
        }

        // Parallel argmin reduction across block (double-barrier safe)
        unsigned mask = 0xffffffffu;
        for (int off_s = 16; off_s > 0; off_s >>= 1) {
            float other_v = __shfl_down_sync(mask, local_best, off_s);
            int other_p = __shfl_down_sync(mask, local_best_pair, off_s);
            if (other_v < local_best) {
                local_best = other_v;
                local_best_pair = other_p;
            }
        }
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = (nthreads + 31) >> 5;
        __syncthreads();
        if (lane == 0) {
            warp_val[wid] = local_best;
            warp_idx[wid] = local_best_pair;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < nwarps) ? warp_val[lane] : 1e30f;
            int bp = (lane < nwarps) ? warp_idx[lane] : -1;
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                float ov = __shfl_down_sync(mask, bv, off_s);
                int op = __shfl_down_sync(mask, bp, off_s);
                if (ov < bv) {
                    bv = ov;
                    bp = op;
                }
            }
            if (lane == 0) {
                warp_val[0] = bv;
                warp_idx[0] = bp;
            }
        }
        __syncthreads();

        int chosen = warp_idx[0];
        if (chosen < 0) {
            break;
        }
        int bu = chosen >> 16;
        int bv = chosen & 0xffff;

        // Pass 2: Apply flip + update degrees + 2-step warm bit-masked SpMV refresh
        if (tid == 0) {
            int had = bit_test_row(adj + bu * words, bv);
            int ds = had ? -1 : 1;
            bit_flip_sym(adj, words, bu, bv);
            deg[bu] += ds;
            deg[bv] += ds;
            tabu_ring[tabu_head] = chosen;
            tabu_head = (tabu_head + 1) & 63;
            total_deg += (float)(2 * ds);
        }
        __syncthreads();

        warm_spmv_refresh_topk(adj, eigvecs, eigvals, warp_val, n, words, k, 2, tid, nthreads);

        cur_score = w_lam1 * eigvals[0] + w_deg * (total_deg / (float)n);
        if (cur_score < best_score) {
            best_score = cur_score;
            best_lam1 = eigvals[0];
            for (int idx = tid; idx < n * words; idx += nthreads) {
                my_adj[idx] = adj[idx];
            }
            for (int idx = tid; idx < k * n; idx += nthreads) {
                my_eigs[idx] = eigvecs[idx];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_best_scores[bid] = best_score;
        g_best_lam1[bid] = best_lam1;
    }
}

// Companion fused kernel: exact rank-1 all-pairs Rayleigh delta + common-neighbor count.
extern "C" __global__ void rank1_edge_screen_sm89(
    const u64* __restrict__ g_adj,  // [N * words]
    const float* __restrict__ g_v,  // [N]
    float* __restrict__ out_delta,  // [N * N]
    int* __restrict__ out_cn,       // [N * N]
    int n,
    int words
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n * n;
    if (idx >= total) return;
    int u = idx / n;
    int v = idx - u * n;
    if (u == v) {
        out_delta[idx] = 0.0f;
        out_cn[idx] = 0;
        return;
    }
    int has_e = bit_test_row(g_adj + u * words, v);
    float s = has_e ? -1.0f : 1.0f;
    out_delta[idx] = 2.0f * s * g_v[u] * g_v[v];
    out_cn[idx] = common_neighbors_popc(g_adj, words, u, v);
}
