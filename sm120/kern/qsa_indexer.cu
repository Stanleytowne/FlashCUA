// SM120 Custom QSA Decode Indexer (BF16 & FP8 e4m3) + In-Register Radix Top-512.
//
// Exact match to vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py:
//   score[r, c] = sum_{h=0..3} max(0.0, dot(Q[r, h, :], K_cache[page_table[req, c/P], c%P, 0, :]))
//   block_indices[r, 0..511] = top-512 distinct indices in [0, vis), or
//     [0..vis-1, -1..-1] when vis <= 512 (fast short-circuit, zero dot products).
//
// 100% CUDA-Graph safe: fixed grid dimensions independent of runtime visible_blocks.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "pdl.cuh"

namespace {

using u32 = uint32_t;
#define DF __device__ __forceinline__

constexpr int BLOCK_TOPK = 512;
constexpr int HEAD_DIM = 128;
constexpr int NUM_HEADS = 4;
constexpr int INDEXER_WARPS = 4;
constexpr int TOPK_THREADS = 512;
constexpr int TOPK_REG_MAX = 8192;    // <= 16 regs/thread (covers seq <= 32,768 in 1 global read)
constexpr int TOPK_CAND_MAX = 4096;   // SMEM candidate buffer for vis > 8,192

DF uint64_t l2_evict_first() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

DF uint4 ld_v4_ef(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

template <bool IS_FP8>
DF void mma_chunk(float4& z, uint4 a, uint4 b, uint4 q) {
    if constexpr (IS_FP8) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
            : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(q.x), "r"(q.y));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
            : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(q.z), "r"(q.w));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
            : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(q.x), "r"(q.y));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
            : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(q.z), "r"(q.w));
    }
}

// Persistent 1-wave MQA indexer scorer:
//   - Grid: (grid_x, num_requests), Block: 128 threads (4 warps)
//   - Each warp processes 16 compressed K blocks per tile against all DQL*4 Q heads.
//   - Short-circuits immediately with zero Q/K loads when max_visible <= 512.
template <int DQL, bool IS_FP8>
__global__ __launch_bounds__(32 * INDEXER_WARPS, 4)
void qsa_indexer_score_kernel(
    const uint8_t* __restrict__ q_bytes,
    const uint8_t* __restrict__ k_bytes,
    const int* __restrict__ page_table,
    const int* __restrict__ visible_blocks,
    float* __restrict__ logits,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_pt_req,
    int64_t stride_logits_row,
    int num_blocks,
    int page_size,
    int page_table_width,
    int columns) {
    constexpr int ELEM_BYTES = IS_FP8 ? 1 : 2;
    constexpr int NG = (DQL + 1) / 2;       // 1..4 groups of up to 2 query rows (8 Q heads)
    constexpr int N_CHUNKS = IS_FP8 ? 2 : 4; // 64 bytes per chunk (4 lanes x 16B)

    const int req = blockIdx.y;
    const int base_row = req * DQL;

    // Load per-row visible block counts (clamped to [0, columns]).
    int vis[DQL];
    int max_vis = 0;
    #pragma unroll
    for (int r = 0; r < DQL; ++r) {
        int v = visible_blocks[base_row + r];
        if (v < 0) v = 0;
        if (v > columns) v = columns;
        vis[r] = v;
        if (v > max_vis) max_vis = v;
    }

    // Fast short-circuit: when every query row has <= 512 visible blocks,
    // top-512 selects [0..vis-1] directly without scoring a single key.
    if (max_vis <= BLOCK_TOPK) {
        pdl_trigger();
        return;
    }

    const int total_tiles = (max_vis + 15) >> 4;
    const int warp = threadIdx.x >> 5;
    const int first_tile = blockIdx.x * INDEXER_WARPS + warp;
    if (first_tile >= total_tiles) {
        pdl_trigger();
        return;
    }

    // Trigger dependent radix top-512 kernel early so it launches, reads visible_blocks,
    // and zeroes its SMEM histogram while score tiles finish writing logits.
    pdl_trigger();

    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;  // 0..7
    const int tid = lane & 3;   // 0..3

    // Load all DQL*4 Q vectors once into registers (reused across all K tiles).
    uint4 q_frag[NG][N_CHUNKS];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int q_local_row = 2 * g + (gid >> 2);
        const int q_head = gid & 3;
        const bool q_ok = (q_local_row < DQL);
        const uint8_t* qp = q_bytes +
            ((int64_t(base_row + (q_ok ? q_local_row : 0)) * stride_q_row +
              int64_t(q_head) * stride_q_head) * ELEM_BYTES);
        #pragma unroll
        for (int j = 0; j < N_CHUNKS; ++j) {
            q_frag[g][j] = q_ok
                ? *reinterpret_cast<const uint4*>(qp + j * 64 + tid * 16)
                : uint4{0, 0, 0, 0};
        }
    }

    const int* pt_row = page_table + int64_t(req) * stride_pt_req;
    const uint64_t pol = l2_evict_first();
    const int tile_step = gridDim.x * INDEXER_WARPS;

    #pragma unroll 1
    for (int tile = first_tile; tile < total_tiles; tile += tile_step) {
        const int col_base = tile << 4;
        const int col_lo = col_base + gid;
        const int col_hi = col_base + 8 + gid;

        // Resolve physical KV cache byte offsets once per gid (tid == 0) and broadcast.
        int64_t off_lo = -1;
        int64_t off_hi = -1;
        if (tid == 0) {
            if (col_lo < max_vis) {
                int pg = col_lo / page_size;
                int po = col_lo - pg * page_size;
                int phy = (pg < page_table_width) ? pt_row[pg] : -1;
                if (phy >= 0 && phy < num_blocks) {
                    off_lo = (int64_t(phy) * stride_k_block +
                              int64_t(po) * stride_k_token) * ELEM_BYTES;
                }
            }
            if (col_hi < max_vis) {
                int pg = col_hi / page_size;
                int po = col_hi - pg * page_size;
                int phy = (pg < page_table_width) ? pt_row[pg] : -1;
                if (phy >= 0 && phy < num_blocks) {
                    off_hi = (int64_t(phy) * stride_k_block +
                              int64_t(po) * stride_k_token) * ELEM_BYTES;
                }
            }
        }
        off_lo = __shfl_sync(~0u, off_lo, gid * 4);
        off_hi = __shfl_sync(~0u, off_hi, gid * 4);

        float4 acc[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) acc[g] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int j = 0; j < N_CHUNKS; ++j) {
            const int byte_off = j * 64 + tid * 16;
            uint4 k_lo = (off_lo >= 0) ? ld_v4_ef(k_bytes + off_lo + byte_off, pol)
                                       : uint4{0, 0, 0, 0};
            uint4 k_hi = (off_hi >= 0) ? ld_v4_ef(k_bytes + off_hi + byte_off, pol)
                                       : uint4{0, 0, 0, 0};
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                mma_chunk<IS_FP8>(acc[g], k_lo, k_hi, q_frag[g][j]);
            }
        }

        // ReLU + sum across 4 heads via a single XOR-1 shuffle; coalesced 16-float store per row.
        const int store_col = col_base + ((tid & 1) << 3) + gid;
        const int half_sel = tid >> 1;  // 0 for row 2*g, 1 for row 2*g + 1
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            float s_lo = fmaxf(acc[g].x, 0.f) + fmaxf(acc[g].y, 0.f);
            float s_hi = fmaxf(acc[g].z, 0.f) + fmaxf(acc[g].w, 0.f);
            s_lo += __shfl_xor_sync(~0u, s_lo, 1);
            s_hi += __shfl_xor_sync(~0u, s_hi, 1);
            const float val = (tid & 1) ? s_hi : s_lo;
            const int local_r = 2 * g + half_sel;
            if (local_r < DQL && store_col < vis[local_r]) {
                logits[int64_t(base_row + local_r) * stride_logits_row + store_col] = val;
            }
        }
    }
}

// Order-preserving float32 -> uint32 map (immune to --use_fast_math NaN/Inf assumptions).
// NaN maps to 0 (lowest); -0.0f and +0.0f both map to 0x80000000u.
DF u32 float_to_ordered(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    u32 mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

DF void warp_add_bin(u32* sm_hist, int bin, u32 cnt, int lane) {
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        cnt += __shfl_xor_sync(~0u, cnt, sh);
    }
    if (lane == 0 && cnt > 0u) {
        atomicAdd(&sm_hist[bin], cnt);
    }
}

// Parallel descending prefix scan over BINS (2048 or 1024) using 512 threads.
// Finds the unique threshold bin T where:
//   sum_{b > T} hist[b] < need <= sum_{b >= T} hist[b].
template <int BINS>
DF void find_threshold(
    const u32* sm_hist,
    u32* sm_warp,
    u32& sm_thresh,
    u32& sm_gt_cnt,
    u32& sm_eq_cnt,
    u32 need,
    int tid) {
    constexpr int E = BINS / TOPK_THREADS;  // 4 for 2048, 2 for 1024
    const int warp = tid >> 5;
    const int lane = tid & 31;

    u32 vals[E];
    u32 tsum = 0u;
    #pragma unroll
    for (int k = 0; k < E; ++k) {
        vals[k] = sm_hist[(BINS - 1) - (tid * E + k)];
        tsum += vals[k];
    }

    u32 wscan = tsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        u32 n = __shfl_up_sync(~0u, wscan, off);
        if (lane >= off) wscan += n;
    }
    if (lane == 31) sm_warp[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        u32 v = (lane < 16) ? sm_warp[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            u32 n = __shfl_up_sync(~0u, v, off);
            if (lane >= off) v += n;
        }
        if (lane < 16) sm_warp[lane] = v;
    }
    __syncthreads();

    const u32 warp_base = (warp > 0) ? sm_warp[warp - 1] : 0u;
    u32 excl = warp_base + (wscan - tsum);
    #pragma unroll
    for (int k = 0; k < E; ++k) {
        u32 next_excl = excl + vals[k];
        if (excl < need && next_excl >= need) {
            sm_thresh = static_cast<u32>((BINS - 1) - (tid * E + k));
            sm_gt_cnt = excl;
            sm_eq_cnt = vals[k];
        }
        excl = next_excl;
    }
    __syncthreads();
}

template <typename Fn>
DF void scan_logits_row(const float* __restrict__ row_ptr, int vis, int tid, Fn&& fn) {
    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
        const int vis4 = vis & ~3;
        for (int c4 = tid * 4; c4 < vis4; c4 += TOPK_THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(row_ptr + c4);
            fn(float_to_ordered(v.x), c4);
            fn(float_to_ordered(v.y), c4 + 1);
            fn(float_to_ordered(v.z), c4 + 2);
            fn(float_to_ordered(v.w), c4 + 3);
        }
        if (tid < (vis - vis4)) {
            int c = vis4 + tid;
            fn(float_to_ordered(row_ptr[c]), c);
        }
    } else {
        for (int c = tid; c < vis; c += TOPK_THREADS) {
            fn(float_to_ordered(row_ptr[c]), c);
        }
    }
}

// 1-CTA-per-row Exact Radix Top-512 (512 threads):
//   - vis <= 512: instant short-circuit [0..vis-1, -1..-1]
//   - 512 < vis <= 8192 (seq <= 32K): 1 global read into registers (<= 16 regs/thread) + exact 3-pass SMEM radix
//   - vis > 8192 (seq 32K..131K+): 2-pass vectorized float4 + SMEM candidate gathering (4096 cap),
//     with exact multi-pass fallback for degenerate >4096 ties.
__global__ __launch_bounds__(TOPK_THREADS, 2)
void qsa_radix_top512_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ visible_blocks,
    int* __restrict__ block_indices,
    int64_t stride_logits_row,
    int64_t stride_out_row,
    int columns) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    int vis = visible_blocks[row];
    if (vis < 0) vis = 0;
    if (vis > columns) vis = columns;

    int* out_row = block_indices + int64_t(row) * stride_out_row;

    // Case 1: Fast short-circuit (seq <= 2048 -> vis <= 512).
    if (vis <= BLOCK_TOPK) {
        out_row[tid] = (tid < vis) ? tid : -1;
        return;
    }

    __shared__ u32 sm_hist[2048];
    __shared__ int sm_out[BLOCK_TOPK];
    __shared__ u32 sm_cand_key[TOPK_CAND_MAX];
    __shared__ int sm_cand_idx[TOPK_CAND_MAX];
    __shared__ u32 sm_warp[16];
    __shared__ u32 sm_thresh;
    __shared__ u32 sm_gt_cnt;
    __shared__ u32 sm_eq_cnt;
    __shared__ u32 sm_gt_pos;
    __shared__ u32 sm_tie_pos;
    __shared__ u32 sm_cand_pos;

    const float* row_ptr = logits + int64_t(row) * stride_logits_row;

    // Zero 2048-bin histogram while waiting for score kernel logits via PDL.
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
    if (tid == 0) {
        sm_gt_pos = 0u;
        sm_tie_pos = 0u;
        sm_cand_pos = 0u;
    }
    pdl_wait();
    __syncthreads();

    // Case 2: In-register fast path (512 < vis <= 8192 -> seq <= 32,768).
    // Reads logits from global/L2 memory EXACTLY ONCE!
    if (vis <= TOPK_REG_MAX) {
        constexpr int MAX_ITEMS = TOPK_REG_MAX / TOPK_THREADS;  // 16
        u32 keys[MAX_ITEMS];
        int n_local = 0;
        u32 zero_cnt = 0u;

        // Pass 1: Load once + 11-bit top histogram (bits 31..21).
        #pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            int c = i * TOPK_THREADS + tid;
            if (c < vis) {
                u32 k = float_to_ordered(row_ptr[c]);
                keys[i] = k;
                n_local = i + 1;
                if (k == 0x80000000u) {
                    zero_cnt++;
                } else {
                    atomicAdd(&sm_hist[k >> 21], 1u);
                }
            }
        }
        warp_add_bin(sm_hist, 1024, zero_cnt, lane);
        __syncthreads();

        find_threshold<2048>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, BLOCK_TOPK, tid);
        const u32 T1 = sm_thresh;
        const u32 gt1 = sm_gt_cnt;
        const u32 eq1 = sm_eq_cnt;

        if (gt1 + eq1 == BLOCK_TOPK) {
            for (int i = 0; i < n_local; ++i) {
                if ((keys[i] >> 21) >= T1) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = i * TOPK_THREADS + tid;
                }
            }
            __syncthreads();
            out_row[tid] = sm_out[tid];
            return;
        }

        // Pass 2 (in registers): collect b1 > T1, histogram b1 == T1 on bits 20..10.
        #pragma unroll
        for (int i = 0; i < 4; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
        __syncthreads();

        u32 z2 = 0u;
        for (int i = 0; i < n_local; ++i) {
            u32 k = keys[i];
            u32 b1 = k >> 21;
            if (b1 > T1) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = i * TOPK_THREADS + tid;
            } else if (b1 == T1) {
                if (k == 0x80000000u) {
                    z2++;
                } else {
                    atomicAdd(&sm_hist[(k >> 10) & 2047u], 1u);
                }
            }
        }
        if (T1 == 1024u) warp_add_bin(sm_hist, 0, z2, lane);
        __syncthreads();

        const u32 need2 = BLOCK_TOPK - gt1;
        find_threshold<2048>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need2, tid);
        const u32 T2 = sm_thresh;
        const u32 gt2 = sm_gt_cnt;
        const u32 eq2 = sm_eq_cnt;

        if (gt2 + eq2 == need2) {
            for (int i = 0; i < n_local; ++i) {
                u32 k = keys[i];
                if ((k >> 21) == T1 && ((k >> 10) & 2047u) >= T2) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = i * TOPK_THREADS + tid;
                }
            }
            __syncthreads();
            out_row[tid] = sm_out[tid];
            return;
        }

        // Pass 3 (in registers): collect b2 > T2, histogram b2 == T2 on bits 9..0.
        #pragma unroll
        for (int i = 0; i < 2; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
        __syncthreads();

        u32 z3 = 0u;
        for (int i = 0; i < n_local; ++i) {
            u32 k = keys[i];
            if ((k >> 21) == T1) {
                u32 b2 = (k >> 10) & 2047u;
                if (b2 > T2) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = i * TOPK_THREADS + tid;
                } else if (b2 == T2) {
                    if (k == 0x80000000u) {
                        z3++;
                    } else {
                        atomicAdd(&sm_hist[k & 1023u], 1u);
                    }
                }
            }
        }
        if (T1 == 1024u && T2 == 0u) warp_add_bin(sm_hist, 0, z3, lane);
        __syncthreads();

        const u32 out_cnt2 = gt1 + gt2;
        const u32 need3 = BLOCK_TOPK - out_cnt2;
        find_threshold<1024>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need3, tid);
        const u32 T3 = sm_thresh;
        const u32 gt3 = sm_gt_cnt;
        const u32 tie_budget = need3 - gt3;

        for (int i = 0; i < n_local; ++i) {
            u32 k = keys[i];
            if ((k >> 21) == T1 && ((k >> 10) & 2047u) == T2) {
                u32 b3 = k & 1023u;
                if (b3 > T3) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = i * TOPK_THREADS + tid;
                } else if (b3 == T3) {
                    u32 tp = atomicAdd(&sm_tie_pos, 1u);
                    if (tp < tie_budget) {
                        sm_out[out_cnt2 + gt3 + tp] = i * TOPK_THREADS + tid;
                    }
                }
            }
        }
        __syncthreads();
        out_row[tid] = sm_out[tid];
        return;
    }

    // Case 3: Large-context path (vis > 8192, e.g., seq 32K..131K+).
    // Pass 1: Vectorized global scan for bits 31..21.
    u32 zero_cnt = 0u;
    scan_logits_row(row_ptr, vis, tid, [&](u32 k, int /*c*/) {
        if (k == 0x80000000u) {
            zero_cnt++;
        } else {
            atomicAdd(&sm_hist[k >> 21], 1u);
        }
    });
    warp_add_bin(sm_hist, 1024, zero_cnt, lane);
    __syncthreads();

    find_threshold<2048>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, BLOCK_TOPK, tid);
    const u32 T1 = sm_thresh;
    const u32 gt1 = sm_gt_cnt;
    const u32 eq1 = sm_eq_cnt;

    if (gt1 + eq1 == BLOCK_TOPK) {
        scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
            if ((k >> 21) >= T1) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
            }
        });
        __syncthreads();
        out_row[tid] = sm_out[tid];
        return;
    }

    // Reset Pass 2 histogram.
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
    __syncthreads();

    // Sub-case 3A (common): <= 4096 candidates in T1 -> gather into SMEM on Pass 2,
    // finishing Pass 2 & Pass 3 entirely in SMEM with ZERO further global reads.
    if (eq1 <= TOPK_CAND_MAX) {
        u32 z2 = 0u;
        scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
            u32 b1 = k >> 21;
            if (b1 > T1) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
            } else if (b1 == T1) {
                u32 p = atomicAdd(&sm_cand_pos, 1u);
                sm_cand_key[p] = k;
                sm_cand_idx[p] = c;
                if (k == 0x80000000u) {
                    z2++;
                } else {
                    atomicAdd(&sm_hist[(k >> 10) & 2047u], 1u);
                }
            }
        });
        if (T1 == 1024u) warp_add_bin(sm_hist, 0, z2, lane);
        __syncthreads();

        const int ncand = static_cast<int>(sm_cand_pos);
        const u32 need2 = BLOCK_TOPK - gt1;
        find_threshold<2048>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need2, tid);
        const u32 T2 = sm_thresh;
        const u32 gt2 = sm_gt_cnt;
        const u32 eq2 = sm_eq_cnt;

        if (gt2 + eq2 == need2) {
            for (int p = tid; p < ncand; p += TOPK_THREADS) {
                if (((sm_cand_key[p] >> 10) & 2047u) >= T2) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = sm_cand_idx[p];
                }
            }
            __syncthreads();
            out_row[tid] = sm_out[tid];
            return;
        }

        // Pass 3 in SMEM (bits 9..0).
        #pragma unroll
        for (int i = 0; i < 2; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
        __syncthreads();

        u32 z3 = 0u;
        for (int p = tid; p < ncand; p += TOPK_THREADS) {
            u32 k = sm_cand_key[p];
            u32 b2 = (k >> 10) & 2047u;
            if (b2 > T2) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = sm_cand_idx[p];
            } else if (b2 == T2) {
                if (k == 0x80000000u) {
                    z3++;
                } else {
                    atomicAdd(&sm_hist[k & 1023u], 1u);
                }
            }
        }
        if (T1 == 1024u && T2 == 0u) warp_add_bin(sm_hist, 0, z3, lane);
        __syncthreads();

        const u32 out_cnt2 = gt1 + gt2;
        const u32 need3 = BLOCK_TOPK - out_cnt2;
        find_threshold<1024>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need3, tid);
        const u32 T3 = sm_thresh;
        const u32 gt3 = sm_gt_cnt;
        const u32 tie_budget = need3 - gt3;

        for (int p = tid; p < ncand; p += TOPK_THREADS) {
            u32 k = sm_cand_key[p];
            if (((k >> 10) & 2047u) == T2) {
                u32 b3 = k & 1023u;
                if (b3 > T3) {
                    sm_out[atomicAdd(&sm_gt_pos, 1u)] = sm_cand_idx[p];
                } else if (b3 == T3) {
                    u32 tp = atomicAdd(&sm_tie_pos, 1u);
                    if (tp < tie_budget) {
                        sm_out[out_cnt2 + gt3 + tp] = sm_cand_idx[p];
                    }
                }
            }
        }
        __syncthreads();
        out_row[tid] = sm_out[tid];
        return;
    }

    // Sub-case 3B (rare: > 4096 candidates share top-11 bits, e.g. massive all-zero ties).
    u32 z2 = 0u;
    scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
        u32 b1 = k >> 21;
        if (b1 > T1) {
            sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
        } else if (b1 == T1) {
            if (k == 0x80000000u) {
                z2++;
            } else {
                atomicAdd(&sm_hist[(k >> 10) & 2047u], 1u);
            }
        }
    });
    if (T1 == 1024u) warp_add_bin(sm_hist, 0, z2, lane);
    __syncthreads();

    const u32 need2 = BLOCK_TOPK - gt1;
    find_threshold<2048>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need2, tid);
    const u32 T2 = sm_thresh;
    const u32 gt2 = sm_gt_cnt;
    const u32 eq2 = sm_eq_cnt;

    if (gt2 + eq2 == need2) {
        scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
            if ((k >> 21) == T1 && ((k >> 10) & 2047u) >= T2) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
            }
        });
        __syncthreads();
        out_row[tid] = sm_out[tid];
        return;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) sm_hist[i * TOPK_THREADS + tid] = 0u;
    __syncthreads();

    u32 z3 = 0u;
    scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
        if ((k >> 21) == T1) {
            u32 b2 = (k >> 10) & 2047u;
            if (b2 > T2) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
            } else if (b2 == T2) {
                if (k == 0x80000000u) {
                    z3++;
                } else {
                    atomicAdd(&sm_hist[k & 1023u], 1u);
                }
            }
        }
    });
    if (T1 == 1024u && T2 == 0u) warp_add_bin(sm_hist, 0, z3, lane);
    __syncthreads();

    const u32 out_cnt2 = gt1 + gt2;
    const u32 need3 = BLOCK_TOPK - out_cnt2;
    find_threshold<1024>(sm_hist, sm_warp, sm_thresh, sm_gt_cnt, sm_eq_cnt, need3, tid);
    const u32 T3 = sm_thresh;
    const u32 gt3 = sm_gt_cnt;
    const u32 tie_budget = need3 - gt3;

    scan_logits_row(row_ptr, vis, tid, [&](u32 k, int c) {
        if ((k >> 21) == T1 && ((k >> 10) & 2047u) == T2) {
            u32 b3 = k & 1023u;
            if (b3 > T3) {
                sm_out[atomicAdd(&sm_gt_pos, 1u)] = c;
            } else if (b3 == T3) {
                u32 tp = atomicAdd(&sm_tie_pos, 1u);
                if (tp < tie_budget) {
                    sm_out[out_cnt2 + gt3 + tp] = c;
                }
            }
        }
    });
    __syncthreads();
    out_row[tid] = sm_out[tid];
}

template <bool IS_FP8>
int launch_score(
    cudaStream_t stream,
    int num_requests,
    int dql,
    int num_blocks,
    int page_size,
    int page_table_width,
    const void* q,
    const void* k_cache,
    const int* page_table,
    const int* visible_blocks,
    float* logits,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_pt_req,
    int64_t stride_logits_row) {
    const int columns = page_table_width * page_size;
    // Cap total CTAs to <= 160 (1 wave on 188-SM RTX PRO 6000) so there is zero
    // multi-wave launch overhead, while staying 100% CUDA-Graph safe.
    const int max_needed_ctas = (columns + 63) / 64;
    const int budget_per_req = max(1, 160 / num_requests);
    const int grid_x = min(max_needed_ctas, budget_per_req);
    const dim3 grid(grid_x, num_requests);
    const dim3 block(32 * INDEXER_WARPS);
    const auto* qb = static_cast<const uint8_t*>(q);
    const auto* kb = static_cast<const uint8_t*>(k_cache);

    #define LAUNCH_DQL(D) \
        qsa_indexer_score_kernel<D, IS_FP8><<<grid, block, 0, stream>>>( \
            qb, kb, page_table, visible_blocks, logits, \
            stride_q_row, stride_q_head, stride_k_block, stride_k_token, \
            stride_pt_req, stride_logits_row, \
            num_blocks, page_size, page_table_width, columns)
    switch (dql) {
        case 1: LAUNCH_DQL(1); break;
        case 2: LAUNCH_DQL(2); break;
        case 3: LAUNCH_DQL(3); break;
        case 4: LAUNCH_DQL(4); break;
        case 5: LAUNCH_DQL(5); break;
        case 6: LAUNCH_DQL(6); break;
        case 7: LAUNCH_DQL(7); break;
        case 8: LAUNCH_DQL(8); break;
        default: return -2;
    }
    #undef LAUNCH_DQL
    return 0;
}

}  // namespace

extern "C" int qsa_radix_top512(
    cudaStream_t stream,
    int rows,
    int columns,
    const float* logits,
    const int* visible_blocks,
    int* block_indices,
    int64_t stride_logits_row,
    int64_t stride_out_row) {
    if (rows < 1 || columns < 1 || stride_logits_row < columns || stride_out_row < BLOCK_TOPK) {
        return -1;
    }
    qsa_radix_top512_kernel<<<rows, TOPK_THREADS, 0, stream>>>(
        logits, visible_blocks, block_indices, stride_logits_row, stride_out_row, columns);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qsa_select_decode(
    cudaStream_t stream,
    int num_requests,
    int dql,
    int num_blocks,
    int page_size,
    int page_table_width,
    int is_fp8,
    const void* q,
    const void* k_cache,
    const int* page_table,
    const int* visible_blocks,
    float* logits,
    int* block_indices,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_pt_req,
    int64_t stride_logits_row,
    int64_t stride_out_row) {
    if (num_requests < 1 || dql < 1 || dql > 8 ||
        num_blocks < 1 || page_size < 1 || page_table_width < 1) {
        return -1;
    }
    const int columns = page_table_width * page_size;
    if (stride_logits_row < columns || stride_out_row < BLOCK_TOPK) {
        return -1;
    }
    int rc = is_fp8
        ? launch_score<true>(
            stream, num_requests, dql, num_blocks, page_size, page_table_width,
            q, k_cache, page_table, visible_blocks, logits,
            stride_q_row, stride_q_head, stride_k_block, stride_k_token,
            stride_pt_req, stride_logits_row)
        : launch_score<false>(
            stream, num_requests, dql, num_blocks, page_size, page_table_width,
            q, k_cache, page_table, visible_blocks, logits,
            stride_q_row, stride_q_head, stride_k_block, stride_k_token,
            stride_pt_req, stride_logits_row);
    if (rc) return rc;

    const int rows = num_requests * dql;
    cudaError_t err = pdl_launch(
        dim3(rows), dim3(TOPK_THREADS), 0, stream,
        qsa_radix_top512_kernel,
        logits, visible_blocks, block_indices, stride_logits_row, stride_out_row, columns);
    return static_cast<int>(err != cudaSuccess ? err : cudaGetLastError());
}
