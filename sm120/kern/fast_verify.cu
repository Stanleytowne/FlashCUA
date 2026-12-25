// Mathematically exact single-request Top-K / Top-P + Block / Standard Verifier
// for FlashCUA SM120.
//
// Exploits two exact invariants:
// 1. When top_k <= 256 (Live: top_k=20, top_p=0.95) and top_k + num_bias <= R,
//    all non-zero target probability mass P_i(v) > 0 lives inside the R exact
//    BF16 candidates already extracted by head.py (plus any biased token IDs).
// 2. For every token v with P_i(v) == 0, max(0, p * P_i(v) - Q_i(v)) == 0
//    identically. Thus both Sun et al. (2024) block-verification residual mass
//    and residual Gumbel resampling depend ONLY on the <= top_k kept target
//    tokens plus Q_i(x_i) at the K drafted tokens and draft_lse[0..K-1].
//
// Uses bit-exact Philox 4x32-10 (matching Triton tl_rand32) and Murmur3
// Gumbel-max noise (matching vLLM gumbel.py). Safe under nvcc --use_fast_math
// via IEEE bit checks, __fdiv_rn, and double-precision small-set reductions.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>
#include "pdl.cuh"

namespace fc_verify {

using bf = __nv_bfloat16;

constexpr int MAX_K = 8;
constexpr int MAX_STEPS = MAX_K + 1;
constexpr int MAX_R = 2048;
constexpr int MAX_BIAS = 128;
constexpr int MAX_CAND = MAX_R + MAX_BIAS + 1; // 2177
constexpr int MAX_TOPK = 256;
constexpr int MAX_SPLITS = 64;
constexpr int LSE_THREADS = 256;
constexpr int VERIFY_THREADS = 512;
constexpr int VERIFY_WARPS = VERIFY_THREADS / 32; // 16

constexpr int FLAG_USE_BLOCK = 1 << 0;
constexpr int FLAG_USE_FP64 = 1 << 1;
constexpr int FLAG_TARGET_FP32 = 1 << 2;
constexpr int FLAG_DRAFT_FP32 = 1 << 3;
constexpr int FLAG_TOP_IDX_I64 = 1 << 4;
constexpr int FLAG_LOGITS_IDX_I64 = 1 << 5;

// ---- IEEE-754 bit-exact helpers (immune to --use_fast_math) ----

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f64(double x) {
    uint64_t u = static_cast<uint64_t>(__double_as_longlong(x));
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__device__ __forceinline__ bool is_nan_f32(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool is_neg_inf_f32(float x) {
    return __float_as_uint(x) == 0xFF800000u;
}

__device__ __forceinline__ bool is_pos_inf_f32(float x) {
    return __float_as_uint(x) == 0x7F800000u;
}

// Maps float -> uint32_t such that smaller uint32_t == larger float.
// Normalizes -0.0f to +0.0f; maps NaN to 0xFFFFFFFFu (strictly after -inf).
__device__ __forceinline__ uint32_t float_to_ordered_desc(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFu;
    if (u == 0x80000000u) u = 0u;
    uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;
}

__device__ __forceinline__ float ordered_desc_to_float(uint32_t desc) {
    if (desc == 0xFFFFFFFFu) return __uint_as_float(0x7FC00000u);
    uint32_t asc = ~desc;
    uint32_t u = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t make_cand_key(float val, int32_t tok_id) {
    return (static_cast<uint64_t>(float_to_ordered_desc(val)) << 32) |
           static_cast<uint32_t>(tok_id);
}

__device__ __forceinline__ float load_elem(const void *base, int64_t offset, bool is_fp32) {
    if (is_fp32) {
        return static_cast<const float *>(base)[offset];
    }
    return __bfloat162float(static_cast<const bf *>(base)[offset]);
}

__device__ __forceinline__ int32_t load_top_idx(const void *base, int64_t offset, bool is_i64) {
    if (is_i64) {
        return static_cast<int32_t>(static_cast<const int64_t *>(base)[offset]);
    }
    return static_cast<const int32_t *>(base)[offset];
}

__device__ __forceinline__ int64_t load_logits_idx(const void *base, int idx, bool is_i64) {
    if (is_i64) {
        return static_cast<const int64_t *>(base)[idx];
    }
    return static_cast<int64_t>(static_cast<const int32_t *>(base)[idx]);
}

// ---- Exact RNG matching vLLM Triton tl_rand32 & gumbel.py ----

__device__ __forceinline__ float philox_rand32(int64_t seed, int64_t pos, bool includes_zero) {
    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint64_t u_pos = static_cast<uint64_t>(pos);
    uint32_t k0 = static_cast<uint32_t>(u_seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(u_seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(u_pos & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(u_pos >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;

    #pragma unroll
    for (int r = 0; r < 10; r++) {
        uint32_t _c0 = c0;
        uint32_t _c2 = c2;
        c0 = __umulhi(0xCD9E8D57u, _c2) ^ c1 ^ k0;
        c2 = __umulhi(0xD2511F53u, _c0) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * _c2;
        c3 = 0xD2511F53u * _c0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }

    int32_t x = static_cast<int32_t>(c0);
    if (x < 0) x = ~x;
    constexpr float kScale = 4.6566127342e-10f;
    float u = static_cast<float>(x) * kScale;
    if (!includes_zero && u < kScale) u = kScale;
    return u;
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_hash32(
    int64_t seed, int64_t pos, uint32_t offset, uint32_t domain = 0u) {
    uint64_t s = static_cast<uint64_t>(seed);
    uint64_t p = static_cast<uint64_t>(pos);
    uint32_t h = domain;
    h = murmur3_mix(h, static_cast<uint32_t>(s & 0xFFFFFFFFULL));
    h = murmur3_mix(h, static_cast<uint32_t>(s >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(p & 0xFFFFFFFFULL));
    h = murmur3_mix(h, offset);
    return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ float murmur3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
    uint32_t r = murmur3_hash32(seed, pos, offset, 0u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    return static_cast<float>(hi16) * 1.52587890625e-05f +
           (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ double murmur3_uniform64(int64_t seed, int64_t pos, uint32_t offset) {
    uint64_t lo = static_cast<uint64_t>(murmur3_hash32(seed, pos, offset, 0u));
    uint64_t hi = static_cast<uint64_t>(murmur3_hash32(seed, pos, offset, 0x9E3779B9u));
    uint64_t r53 = ((hi << 32) | lo) >> 11;
    double u = (static_cast<double>(r53) + 0.5) * 1.1102230246251565e-16;
    return (u == 1.0) ? (u - 1.1102230246251565e-16) : u;
}

__device__ __forceinline__ float log1p_neg_stable(float value) {
    if (value < 0.25f) {
        float poly = 1.0f / 8.0f;
        poly = 1.0f / 7.0f + value * poly;
        poly = 1.0f / 6.0f + value * poly;
        poly = 1.0f / 5.0f + value * poly;
        poly = 1.0f / 4.0f + value * poly;
        poly = 1.0f / 3.0f + value * poly;
        poly = 1.0f / 2.0f + value * poly;
        poly = 1.0f + value * poly;
        return -value * poly;
    }
    double clipped = fmax(1.0 - static_cast<double>(value), 5.960464477539063e-08);
    return static_cast<float>(log(clipped));
}

// ---- Warp / double helpers ----

__device__ __forceinline__ double shfl_xor_double(double val, int mask) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, mask);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ void online_softmax_add(float &m, float &s, float x) {
    if (!is_finite_f32(x)) return;
    if (!is_finite_f32(m)) {
        m = x;
        s = 1.0f;
    } else if (x > m) {
        s = s * expf(m - x) + 1.0f;
        m = x;
    } else {
        s += expf(x - m);
    }
}

__device__ __forceinline__ void online_softmax_merge(float &m, float &s, float om, float os) {
    if (!is_finite_f32(om) || os <= 0.0f) return;
    if (!is_finite_f32(m) || s <= 0.0f) {
        m = om;
        s = os;
    } else if (om > m) {
        s = s * expf(m - om) + os;
        m = om;
    } else {
        s += os * expf(om - m);
    }
}

// ---- Kernel 1A: Dense draft log-sum-exp partial reduction (BF16 or FP32) ----
// Grid: (splits, K), Block: 256.
// For BF16, vectorized uint4 loads skip 0xFF80FF80 (-inf) octets in 1 branch.

template <bool DRAFT_FP32>
__global__ __launch_bounds__(LSE_THREADS, 2)
void draft_lse_dense_kernel(
    const void *__restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    int req_row,
    int draft_vocab_size,
    float draft_temp,
    int splits,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum) {

    const int split = blockIdx.x;
    const int step = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int chunk = (draft_vocab_size + splits - 1) / splits;
    const int lo = split * chunk;
    const int hi = min(lo + chunk, draft_vocab_size);

    float m = -CUDART_INF_F;
    float s = 0.0f;

    const int64_t row_off = static_cast<int64_t>(req_row) * draft_stride0 +
                            static_cast<int64_t>(step) * draft_stride1;

    if constexpr (!DRAFT_FP32) {
        const bf *row = static_cast<const bf *>(draft_logits) + row_off;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0);
        if (aligned16) {
            const int vec_lo = (lo + 7) >> 3;
            const int vec_hi = hi >> 3;
            const int scalar_pre_hi = min(vec_lo << 3, hi);
            for (int i = lo + tid; i < scalar_pre_hi; i += LSE_THREADS) {
                uint16_t raw16 = __bfloat16_as_ushort(row[i]);
                if (raw16 != 0xFF80u && (raw16 & 0x7FFFu) < 0x7F80u) {
                    float v = __fdiv_rn(__bfloat162float(row[i]), draft_temp);
                    online_softmax_add(m, s, v);
                }
            }
            const uint4 *vrow = reinterpret_cast<const uint4 *>(row);
            for (int vi = vec_lo + tid; vi < vec_hi; vi += LSE_THREADS) {
                uint4 raw = __ldcs(vrow + vi);
                // Fast-skip 8x -inf (0xFF80 in BF16) common with Proposal sparse drafts.
                if (raw.x == 0xFF80FF80u && raw.y == 0xFF80FF80u &&
                    raw.z == 0xFF80FF80u && raw.w == 0xFF80FF80u) {
                    continue;
                }
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (words[j] == 0xFF80FF80u) continue;
                    uint16_t b0 = static_cast<uint16_t>(words[j] & 0xFFFFu);
                    uint16_t b1 = static_cast<uint16_t>(words[j] >> 16);
                    if ((b0 & 0x7FFFu) < 0x7F80u) {
                        float v = __fdiv_rn(__bfloat162float(__ushort_as_bfloat16(b0)), draft_temp);
                        online_softmax_add(m, s, v);
                    }
                    if ((b1 & 0x7FFFu) < 0x7F80u) {
                        float v = __fdiv_rn(__bfloat162float(__ushort_as_bfloat16(b1)), draft_temp);
                        online_softmax_add(m, s, v);
                    }
                }
            }
            const int tail_lo = max(vec_hi << 3, scalar_pre_hi);
            for (int i = tail_lo + tid; i < hi; i += LSE_THREADS) {
                uint16_t raw16 = __bfloat16_as_ushort(row[i]);
                if (raw16 != 0xFF80u && (raw16 & 0x7FFFu) < 0x7F80u) {
                    float v = __fdiv_rn(__bfloat162float(row[i]), draft_temp);
                    online_softmax_add(m, s, v);
                }
            }
        } else {
            for (int i = lo + tid; i < hi; i += LSE_THREADS) {
                uint16_t raw16 = __bfloat16_as_ushort(row[i]);
                if (raw16 != 0xFF80u && (raw16 & 0x7FFFu) < 0x7F80u) {
                    float v = __fdiv_rn(__bfloat162float(row[i]), draft_temp);
                    online_softmax_add(m, s, v);
                }
            }
        }
    } else {
        const float *row = static_cast<const float *>(draft_logits) + row_off;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0);
        if (aligned16) {
            const int vec_lo = (lo + 3) >> 2;
            const int vec_hi = hi >> 2;
            const int scalar_pre_hi = min(vec_lo << 2, hi);
            for (int i = lo + tid; i < scalar_pre_hi; i += LSE_THREADS) {
                float raw_v = row[i];
                if (is_finite_f32(raw_v)) {
                    online_softmax_add(m, s, __fdiv_rn(raw_v, draft_temp));
                }
            }
            const float4 *vrow = reinterpret_cast<const float4 *>(row);
            for (int vi = vec_lo + tid; vi < vec_hi; vi += LSE_THREADS) {
                float4 r = __ldcs(vrow + vi);
                if (is_finite_f32(r.x)) online_softmax_add(m, s, __fdiv_rn(r.x, draft_temp));
                if (is_finite_f32(r.y)) online_softmax_add(m, s, __fdiv_rn(r.y, draft_temp));
                if (is_finite_f32(r.z)) online_softmax_add(m, s, __fdiv_rn(r.z, draft_temp));
                if (is_finite_f32(r.w)) online_softmax_add(m, s, __fdiv_rn(r.w, draft_temp));
            }
            const int tail_lo = max(vec_hi << 2, scalar_pre_hi);
            for (int i = tail_lo + tid; i < hi; i += LSE_THREADS) {
                float raw_v = row[i];
                if (is_finite_f32(raw_v)) {
                    online_softmax_add(m, s, __fdiv_rn(raw_v, draft_temp));
                }
            }
        } else {
            for (int i = lo + tid; i < hi; i += LSE_THREADS) {
                float raw_v = row[i];
                if (is_finite_f32(raw_v)) {
                    online_softmax_add(m, s, __fdiv_rn(raw_v, draft_temp));
                }
            }
        }
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        online_softmax_merge(m, s, om, os);
    }

    __shared__ float sm[LSE_THREADS / 32];
    __shared__ float ss[LSE_THREADS / 32];
    if (lane == 0) {
        sm[warp] = m;
        ss[warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = LSE_THREADS / 32;
        m = (lane < NW) ? sm[lane] : -CUDART_INF_F;
        s = (lane < NW) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int off = NW / 2; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
            online_softmax_merge(m, s, om, os);
        }
        if (lane == 0) {
            partial_max[step * splits + split] = m;
            partial_sum[step * splits + split] = s;
        }
    }
    __syncthreads();
    pdl_trigger();
}

// ---- Kernel 1B: Sparse draft log-sum-exp over unique candidate indices ----
// Grid: (splits, K), Block: 256.

template <bool DRAFT_FP32>
__global__ __launch_bounds__(LSE_THREADS, 2)
void draft_lse_sparse_kernel(
    const void *__restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    int req_row,
    int draft_vocab_size,
    float draft_temp,
    const int32_t *__restrict__ cand_rows,
    int64_t cand_stride,
    int n_cand,
    int splits,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum) {

    const int split = blockIdx.x;
    const int step = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int chunk = (n_cand + splits - 1) / splits;
    const int lo = split * chunk;
    const int hi = min(lo + chunk, n_cand);

    const int64_t row_off = static_cast<int64_t>(req_row) * draft_stride0 +
                            static_cast<int64_t>(step) * draft_stride1;
    const int32_t *c_row = cand_rows + static_cast<int64_t>(step) * cand_stride;

    float m = -CUDART_INF_F;
    float s = 0.0f;

    for (int i = lo + tid; i < hi; i += LSE_THREADS) {
        int32_t col = c_row[i];
        if (static_cast<uint32_t>(col) < static_cast<uint32_t>(draft_vocab_size)) {
            float raw_v = load_elem(draft_logits, row_off + col, DRAFT_FP32);
            if (is_finite_f32(raw_v)) {
                online_softmax_add(m, s, __fdiv_rn(raw_v, draft_temp));
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        online_softmax_merge(m, s, om, os);
    }

    __shared__ float sm[LSE_THREADS / 32];
    __shared__ float ss[LSE_THREADS / 32];
    if (lane == 0) {
        sm[warp] = m;
        ss[warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NW = LSE_THREADS / 32;
        m = (lane < NW) ? sm[lane] : -CUDART_INF_F;
        s = (lane < NW) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int off = NW / 2; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
            online_softmax_merge(m, s, om, os);
        }
        if (lane == 0) {
            partial_max[step * splits + split] = m;
            partial_sum[step * splits + split] = s;
        }
    }
    __syncthreads();
    pdl_trigger();
}

// ---- Helper: finalize draft_lse for 1 step across 1 warp (splits <= 64) ----

__device__ __forceinline__ float warp_finalize_draft_lse(
    const float *__restrict__ partial_max,
    const float *__restrict__ partial_sum,
    int step,
    int splits,
    int lane) {
    float pm0 = (lane < splits) ? partial_max[step * splits + lane] : -CUDART_INF_F;
    float ps0 = (lane < splits) ? partial_sum[step * splits + lane] : 0.0f;
    float pm1 = (lane + 32 < splits) ? partial_max[step * splits + lane + 32] : -CUDART_INF_F;
    float ps1 = (lane + 32 < splits) ? partial_sum[step * splits + lane + 32] : 0.0f;

    float gmax = pm0;
    if (is_finite_f32(pm1) && (!is_finite_f32(gmax) || pm1 > gmax)) gmax = pm1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, gmax, off);
        if (is_finite_f32(om) && (!is_finite_f32(gmax) || om > gmax)) gmax = om;
    }

    double term = 0.0;
    if (lane < splits && is_finite_f32(pm0) && is_finite_f32(gmax) && ps0 > 0.0f) {
        term += static_cast<double>(ps0) * exp(static_cast<double>(pm0) - static_cast<double>(gmax));
    }
    if (lane + 32 < splits && is_finite_f32(pm1) && is_finite_f32(gmax) && ps1 > 0.0f) {
        term += static_cast<double>(ps1) * exp(static_cast<double>(pm1) - static_cast<double>(gmax));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        term += shfl_xor_double(term, off);
    }

    return (is_finite_f32(gmax) && term > 0.0)
               ? static_cast<float>(static_cast<double>(gmax) + log(term))
               : -CUDART_INF_F;
}

// ---- Kernel 2A: Parallel (K+1)-Warp Fast Verifier (top_k <= 32, R <= 1024) ----
// Grid: 1, Block: (K + 1) * 32.
// Runs all K+1 steps simultaneously (1 warp/step, zero SMEM atomics, zero
// radix passes, redux.sync.min.u32 top-k extraction already in sorted order)
// and overlaps Phase 1 + draft_logits prefetch with Kernel 1 via PDL.

template <bool FUSED_BATCH, int FAST_CAP>
__global__ __launch_bounds__(MAX_STEPS * 32)
void fast_block_verify_fast_kernel(
    int K,
    int vocab_size,
    int draft_vocab_size,
    int R,
    int top_k,
    float top_p,
    float temp,
    float draft_temp,
    int req_state_idx,
    int num_bias,
    int splits,
    int flags,
    int64_t target_stride,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const void *__restrict__ target_logits,
    const void *__restrict__ top_idx,
    const void *__restrict__ draft_logits,
    const int32_t *__restrict__ bias_ids,
    const float *__restrict__ bias_vals,
    const int64_t *__restrict__ seeds,
    const float *__restrict__ partial_max,
    const float *__restrict__ partial_sum,
    // Batch-mode inputs (used when FUSED_BATCH == true)
    const int32_t *__restrict__ input_ids,
    const int64_t *__restrict__ positions,
    const void *__restrict__ logits_indices,
    const int32_t *__restrict__ expanded_local_pos,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ prefill_len,
    // Raw-mode inputs (used when FUSED_BATCH == false)
    const int32_t *__restrict__ draft_sampled_raw,
    const int64_t *__restrict__ pos_raw,
    // Outputs
    int64_t *__restrict__ sampled_out,
    int32_t *__restrict__ num_sampled_out,
    int32_t *__restrict__ num_rejected_out) {

    constexpr int MAIN_SLOTS = FAST_CAP;                 // 16 (R<=512) or 32 (R<=1024)
    constexpr int BIAS_WORDS = (FAST_CAP == 16) ? 1 : 4; // 32 or 128 bias tokens
    constexpr int TOT_SLOTS = MAIN_SLOTS + BIAS_WORDS + 1;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int step = tid >> 5;
    const int num_steps = K + 1;

    const bool use_block = (flags & FLAG_USE_BLOCK) != 0;
    const bool use_fp64 = (flags & FLAG_USE_FP64) != 0;
    const bool target_fp32 = (flags & FLAG_TARGET_FP32) != 0;
    const bool draft_fp32 = (flags & FLAG_DRAFT_FP32) != 0;
    const bool top_idx_i64 = (flags & FLAG_TOP_IDX_I64) != 0;
    const bool logits_idx_i64 = (flags & FLAG_LOGITS_IDX_I64) != 0;
    const bool apply_temp = (temp != 1.0f);

    __shared__ int32_t s_kept_id[MAX_STEPS][32];
    __shared__ float s_kept_val[MAX_STEPS][32];
    __shared__ float s_kept_draw[MAX_K][32];
    __shared__ double s_step_w[MAX_STEPS][32];
    __shared__ int32_t s_kept_cnt[MAX_STEPS];
    __shared__ float s_target_lse[MAX_STEPS];
    __shared__ float s_draft_lse[MAX_K];
    __shared__ int32_t s_draft_tok[MAX_STEPS];
    __shared__ int64_t s_pos[MAX_STEPS];
    __shared__ int32_t s_bias_id[MAX_BIAS];
    __shared__ float s_bias_val[MAX_BIAS];
    __shared__ float s_t_logp[MAX_K];
    __shared__ float s_d_logp[MAX_K];
    __shared__ float s_cum_log_p[MAX_K];
    __shared__ float s_res_mass[MAX_K];

    // ---- Load metadata (independent of Kernel 1) ----

    if (tid < num_steps) {
        if constexpr (FUSED_BATCH) {
            int64_t tok_idx = load_logits_idx(logits_indices, tid, logits_idx_i64);
            int32_t tok_id = input_ids[tok_idx];
            int64_t p = positions[tok_idx];
            int32_t lpos = expanded_local_pos[tid];
            int32_t pf = prefill_len[req_state_idx];
            bool is_ph = (lpos > 0) && (p - static_cast<int64_t>(lpos) < static_cast<int64_t>(pf));
            s_draft_tok[tid] = is_ph ? -1 : tok_id;
            s_pos[tid] = p;
        } else {
            s_draft_tok[tid] = draft_sampled_raw[tid];
            s_pos[tid] = pos_raw[tid];
        }
    }
    for (int i = tid; i < num_bias; i += blockDim.x) {
        s_bias_id[i] = bias_ids[i];
        s_bias_val[i] = bias_vals[i];
    }
    __syncthreads();

    const int64_t seed = seeds[req_state_idx];
    const int64_t draft_req_off = static_cast<int64_t>(req_state_idx) * draft_stride0;

    // ---- Phase 1: All K+1 steps in parallel (1 warp per step, 0 barriers) ----

    const int64_t t_row_off = static_cast<int64_t>(step) * target_stride;
    const int64_t idx_row_off = static_cast<int64_t>(step) * static_cast<int64_t>(R);
    const int32_t step_draft_tok = (step < K) ? s_draft_tok[step + 1] : -1;

    uint32_t loc_hi[TOT_SLOTS];
    uint32_t loc_id[TOT_SLOTS];
    #pragma unroll
    for (int j = 0; j < TOT_SLOTS; j++) {
        loc_hi[j] = 0xFFFFFFFFu;
        loc_id[j] = 0xFFFFFFFFu;
    }

    // 1a. Coalesced top_idx load followed by high-ILP target_logits gather.
    int32_t ids_tmp[MAIN_SLOTS];
    #pragma unroll
    for (int j = 0; j < MAIN_SLOTS; j++) {
        int idx = lane + j * 32;
        ids_tmp[j] = (idx < R) ? load_top_idx(top_idx, idx_row_off + idx, top_idx_i64) : -1;
    }
    float vals_tmp[MAIN_SLOTS];
    #pragma unroll
    for (int j = 0; j < MAIN_SLOTS; j++) {
        int32_t id = ids_tmp[j];
        vals_tmp[j] = (static_cast<uint32_t>(id) < static_cast<uint32_t>(vocab_size))
                          ? load_elem(target_logits, t_row_off + id, target_fp32)
                          : 0.0f;
    }

    uint32_t my_bias_mask[BIAS_WORDS];
    #pragma unroll
    for (int w = 0; w < BIAS_WORDS; w++) my_bias_mask[w] = 0u;
    bool my_seen_draft = false;

    uint32_t best_hi = 0xFFFFFFFFu;
    uint32_t best_lo = 0xFFFFFFFFu;

    #pragma unroll
    for (int j = 0; j < MAIN_SLOTS; j++) {
        int32_t id = ids_tmp[j];
        if (static_cast<uint32_t>(id) < static_cast<uint32_t>(vocab_size)) {
            float v = vals_tmp[j];
            for (int b = 0; b < num_bias; b++) {
                if (id == s_bias_id[b]) {
                    v += s_bias_val[b];
                    if constexpr (BIAS_WORDS == 1) {
                        my_bias_mask[0] |= (1u << b);
                    } else {
                        const int bw = b >> 5;
                        const uint32_t bit = 1u << (b & 31);
                        if (bw == 0) my_bias_mask[0] |= bit;
                        else if (bw == 1) my_bias_mask[1] |= bit;
                        else if (bw == 2) my_bias_mask[2] |= bit;
                        else my_bias_mask[3] |= bit;
                    }
                }
            }
            if (id == step_draft_tok) my_seen_draft = true;
            if (apply_temp) v = __fdiv_rn(v, temp);
            uint32_t hi = float_to_ordered_desc(v);
            uint32_t lo = static_cast<uint32_t>(id);
            loc_hi[j] = hi;
            loc_id[j] = lo;
            if (hi < best_hi || (hi == best_hi && lo < best_lo)) {
                best_hi = hi;
                best_lo = lo;
            }
        }
    }

    // 1b. Append any biased tokens not already in top_idx[step].
    if (num_bias > 0) {
        #pragma unroll
        for (int w = 0; w < BIAS_WORDS; w++) {
            uint32_t seen_w = __reduce_or_sync(0xFFFFFFFFu, my_bias_mask[w]);
            int b = w * 32 + lane;
            if (b < num_bias && !(seen_w & (1u << lane))) {
                int32_t bid = s_bias_id[b];
                if (static_cast<uint32_t>(bid) < static_cast<uint32_t>(vocab_size)) {
                    float v = load_elem(target_logits, t_row_off + bid, target_fp32) + s_bias_val[b];
                    if (apply_temp) v = __fdiv_rn(v, temp);
                    if (bid == step_draft_tok) my_seen_draft = true;
                    uint32_t hi = float_to_ordered_desc(v);
                    uint32_t lo = static_cast<uint32_t>(bid);
                    loc_hi[MAIN_SLOTS + w] = hi;
                    loc_id[MAIN_SLOTS + w] = lo;
                    if (hi < best_hi || (hi == best_hi && lo < best_lo)) {
                        best_hi = hi;
                        best_lo = lo;
                    }
                }
            }
        }
    }

    // 1c. Append drafted token x_step if not already in top_idx or bias_ids.
    if (step_draft_tok >= 0 && step_draft_tok < vocab_size) {
        if (!__any_sync(0xFFFFFFFFu, my_seen_draft) && lane == 0) {
            float v = load_elem(target_logits, t_row_off + step_draft_tok, target_fp32);
            if (apply_temp) v = __fdiv_rn(v, temp);
            uint32_t hi = float_to_ordered_desc(v);
            uint32_t lo = static_cast<uint32_t>(step_draft_tok);
            loc_hi[TOT_SLOTS - 1] = hi;
            loc_id[TOT_SLOTS - 1] = lo;
            if (hi < best_hi || (hi == best_hi && lo < best_lo)) {
                best_hi = hi;
                best_lo = lo;
            }
        }
    }

    // 1d+1e. Exact sorted Top-K via warp redux.sync.min.u32 (ties broken by smallest token_id).
    int32_t my_kept_id = -1;
    float my_kept_val = __uint_as_float(0x7FC00000u);
    for (int r = 0; r < top_k; r++) {
        uint32_t win_hi = __reduce_min_sync(0xFFFFFFFFu, best_hi);
        uint32_t tie_lo = (best_hi == win_hi) ? best_lo : 0xFFFFFFFFu;
        uint32_t win_lo = __reduce_min_sync(0xFFFFFFFFu, tie_lo);
        if (lane == r) {
            my_kept_id = static_cast<int32_t>(win_lo);
            my_kept_val = ordered_desc_to_float(win_hi);
        }
        if (r + 1 < top_k) {
            uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, best_hi == win_hi && best_lo == win_lo);
            int win_lane = __ffs(win_mask) - 1;
            if (lane == win_lane) {
                uint32_t next_hi = 0xFFFFFFFFu;
                uint32_t next_lo = 0xFFFFFFFFu;
                bool cleared = false;
                #pragma unroll
                for (int j = 0; j < TOT_SLOTS; j++) {
                    if (!cleared && loc_hi[j] == win_hi && loc_id[j] == win_lo) {
                        loc_hi[j] = 0xFFFFFFFFu;
                        loc_id[j] = 0xFFFFFFFFu;
                        cleared = true;
                    }
                    uint32_t h = loc_hi[j];
                    uint32_t l = loc_id[j];
                    if (h < next_hi || (h == next_hi && l < next_lo)) {
                        next_hi = h;
                        next_lo = l;
                    }
                }
                best_hi = next_hi;
                best_lo = next_lo;
            }
        }
    }

    // 1f. Parallel exp() across top_k lanes + exact sequential FP64 Top-P & target_lse.
    const float best_val = __shfl_sync(0xFFFFFFFFu, my_kept_val, 0);
    const bool best_finite = is_finite_f32(best_val);
    if (lane < top_k) {
        s_kept_id[step][lane] = my_kept_id;
        s_kept_val[step][lane] = my_kept_val;
        s_step_w[step][lane] = (best_finite && is_finite_f32(my_kept_val))
                                   ? exp(static_cast<double>(my_kept_val) - static_cast<double>(best_val))
                                   : 0.0;
    }
    __syncwarp();

    int kept = 1;
    float t_lse = -CUDART_INF_F;
    if (lane == 0) {
        if (!best_finite) {
            kept = 1;
            t_lse = -CUDART_INF_F;
        } else {
            double total_w = 0.0;
            int finite_cnt = 0;
            for (int r = 0; r < top_k; r++) {
                if (is_finite_f32(s_kept_val[step][r])) {
                    total_w += s_step_w[step][r];
                    finite_cnt = r + 1;
                }
            }
            if (finite_cnt == 0) finite_cnt = 1;

            kept = finite_cnt;
            double kept_sum = total_w;
            if (top_p < 1.0f && total_w > 0.0) {
                const double p_thresh = static_cast<double>(top_p) * total_w;
                double prefix = 0.0;
                kept = 0;
                kept_sum = 0.0;
                for (int r = 0; r < finite_cnt; r++) {
                    if (r == 0 || prefix < p_thresh) {
                        double wr = s_step_w[step][r];
                        prefix += wr;
                        kept_sum += wr;
                        kept = r + 1;
                    } else {
                        break;
                    }
                }
            }
            t_lse = (kept_sum > 0.0)
                        ? static_cast<float>(static_cast<double>(best_val) + log(kept_sum))
                        : -CUDART_INF_F;
        }
        s_kept_cnt[step] = kept;
        s_target_lse[step] = t_lse;
    }
    kept = __shfl_sync(0xFFFFFFFFu, kept, 0);
    t_lse = __shfl_sync(0xFFFFFFFFu, t_lse, 0);

    // 2a-pre: Compute s_t_logp and prefetch draft_logits BEFORE pdl_wait()!
    float my_d_raw = -CUDART_INF_F;
    float tok_d_raw = -CUDART_INF_F;
    if (step < K) {
        bool match = (step_draft_tok >= 0) && (lane < kept) && (my_kept_id == step_draft_tok);
        uint32_t match_mask = __ballot_sync(0xFFFFFFFFu, match);
        float found_val = -CUDART_INF_F;
        if (match_mask) {
            found_val = __shfl_sync(0xFFFFFFFFu, my_kept_val, __ffs(match_mask) - 1);
        }
        if (lane == 0) {
            s_t_logp[step] = (step_draft_tok >= 0 && is_finite_f32(found_val) && is_finite_f32(t_lse))
                                 ? (found_val - t_lse)
                                 : -CUDART_INF_F;
        }

        const int64_t d_row_off = draft_req_off + static_cast<int64_t>(step) * draft_stride1;
        if (lane < kept && static_cast<uint32_t>(my_kept_id) < static_cast<uint32_t>(draft_vocab_size)) {
            my_d_raw = load_elem(draft_logits, d_row_off + my_kept_id, draft_fp32);
        }
        if (lane < kept) {
            s_kept_draw[step][lane] = my_d_raw;
        }
        if (lane == 0 && step_draft_tok >= 0 && step_draft_tok < draft_vocab_size) {
            tok_d_raw = load_elem(draft_logits, d_row_off + step_draft_tok, draft_fp32);
        }
    }

    // ---- Synchronize with Kernel 1 (partial_max / partial_sum) ----
    pdl_wait();

    float d_lse = -CUDART_INF_F;
    if (step < K) {
        d_lse = warp_finalize_draft_lse(partial_max, partial_sum, step, splits, lane);
        if (lane == 0) {
            s_draft_lse[step] = d_lse;
            if (step_draft_tok >= 0 && step_draft_tok < draft_vocab_size &&
                is_finite_f32(d_lse) && is_finite_f32(tok_d_raw)) {
                s_d_logp[step] = __fdiv_rn(tok_d_raw, draft_temp) - d_lse;
            } else {
                s_d_logp[step] = -CUDART_INF_F;
            }
        }
    }
    __syncthreads();

    // ---- Phase 2b + 2c: Cumulative log_p + parallel residual_mass (0 global loads) ----
    float prev_cum_lp = -CUDART_INF_F;
    if (step < K) {
        double log_p = 0.0;
        for (int s = 0; s < K; s++) {
            if (s_draft_tok[s + 1] >= 0) {
                float tlp = s_t_logp[s];
                float dlp = s_d_logp[s];
                if (!is_finite_f32(tlp)) {
                    log_p = -CUDART_INF;
                } else if (!is_finite_f32(dlp)) {
                    if (is_finite_f64(log_p)) log_p = 0.0;
                } else {
                    if (is_finite_f64(log_p)) {
                        log_p = fmin(log_p + (static_cast<double>(tlp) - static_cast<double>(dlp)), 0.0);
                    }
                }
            }
            float clp = is_finite_f64(log_p) ? static_cast<float>(log_p) : -CUDART_INF_F;
            if (s == step - 1) prev_cum_lp = clp;
            if (step == 0 && lane == 0) s_cum_log_p[s] = clp;
        }
    }

    if (use_block && step >= 1 && step < K) {
        double acc = 0.0;
        if (step_draft_tok >= 0 && is_finite_f32(prev_cum_lp) && is_finite_f32(t_lse)) {
            const double p_prev = exp(static_cast<double>(prev_cum_lp));
            const bool d_lse_ok = is_finite_f32(d_lse);
            if (lane < kept) {
                const double m_b = exp(static_cast<double>(my_kept_val) - static_cast<double>(t_lse));
                double m_s = 0.0;
                if (d_lse_ok && is_finite_f32(my_d_raw)) {
                    m_s = exp(static_cast<double>(__fdiv_rn(my_d_raw, draft_temp)) - static_cast<double>(d_lse));
                }
                const double diff = p_prev * m_b - m_s;
                if (diff > 0.0) acc = diff;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += shfl_xor_double(acc, off);
            }
        }
        if (lane == 0) {
            s_res_mass[step] = static_cast<float>(acc);
        }
    }
    __syncthreads();

    // ---- Phase 2d + 2e: Acceptance loop + single-warp Gumbel resample (0 global loads) ----
    if (step == 0) {
        int tau = 0;
        if (lane == 0) {
            int accepted_length = 0;
            bool verifying = true;
            for (int i = 0; i < K; i++) {
                int32_t d_tok = s_draft_tok[i + 1];
                bool is_valid = (d_tok >= 0);
                verifying = verifying && is_valid;
                if (verifying) {
                    if (use_block) {
                        int64_t step_seed = seed ^ (static_cast<int64_t>(i) << 32);
                        float u = philox_rand32(step_seed, s_pos[i], /*includes_zero=*/false);
                        double prefix_ratio = is_finite_f32(s_cum_log_p[i])
                                                  ? exp(static_cast<double>(s_cum_log_p[i]))
                                                  : 0.0;
                        int32_t next_d_tok = (i < K - 1) ? s_draft_tok[i + 2] : -1;
                        double h;
                        if (next_d_tok >= 0) {
                            double rm = static_cast<double>(s_res_mass[i + 1]);
                            double denom = rm + 1.0 - prefix_ratio;
                            h = (denom > 0.0) ? (rm / denom) : 1.0;
                        } else {
                            h = prefix_ratio;
                        }
                        if (static_cast<double>(u) <= h) {
                            accepted_length = i + 1;
                        }
                        sampled_out[i] = static_cast<int64_t>(d_tok);
                    } else {
                        float u = philox_rand32(seed, s_pos[i], /*includes_zero=*/false);
                        float tlp = s_t_logp[i];
                        float dlp = s_d_logp[i];
                        bool accepted;
                        if (!is_finite_f32(tlp)) {
                            accepted = false;
                        } else if (!is_finite_f32(dlp)) {
                            accepted = true;
                        } else {
                            accepted = static_cast<double>(tlp) >
                                       log(static_cast<double>(u)) + static_cast<double>(dlp);
                        }
                        verifying = accepted;
                        if (accepted) accepted_length += 1;
                        sampled_out[i] = static_cast<int64_t>(d_tok);
                    }
                }
            }
            tau = accepted_length;
        }
        tau = __shfl_sync(0xFFFFFFFFu, tau, 0);

        const bool is_bonus = (tau == K);
        const bool is_valid_rejected = (!is_bonus) && (s_draft_tok[tau + 1] >= 0);
        const int M = s_kept_cnt[tau];
        const int64_t rpos = s_pos[tau];

        double my_score = -CUDART_INF;
        int32_t my_id = 0x7FFFFFFF;
        double my_fb_score = -CUDART_INF;
        int32_t my_fb_id = 0x7FFFFFFF;

        if (lane < M) {
            const int32_t v = s_kept_id[tau][lane];
            const float t_val = s_kept_val[tau][lane];
            float res_logit;

            if (is_bonus || !is_valid_rejected) {
                res_logit = t_val;
            } else {
                const double log_p_tau =
                    (use_block && tau > 0)
                        ? (is_finite_f32(s_cum_log_p[tau - 1]) ? static_cast<double>(s_cum_log_p[tau - 1])
                                                               : -CUDART_INF)
                        : 0.0;
                if (!is_finite_f32(t_val) || !is_finite_f32(s_target_lse[tau]) || !is_finite_f64(log_p_tau)) {
                    res_logit = -CUDART_INF_F;
                } else {
                    const double t_lp =
                        static_cast<double>(t_val) - static_cast<double>(s_target_lse[tau]) + log_p_tau;
                    const bool d_lse_ok = is_finite_f32(s_draft_lse[tau]);
                    float d_raw = d_lse_ok ? s_kept_draw[tau][lane] : -CUDART_INF_F;
                    if (!is_finite_f32(d_raw)) {
                        res_logit = static_cast<float>(t_lp);
                    } else {
                        const double d_lp =
                            static_cast<double>(__fdiv_rn(d_raw, draft_temp)) -
                            static_cast<double>(s_draft_lse[tau]);
                        const double ratio = exp(d_lp - t_lp);
                        if (ratio < 1.0) {
                            res_logit = static_cast<float>(t_lp + log1p(-ratio));
                        } else {
                            res_logit = -CUDART_INF_F;
                        }
                    }
                }
            }

            double g_noise;
            if (use_fp64) {
                double u = murmur3_uniform64(seed, rpos, static_cast<uint32_t>(v));
                g_noise = -log(-log(u));
                my_score = is_finite_f32(res_logit) ? (static_cast<double>(res_logit) + g_noise) : -CUDART_INF;
                my_fb_score = is_finite_f32(t_val) ? (static_cast<double>(t_val) + g_noise) : -CUDART_INF;
            } else {
                float u = murmur3_uniform32(seed, rpos, static_cast<uint32_t>(v));
                float gf = static_cast<float>(-log(-static_cast<double>(log1p_neg_stable(u))));
                my_score = is_finite_f32(res_logit) ? static_cast<double>(res_logit + gf) : -CUDART_INF;
                my_fb_score = is_finite_f32(t_val) ? static_cast<double>(t_val + gf) : -CUDART_INF;
            }
            if (my_score != my_score) my_score = -CUDART_INF;
            if (my_fb_score != my_fb_score) my_fb_score = -CUDART_INF;
            my_id = v;
            my_fb_id = v;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            double os = shfl_xor_double(my_score, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_id, off);
            if (os > my_score || (os == my_score && oi < my_id)) {
                my_score = os;
                my_id = oi;
            }
            double ofs = shfl_xor_double(my_fb_score, off);
            int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, my_fb_id, off);
            if (ofs > my_fb_score || (ofs == my_fb_score && ofi < my_fb_id)) {
                my_fb_score = ofs;
                my_fb_id = ofi;
            }
        }

        if (lane == 0) {
            int32_t winner = is_finite_f64(my_score) ? my_id
                             : (is_finite_f64(my_fb_score) ? my_fb_id : s_kept_id[tau][0]);
            sampled_out[tau] = static_cast<int64_t>(winner);
            const int32_t produced = tau + 1;
            if constexpr (FUSED_BATCH) {
                const bool chunked = (seq_lens[0] < prefill_len[req_state_idx]);
                num_sampled_out[0] = chunked ? 0 : produced;
                num_rejected_out[0] = chunked ? 0 : (num_steps - produced);
            } else {
                num_sampled_out[0] = produced;
            }
        }
    }
}

// ---- Kernel 2B: General Single-CTA Verifier (top_k > 32 or R > 1024) ----
// Grid: 1, Block: 512.

template <bool FUSED_BATCH>
__global__ __launch_bounds__(VERIFY_THREADS)
void fast_block_verify_kernel(
    int K,
    int vocab_size,
    int draft_vocab_size,
    int R,
    int top_k,
    float top_p,
    float temp,
    float draft_temp,
    int req_state_idx,
    int num_bias,
    int splits,
    int flags,
    int64_t target_stride,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const void *__restrict__ target_logits,
    const void *__restrict__ top_idx,
    const void *__restrict__ draft_logits,
    const int32_t *__restrict__ bias_ids,
    const float *__restrict__ bias_vals,
    const int64_t *__restrict__ seeds,
    const float *__restrict__ partial_max,
    const float *__restrict__ partial_sum,
    // Batch-mode inputs (used when FUSED_BATCH == true)
    const int32_t *__restrict__ input_ids,
    const int64_t *__restrict__ positions,
    const void *__restrict__ logits_indices,
    const int32_t *__restrict__ expanded_local_pos,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ prefill_len,
    // Raw-mode inputs (used when FUSED_BATCH == false)
    const int32_t *__restrict__ draft_sampled_raw,
    const int64_t *__restrict__ pos_raw,
    // Outputs
    int64_t *__restrict__ sampled_out,
    int32_t *__restrict__ num_sampled_out,
    int32_t *__restrict__ num_rejected_out) {

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_steps = K + 1;

    const bool use_block = (flags & FLAG_USE_BLOCK) != 0;
    const bool use_fp64 = (flags & FLAG_USE_FP64) != 0;
    const bool target_fp32 = (flags & FLAG_TARGET_FP32) != 0;
    const bool draft_fp32 = (flags & FLAG_DRAFT_FP32) != 0;
    const bool top_idx_i64 = (flags & FLAG_TOP_IDX_I64) != 0;
    const bool logits_idx_i64 = (flags & FLAG_LOGITS_IDX_I64) != 0;
    const bool apply_temp = (temp != 1.0f);

    // Static SMEM (< 44 KB, well within 48 KB default limit)
    __shared__ union {
        uint64_t keys[MAX_CAND];
        double dbl_buf[MAX_TOPK];
    } s_work;
    __shared__ uint64_t s_topk[MAX_TOPK];
    __shared__ int32_t s_kept_id[MAX_STEPS][MAX_TOPK];
    __shared__ float s_kept_val[MAX_STEPS][MAX_TOPK];
    __shared__ int32_t s_kept_cnt[MAX_STEPS];
    __shared__ float s_target_lse[MAX_STEPS];
    __shared__ float s_draft_lse[MAX_K];
    __shared__ int32_t s_draft_tok[MAX_STEPS];
    __shared__ int64_t s_pos[MAX_STEPS];
    __shared__ int32_t s_bias_id[MAX_BIAS];
    __shared__ float s_bias_val[MAX_BIAS];
    __shared__ int32_t s_bias_seen[MAX_BIAS];
    __shared__ int32_t s_hist[256];
    __shared__ float s_t_logp[MAX_K];
    __shared__ float s_d_logp[MAX_K];
    __shared__ float s_cum_log_p[MAX_K];
    __shared__ float s_res_mass[MAX_K];
    __shared__ double s_warp_score[VERIFY_WARPS];
    __shared__ int32_t s_warp_id[VERIFY_WARPS];
    __shared__ double s_warp_fb_score[VERIFY_WARPS];
    __shared__ int32_t s_warp_fb_id[VERIFY_WARPS];
    __shared__ int32_t s_scalars[8];
    // s_scalars:
    //   0: n_cand
    //   1: draft_seen
    //   2: chosen_byte
    //   3: before_cnt
    //   4: bucket_cnt
    //   5: out_cnt
    //   6: tau (accepted_length)
    //   7: reserved

    // ---- Phase 0: Gather draft tokens/pos & bias (before pdl_wait) ----

    if (tid < num_steps) {
        if constexpr (FUSED_BATCH) {
            int64_t tok_idx = load_logits_idx(logits_indices, tid, logits_idx_i64);
            int32_t tok_id = input_ids[tok_idx];
            int64_t p = positions[tok_idx];
            int32_t lpos = expanded_local_pos[tid];
            int32_t pf = prefill_len[req_state_idx];
            bool is_ph = (lpos > 0) && (p - static_cast<int64_t>(lpos) < static_cast<int64_t>(pf));
            s_draft_tok[tid] = is_ph ? -1 : tok_id;
            s_pos[tid] = p;
        } else {
            s_draft_tok[tid] = draft_sampled_raw[tid];
            s_pos[tid] = pos_raw[tid];
        }
    }

    if (tid < num_bias) {
        s_bias_id[tid] = bias_ids[tid];
        s_bias_val[tid] = bias_vals[tid];
    }
    __syncthreads();

    const int64_t seed = seeds[req_state_idx];
    const int64_t draft_req_off = static_cast<int64_t>(req_state_idx) * draft_stride0;

    // ---- Phase 1: Per-step gather + bias + temp + exact Top-K + Top-P ----

    for (int step = 0; step < num_steps; step++) {
        if (tid < num_bias) s_bias_seen[tid] = 0;
        if (tid == 0) {
            s_scalars[0] = R;
            s_scalars[1] = 0; // draft_seen
        }
        __syncthreads();

        const int64_t t_row_off = static_cast<int64_t>(step) * target_stride;
        const int64_t idx_row_off = static_cast<int64_t>(step) * static_cast<int64_t>(R);
        const int32_t step_draft_tok = (step < K) ? s_draft_tok[step + 1] : -1;

        // 1a. Load R candidates from head.py's top_idx[step], apply bias & temperature.
        for (int i = tid; i < R; i += VERIFY_THREADS) {
            int32_t id = load_top_idx(top_idx, idx_row_off + i, top_idx_i64);
            if (static_cast<uint32_t>(id) < static_cast<uint32_t>(vocab_size)) {
                float v = load_elem(target_logits, t_row_off + id, target_fp32);
                for (int b = 0; b < num_bias; b++) {
                    if (id == s_bias_id[b]) {
                        v += s_bias_val[b];
                        s_bias_seen[b] = 1;
                    }
                }
                if (id == step_draft_tok) {
                    s_scalars[1] = 1;
                }
                if (apply_temp) v = __fdiv_rn(v, temp);
                s_work.keys[i] = make_cand_key(v, id);
            } else {
                s_work.keys[i] = 0xFFFFFFFFFFFFFFFFULL;
            }
        }
        __syncthreads();

        // 1b. Append any biased tokens not already in top_idx[step].
        if (num_bias > 0 && tid < num_bias) {
            if (s_bias_seen[tid] == 0) {
                int32_t bid = s_bias_id[tid];
                if (static_cast<uint32_t>(bid) < static_cast<uint32_t>(vocab_size)) {
                    float v = load_elem(target_logits, t_row_off + bid, target_fp32) + s_bias_val[tid];
                    if (apply_temp) v = __fdiv_rn(v, temp);
                    if (bid == step_draft_tok) s_scalars[1] = 1;
                    int pos = atomicAdd(&s_scalars[0], 1);
                    if (pos < MAX_CAND) s_work.keys[pos] = make_cand_key(v, bid);
                }
            }
        }
        __syncthreads();

        // 1c. Append drafted token x_step if not already in top_idx or bias_ids.
        if (tid == 0 && step_draft_tok >= 0 && step_draft_tok < vocab_size && s_scalars[1] == 0) {
            float v = load_elem(target_logits, t_row_off + step_draft_tok, target_fp32);
            if (apply_temp) v = __fdiv_rn(v, temp);
            int pos = s_scalars[0];
            if (pos < MAX_CAND) {
                s_work.keys[pos] = make_cand_key(v, step_draft_tok);
                s_scalars[0] = pos + 1;
            }
        }
        __syncthreads();

        const int n_cand = min(s_scalars[0], MAX_CAND);
        const int eff_k = min(top_k, n_cand);

        // 1d. Exact Top-K selection via 8-bit MSB Radix Select on unique 64-bit keys.
        if (n_cand <= eff_k) {
            if (tid < eff_k) s_topk[tid] = s_work.keys[tid];
            __syncthreads();
        } else {
            uint64_t prefix_val = 0ULL;
            uint64_t prefix_mask = 0ULL;
            int rem = eff_k - 1;

            for (int shift = 56; shift >= 0; shift -= 8) {
                if (tid < 256) s_hist[tid] = 0;
                __syncthreads();

                for (int i = tid; i < n_cand; i += VERIFY_THREADS) {
                    uint64_t key = s_work.keys[i];
                    if ((key & prefix_mask) == prefix_val) {
                        uint32_t byte = static_cast<uint32_t>((key >> shift) & 0xFFu);
                        atomicAdd(&s_hist[byte], 1);
                    }
                }
                __syncthreads();

                // 1-warp scan over 256 histogram bins
                if (tid < 32) {
                    int vals[8];
                    int sum8 = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        vals[j] = s_hist[tid * 8 + j];
                        sum8 += vals[j];
                    }
                    int incl = sum8;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int other = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                        if (tid >= off) incl += other;
                    }
                    int excl = incl - sum8;
                    if (excl <= rem && rem < incl) {
                        int acc = excl;
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            int next_acc = acc + vals[j];
                            if (rem < next_acc) {
                                s_scalars[2] = tid * 8 + j; // chosen_byte
                                s_scalars[3] = acc;         // before_cnt
                                s_scalars[4] = vals[j];     // bucket_cnt
                                break;
                            }
                            acc = next_acc;
                        }
                    }
                }
                __syncthreads();

                const uint64_t chosen = static_cast<uint64_t>(s_scalars[2]);
                rem -= s_scalars[3];
                prefix_val |= (chosen << shift);
                prefix_mask |= (0xFFULL << shift);
                if (s_scalars[4] == 1) break;
            }

            // Compact exact top eff_k keys: (key & prefix_mask) <= prefix_val
            if (tid == 0) s_scalars[5] = 0;
            __syncthreads();

            for (int i = tid; i < n_cand; i += VERIFY_THREADS) {
                uint64_t key = s_work.keys[i];
                uint64_t masked = key & prefix_mask;
                if (masked < prefix_val) {
                    int dst = atomicAdd(&s_scalars[5], 1);
                    if (dst < eff_k) s_topk[dst] = key;
                }
            }
            __syncthreads();

            for (int i = tid; i < n_cand; i += VERIFY_THREADS) {
                uint64_t key = s_work.keys[i];
                if ((key & prefix_mask) == prefix_val) {
                    int dst = atomicAdd(&s_scalars[5], 1);
                    if (dst < eff_k) s_topk[dst] = key;
                }
            }
            __syncthreads();
        }

        // 1e. Bitonic sort s_topk[0..P-1] ascending (= logit DESC, token_id ASC).
        int P = 1;
        while (P < eff_k) P <<= 1;

        if (tid < P && tid >= eff_k) s_topk[tid] = 0xFFFFFFFFFFFFFFFFULL;
        __syncthreads();

        if (P <= 32) {
            if (tid < 32) {
                uint64_t val = (tid < P) ? s_topk[tid] : 0xFFFFFFFFFFFFFFFFULL;
                for (int size = 2; size <= P; size <<= 1) {
                    bool dir = ((tid & size) == 0);
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        uint32_t lo = static_cast<uint32_t>(val);
                        uint32_t hi = static_cast<uint32_t>(val >> 32);
                        uint32_t o_lo = __shfl_xor_sync(0xFFFFFFFFu, lo, stride);
                        uint32_t o_hi = __shfl_xor_sync(0xFFFFFFFFu, hi, stride);
                        uint64_t other = (static_cast<uint64_t>(o_hi) << 32) | o_lo;
                        bool swap = ((tid & stride) == 0)
                                        ? (dir ? (val > other) : (val < other))
                                        : (dir ? (val < other) : (val > other));
                        if (swap) val = other;
                    }
                }
                if (tid < eff_k) s_topk[tid] = val;
            }
            __syncthreads();
        } else {
            for (int size = 2; size <= P; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    if (tid < P) {
                        int partner = tid ^ stride;
                        if (partner > tid) {
                            bool asc = ((tid & size) == 0);
                            uint64_t a = s_topk[tid];
                            uint64_t b = s_topk[partner];
                            if (asc ? (a > b) : (a < b)) {
                                s_topk[tid] = b;
                                s_topk[partner] = a;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // 1f. Unpack sorted top-k, apply exact Top-P nucleus cutoff, compute target_lse[step].
        const float best_val = ordered_desc_to_float(static_cast<uint32_t>(s_topk[0] >> 32));
        const bool best_finite = is_finite_f32(best_val);

        if (tid < eff_k) {
            uint64_t key = s_topk[tid];
            float v = ordered_desc_to_float(static_cast<uint32_t>(key >> 32));
            int32_t id = static_cast<int32_t>(key & 0xFFFFFFFFULL);
            s_kept_id[step][tid] = id;
            s_kept_val[step][tid] = v;
            double w = (best_finite && is_finite_f32(v))
                           ? exp(static_cast<double>(v) - static_cast<double>(best_val))
                           : 0.0;
            s_work.dbl_buf[tid] = w;
        }
        __syncthreads();

        if (tid == 0) {
            if (!best_finite) {
                s_kept_cnt[step] = 1;
                s_target_lse[step] = -CUDART_INF_F;
            } else {
                double total_w = 0.0;
                int finite_cnt = 0;
                for (int r = 0; r < eff_k; r++) {
                    if (is_finite_f32(s_kept_val[step][r])) {
                        total_w += s_work.dbl_buf[r];
                        finite_cnt = r + 1;
                    }
                }
                if (finite_cnt == 0) finite_cnt = 1;

                int kept = finite_cnt;
                double kept_sum = total_w;
                if (top_p < 1.0f && total_w > 0.0) {
                    const double p_thresh = static_cast<double>(top_p) * total_w;
                    double prefix = 0.0;
                    kept = 0;
                    kept_sum = 0.0;
                    for (int r = 0; r < finite_cnt; r++) {
                        if (r == 0 || prefix < p_thresh) {
                            double w = s_work.dbl_buf[r];
                            prefix += w;
                            kept_sum += w;
                            kept = r + 1;
                        } else {
                            break;
                        }
                    }
                }
                s_kept_cnt[step] = kept;
                s_target_lse[step] = (kept_sum > 0.0)
                                         ? static_cast<float>(static_cast<double>(best_val) + log(kept_sum))
                                         : -CUDART_INF_F;
            }
        }
        __syncthreads();
    }

    // ---- Phase 2: Exact Verification + Residual Mass + Seeded Gumbel Resample ----

    pdl_wait();
    if (warp < K) {
        float d_lse = warp_finalize_draft_lse(partial_max, partial_sum, warp, splits, lane);
        if (lane == 0) s_draft_lse[warp] = d_lse;
    }
    __syncthreads();

    // 2a. Look up target_logp and draft_logp at each drafted token x_step (steps 0..K-1 in parallel).
    if (warp < K) {
        const int step = warp;
        const int32_t d_tok = s_draft_tok[step + 1];
        const int M = s_kept_cnt[step];
        float found_val = -CUDART_INF_F;
        if (d_tok >= 0) {
            for (int r = lane; r < M; r += 32) {
                if (s_kept_id[step][r] == d_tok) {
                    found_val = s_kept_val[step][r];
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, found_val, off);
                if (is_finite_f32(ov)) found_val = ov;
            }
        }
        if (lane == 0) {
            if (d_tok >= 0 && is_finite_f32(found_val) && is_finite_f32(s_target_lse[step])) {
                s_t_logp[step] = found_val - s_target_lse[step];
            } else {
                s_t_logp[step] = -CUDART_INF_F;
            }
            if (d_tok >= 0 && d_tok < draft_vocab_size && is_finite_f32(s_draft_lse[step])) {
                float d_raw = load_elem(
                    draft_logits,
                    draft_req_off + static_cast<int64_t>(step) * draft_stride1 + d_tok,
                    draft_fp32);
                s_d_logp[step] = is_finite_f32(d_raw)
                                     ? (__fdiv_rn(d_raw, draft_temp) - s_draft_lse[step])
                                     : -CUDART_INF_F;
            } else {
                s_d_logp[step] = -CUDART_INF_F;
            }
        }
    }
    __syncthreads();

    // 2b. Compute cumulative_log_p[0..K-1] (thread 0, <= 8 iterations).
    if (tid == 0) {
        double log_p = 0.0;
        for (int step = 0; step < K; step++) {
            if (s_draft_tok[step + 1] >= 0) {
                float tlp = s_t_logp[step];
                float dlp = s_d_logp[step];
                if (!is_finite_f32(tlp)) {
                    log_p = -CUDART_INF;
                } else if (!is_finite_f32(dlp)) {
                    // P(x) > 0, Q(x) == 0 -> ratio = +inf, clamped to 0 if log_p is finite.
                    if (is_finite_f64(log_p)) log_p = 0.0;
                } else {
                    if (is_finite_f64(log_p)) {
                        log_p = fmin(log_p + (static_cast<double>(tlp) - static_cast<double>(dlp)), 0.0);
                    }
                }
            }
            s_cum_log_p[step] = is_finite_f64(log_p) ? static_cast<float>(log_p) : -CUDART_INF_F;
        }
    }
    __syncthreads();

    // 2c. Compute exact block-verification residual_mass[1..K-1] in parallel across K-1 warps.
    if (use_block && warp >= 1 && warp < K) {
        const int step = warp;
        double acc = 0.0;
        if (s_draft_tok[step + 1] >= 0 && is_finite_f32(s_cum_log_p[step - 1]) &&
            is_finite_f32(s_target_lse[step])) {
            const double p_prev = exp(static_cast<double>(s_cum_log_p[step - 1]));
            const int M = s_kept_cnt[step];
            const double t_lse = static_cast<double>(s_target_lse[step]);
            const double d_lse = static_cast<double>(s_draft_lse[step]);
            const bool d_lse_ok = is_finite_f32(s_draft_lse[step]);
            const int64_t d_row_off = draft_req_off + static_cast<int64_t>(step) * draft_stride1;

            for (int r = lane; r < M; r += 32) {
                const int32_t v = s_kept_id[step][r];
                const double m_b = exp(static_cast<double>(s_kept_val[step][r]) - t_lse);
                double m_s = 0.0;
                if (d_lse_ok && static_cast<uint32_t>(v) < static_cast<uint32_t>(draft_vocab_size)) {
                    float d_raw = load_elem(draft_logits, d_row_off + v, draft_fp32);
                    if (is_finite_f32(d_raw)) {
                        m_s = exp(static_cast<double>(__fdiv_rn(d_raw, draft_temp)) - d_lse);
                    }
                }
                const double diff = p_prev * m_b - m_s;
                if (diff > 0.0) acc += diff;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += shfl_xor_double(acc, off);
            }
        }
        if (lane == 0) {
            s_res_mass[step] = static_cast<float>(acc);
        }
    }
    __syncthreads();

    // 2d. Exact acceptance loop (thread 0, <= 8 iterations).
    if (tid == 0) {
        int accepted_length = 0;
        bool verifying = true;
        for (int i = 0; i < K; i++) {
            int32_t d_tok = s_draft_tok[i + 1];
            bool is_valid = (d_tok >= 0);
            verifying = verifying && is_valid;
            if (verifying) {
                if (use_block) {
                    int64_t step_seed = seed ^ (static_cast<int64_t>(i) << 32);
                    float u = philox_rand32(step_seed, s_pos[i], /*includes_zero=*/false);
                    double prefix_ratio = is_finite_f32(s_cum_log_p[i])
                                              ? exp(static_cast<double>(s_cum_log_p[i]))
                                              : 0.0;
                    int32_t next_d_tok = (i < K - 1) ? s_draft_tok[i + 2] : -1;
                    double h;
                    if (next_d_tok >= 0) {
                        double rm = static_cast<double>(s_res_mass[i + 1]);
                        double denom = rm + 1.0 - prefix_ratio;
                        h = (denom > 0.0) ? (rm / denom) : 1.0;
                    } else {
                        h = prefix_ratio;
                    }
                    if (static_cast<double>(u) <= h) {
                        accepted_length = i + 1;
                    }
                    sampled_out[i] = static_cast<int64_t>(d_tok);
                } else {
                    float u = philox_rand32(seed, s_pos[i], /*includes_zero=*/false);
                    float tlp = s_t_logp[i];
                    float dlp = s_d_logp[i];
                    bool accepted;
                    if (!is_finite_f32(tlp)) {
                        accepted = false;
                    } else if (!is_finite_f32(dlp)) {
                        accepted = true;
                    } else {
                        accepted = static_cast<double>(tlp) >
                                   log(static_cast<double>(u)) + static_cast<double>(dlp);
                    }
                    verifying = accepted;
                    if (accepted) accepted_length += 1;
                    sampled_out[i] = static_cast<int64_t>(d_tok);
                }
            }
        }
        s_scalars[6] = accepted_length;
    }
    __syncthreads();

    // 2e. Exact seeded Gumbel-max resampling at step tau = accepted_length.
    const int tau = s_scalars[6];
    const bool is_bonus = (tau == K);
    const bool is_valid_rejected = (!is_bonus) && (s_draft_tok[tau + 1] >= 0);
    const int M = s_kept_cnt[tau];
    const int64_t rpos = s_pos[tau];

    double my_score = -CUDART_INF;
    int32_t my_id = 0x7FFFFFFF;
    double my_fb_score = -CUDART_INF;
    int32_t my_fb_id = 0x7FFFFFFF;

    if (tid < M) {
        const int32_t v = s_kept_id[tau][tid];
        const float t_val = s_kept_val[tau][tid];
        float res_logit;

        if (is_bonus || !is_valid_rejected) {
            res_logit = t_val;
        } else {
            const double log_p_tau =
                (use_block && tau > 0)
                    ? (is_finite_f32(s_cum_log_p[tau - 1]) ? static_cast<double>(s_cum_log_p[tau - 1])
                                                           : -CUDART_INF)
                    : 0.0;
            if (!is_finite_f32(t_val) || !is_finite_f32(s_target_lse[tau]) || !is_finite_f64(log_p_tau)) {
                res_logit = -CUDART_INF_F;
            } else {
                const double t_lp =
                    static_cast<double>(t_val) - static_cast<double>(s_target_lse[tau]) + log_p_tau;
                const bool d_lse_ok = is_finite_f32(s_draft_lse[tau]);
                float d_raw = (d_lse_ok && static_cast<uint32_t>(v) < static_cast<uint32_t>(draft_vocab_size))
                                  ? load_elem(
                                        draft_logits,
                                        draft_req_off + static_cast<int64_t>(tau) * draft_stride1 + v,
                                        draft_fp32)
                                  : -CUDART_INF_F;
                if (!is_finite_f32(d_raw)) {
                    res_logit = static_cast<float>(t_lp);
                } else {
                    const double d_lp =
                        static_cast<double>(__fdiv_rn(d_raw, draft_temp)) -
                        static_cast<double>(s_draft_lse[tau]);
                    const double ratio = exp(d_lp - t_lp);
                    if (ratio < 1.0) {
                        res_logit = static_cast<float>(t_lp + log1p(-ratio));
                    } else {
                        res_logit = -CUDART_INF_F;
                    }
                }
            }
        }

        double g_noise;
        if (use_fp64) {
            double u = murmur3_uniform64(seed, rpos, static_cast<uint32_t>(v));
            g_noise = -log(-log(u));
            my_score = is_finite_f32(res_logit) ? (static_cast<double>(res_logit) + g_noise) : -CUDART_INF;
            my_fb_score = is_finite_f32(t_val) ? (static_cast<double>(t_val) + g_noise) : -CUDART_INF;
        } else {
            float u = murmur3_uniform32(seed, rpos, static_cast<uint32_t>(v));
            float gf = static_cast<float>(-log(-static_cast<double>(log1p_neg_stable(u))));
            my_score = is_finite_f32(res_logit) ? static_cast<double>(res_logit + gf) : -CUDART_INF;
            my_fb_score = is_finite_f32(t_val) ? static_cast<double>(t_val + gf) : -CUDART_INF;
        }
        if (my_score != my_score) my_score = -CUDART_INF;
        if (my_fb_score != my_fb_score) my_fb_score = -CUDART_INF;
        my_id = v;
        my_fb_id = v;
    }

    // Warp argmax (ties broken by smallest token_id)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double os = shfl_xor_double(my_score, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_id, off);
        if (os > my_score || (os == my_score && oi < my_id)) {
            my_score = os;
            my_id = oi;
        }
        double ofs = shfl_xor_double(my_fb_score, off);
        int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, my_fb_id, off);
        if (ofs > my_fb_score || (ofs == my_fb_score && ofi < my_fb_id)) {
            my_fb_score = ofs;
            my_fb_id = ofi;
        }
    }

    if (lane == 0) {
        s_warp_score[warp] = my_score;
        s_warp_id[warp] = my_id;
        s_warp_fb_score[warp] = my_fb_score;
        s_warp_fb_id[warp] = my_fb_id;
    }
    __syncthreads();

    if (warp == 0) {
        my_score = (lane < VERIFY_WARPS) ? s_warp_score[lane] : -CUDART_INF;
        my_id = (lane < VERIFY_WARPS) ? s_warp_id[lane] : 0x7FFFFFFF;
        my_fb_score = (lane < VERIFY_WARPS) ? s_warp_fb_score[lane] : -CUDART_INF;
        my_fb_id = (lane < VERIFY_WARPS) ? s_warp_fb_id[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = VERIFY_WARPS / 2; off > 0; off >>= 1) {
            double os = shfl_xor_double(my_score, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_id, off);
            if (os > my_score || (os == my_score && oi < my_id)) {
                my_score = os;
                my_id = oi;
            }
            double ofs = shfl_xor_double(my_fb_score, off);
            int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, my_fb_id, off);
            if (ofs > my_fb_score || (ofs == my_fb_score && ofi < my_fb_id)) {
                my_fb_score = ofs;
                my_fb_id = ofi;
            }
        }
        if (lane == 0) {
            int32_t winner = is_finite_f64(my_score) ? my_id
                             : (is_finite_f64(my_fb_score) ? my_fb_id : s_kept_id[tau][0]);
            sampled_out[tau] = static_cast<int64_t>(winner);
            const int32_t produced = tau + 1;
            if constexpr (FUSED_BATCH) {
                const bool chunked = (seq_lens[0] < prefill_len[req_state_idx]);
                num_sampled_out[0] = chunked ? 0 : produced;
                num_rejected_out[0] = chunked ? 0 : (num_steps - produced);
            } else {
                num_sampled_out[0] = produced;
            }
        }
    }
}

static int launch_draft_lse(
    cudaStream_t stream,
    int K,
    int draft_vocab_size,
    int req_state_idx,
    float draft_temp,
    int n_draft_cand,
    bool draft_fp32,
    int64_t draft_stride0,
    int64_t draft_stride1,
    int64_t draft_cand_stride,
    const void *draft_logits,
    const int32_t *draft_cand_rows,
    float *partial_max,
    float *partial_sum,
    int &splits_out) {

    cudaError_t err;
    if (draft_cand_rows != nullptr && n_draft_cand > 0) {
        int splits = (n_draft_cand + 511) / 512;
        if (splits < 1) splits = 1;
        if (splits > 16) splits = 16;
        splits_out = splits;
        dim3 grid(splits, K);
        if (draft_fp32) {
            err = pdl_launch(
                grid, LSE_THREADS, 0, stream, draft_lse_sparse_kernel<true>,
                draft_logits, draft_stride0, draft_stride1, req_state_idx,
                draft_vocab_size, draft_temp, draft_cand_rows, draft_cand_stride,
                n_draft_cand, splits, partial_max, partial_sum);
        } else {
            err = pdl_launch(
                grid, LSE_THREADS, 0, stream, draft_lse_sparse_kernel<false>,
                draft_logits, draft_stride0, draft_stride1, req_state_idx,
                draft_vocab_size, draft_temp, draft_cand_rows, draft_cand_stride,
                n_draft_cand, splits, partial_max, partial_sum);
        }
    } else {
        int splits = (draft_vocab_size + 2047) / 2048;
        if (splits < 1) splits = 1;
        if (splits > MAX_SPLITS) splits = MAX_SPLITS;
        splits_out = splits;
        dim3 grid(splits, K);
        if (draft_fp32) {
            err = pdl_launch(
                grid, LSE_THREADS, 0, stream, draft_lse_dense_kernel<true>,
                draft_logits, draft_stride0, draft_stride1, req_state_idx,
                draft_vocab_size, draft_temp, splits, partial_max, partial_sum);
        } else {
            err = pdl_launch(
                grid, LSE_THREADS, 0, stream, draft_lse_dense_kernel<false>,
                draft_logits, draft_stride0, draft_stride1, req_state_idx,
                draft_vocab_size, draft_temp, splits, partial_max, partial_sum);
        }
    }
    return static_cast<int>(err);
}

template <bool FUSED_BATCH>
static int launch_verify(
    cudaStream_t stream,
    int K,
    int vocab_size,
    int draft_vocab_size,
    int R,
    int top_k,
    float top_p,
    float temp,
    float draft_temp,
    int req_state_idx,
    int num_bias,
    int splits,
    int flags,
    int64_t target_stride,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const void *target_logits,
    const void *top_idx,
    const void *draft_logits,
    const int32_t *bias_ids,
    const float *bias_vals,
    const int64_t *seeds,
    const float *partial_max,
    const float *partial_sum,
    const int32_t *input_ids,
    const int64_t *positions,
    const void *logits_indices,
    const int32_t *expanded_local_pos,
    const int32_t *seq_lens,
    const int32_t *prefill_len,
    const int32_t *draft_sampled_raw,
    const int64_t *pos_raw,
    int64_t *sampled_out,
    int32_t *num_sampled_out,
    int32_t *num_rejected_out) {

    const int fast_threads = (K + 1) * 32;
    cudaError_t err;
    if (top_k <= 32 && R <= 512 && num_bias <= 32) {
        err = pdl_launch(
            dim3(1), fast_threads, 0, stream, fast_block_verify_fast_kernel<FUSED_BATCH, 16>,
            K, vocab_size, draft_vocab_size, R, top_k, top_p, temp, draft_temp,
            req_state_idx, num_bias, splits, flags,
            target_stride, draft_stride0, draft_stride1,
            target_logits, top_idx, draft_logits, bias_ids, bias_vals, seeds,
            partial_max, partial_sum,
            input_ids, positions, logits_indices, expanded_local_pos, seq_lens, prefill_len,
            draft_sampled_raw, pos_raw,
            sampled_out, num_sampled_out, num_rejected_out);
    } else if (top_k <= 32 && R <= 1024) {
        err = pdl_launch(
            dim3(1), fast_threads, 0, stream, fast_block_verify_fast_kernel<FUSED_BATCH, 32>,
            K, vocab_size, draft_vocab_size, R, top_k, top_p, temp, draft_temp,
            req_state_idx, num_bias, splits, flags,
            target_stride, draft_stride0, draft_stride1,
            target_logits, top_idx, draft_logits, bias_ids, bias_vals, seeds,
            partial_max, partial_sum,
            input_ids, positions, logits_indices, expanded_local_pos, seq_lens, prefill_len,
            draft_sampled_raw, pos_raw,
            sampled_out, num_sampled_out, num_rejected_out);
    } else {
        err = pdl_launch(
            dim3(1), VERIFY_THREADS, 0, stream, fast_block_verify_kernel<FUSED_BATCH>,
            K, vocab_size, draft_vocab_size, R, top_k, top_p, temp, draft_temp,
            req_state_idx, num_bias, splits, flags,
            target_stride, draft_stride0, draft_stride1,
            target_logits, top_idx, draft_logits, bias_ids, bias_vals, seeds,
            partial_max, partial_sum,
            input_ids, positions, logits_indices, expanded_local_pos, seq_lens, prefill_len,
            draft_sampled_raw, pos_raw,
            sampled_out, num_sampled_out, num_rejected_out);
    }
    return static_cast<int>(err);
}

static int validate_common(
    int K, int vocab_size, int draft_vocab_size, int R, int top_k,
    float top_p, float temp, float draft_temp, int req_state_idx, int num_bias) {
    if (K < 1 || K > MAX_K) return -1;
    if (vocab_size < 1 || draft_vocab_size < 1 || draft_vocab_size > vocab_size) return -2;
    if (R < 1 || R > MAX_R) return -3;
    if (top_k < 1 || top_k > MAX_TOPK || top_k > R) return -4;
    if (!(top_p > 0.0f && top_p <= 1.0f)) return -5;
    if (!(temp > 0.0f) || !(draft_temp > 0.0f)) return -6;
    if (req_state_idx < 0) return -7;
    if (num_bias < 0 || num_bias > MAX_BIAS) return -8;
    return 0;
}

} // namespace fc_verify

using namespace fc_verify;

extern "C" int fast_verify_batch(
    cudaStream_t stream,
    int K,
    int vocab_size,
    int draft_vocab_size,
    int R,
    int top_k,
    float top_p,
    float temp,
    float draft_temp,
    int req_state_idx,
    int num_bias,
    int n_draft_cand,
    int flags,
    int64_t target_stride,
    int64_t draft_stride0,
    int64_t draft_stride1,
    int64_t draft_cand_stride,
    const void *target_logits,
    const void *top_idx,
    const void *draft_logits,
    const int32_t *draft_cand_rows,
    const int32_t *bias_ids,
    const float *bias_vals,
    const int64_t *seeds,
    const int32_t *input_ids,
    const int64_t *positions,
    const void *logits_indices,
    const int32_t *expanded_local_pos,
    const int32_t *seq_lens,
    const int32_t *prefill_len,
    float *scratch,
    int64_t *sampled_out,
    int32_t *num_sampled_out,
    int32_t *num_rejected_out) {

    int rc = validate_common(K, vocab_size, draft_vocab_size, R, top_k, top_p,
                             temp, draft_temp, req_state_idx, num_bias);
    if (rc) return rc;

    float *partial_max = scratch;
    float *partial_sum = scratch + MAX_K * MAX_SPLITS;
    int splits = 1;
    rc = launch_draft_lse(
        stream, K, draft_vocab_size, req_state_idx, draft_temp,
        n_draft_cand, (flags & FLAG_DRAFT_FP32) != 0,
        draft_stride0, draft_stride1, draft_cand_stride,
        draft_logits, draft_cand_rows, partial_max, partial_sum, splits);
    if (rc) return rc;

    return launch_verify<true>(
        stream, K, vocab_size, draft_vocab_size, R, top_k, top_p, temp, draft_temp,
        req_state_idx, num_bias, splits, flags,
        target_stride, draft_stride0, draft_stride1,
        target_logits, top_idx, draft_logits, bias_ids, bias_vals, seeds,
        partial_max, partial_sum,
        input_ids, positions, logits_indices, expanded_local_pos, seq_lens, prefill_len,
        nullptr, nullptr,
        sampled_out, num_sampled_out, num_rejected_out);
}

extern "C" int fast_verify_raw(
    cudaStream_t stream,
    int K,
    int vocab_size,
    int draft_vocab_size,
    int R,
    int top_k,
    float top_p,
    float temp,
    float draft_temp,
    int req_state_idx,
    int num_bias,
    int n_draft_cand,
    int flags,
    int64_t target_stride,
    int64_t draft_stride0,
    int64_t draft_stride1,
    int64_t draft_cand_stride,
    const void *target_logits,
    const void *top_idx,
    const void *draft_logits,
    const int32_t *draft_cand_rows,
    const int32_t *bias_ids,
    const float *bias_vals,
    const int64_t *seeds,
    const int32_t *draft_sampled,
    const int64_t *pos,
    float *scratch,
    int64_t *sampled_out,
    int32_t *num_sampled_out) {

    int rc = validate_common(K, vocab_size, draft_vocab_size, R, top_k, top_p,
                             temp, draft_temp, req_state_idx, num_bias);
    if (rc) return rc;

    float *partial_max = scratch;
    float *partial_sum = scratch + MAX_K * MAX_SPLITS;
    int splits = 1;
    rc = launch_draft_lse(
        stream, K, draft_vocab_size, req_state_idx, draft_temp,
        n_draft_cand, (flags & FLAG_DRAFT_FP32) != 0,
        draft_stride0, draft_stride1, draft_cand_stride,
        draft_logits, draft_cand_rows, partial_max, partial_sum, splits);
    if (rc) return rc;

    return launch_verify<false>(
        stream, K, vocab_size, draft_vocab_size, R, top_k, top_p, temp, draft_temp,
        req_state_idx, num_bias, splits, flags,
        target_stride, draft_stride0, draft_stride1,
        target_logits, top_idx, draft_logits, bias_ids, bias_vals, seeds,
        partial_max, partial_sum,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        draft_sampled, pos,
        sampled_out, num_sampled_out, nullptr);
}
