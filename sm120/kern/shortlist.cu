// First pass over the full LM head. Used only with original BF16 row refinement.
// Supports:
//  1) Group-32 W4A8 (m16n8k32 INT8 MMA) with 2-stage register prefetch & L2 streaming.
//  2) Group-16 NVFP4 (m16n8k64 FP4 block-scaled MMA) with 2x finer scales & zero unpack ALU.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "fp4.cuh"

namespace {
using bf = __nv_bfloat16;
using u32 = uint32_t;
constexpr int K = 2048, G = 32, NG = K / G;
constexpr int KK_FP4 = K / 64;
struct alignas(8) BF4 { bf data[4]; };
struct alignas(16) BF8 { bf v[8]; };

__device__ __forceinline__ half2 ldcs_half2(const half2 *p) {
    u32 raw = __ldcs(reinterpret_cast<const u32 *>(p));
    return *reinterpret_cast<const half2 *>(&raw);
}

__global__ __launch_bounds__(256)
void quant_groups(const BF4 *__restrict__ x, uint2 *__restrict__ q, float *__restrict__ s, int t) {
    int tid = threadIdx.x, v = blockIdx.x * 4 + tid / 64, tok = tid / 8 % 8, k = tid % 8;
    auto a = x[(min(tok, t - 1) * NG + v) * 8 + k];
    float u[4], m = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        u[l] = __bfloat162float(a.data[l]);
        m = fmaxf(m, fabsf(u[l]));
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    u32 b = 0;
    float inv = 127.f / fmaxf(m, 1.e-20f);
    #pragma unroll
    for (int l = 0; l < 4; l++) b |= (__float2int_rn(u[l] * inv) & 255u) << (l * 8);
    u32 c = __shfl_xor_sync(~0u, b, 4);
    if (k < 4) q[v * 32 + tok * 4 + k] = make_uint2(b, c);
    if (!k) s[v * 8 + tok] = m / 127.f;
}

__device__ __forceinline__ u32 decode(u32 r) {
    // Add separately in each byte without byte overflow. Flipping the sign
    // bit then implements byte-wise subtraction of the stored zero point.
    return ((r & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ int4 mma(uint2 a, uint2 b) {
    int4 z;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                 : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
                 : "r"(decode(a.x)), "r"(decode(a.y)),
                   "r"(decode(a.x >> 4)), "r"(decode(a.y >> 4)), "r"(b.x), "r"(b.y));
    return z;
}

// W4A8 shortlist GEMM with 2-stage register prefetch & L2 evict-first (__ldcs)
// on the 286 MB streaming vocab weights so MTP proposal tables stay hot in L2.
template <int NW>
__global__ __launch_bounds__(32 * NW)
void predict(const uint2 *__restrict__ w, const half2 *__restrict__ s,
             const uint2 *__restrict__ x, const float *__restrict__ a,
             bf *__restrict__ logits, int n, int t) {
    constexpr int ITERS = NG / NW;
    int i = threadIdx.x, warp = i >> 5, lane = i & 31;
    int tile = blockIdx.x;
    const uint2 *wb = w + size_t(tile) * NG * 32;
    const half2 *sb = s + size_t(tile) * NG * 8;
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    int gID = lane >> 2, tID = lane & 3;

    int g0 = warp;
    uint2 v = __ldcs(wb + g0 * 32 + lane);
    half2 wsh = ldcs_half2(sb + g0 * 8 + gID);
    uint2 input = x[g0 * 32 + lane];
    float2 scale = a2[g0 * 4 + tID];
    float4 acc = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        uint2 v_n;
        half2 wsh_n;
        uint2 input_n;
        float2 scale_n;
        if (j + 1 < ITERS) {
            int gn = (j + 1) * NW + warp;
            v_n = __ldcs(wb + gn * 32 + lane);
            wsh_n = ldcs_half2(sb + gn * 8 + gID);
            input_n = x[gn * 32 + lane];
            scale_n = a2[gn * 4 + tID];
        }
        int4 z = mma(v, input);
        float2 ws = __half22float2(wsh);
        acc.x = fmaf(float(z.x) * scale.x, ws.x, acc.x);
        acc.y = fmaf(float(z.y) * scale.y, ws.x, acc.y);
        acc.z = fmaf(float(z.z) * scale.x, ws.y, acc.z);
        acc.w = fmaf(float(z.w) * scale.y, ws.y, acc.w);
        v = v_n;
        wsh = wsh_n;
        input = input_n;
        scale = scale_n;
    }

    __shared__ float4 sm[NW][32];
    sm[warp][lane] = acc;
    __syncthreads();
    if (i < 16 * t) {
        int tok = i / 16, c = i % 16, pos = (c % 8) * 4 + tok / 2;
        float total = 0.f;
        #pragma unroll
        for (int r = 0; r < NW; r++)
            total += reinterpret_cast<float *>(&sm[r][pos])[(c / 8) * 2 + (tok % 2)];
        logits[size_t(tok) * n + tile * 16 + c] = __float2bfloat16_rn(total);
    }
}

// Direct BF16 -> NVFP4 WTile packer for LM head [n, 2048].
// One warp packs one 16x64 WTile (4 group-16 ue4m3 scales per row).
__device__ __forceinline__ void quant_w8_fp4(const BF8 *src, float gs_w,
                                             fc::u32 &q_out, fc::u8 &code_out) {
    BF8 a = *src;
    float v[8], am = 0.f;
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        v[l] = __bfloat162float(a.v[l]);
        am = fmaxf(am, fabsf(v[l]));
    }
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
    fc::u8 code = fc::e4(am * gs_w * (1.f / 6.f));
    float sc = fc::e4val(code);
    float inv = sc > 0.f ? (gs_w / sc) : 0.f;
    q_out = fc::cvt8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                     v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    code_out = code;
}

__global__ __launch_bounds__(128)
void pack_fp4_kernel(const BF8 *__restrict__ w, fc::WTile *__restrict__ wtiles,
                     int n, float gs_w) {
    int t_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int total_tiles = (n / 16) * KK_FP4;
    if (t_idx >= total_tiles) return;

    int lane = threadIdx.x & 31, gID = lane >> 2, tID = lane & 3;
    int m = t_idx / KK_FP4, p = t_idx % KK_FP4;
    int row0 = m * 16 + gID;
    int row1 = row0 + 8;
    const BF8 *r0 = w + size_t(row0) * (K / 8) + p * 8;
    const BF8 *r1 = w + size_t(row1) * (K / 8) + p * 8;

    fc::u32 q0_lo, q1_lo, q0_hi, q1_hi;
    fc::u8 c0_lo, c1_lo, c0_hi, c1_hi;
    quant_w8_fp4(r0 + tID, gs_w, q0_lo, c0_lo);
    quant_w8_fp4(r1 + tID, gs_w, q1_lo, c1_lo);
    quant_w8_fp4(r0 + 4 + tID, gs_w, q0_hi, c0_hi);
    quant_w8_fp4(r1 + 4 + tID, gs_w, q1_hi, c1_hi);

    wtiles[t_idx].w[lane] = make_uint4(q0_lo, q1_lo, q0_hi, q1_hi);

    u32 c0_g1 = __shfl_xor_sync(~0u, u32(c0_lo), 2);
    u32 c0_g3 = __shfl_xor_sync(~0u, u32(c0_hi), 2);
    u32 c1_g1 = __shfl_xor_sync(~0u, u32(c1_lo), 2);
    u32 c1_g3 = __shfl_xor_sync(~0u, u32(c1_hi), 2);
    if (tID == 0) {
        wtiles[t_idx].sf[gID * 2 + 0] =
            u32(c0_lo) | (c0_g1 << 8) | (u32(c0_hi) << 16) | (c0_g3 << 24);
        wtiles[t_idx].sf[gID * 2 + 1] =
            u32(c1_lo) | (c1_g1 << 8) | (u32(c1_hi) << 16) | (c1_g3 << 24);
    }
}

// Per-token dynamic NVFP4 activation quantizer: 1 CTA of 256 threads per token.
// Computes per-token global scale gs_x so ue4m3 never saturates or underflows.
__global__ __launch_bounds__(256)
void quant_fp4_x(const BF8 *__restrict__ x, fc::u32 *__restrict__ xq,
                 fc::u8 *__restrict__ xs, float *__restrict__ alpha_x, float gs_w) {
    __shared__ float sm_max[8];
    int tok = blockIdx.x;
    int i = threadIdx.x;
    BF8 a = x[tok * (K / 8) + i];
    float v[8], am8 = 0.f;
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        v[l] = __bfloat162float(a.v[l]);
        am8 = fmaxf(am8, fabsf(v[l]));
    }
    // Per-token global amax across all 256 threads.
    float am_w = am8;
    #pragma unroll
    for (int d = 16; d; d >>= 1) am_w = fmaxf(am_w, __shfl_xor_sync(~0u, am_w, d));
    if ((i & 31) == 0) sm_max[i >> 5] = am_w;
    __syncthreads();
    float tok_max = sm_max[i & 7];
    #pragma unroll
    for (int d = 4; d; d >>= 1) tok_max = fmaxf(tok_max, __shfl_xor_sync(~0u, tok_max, d));

    float gs_x = (256.f * 6.f) / fmaxf(tok_max, 1.e-8f);
    if (i == 0) alpha_x[tok] = 1.f / (gs_w * gs_x);

    // Group-16 quantization (pairs of adjacent threads).
    float am16 = fmaxf(am8, __shfl_xor_sync(~0u, am8, 1));
    fc::u8 code = fc::e4(am16 * gs_x * (1.f / 6.f));
    float sc = fc::e4val(code);
    float inv = sc > 0.f ? (gs_x / sc) : 0.f;
    xq[tok * (K / 8) + i] = fc::cvt8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                     v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    if ((i & 1) == 0) xs[tok * (K / 16) + (i >> 1)] = code;
}

// NVFP4 m16n8k64 shortlist GEMM with 2-stage register prefetch & L2 streaming.
template <int NW>
__global__ __launch_bounds__(32 * NW)
void predict_fp4(const fc::WTile *__restrict__ wtiles,
                 const fc::u32 *__restrict__ xq, const fc::u32 *__restrict__ xs,
                 const float *__restrict__ alpha_x,
                 bf *__restrict__ logits, int n, int t) {
    constexpr int ITERS = KK_FP4 / NW;
    int i = threadIdx.x, warp = i >> 5, lane = i & 31;
    int tile = blockIdx.x;
    int tok_b = min(lane >> 2, t - 1);
    int tID = lane & 3;
    int sf_idx = fc::sf_lane(lane);
    const fc::WTile *wb = wtiles + size_t(tile) * KK_FP4;

    int p0 = warp;
    uint4 wt = __ldcs(&wb[p0].w[lane]);
    fc::u32 ws = __ldcs(&wb[p0].sf[sf_idx]);
    uint2 act = fc::load_b(xq + (tok_b * KK_FP4 + p0) * 8, tID);
    fc::u32 bs = xs[tok_b * KK_FP4 + p0];
    float4 acc = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        uint4 wt_n;
        fc::u32 ws_n, bs_n;
        uint2 act_n;
        if (j + 1 < ITERS) {
            int pn = (j + 1) * NW + warp;
            wt_n = __ldcs(&wb[pn].w[lane]);
            ws_n = __ldcs(&wb[pn].sf[sf_idx]);
            act_n = fc::load_b(xq + (tok_b * KK_FP4 + pn) * 8, tID);
            bs_n = xs[tok_b * KK_FP4 + pn];
        }
        fc::mma(acc, wt, act, ws, bs);
        wt = wt_n;
        ws = ws_n;
        act = act_n;
        bs = bs_n;
    }

    __shared__ float4 sm[NW][32];
    sm[warp][lane] = acc;
    __syncthreads();
    if (i < 16 * t) {
        int tok = i / 16, c = i % 16, pos = (c % 8) * 4 + tok / 2;
        float total = 0.f;
        #pragma unroll
        for (int r = 0; r < NW; r++)
            total += reinterpret_cast<float *>(&sm[r][pos])[(c / 8) * 2 + (tok % 2)];
        logits[size_t(tok) * n + tile * 16 + c] = __float2bfloat16_rn(total * alpha_x[tok]);
    }
}
} // namespace

extern "C" int shortlist(cudaStream_t stream, int t, int n, int mode,
                         const void *x, const uint2 *w, const half2 *ws,
                         uint2 *xq, float *xs, bf *y) {
    if (t < 1 || t > 8 || n % 16 || n < 16) return -1;
    quant_groups<<<NG / 4, 256, 0, stream>>>(static_cast<const BF4 *>(x), xq, xs, t);
    #define RUN(W) predict<W><<<n / 16, 32 * W, 0, stream>>>(w, ws, xq, xs, y, n, t)
    switch (mode) {
        case 0: RUN(4); break;
        case 1: RUN(8); break;
        case 2: RUN(16); break;
        default: return -2;
    }
    #undef RUN
    return cudaGetLastError();
}

extern "C" int pack_fp4(cudaStream_t stream, int n, float gs_w,
                        const void *w_bf16, void *wtiles) {
    if (n % 16 || n < 16) return -1;
    int total_tiles = (n / 16) * KK_FP4;
    pack_fp4_kernel<<<(total_tiles + 3) / 4, 128, 0, stream>>>(
        static_cast<const BF8 *>(w_bf16), static_cast<fc::WTile *>(wtiles), n, gs_w);
    return cudaGetLastError();
}

extern "C" int shortlist_fp4(cudaStream_t stream, int t, int n, int mode, float gs_w,
                             const void *x, const void *wtiles,
                             void *xq, void *xs, float *alpha_x, bf *y) {
    if (t < 1 || t > 8 || n % 16 || n < 16) return -1;
    quant_fp4_x<<<t, 256, 0, stream>>>(
        static_cast<const BF8 *>(x), static_cast<fc::u32 *>(xq),
        static_cast<fc::u8 *>(xs), alpha_x, gs_w);
    #define RUN4(W) predict_fp4<W><<<n / 16, 32 * W, 0, stream>>>( \
        static_cast<const fc::WTile *>(wtiles), static_cast<const fc::u32 *>(xq), \
        static_cast<const fc::u32 *>(xs), alpha_x, y, n, t)
    switch (mode) {
        case 0: RUN4(4); break;
        case 1: RUN4(8); break;
        case 2: RUN4(16); break;
        default: return -2;
    }
    #undef RUN4
    return cudaGetLastError();
}
