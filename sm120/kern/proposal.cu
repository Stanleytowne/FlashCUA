// Approximate *proposal* search for Qwen4 MTP. No target-side filtering.
// Bucket-major fused search+choose, optional L2-resident W8/W4 rerank with
// contiguous fixed rows, and fused sparse-clear of persistent -inf logits.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.cuh"

using bf = __nv_bfloat16;
struct alignas(16) Vec { bf v[8]; };

namespace {
using bf2 = __nv_bfloat162;
using u32 = unsigned;
constexpr int K = 2048;

struct alignas(16) Act4 {
    int4 lo, hi;
};

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(~0u, x, s);
    return x;
}

__device__ __forceinline__ half ldcs_half(const half *p) {
    return __ushort_as_half(__ldcs(reinterpret_cast<const unsigned short *>(p)));
}

__device__ __forceinline__ int dot_w4(u32 a, int lo, int hi, int acc) {
    return __dp4a(int((a >> 4) & 0x0f0f0f0fu), hi,
                  __dp4a(int(a & 0x0f0f0f0fu), lo, acc));
}

__device__ __forceinline__ int madd_w4(uint4 w, int4 lo, int4 hi, int corr) {
    int s = dot_w4(w.x, lo.x, hi.x, corr);
    s = dot_w4(w.y, lo.y, hi.y, s);
    s = dot_w4(w.z, lo.z, hi.z, s);
    s = dot_w4(w.w, lo.w, hi.w, s);
    return s;
}

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Legacy row-major packers (kept for backward ABI compatibility with build()).
__global__ void pack(const bf2 *__restrict__ w, uint2 *bits, float *scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / 32, lane = i % 32;
    float am = 0;
    u32 q[2] = {0, 0};
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        float2 a = __bfloat1622float2(w[size_t(row) * (K / 2) + j * 64 + lane * 2]);
        float2 b = __bfloat1622float2(w[size_t(row) * (K / 2) + j * 64 + lane * 2 + 1]);
        am += fabsf(a.x) + fabsf(a.y) + fabsf(b.x) + fabsf(b.y);
        u32 mask = (a.x > 0) | ((a.y > 0) << 1) | ((b.x > 0) << 2) | ((b.y > 0) << 3);
        q[j / 8] |= mask << (j % 8 * 4);
    }
    bits[i] = make_uint2(q[0], q[1]);
    am = warp_sum(am);
    if (lane == 0) scale[row] = am;
}

__global__ void pack_two(const bf2 *__restrict__ w, uint4 *bits, float *scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / 32, lane = i % 32;
    float a[64], mean = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        size_t l = size_t(row) * (K / 2) + j * 64 + lane * 2;
        float2 u = __bfloat1622float2(w[l]), v = __bfloat1622float2(w[l + 1]);
        a[4 * j] = u.x; a[4 * j + 1] = u.y; a[4 * j + 2] = v.x; a[4 * j + 3] = v.y;
        mean += fabsf(u.x) + fabsf(u.y) + fabsf(v.x) + fabsf(v.y);
    }
    float s = warp_sum(mean) * (0.615f / K);
    uint4 packed;
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        u32 codes[4] = {};
        float num = 0.f, den = 0.f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            unsigned hi = fabsf(a[j]) >= 2 * s, positive = a[j] > 0.f;
            unsigned c = positive ? 2 + hi : 1 - hi;
            codes[j / 16] |= c << ((j % 4) * 8 + (j / 4 % 4) * 2);
            num += fabsf(a[j]) * (hi ? 3.f : 1.f);
            den += hi ? 9.f : 1.f;
        }
        s = warp_sum(num) / warp_sum(den);
        packed = {codes[0], codes[1], codes[2], codes[3]};
    }
    bits[i] = packed;
    if (!lane) scale[row] = s;
}

// Bucket-major packers: row r = g + ng * m is stored at dst = g * B + m.
// Also writes row-major scale[row] for compatibility with diagnostics/tests.
__global__ void pack_bucketed_1b(const bf2 *__restrict__ w, uint2 *__restrict__ bbits,
                                 float *__restrict__ bscale, float *__restrict__ scale,
                                 int B, int ng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / 32, lane = i % 32;
    float am = 0.f;
    u32 q[2] = {0, 0};
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        size_t l = size_t(row) * (K / 2) + j * 64 + lane * 2;
        float2 a = __bfloat1622float2(w[l]);
        float2 b = __bfloat1622float2(w[l + 1]);
        am += fabsf(a.x) + fabsf(a.y) + fabsf(b.x) + fabsf(b.y);
        u32 mask = (a.x > 0.f) | ((a.y > 0.f) << 1) | ((b.x > 0.f) << 2) | ((b.y > 0.f) << 3);
        q[j / 8] |= mask << ((j % 8) * 4);
    }
    int g = row % ng, m = row / ng;
    int dst = g * B + m;
    bbits[size_t(dst) * 32 + lane] = make_uint2(q[0], q[1]);
    am = warp_sum(am);
    if (lane == 0) {
        bscale[dst] = am;
        if (scale) scale[row] = am;
    }
}

__global__ void pack_bucketed_2b(const bf2 *__restrict__ w, uint4 *__restrict__ bbits,
                                 float *__restrict__ bscale, float *__restrict__ scale,
                                 int B, int ng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / 32, lane = i % 32;
    float a[64], mean = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        size_t l = size_t(row) * (K / 2) + j * 64 + lane * 2;
        float2 u = __bfloat1622float2(w[l]), v = __bfloat1622float2(w[l + 1]);
        a[4 * j] = u.x; a[4 * j + 1] = u.y; a[4 * j + 2] = v.x; a[4 * j + 3] = v.y;
        mean += fabsf(u.x) + fabsf(u.y) + fabsf(v.x) + fabsf(v.y);
    }
    float s = warp_sum(mean) * (0.615f / K);
    uint4 packed;
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        u32 codes[4] = {};
        float num = 0.f, den = 0.f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            unsigned hi = fabsf(a[j]) >= 2 * s, positive = a[j] > 0.f;
            unsigned c = positive ? 2 + hi : 1 - hi;
            codes[j / 16] |= c << ((j % 4) * 8 + (j / 4 % 4) * 2);
            num += fabsf(a[j]) * (hi ? 3.f : 1.f);
            den += hi ? 9.f : 1.f;
        }
        s = warp_sum(num) / warp_sum(den);
        packed = {codes[0], codes[1], codes[2], codes[3]};
    }
    int g = row % ng, m = row / ng;
    int dst = g * B + m;
    bbits[size_t(dst) * 32 + lane] = packed;
    if (!lane) {
        bscale[dst] = s;
        if (scale) scale[row] = s;
    }
}

// Quantize BF16 weight rows into group-64 INT8 (W8) for L2-resident rerank.
// Layout per row: 4 chunks x 32 lanes x 16 bytes (uint4) = 2048 B; 32 half scales = 64 B.
// Within each chunk, 4 consecutive lanes share one group-64 scale: g = c*8 + (lane>>2).
__global__ void pack_w8_rows(const Vec *__restrict__ w, const int *__restrict__ row_ids,
                             uint4 *__restrict__ w_out, half *__restrict__ ws_out, int count) {
    int out_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (out_row >= count) return;
    int src_row = row_ids ? row_ids[out_row] : out_row;
    const Vec *src = w + size_t(src_row) * (K / 8);
    uint4 *dst = w_out + size_t(out_row) * 128;
    half *sdst = ws_out + size_t(out_row) * 32;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int elem_base = (c * 32 + lane) * 2;
        Vec v0 = src[elem_base];
        Vec v1 = src[elem_base + 1];
        float f[16], am = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            f[j] = __bfloat162float(v0.v[j]);
            f[j + 8] = __bfloat162float(v1.v[j]);
            am = fmaxf(am, fmaxf(fabsf(f[j]), fabsf(f[j + 8])));
        }
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
        float sc_f = fmaxf(am, 1.e-8f) * (1.f / 127.f);
        half sc_h = __float2half(sc_f);
        float inv = 1.f / fmaxf(__half2float(sc_h), 1.e-8f);
        u32 packed[4] = {};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q0 = clamp_int(__float2int_rn(f[4 * k + 0] * inv), -127, 127);
            int q1 = clamp_int(__float2int_rn(f[4 * k + 1] * inv), -127, 127);
            int q2 = clamp_int(__float2int_rn(f[4 * k + 2] * inv), -127, 127);
            int q3 = clamp_int(__float2int_rn(f[4 * k + 3] * inv), -127, 127);
            packed[k] = (q0 & 255u) | ((q1 & 255u) << 8) | ((q2 & 255u) << 16) | ((q3 & 255u) << 24);
        }
        dst[c * 32 + lane] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        if ((lane & 3) == 0) sdst[c * 8 + (lane >> 2)] = sc_h;
    }
}

// Quantize BF16 weight rows into group-32 fitted INT4 (W4) for L2-resident rerank.
// Layout per row: 2 chunks x 32 lanes x 16 bytes (uint4) = 1024 B; 64 half scales = 128 B.
// Each lane holds one complete 32-element group g = c*32 + lane.
__global__ void pack_w4_rows(const Vec *__restrict__ w, const int *__restrict__ row_ids,
                             uint4 *__restrict__ w_out, half *__restrict__ ws_out, int count) {
    int out_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (out_row >= count) return;
    int src_row = row_ids ? row_ids[out_row] : out_row;
    const Vec *src = w + size_t(src_row) * (K / 8);
    uint4 *dst = w_out + size_t(out_row) * 64;
    half *sdst = ws_out + size_t(out_row) * 64;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        int g = c * 32 + lane;
        float f[32], am = 0.f;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            Vec v = src[g * 4 + b];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                float val = __bfloat162float(v.v[j]);
                f[b * 8 + j] = val;
                am = fmaxf(am, fabsf(val));
            }
        }
        float sc = fmaxf(am, 1.e-8f) * (1.f / 7.f);
        float inv0 = 1.f / sc;
        float num = 0.f, den = 0.f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            int q = clamp_int(__float2int_rn(f[j] * inv0), -8, 7);
            num += f[j] * float(q);
            den += float(q * q);
        }
        if (den > 0.f) sc = fmaxf(num / den, 1.e-8f);
        half sc_h = __float2half(sc);
        float inv = 1.f / fmaxf(__half2float(sc_h), 1.e-8f);
        u32 words[4] = {};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            u32 word = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                u32 lo = u32(clamp_int(__float2int_rn(f[8 * k + j] * inv), -8, 7) + 8);
                u32 hi = u32(clamp_int(__float2int_rn(f[8 * k + 4 + j] * inv), -8, 7) + 8);
                word |= (lo | (hi << 4)) << (8 * j);
            }
            words[k] = word;
        }
        dst[g] = make_uint4(words[0], words[1], words[2], words[3]);
        sdst[g] = sc_h;
    }
}

// Legacy quant kernel (for legacy project()).
__global__ void quant(const bf2 *x, int *xq) {
    __shared__ float maxima[16];
    __shared__ int total[16];
    int i = threadIdx.x;
    float2 a = __bfloat1622float2(x[i * 2]), b = __bfloat1622float2(x[i * 2 + 1]);
    float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    #pragma unroll
    for (int j = 16; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
    if (!(i & 31)) maxima[i >> 5] = m;
    __syncthreads();
    m = maxima[i & 15];
    #pragma unroll
    for (int j = 8; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
    float f = 127.f / fmaxf(m, 1.e-20f);
    int v0 = __float2int_rn(a.x * f), v1 = __float2int_rn(a.y * f);
    int v2 = __float2int_rn(b.x * f), v3 = __float2int_rn(b.y * f);
    xq[i] = (v0 & 255) | ((v1 & 255) << 8) | ((v2 & 255) << 16) | ((v3 & 255) << 24);
    int r = __reduce_add_sync(~0u, v0 + v1 + v2 + v3);
    if (!(i & 31)) total[i >> 5] = r;
    __syncthreads();
    if (i < 32) {
        r = __reduce_add_sync(~0u, i < 16 ? total[i] : 0);
        if (i == 0) xq[512] = r;
    }
}

// Fused input quantizer: produces global INT8 xq (for search_choose) AND
// group-64 (W8) or group-32 (W4) INT8 activations for rerank in one 512-thread CTA.
template <bool DO_SEARCH, int RERANK_MODE>
__global__ __launch_bounds__(512)
void quant_all(const bf2 *__restrict__ x, int *__restrict__ xq,
               void *__restrict__ xq_r, float *__restrict__ xs_r, int *__restrict__ xc_r) {
    __shared__ float maxima[16];
    __shared__ int total[16];
    int i = threadIdx.x;
    pdl_wait();
    float2 a = __bfloat1622float2(x[i * 2]), b = __bfloat1622float2(x[i * 2 + 1]);
    float m4 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));

    if constexpr (DO_SEARCH) {
        float m = m4;
        #pragma unroll
        for (int j = 16; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
        if (!(i & 31)) maxima[i >> 5] = m;
        __syncthreads();
        m = maxima[i & 15];
        #pragma unroll
        for (int j = 8; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
        float f = 127.f / fmaxf(m, 1.e-20f);
        int v0 = __float2int_rn(a.x * f), v1 = __float2int_rn(a.y * f);
        int v2 = __float2int_rn(b.x * f), v3 = __float2int_rn(b.y * f);
        xq[i] = (v0 & 255) | ((v1 & 255) << 8) | ((v2 & 255) << 16) | ((v3 & 255) << 24);
        int r = __reduce_add_sync(~0u, v0 + v1 + v2 + v3);
        if (!(i & 31)) total[i >> 5] = r;
        __syncthreads();
        if (i < 32) {
            r = __reduce_add_sync(~0u, i < 16 ? total[i] : 0);
            if (i == 0) xq[512] = r;
        }
    }

    if constexpr (RERANK_MODE == 1) {
        // Group-64 INT8: 16 consecutive threads per group.
        float m64 = m4;
        #pragma unroll
        for (int d = 8; d; d >>= 1) m64 = fmaxf(m64, __shfl_xor_sync(~0u, m64, d));
        float inv = 127.f / fmaxf(m64, 1.e-20f);
        int v0 = __float2int_rn(a.x * inv), v1 = __float2int_rn(a.y * inv);
        int v2 = __float2int_rn(b.x * inv), v3 = __float2int_rn(b.y * inv);
        static_cast<int *>(xq_r)[i] =
            (v0 & 255) | ((v1 & 255) << 8) | ((v2 & 255) << 16) | ((v3 & 255) << 24);
        if ((i & 15) == 0) xs_r[i >> 4] = m64 * (1.f / 127.f);
    } else if constexpr (RERANK_MODE == 2) {
        // Group-32 INT8: 8 consecutive threads per group, packed as Act4 {lo, hi}.
        float m32 = m4;
        #pragma unroll
        for (int d = 4; d; d >>= 1) m32 = fmaxf(m32, __shfl_xor_sync(~0u, m32, d));
        float inv = 127.f / fmaxf(m32, 1.e-20f);
        int v0 = __float2int_rn(a.x * inv), v1 = __float2int_rn(a.y * inv);
        int v2 = __float2int_rn(b.x * inv), v3 = __float2int_rn(b.y * inv);
        int p = (v0 & 255) | ((v1 & 255) << 8) | ((v2 & 255) << 16) | ((v3 & 255) << 24);
        int s = v0 + v1 + v2 + v3;
        #pragma unroll
        for (int d = 4; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
        int g32 = i >> 3, l32 = i & 7;
        reinterpret_cast<int *>(static_cast<Act4 *>(xq_r) + g32)[(l32 & 1) * 4 + (l32 >> 1)] = p;
        if (l32 == 0) {
            xs_r[g32] = m32 * (1.f / 127.f);
            xc_r[g32] = -8 * s;
        }
    }
    __syncthreads();
    pdl_trigger();
}

// Legacy search / choose kernels (kept for backward compatibility with project()).
__global__ void search(const int *__restrict__ xq, const uint2 *__restrict__ bits,
                       const float *__restrict__ scale, float *results) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i % 32, row = i / 32;
    uint2 q = bits[i];
    int accum[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        u32 z = ((j < 8 ? q.x : q.y) >> (4 * (j % 8))) & 15;
        int mask = (z * 0x204081u) & 0x01010101u;
        accum[j % 4] = __dp4a(xq[j * 32 + lane], mask, accum[j % 4]);
    }
    int s = __reduce_add_sync(~0u, accum[0] + accum[1] + accum[2] + accum[3]);
    if (!lane) results[row] = float(2 * s - xq[512]) * scale[row];
}

__global__ void search_two(const int *__restrict__ xq, const uint4 *__restrict__ bits,
                           const float *__restrict__ scale, float *results) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i % 32, row = i / 32;
    uint4 p = bits[i];
    u32 q[4] = {p.x, p.y, p.z, p.w};
    int acc[4] = {};
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        int mask = (q[j / 4] >> (2 * (j % 4))) & 0x03030303u;
        acc[j % 4] = __dp4a(xq[j * 32 + lane], mask, acc[j % 4]);
    }
    int r = __reduce_add_sync(~0u, acc[0] + acc[1] + acc[2] + acc[3]);
    if (!lane) results[row] = float(2 * r - 3 * xq[512]) * scale[row];
}

template <int B>
__global__ void choose(const float *scores, int *rows, int n, int first,
                       int zhstart, int zhcount, int tail) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i & 31, g = i >> 5, ng = n / B;
    if (g >= ng) return;
    int id = -1;
    float best = -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < B / 32; j++) {
        int r = g + ng * (lane + 32 * j);
        float u = scores[r];
        if (r >= first && (r < zhstart || r >= zhstart + zhcount) && r < tail && u > best) {
            best = u; id = r;
        }
    }
    #pragma unroll
    for (int j = 16; j; j >>= 1) {
        float y = __shfl_xor_sync(~0u, best, j);
        int yi = __shfl_xor_sync(~0u, id, j);
        if (y > best) { best = y; id = yi; }
    }
    if (!lane) rows[g] = id;
}

// Fused bucket-major search + bucket argmax + sparse-clear of previous dynamic row.
// 1 CTA per bucket (3,880 CTAs for B=64 vs 62,080 CTAs in legacy search).
// 8 warps/CTA share xq[512] in SMEM; bbits & bscale use normal L2 caching to stay
// L2-resident across MTP steps 1..4.
template <int B, int LEVELS>
__global__ __launch_bounds__(256)
void search_choose(const int *__restrict__ xq, const void *__restrict__ bbits,
                   const float *__restrict__ bscale, float *__restrict__ scores,
                   int *__restrict__ rows, bf *__restrict__ out,
                   int ng, int fixed, int first, int zhstart, int zhcount, int tail) {
    constexpr int NW = 8;
    constexpr int ROWS_PER_WARP = B / NW;
    alignas(16) __shared__ int sxq[512];
    __shared__ float w_sc[NW];
    __shared__ int w_id[NW];

    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int g = blockIdx.x;
    size_t bucket_base = size_t(g) * B;

    // Prefetch static read-only bbits for k = 0 before waiting on quant_all.
    int m_pre = warp;
    int r_pre = g + ng * m_pre;
    bool elig0 = (r_pre >= first && (r_pre < zhstart || r_pre >= zhstart + zhcount) && r_pre < tail);
    bool need0 = (scores != nullptr && r_pre < 128);
    uint2 q0_2{};
    uint4 q0_4{};
    if (elig0 || need0) {
        if constexpr (LEVELS == 2) q0_2 = static_cast<const uint2 *>(bbits)[(bucket_base + m_pre) * 32 + lane];
        else q0_4 = static_cast<const uint4 *>(bbits)[(bucket_base + m_pre) * 32 + lane];
    }

    pdl_wait();

    // Cooperatively load xq[0..511] into SMEM once per CTA.
    reinterpret_cast<int2 *>(sxq)[tid] = reinterpret_cast<const int2 *>(xq)[tid];
    int xq_sum = xq[512];
    __syncthreads();

    float best_sc = -CUDART_INF_F;
    int best_id = -1;

    #pragma unroll
    for (int k = 0; k < ROWS_PER_WARP; k++) {
        int m = warp + k * NW;
        int r = g + ng * m;
        bool eligible = (r >= first && (r < zhstart || r >= zhstart + zhcount) && r < tail);
        bool need_score = (scores != nullptr && r < 128);
        if (!eligible && !need_score) continue;

        int s;
        if constexpr (LEVELS == 2) {
            uint2 q = (k == 0) ? q0_2 : static_cast<const uint2 *>(bbits)[(bucket_base + m) * 32 + lane];
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                u32 z0 = (q.x >> (4 * j)) & 15u;
                u32 z1 = (q.y >> (4 * j)) & 15u;
                int m0 = int((z0 * 0x204081u) & 0x01010101u);
                int m1 = int((z1 * 0x204081u) & 0x01010101u);
                if ((j & 1) == 0) {
                    a0 = __dp4a(sxq[j * 32 + lane], m0, a0);
                    a2 = __dp4a(sxq[(j + 8) * 32 + lane], m1, a2);
                } else {
                    a1 = __dp4a(sxq[j * 32 + lane], m0, a1);
                    a3 = __dp4a(sxq[(j + 8) * 32 + lane], m1, a3);
                }
            }
            s = __reduce_add_sync(~0u, (a0 + a1) + (a2 + a3));
        } else {
            uint4 p = (k == 0) ? q0_4 : static_cast<const uint4 *>(bbits)[(bucket_base + m) * 32 + lane];
            u32 q[4] = {p.x, p.y, p.z, p.w};
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                int mask = int((q[j / 4] >> (2 * (j % 4))) & 0x03030303u);
                int xv = sxq[j * 32 + lane];
                if ((j & 3) == 0) a0 = __dp4a(xv, mask, a0);
                else if ((j & 3) == 1) a1 = __dp4a(xv, mask, a1);
                else if ((j & 3) == 2) a2 = __dp4a(xv, mask, a2);
                else a3 = __dp4a(xv, mask, a3);
            }
            s = __reduce_add_sync(~0u, (a0 + a1) + (a2 + a3));
        }
        if (lane == 0) {
            float sc = float(LEVELS == 2 ? (2 * s - xq_sum) : (2 * s - 3 * xq_sum))
                     * bscale[bucket_base + m];
            if (need_score) scores[r] = sc;
            if (eligible && sc > best_sc) {
                best_sc = sc;
                best_id = r;
            }
        }
    }

    if (lane == 0) {
        w_sc[warp] = best_sc;
        w_id[warp] = best_id;
    }
    __syncthreads();

    if (tid < NW) {
        float bs = w_sc[tid];
        int bi = w_id[tid];
        #pragma unroll
        for (int d = NW / 2; d; d >>= 1) {
            float ys = __shfl_xor_sync(0xffu, bs, d);
            int yi = __shfl_xor_sync(0xffu, bi, d);
            if (ys > bs || (ys == bs && yi >= 0 && (bi < 0 || yi < bi))) {
                bs = ys;
                bi = yi;
            }
        }
        if (tid == 0) {
            int old_row = rows[fixed + g];
            if (out && old_row >= 0) out[old_row] = __ushort_as_bfloat16(0xFF80u);
            rows[fixed + g] = bi;
            pdl_trigger();
        }
    }
}

// Optimized BF16 rerank: SMEM caches x (4 KB), 2-stage register prefetch on w,
// streaming __ldcs on dynamic rows to preserve L2-resident bbits.
__global__ __launch_bounds__(256)
void rerank_bf16(const Vec *__restrict__ x, const Vec *__restrict__ w,
                 const int *__restrict__ rows, bf *__restrict__ out, int n, int fixed) {
    __shared__ uint4 sx[K / 8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 8 + (tid >> 5);
    int lane = tid & 31;
    pdl_wait();
    sx[tid] = reinterpret_cast<const uint4 *>(x)[tid];
    __syncthreads();

    if (idx < n) {
        int row = rows[idx];
        if (row >= 0) {
            bool is_fixed = (idx < fixed);
            const uint4 *wp = reinterpret_cast<const uint4 *>(w) + size_t(row) * (K / 8);
            uint4 raw = is_fixed ? wp[lane] : __ldcs(wp + lane);
            float v[4] = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (int j = 0; j < K / 256; j++) {
                uint4 next_raw;
                if (j + 1 < K / 256) {
                    int off = (j + 1) * 32 + lane;
                    next_raw = is_fixed ? wp[off] : __ldcs(wp + off);
                }
                Vec a = *reinterpret_cast<const Vec *>(&sx[j * 32 + lane]);
                Vec b = *reinterpret_cast<const Vec *>(&raw);
                #pragma unroll
                for (int l = 0; l < 8; l++) {
                    v[l & 3] = fmaf(__bfloat162float(a.v[l]), __bfloat162float(b.v[l]), v[l & 3]);
                }
                raw = next_raw;
            }
            float r = warp_sum((v[0] + v[1]) + (v[2] + v[3]));
            if (!lane) out[row] = __float2bfloat16(r);
        }
    }
    __syncthreads();
    pdl_trigger();
}

// L2-resident group-64 W8 rerank (~17.6 MB active; contiguous fixed slab stays hot in L2).
__global__ __launch_bounds__(256)
void rerank_w8(const uint4 *__restrict__ xq, const float *__restrict__ xs,
               const uint4 *__restrict__ w_fixed, const half *__restrict__ ws_fixed,
               const uint4 *__restrict__ w_all, const half *__restrict__ ws_all,
               const int *__restrict__ rows, bf *__restrict__ out, int n, int fixed) {
    __shared__ uint4 sx[128];
    __shared__ float sxs[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 8 + (tid >> 5);
    int lane = tid & 31;
    bool is_fixed = (idx < fixed);

    // Prefetch static fixed-slab chunk 0 before waiting on search_choose / quant_all.
    uint4 wv_pre{};
    half ws_pre = __ushort_as_half(0);
    if (is_fixed && w_fixed && ws_fixed) {
        wv_pre = (w_fixed + size_t(idx) * 128)[lane];
        ws_pre = (ws_fixed + size_t(idx) * 32)[lane >> 2];
    }

    pdl_wait();
    if (tid < 128) sx[tid] = xq[tid];
    if (tid < 32) sxs[tid] = xs[tid];
    __syncthreads();

    if (idx < n) {
        int row = rows[idx];
        if (row >= 0) {
            const uint4 *wp = is_fixed ? (w_fixed + size_t(idx) * 128) : (w_all + size_t(row) * 128);
            const half *sp = is_fixed ? (ws_fixed + size_t(idx) * 32) : (ws_all + size_t(row) * 32);

            uint4 wv = is_fixed ? wv_pre : __ldcs(wp + lane);
            half ws_h = is_fixed ? ws_pre : ldcs_half(sp + (lane >> 2));
            float acc = 0.f;

            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 next_wv;
                half next_ws;
                if (c + 1 < 4) {
                    int wo = (c + 1) * 32 + lane;
                    int so = (c + 1) * 8 + (lane >> 2);
                    next_wv = is_fixed ? wp[wo] : __ldcs(wp + wo);
                    next_ws = is_fixed ? sp[so] : ldcs_half(sp + so);
                }
                uint4 xv = sx[c * 32 + lane];
                int q = __dp4a(int(wv.x), int(xv.x),
                        __dp4a(int(wv.y), int(xv.y),
                        __dp4a(int(wv.z), int(xv.z),
                        __dp4a(int(wv.w), int(xv.w), 0))));
                acc = fmaf(float(q) * sxs[c * 8 + (lane >> 2)], __half2float(ws_h), acc);
                wv = next_wv;
                ws_h = next_ws;
            }
            float r = warp_sum(acc);
            if (!lane) out[row] = __float2bfloat16(r);
        }
    }
    __syncthreads();
    pdl_trigger();
}

// L2-resident group-32 W4 rerank (~9.6 MB active; contiguous fixed slab stays hot in L2).
__global__ __launch_bounds__(256)
void rerank_w4(const Act4 *__restrict__ xq, const float *__restrict__ xs,
               const int *__restrict__ xc,
               const uint4 *__restrict__ w_fixed, const half *__restrict__ ws_fixed,
               const uint4 *__restrict__ w_all, const half *__restrict__ ws_all,
               const int *__restrict__ rows, bf *__restrict__ out, int n, int fixed) {
    __shared__ Act4 sx[64];
    __shared__ float sxs[64];
    __shared__ int sxc[64];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 8 + (tid >> 5);
    int lane = tid & 31;
    bool is_fixed = (idx < fixed);

    // Prefetch static fixed-slab weights before waiting on search_choose / quant_all.
    uint4 w0_pre{}, w1_pre{};
    half s0_pre = __ushort_as_half(0), s1_pre = __ushort_as_half(0);
    if (is_fixed && w_fixed && ws_fixed) {
        const uint4 *wp = w_fixed + size_t(idx) * 64;
        const half *sp = ws_fixed + size_t(idx) * 64;
        w0_pre = wp[lane];
        w1_pre = wp[32 + lane];
        s0_pre = sp[lane];
        s1_pre = sp[32 + lane];
    }

    pdl_wait();
    if (tid < 128) {
        reinterpret_cast<int4 *>(sx)[tid] = reinterpret_cast<const int4 *>(xq)[tid];
    }
    if (tid < 64) {
        sxs[tid] = xs[tid];
        sxc[tid] = xc[tid];
    }
    __syncthreads();

    if (idx < n) {
        int row = rows[idx];
        if (row >= 0) {
            const uint4 *wp = is_fixed ? (w_fixed + size_t(idx) * 64) : (w_all + size_t(row) * 64);
            const half *sp = is_fixed ? (ws_fixed + size_t(idx) * 64) : (ws_all + size_t(row) * 64);

            uint4 w0 = is_fixed ? w0_pre : __ldcs(wp + lane);
            uint4 w1 = is_fixed ? w1_pre : __ldcs(wp + 32 + lane);
            half s0 = is_fixed ? s0_pre : ldcs_half(sp + lane);
            half s1 = is_fixed ? s1_pre : ldcs_half(sp + 32 + lane);

            int q0 = madd_w4(w0, sx[lane].lo, sx[lane].hi, sxc[lane]);
            int q1 = madd_w4(w1, sx[32 + lane].lo, sx[32 + lane].hi, sxc[32 + lane]);
            float acc = fmaf(float(q0) * sxs[lane], __half2float(s0),
                             float(q1) * sxs[32 + lane] * __half2float(s1));
            float r = warp_sum(acc);
            if (!lane) out[row] = __float2bfloat16(r);
        }
    }
    __syncthreads();
    pdl_trigger();
}

// Legacy rerank (kept for legacy project()).
__global__ void rerank(const Vec *__restrict__ x, const Vec *__restrict__ w,
                       const int *__restrict__ rows, bf *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i & 31;
    if (i / 32 >= n) return;
    int row = rows[i / 32];
    if (row < 0) return;
    float v[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < K / 256; j++) {
        Vec a = x[j * 32 + lane], b = w[size_t(row) * (K / 8) + j * 32 + lane];
        #pragma unroll
        for (int l = 0; l < 8; l++) v[l % 4] = fmaf(float(a.v[l]), float(b.v[l]), v[l % 4]);
    }
    float r = warp_sum((v[0] + v[1]) + (v[2] + v[3]));
    if (!lane) out[row] = __float2bfloat16(r);
}
} // namespace

extern "C" int build(cudaStream_t stream, int n, int levels, const bf2 *w, uint2 *bits, float *scales) {
    if (n % 128) return -1;
    if (levels == 2) pack<<<n / 4, 128, 0, stream>>>(w, bits, scales);
    else if (levels == 4) pack_two<<<n / 4, 128, 0, stream>>>(w, (uint4 *)bits, scales);
    else return -2;
    return cudaGetLastError();
}

extern "C" int build_bucketed(cudaStream_t stream, int n, int group, int levels,
                              const bf2 *w, void *bbits, float *bscale, float *scale) {
    if (n % 128 || (group != 32 && group != 64 && group != 128)) return -1;
    int ng = n / group;
    if (levels == 2) {
        pack_bucketed_1b<<<n / 4, 128, 0, stream>>>(w, static_cast<uint2 *>(bbits), bscale, scale, group, ng);
    } else if (levels == 4) {
        pack_bucketed_2b<<<n / 4, 128, 0, stream>>>(w, static_cast<uint4 *>(bbits), bscale, scale, group, ng);
    } else {
        return -2;
    }
    return cudaGetLastError();
}

extern "C" int pack_rerank(cudaStream_t stream, int n, int fixed, int rerank_mode,
                           const Vec *w, const int *fixed_rows,
                           uint4 *w_fixed, half *ws_fixed,
                           uint4 *w_all, half *ws_all) {
    if (rerank_mode == 1) {
        if (fixed > 0 && w_fixed && ws_fixed)
            pack_w8_rows<<<(fixed + 3) / 4, 128, 0, stream>>>(w, fixed_rows, w_fixed, ws_fixed, fixed);
        if (n > 0 && w_all && ws_all)
            pack_w8_rows<<<(n + 3) / 4, 128, 0, stream>>>(w, nullptr, w_all, ws_all, n);
    } else if (rerank_mode == 2) {
        if (fixed > 0 && w_fixed && ws_fixed)
            pack_w4_rows<<<(fixed + 3) / 4, 128, 0, stream>>>(w, fixed_rows, w_fixed, ws_fixed, fixed);
        if (n > 0 && w_all && ws_all)
            pack_w4_rows<<<(n + 3) / 4, 128, 0, stream>>>(w, nullptr, w_all, ws_all, n);
    } else {
        return -1;
    }
    return cudaGetLastError();
}

extern "C" int project(cudaStream_t stream, int n, int group, int first, int zhstart, int zhcount, int tail, int levels,
                       const Vec *x, const Vec *w, const uint2 *bits, const float *scales, int *xq, float *scores,
                       int *rows, bf *out) {
    int m = first + zhcount + n - tail;
    if (group) {
        quant<<<1, 512, 0, stream>>>((const bf2 *)x, xq);
        if (levels == 2) search<<<n / 4, 128, 0, stream>>>(xq, bits, scales, scores);
        else if (levels == 4) search_two<<<n / 4, 128, 0, stream>>>(xq, (const uint4 *)bits, scales, scores);
        else return -3;
        #define PICK(B) choose<B><<<(n / B + 3) / 4, 128, 0, stream>>>(scores, rows + m, n, first, zhstart, zhcount, tail)
        switch (group) {
            case 32: PICK(32); break;
            case 64: PICK(64); break;
            case 128: PICK(128); break;
            default: return -2;
        }
        #undef PICK
        m += n / group;
    }
    rerank<<<(m + 3) / 4, 128, 0, stream>>>(x, w, rows, out, m);
    return cudaGetLastError();
}

extern "C" int project_fast(cudaStream_t stream, int n, int group, int first, int zhstart, int zhcount, int tail,
                            int levels, int rerank_mode,
                            const Vec *x, const Vec *w_bf16,
                            const uint4 *w_fixed, const half *ws_fixed,
                            const uint4 *w_all, const half *ws_all,
                            const void *bbits, const float *bscale,
                            int *xq, void *xq_r, float *xs_r, int *xc_r,
                            float *scores, int *rows, bf *out) {
    int fixed = first + zhcount + n - tail;
    int m = fixed;
    if (rerank_mode < 0 || rerank_mode > 2) return -4;

    if (group > 0) {
        switch (rerank_mode) {
            case 0: pdl_launch(1, 512, 0, stream, quant_all<true, 0>, (const bf2 *)x, xq, xq_r, xs_r, xc_r); break;
            case 1: pdl_launch(1, 512, 0, stream, quant_all<true, 1>, (const bf2 *)x, xq, xq_r, xs_r, xc_r); break;
            case 2: pdl_launch(1, 512, 0, stream, quant_all<true, 2>, (const bf2 *)x, xq, xq_r, xs_r, xc_r); break;
        }
        int ng = n / group;
        #define SC(B, L) pdl_launch(ng, 256, 0, stream, search_choose<B, L>, xq, bbits, bscale, scores, rows, out, ng, fixed, first, zhstart, zhcount, tail)
        if (levels == 2) {
            switch (group) {
                case 32: SC(32, 2); break;
                case 64: SC(64, 2); break;
                case 128: SC(128, 2); break;
                default: return -2;
            }
        } else if (levels == 4) {
            switch (group) {
                case 32: SC(32, 4); break;
                case 64: SC(64, 4); break;
                case 128: SC(128, 4); break;
                default: return -2;
            }
        } else {
            return -3;
        }
        #undef SC
        m += ng;
    } else if (rerank_mode == 1) {
        pdl_launch(1, 512, 0, stream, quant_all<false, 1>, (const bf2 *)x, xq, xq_r, xs_r, xc_r);
    } else if (rerank_mode == 2) {
        pdl_launch(1, 512, 0, stream, quant_all<false, 2>, (const bf2 *)x, xq, xq_r, xs_r, xc_r);
    }

    int blocks = (m + 7) / 8;
    if (rerank_mode == 0) {
        pdl_launch(blocks, 256, 0, stream, rerank_bf16, x, w_bf16, rows, out, m, fixed);
    } else if (rerank_mode == 1) {
        pdl_launch(blocks, 256, 0, stream, rerank_w8, static_cast<const uint4 *>(xq_r), xs_r,
                   w_fixed, ws_fixed, w_all, ws_all, rows, out, m, fixed);
    } else {
        pdl_launch(blocks, 256, 0, stream, rerank_w4, static_cast<const Act4 *>(xq_r), xs_r, xc_r,
                   w_fixed, ws_fixed, w_all, ws_all, rows, out, m, fixed);
    }
    return cudaGetLastError();
}
