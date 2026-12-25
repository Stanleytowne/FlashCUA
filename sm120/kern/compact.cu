// SM120 small-batch signed integer GEMM. Each warp owns sixteen output
// channels. Each activation and weight group spans two k32 MMA instructions.
// Low four bits for each register pair are interleaved in one word; the next
// two bits of four registers live in a third word for the W6 layout.
//
// Optimizations:
//  - 2-stage software-pipelined register prefetch separating global loads from
//    asm volatile MMA instructions.
//  - L1::no_allocate + L2::evict_first cache hints on streaming weight/scale loads
//    to keep activations hot in L1/L2.
//  - 2-way and 4-way Cluster DSMEM Split-K (compact_cluster) saturating all 188
//    SMs for narrow N=2048, K=4096 projections with a single DSMEM reduction.
//  - Zero-bank-conflict warp reduction + padded transpose epilogue (coalesced bf2 stores).
//  - Optional FP32 group-64 weight scales (compact_linear_ex) for precision A/B.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include "pdl.cuh"

namespace cg = cooperative_groups;

namespace {
using bf = __nv_bfloat16;
using u = unsigned;

struct alignas(8) X4 { bf v[4]; };
struct Tile6 { uint2 low[32]; u high[32]; };
struct Tile4 { uint2 low[32]; };
static_assert(sizeof(Tile6) == 384);

#define FI __device__ __forceinline__

FI uint64_t evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

FI u ld_u1_ef(const u* p, uint64_t pol) {
    u r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

FI uint2 ld_u2_ef(const uint2* p, uint64_t pol) {
    uint2 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
}

FI uint4 ld_u4_ef(const uint4* p, uint64_t pol) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}

FI float2 ld_f2_ef(const float2* p, uint64_t pol) {
    float2 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
        : "=f"(r.x), "=f"(r.y) : "l"(p), "l"(pol));
    return r;
}

__global__ __launch_bounds__(256, 4)
void quant64(const X4* __restrict__ x, uint2* __restrict__ a,
             float* __restrict__ scale, int t, int groups) {
    // Two activation groups and eight tokens per block.
    int i = threadIdx.x, k = i & 15, tok = (i >> 4) & 7, g = blockIdx.x * 2 + (i >> 7);
    int idx = (min(t - 1, tok) * groups + g) * 16 + k;
    pdl_wait();
    X4 r = x[idx];
    float v[4], peak = 0.f;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        v[c] = __bfloat162float(r.v[c]);
        peak = fmaxf(peak, fabsf(v[c]));
    }
    #pragma unroll
    for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    float inv = 127.f / fmaxf(peak, 1.e-20f);
    u q = 0;
    #pragma unroll
    for (int c = 0; c < 4; c++) q |= (__float2int_rn(v[c] * inv) & 255u) << (8 * c);
    u h = __shfl_xor_sync(~0u, q, 4);
    if (!(k & 4)) a[(g * 2 + (k >> 3)) * 32 + tok * 4 + (k & 3)] = make_uint2(q, h);
    if (!k) scale[g * 8 + tok] = peak / 127.f;
    __syncthreads();
    pdl_trigger();
}

template<int B, int J>
FI u unpack(u low, u high) {
    u v = (low >> ((J / 2) * 4)) & 0x0f0f0f0fu;
    if constexpr (B == 6) v |= ((high >> (J * 2)) & 0x03030303u) << 4;
    return (v + (B == 6 ? 0x60606060u : 0x78787878u)) ^ 0x80808080u;
}

template<int B> struct RawW;
template<> struct RawW<8> { uint4 a, c; };
template<> struct RawW<6> { uint2 v0, v1; u h0, h1; };
template<> struct RawW<4> { uint2 v0, v1; };

template<int B>
FI RawW<B> load_raw(const void* __restrict__ base, int f0, int lane, uint64_t pol) {
    RawW<B> rw;
    if constexpr (B == 8) {
        auto p = static_cast<const uint4*>(base);
        rw.a = ld_u4_ef(p + f0 * 32 + lane, pol);
        rw.c = ld_u4_ef(p + (f0 + 1) * 32 + lane, pol);
    } else if constexpr (B == 6) {
        auto p = static_cast<const Tile6*>(base) + f0;
        rw.v0 = ld_u2_ef(&p[0].low[lane], pol);
        rw.h0 = ld_u1_ef(&p[0].high[lane], pol);
        rw.v1 = ld_u2_ef(&p[1].low[lane], pol);
        rw.h1 = ld_u1_ef(&p[1].high[lane], pol);
    } else {
        auto p = static_cast<const Tile4*>(base) + f0;
        rw.v0 = ld_u2_ef(&p[0].low[lane], pol);
        rw.v1 = ld_u2_ef(&p[1].low[lane], pol);
    }
    return rw;
}

template<int B>
FI void decode_raw(const RawW<B>& rw, uint4& a, uint4& c) {
    if constexpr (B == 8) {
        a = rw.a;
        c = rw.c;
    } else if constexpr (B == 6) {
        a = {unpack<6, 0>(rw.v0.x, rw.h0), unpack<6, 1>(rw.v0.y, rw.h0),
             unpack<6, 2>(rw.v0.x, rw.h0), unpack<6, 3>(rw.v0.y, rw.h0)};
        c = {unpack<6, 0>(rw.v1.x, rw.h1), unpack<6, 1>(rw.v1.y, rw.h1),
             unpack<6, 2>(rw.v1.x, rw.h1), unpack<6, 3>(rw.v1.y, rw.h1)};
    } else {
        a = {unpack<4, 0>(rw.v0.x, 0u), unpack<4, 1>(rw.v0.y, 0u),
             unpack<4, 2>(rw.v0.x, 0u), unpack<4, 3>(rw.v0.y, 0u)};
        c = {unpack<4, 0>(rw.v1.x, 0u), unpack<4, 1>(rw.v1.y, 0u),
             unpack<4, 2>(rw.v1.x, 0u), unpack<4, 3>(rw.v1.y, 0u)};
    }
}

template<bool FP32_SCALE>
FI float2 load_wscale(const void* __restrict__ ws, int idx, uint64_t pol) {
    if constexpr (FP32_SCALE) {
        return ld_f2_ef(static_cast<const float2*>(ws) + idx, pol);
    } else {
        u raw = ld_u1_ef(static_cast<const u*>(ws) + idx, pol);
        return __half22float2(*reinterpret_cast<const half2*>(&raw));
    }
}

FI int4 multiply(uint4 a, uint2 b, int4 z) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(z.x), "+r"(z.y), "+r"(z.z), "+r"(z.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return z;
}

template<int NG, int ITERS, int NW, int B, bool FP32_SCALE>
FI float4 accum_groups(const uint2* __restrict__ x, const float2* __restrict__ xs,
                       const void* __restrict__ w, const void* __restrict__ ws,
                       int tile, int g_base, int warp, int lane) {
    const uint64_t pol = evict_first();
    float4 sum = {0.f, 0.f, 0.f, 0.f};

    auto load_stage = [&](int j, RawW<B>& rw, uint2& x0, uint2& x1, float2& sw, float2& sx) {
        int g = g_base + j * NW + warp;
        int b = tile * NG + g;
        rw = load_raw<B>(w, b * 2, lane, pol);
        x0 = x[g * 64 + lane];
        x1 = x[g * 64 + lane + 32];
        sw = load_wscale<FP32_SCALE>(ws, b * 8 + (lane >> 2), pol);
        sx = xs[g * 4 + (lane & 3)];
    };

    // Hoist static read-only weight & scale prefetch for stage 0 before pdl_wait().
    int g0 = g_base + warp;
    int b0 = tile * NG + g0;
    RawW<B> rw_cur = load_raw<B>(w, b0 * 2, lane, pol);
    float2 sw_cur = load_wscale<FP32_SCALE>(ws, b0 * 8 + (lane >> 2), pol);
    pdl_wait();
    uint2 x0_cur = x[g0 * 64 + lane];
    uint2 x1_cur = x[g0 * 64 + lane + 32];
    float2 sx_cur = xs[g0 * 4 + (lane & 3)];

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        RawW<B> rw_nxt;
        uint2 x0_nxt, x1_nxt;
        float2 sw_nxt, sx_nxt;
        if (j + 1 < ITERS) {
            load_stage(j + 1, rw_nxt, x0_nxt, x1_nxt, sw_nxt, sx_nxt);
        }
        uint4 a, c;
        decode_raw<B>(rw_cur, a, c);
        int4 z = multiply(c, x1_cur, multiply(a, x0_cur, {0, 0, 0, 0}));
        sum.x = fmaf(float(z.x) * sx_cur.x, sw_cur.x, sum.x);
        sum.y = fmaf(float(z.y) * sx_cur.y, sw_cur.x, sum.y);
        sum.z = fmaf(float(z.z) * sx_cur.x, sw_cur.y, sum.z);
        sum.w = fmaf(float(z.w) * sx_cur.y, sw_cur.y, sum.w);
        if (j + 1 < ITERS) {
            rw_cur = rw_nxt;
            x0_cur = x0_nxt;
            x1_cur = x1_nxt;
            sw_cur = sw_nxt;
            sx_cur = sx_nxt;
        }
    }
    return sum;
}

// Warp-0 zero-bank-conflict transpose via out_sm[8][20] (2*20 = 8 mod 32 -> 32 distinct banks)
// followed by coalesced 32-bit bf2 stores (8 pairs = 16 channels per token).
FI void store_tile_warp0(float4 sum, int lane, int tile, int n, int t,
                         float (*out_sm)[20], bf* __restrict__ out) {
    int row0 = lane >> 2, row1 = row0 + 8;
    int tok0 = (lane & 3) << 1, tok1 = tok0 + 1;
    if (tok0 < t) {
        out_sm[tok0][row0] = sum.x;
        out_sm[tok0][row1] = sum.z;
    }
    if (tok1 < t) {
        out_sm[tok1][row0] = sum.y;
        out_sm[tok1][row1] = sum.w;
    }
    __syncwarp();
    int p = lane & 7;
    int tok_a = lane >> 3;
    int tok_b = tok_a + 4;
    if (tok_a < t) {
        auto dst = reinterpret_cast<__nv_bfloat162*>(out + tok_a * n + tile * 16);
        dst[p] = __floats2bfloat162_rn(out_sm[tok_a][2 * p], out_sm[tok_a][2 * p + 1]);
    }
    if (tok_b < t) {
        auto dst = reinterpret_cast<__nv_bfloat162*>(out + tok_b * n + tile * 16);
        dst[p] = __floats2bfloat162_rn(out_sm[tok_b][2 * p], out_sm[tok_b][2 * p + 1]);
    }
}

template<int K, int NW, int B, bool FP32_SCALE>
__global__ __launch_bounds__(32 * NW, NW == 4 ? 4 : (NW == 8 ? 2 : 1))
void compact_single(const uint2* __restrict__ x, const float2* __restrict__ xs,
                    const void* __restrict__ w, const void* __restrict__ ws,
                    bf* __restrict__ out, int n, int t) {
    constexpr int NG = K / 64;
    constexpr int ITERS = NG / NW;
    static_assert(NG % NW == 0);
    int i = threadIdx.x, lane = i & 31, warp = i >> 5, tile = blockIdx.x;
    float4 sum = accum_groups<NG, ITERS, NW, B, FP32_SCALE>(x, xs, w, ws, tile, 0, warp, lane);
    __shared__ float4 sm[NW][32];
    __shared__ float out_sm[8][20];
    sm[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 1; j < NW; j++) {
            float4 u = sm[j][lane];
            sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        store_tile_warp0(sum, lane, tile, n, t, out_sm, out);
        __syncwarp();
        pdl_trigger();
    }
}

template<int K, int NW, int B, int SC, bool FP32_SCALE>
__global__ __launch_bounds__(32 * NW, NW == 4 ? 4 : (NW == 8 ? 2 : 1))
void compact_cluster(
    const uint2* __restrict__ x, const float2* __restrict__ xs,
    const void* __restrict__ w, const void* __restrict__ ws,
    bf* __restrict__ out, int n, int t) {
    constexpr int NG = K / 64;
    constexpr int NG_CTA = NG / SC;
    constexpr int ITERS = NG_CTA / NW;
    static_assert(NG % (SC * NW) == 0);
    auto cluster = cg::this_cluster();
    unsigned rank = cluster.block_rank();
    int tile = blockIdx.x / SC;
    int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    float4 sum = accum_groups<NG, ITERS, NW, B, FP32_SCALE>(
        x, xs, w, ws, tile, int(rank) * NG_CTA, warp, lane);
    __shared__ float4 sm[NW][32];
    __shared__ float out_sm[8][20];
    sm[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 1; j < NW; j++) {
            float4 u = sm[j][lane];
            sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        sm[0][lane] = sum;
    }
    cluster.sync();
    if (rank == 0 && warp == 0) {
        #pragma unroll
        for (unsigned r = 1; r < SC; r++) {
            const float4* rem = cluster.map_shared_rank(&sm[0][0], r);
            float4 u = rem[lane];
            sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        store_tile_warp0(sum, lane, tile, n, t, out_sm, out);
        __syncwarp();
        pdl_trigger();
    } else if (rank != 0 && warp == 0) {
        pdl_trigger();
    }
    cluster.sync();
}

template<int K, int B, bool FP32_SCALE>
int dispatch_nw_sc(cudaStream_t stream, int t, int n, int nw, int split_k,
                   const uint2* q, const float2* s, const void* w,
                   const void* ws, bf* out) {
    if (split_k == 1) {
        switch (nw) {
            case 4:  pdl_launch(n / 16, 128, 0, stream, compact_single<K, 4, B, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 8:  pdl_launch(n / 16, 256, 0, stream, compact_single<K, 8, B, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 16: pdl_launch(n / 16, 512, 0, stream, compact_single<K, 16, B, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            default: return -2;
        }
        return cudaPeekAtLastError();
    }
    if (split_k == 2) {
        switch (nw) {
            case 4:  pdl_launch_cluster<2>((n / 16) * 2, 128, 0, stream, compact_cluster<K, 4, B, 2, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 8:  pdl_launch_cluster<2>((n / 16) * 2, 256, 0, stream, compact_cluster<K, 8, B, 2, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 16: pdl_launch_cluster<2>((n / 16) * 2, 512, 0, stream, compact_cluster<K, 16, B, 2, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            default: return -2;
        }
        return cudaPeekAtLastError();
    }
    if (split_k == 4) {
        switch (nw) {
            case 4:  pdl_launch_cluster<4>((n / 16) * 4, 128, 0, stream, compact_cluster<K, 4, B, 4, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 8:  pdl_launch_cluster<4>((n / 16) * 4, 256, 0, stream, compact_cluster<K, 8, B, 4, FP32_SCALE>, q, s, w, ws, out, n, t); break;
            case 16:
                if constexpr (K == 4096) {
                    pdl_launch_cluster<4>((n / 16) * 4, 512, 0, stream, compact_cluster<4096, 16, B, 4, FP32_SCALE>, q, s, w, ws, out, n, t);
                    break;
                }
                return -4;
            default: return -2;
        }
        return cudaPeekAtLastError();
    }
    return -4;
}

template<int K, bool FP32_SCALE>
int dispatch_bits(cudaStream_t stream, int t, int n, int bits, int nw, int split_k,
                  const uint2* q, const float2* s, const void* w,
                  const void* ws, bf* out) {
    switch (bits) {
        case 4: return dispatch_nw_sc<K, 4, FP32_SCALE>(stream, t, n, nw, split_k, q, s, w, ws, out);
        case 6: return dispatch_nw_sc<K, 6, FP32_SCALE>(stream, t, n, nw, split_k, q, s, w, ws, out);
        case 8: return dispatch_nw_sc<K, 8, FP32_SCALE>(stream, t, n, nw, split_k, q, s, w, ws, out);
        default: return -3;
    }
}
} // namespace

extern "C" int compact_linear_ex(cudaStream_t stream, int t, int n, int k,
                                 int bits, int nw, int split_k, int fp32_scale,
                                 const void* x, const void* w, const void* ws,
                                 uint2* q, float* s, bf* out) {
    if (t < 1 || t > 8 || n < 16 || (n & 15) || (k != 2048 && k != 4096)) return -1;
    pdl_launch(k / 128, 256, 0, stream, quant64, static_cast<const X4*>(x), q, s, t, k / 64);
    auto sf = reinterpret_cast<const float2*>(s);
    if (k == 2048) {
        return fp32_scale
            ? dispatch_bits<2048, true>(stream, t, n, bits, nw, split_k, q, sf, w, ws, out)
            : dispatch_bits<2048, false>(stream, t, n, bits, nw, split_k, q, sf, w, ws, out);
    }
    return fp32_scale
        ? dispatch_bits<4096, true>(stream, t, n, bits, nw, split_k, q, sf, w, ws, out)
        : dispatch_bits<4096, false>(stream, t, n, bits, nw, split_k, q, sf, w, ws, out);
}

extern "C" int compact_linear(cudaStream_t stream, int t, int n, int k, int bits, int nw,
                              const void* x, const void* w, const half2* ws,
                              uint2* q, float* s, bf* out) {
    return compact_linear_ex(stream, t, n, k, bits, nw, 1, 0, x, w, ws, q, s, out);
}
