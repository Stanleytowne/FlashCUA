// SM120 W8A8 Tensor Core (m16n8k32) MTP MoE kernels with expert grouping,
// 2-stage register prefetch, and fused SiLU*mul + online quant / fused reduce.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
using u32 = uint32_t;

constexpr int E = 256, H = 2048, I = 512, R = 8;
constexpr int NG_UP = H / 32;  // 64
constexpr int NG_DN = I / 32;  // 16

struct alignas(8) BF4 { bf data[4]; };
struct alignas(16) Job { int eid, padding; unsigned long long rows; };

struct Args {
    const bf *x;
    const int *ids;
    const float *probs;
    const void *w1, *w2;
    const half2 *s1, *s2;
    void *in, *mid;
    float *ing, *midg;
    void *tmp;
    float *tmp2;
    bf *out;
};

__device__ __forceinline__ int slot(Job j, int tok) {
    return int(j.rows >> (8 * tok)) & 255;
}

__device__ __forceinline__ int4 mma_s8(uint4 a, uint2 b) {
    int4 z;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return z;
}

// Group identical routed experts across t tokens so each unique expert's weights
// are read once per forward pass.
__global__ __launch_bounds__(256)
void schedule_draft(const int *__restrict__ ids, Job *__restrict__ jobs, int t) {
    __shared__ int leader[E];
    __shared__ unsigned long long rows[E];
    int i = threadIdx.x;
    leader[i] = R * 8;
    rows[i] = ~0ull;
    __syncthreads();
    int e = i < t * R ? ids[i] : 0;
    if (i < t * R) {
        atomicMin(leader + e, i);
        reinterpret_cast<uint8_t *>(rows + e)[i / R] = static_cast<uint8_t>(i);
    }
    __syncthreads();
    if (i < t * R) jobs[i] = Job{i == leader[e] ? e : -1, 0, rows[e]};
}

// Compact single-token (t=1) group-32 INT8 quantizer into m16n8k32 B-operand layout.
// Uses __fdiv_rn so --use_fast_math never flips halfway rounding.
__global__ __launch_bounds__(128)
void quant_in_t1(const BF4 *__restrict__ x, uint2 *__restrict__ q, float *__restrict__ s) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int g = tid >> 3, k = tid & 7;
    BF4 a = x[tid];
    float u[4], m = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        u[l] = __bfloat162float(a.data[l]);
        m = fmaxf(m, fabsf(u[l]));
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    float denom = fmaxf(m, 1.e-20f);
    u32 b = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        b |= (__float2int_rn(__fdiv_rn(127.f * u[l], denom)) & 255u) << (l * 8);
    }
    u32 c = __shfl_xor_sync(~0u, b, 4);
    if (k < 4) q[g * 4 + k] = make_uint2(b, c);
    if (!k) s[g] = __fdiv_rn(m, 127.f);
}

// Multi-token (t=2..8) group-32 INT8 quantizer into m16n8k32 B-operand layout [64, 32].
__global__ __launch_bounds__(256)
void quant_in_mma(const BF4 *__restrict__ x, uint2 *__restrict__ q, float *__restrict__ s, int t) {
    int tid = threadIdx.x;
    int v = blockIdx.x * 4 + (tid >> 6);
    int tok = (tid >> 3) & 7;
    int k = tid & 7;
    BF4 a = x[(min(tok, t - 1) * NG_UP + v) * 8 + k];
    float u[4], m = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        u[l] = __bfloat162float(a.data[l]);
        m = fmaxf(m, fabsf(u[l]));
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    float denom = fmaxf(m, 1.e-20f);
    u32 b = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        b |= (__float2int_rn(__fdiv_rn(127.f * u[l], denom)) & 255u) << (l * 8);
    }
    u32 c = __shfl_xor_sync(~0u, b, 4);
    if (k < 4) q[v * 32 + tok * 4 + k] = make_uint2(b, c);
    if (!k) s[v * 8 + tok] = __fdiv_rn(m, 127.f);
}

// Single-token (t=1) fused Gate/Up MMA + SiLU*mul + group-32 INT8 quant.
// Grid: (16 groups, 8 experts) = 128 CTAs. Eliminates tmp buffer & activate launch.
template <int SK>
__global__ __launch_bounds__(128 * SK)
void up_fused_t1(const uint2 *__restrict__ xq, const float *__restrict__ xs,
                 const uint4 *__restrict__ w1, const half2 *__restrict__ s1,
                 const int *__restrict__ ids,
                 uint2 *__restrict__ mid_q, float *__restrict__ mid_s) {
    constexpr int ITERS = NG_UP / SK;
    int g_mid = blockIdx.x;
    int r = blockIdx.y;
    int eid = ids[r];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, gID = lane >> 2, tID = lane & 3;
    int tw = warp / SK, sk = warp % SK;
    int tile = g_mid * 4 + tw;

    const uint4 *wb = w1 + size_t(eid * 64 + tile) * NG_UP * 32;
    const half2 *sb = s1 + size_t(eid * 64 + tile) * NG_UP * 8;

    int kg0 = sk;
    uint4 wv = wb[kg0 * 32 + lane];
    half2 wsh = sb[kg0 * 8 + gID];
    uint2 xv = xq[kg0 * 4 + tID];
    float xsc = xs[kg0];
    float acc_g = 0.f, acc_u = 0.f;

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        uint4 wv_n;
        half2 wsh_n;
        uint2 xv_n;
        float xsc_n;
        if (j + 1 < ITERS) {
            int kg = sk + (j + 1) * SK;
            wv_n = wb[kg * 32 + lane];
            wsh_n = sb[kg * 8 + gID];
            xv_n = xq[kg * 4 + tID];
            xsc_n = xs[kg];
        }
        int4 z = mma_s8(wv, xv);
        float2 ws = __half22float2(wsh);
        acc_g = fmaf(float(z.x) * xsc, ws.x, acc_g);
        acc_u = fmaf(float(z.z) * xsc, ws.y, acc_u);
        wv = wv_n;
        wsh = wsh_n;
        xv = xv_n;
        xsc = xsc_n;
    }

    __shared__ float sm_z[32];
    if constexpr (SK > 1) {
        __shared__ float2 sm_sk[4][8];
        if (sk == 1 && tID == 0) sm_sk[tw][gID] = make_float2(acc_g, acc_u);
        __syncthreads();
        if (sk == 0 && tID == 0) {
            float2 o = sm_sk[tw][gID];
            acc_g += o.x;
            acc_u += o.y;
            sm_z[tw * 8 + gID] = (acc_g / (1.f + __expf(-acc_g))) * acc_u;
        }
    } else {
        if (tID == 0) {
            sm_z[tw * 8 + gID] = (acc_g / (1.f + __expf(-acc_g))) * acc_u;
        }
    }
    __syncthreads();

    // First 8 threads quantize the 32-channel group into mid_q / mid_s.
    if (tid < 8) {
        float v0 = sm_z[4 * tid + 0], v1 = sm_z[4 * tid + 1];
        float v2 = sm_z[4 * tid + 2], v3 = sm_z[4 * tid + 3];
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, d));
        float denom = fmaxf(m, 1.e-20f);
        u32 p = (__float2int_rn(__fdiv_rn(127.f * v0, denom)) & 255u)
              | ((__float2int_rn(__fdiv_rn(127.f * v1, denom)) & 255u) << 8)
              | ((__float2int_rn(__fdiv_rn(127.f * v2, denom)) & 255u) << 16)
              | ((__float2int_rn(__fdiv_rn(127.f * v3, denom)) & 255u) << 24);
        u32 p_hi = __shfl_xor_sync(0xffu, p, 4);
        if (tid < 4) mid_q[(r * NG_DN + g_mid) * 4 + tid] = make_uint2(p, p_hi);
        if (tid == 0) mid_s[r * NG_DN + g_mid] = __fdiv_rn(m, 127.f);
    }
}

// High-CTA split-K=4 t=1 up kernel (mode=2): 512 CTAs x 4 warps = full 188-SM saturation.
__global__ __launch_bounds__(128)
void up_t1_split(const uint2 *__restrict__ xq, const float *__restrict__ xs,
                 const uint4 *__restrict__ w1, const half2 *__restrict__ s1,
                 const int *__restrict__ ids, float *__restrict__ mid_f) {
    constexpr int SK = 4;
    constexpr int ITERS = NG_UP / SK;
    int tile = blockIdx.x;
    int r = blockIdx.y;
    int eid = ids[r];
    int tid = threadIdx.x;
    int sk = tid >> 5, lane = tid & 31, gID = lane >> 2, tID = lane & 3;

    const uint4 *wb = w1 + size_t(eid * 64 + tile) * NG_UP * 32;
    const half2 *sb = s1 + size_t(eid * 64 + tile) * NG_UP * 8;

    uint4 wv = wb[sk * 32 + lane];
    half2 wsh = sb[sk * 8 + gID];
    uint2 xv = xq[sk * 4 + tID];
    float xsc = xs[sk];
    float acc_g = 0.f, acc_u = 0.f;

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        uint4 wv_n;
        half2 wsh_n;
        uint2 xv_n;
        float xsc_n;
        if (j + 1 < ITERS) {
            int kg = sk + (j + 1) * SK;
            wv_n = wb[kg * 32 + lane];
            wsh_n = sb[kg * 8 + gID];
            xv_n = xq[kg * 4 + tID];
            xsc_n = xs[kg];
        }
        int4 z = mma_s8(wv, xv);
        float2 ws = __half22float2(wsh);
        acc_g = fmaf(float(z.x) * xsc, ws.x, acc_g);
        acc_u = fmaf(float(z.z) * xsc, ws.y, acc_u);
        wv = wv_n;
        wsh = wsh_n;
        xv = xv_n;
        xsc = xsc_n;
    }

    __shared__ float2 sm[SK][8];
    if (tID == 0) sm[sk][gID] = make_float2(acc_g, acc_u);
    __syncthreads();
    if (tid < 8) {
        float g = sm[0][tid].x + sm[1][tid].x + sm[2][tid].x + sm[3][tid].x;
        float u = sm[0][tid].y + sm[1][tid].y + sm[2][tid].y + sm[3][tid].y;
        mid_f[r * I + tile * 8 + tid] = (g / (1.f + __expf(-g))) * u;
    }
}

__global__ __launch_bounds__(128)
void quant_mid_t1(const float *__restrict__ mid_f, uint2 *__restrict__ mid_q, float *__restrict__ mid_s) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int g = tid >> 3, lq = tid & 7;
    float4 a = reinterpret_cast<const float4 *>(mid_f + r * I)[tid];
    float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    #pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    float denom = fmaxf(m, 1.e-20f);
    u32 p = (__float2int_rn(__fdiv_rn(127.f * a.x, denom)) & 255u)
          | ((__float2int_rn(__fdiv_rn(127.f * a.y, denom)) & 255u) << 8)
          | ((__float2int_rn(__fdiv_rn(127.f * a.z, denom)) & 255u) << 16)
          | ((__float2int_rn(__fdiv_rn(127.f * a.w, denom)) & 255u) << 24);
    u32 p_hi = __shfl_xor_sync(~0u, p, 4);
    if (lq < 4) mid_q[(r * NG_DN + g) * 4 + lq] = make_uint2(p, p_hi);
    if (lq == 0) mid_s[r * NG_DN + g] = __fdiv_rn(m, 127.f);
}

// Single-token (t=1) fused Down MMA + FP32 weighted reduction across all 8 experts -> BF16 out.
// Grid: 128 CTAs (16 channels/CTA), 8 warps/CTA (1 warp per routed expert).
// Eliminates tmp2 buffer & reduce kernel launch!
__global__ __launch_bounds__(256)
void dn_fused_t1(const uint2 *__restrict__ mid_q, const float *__restrict__ mid_s,
                 const uint4 *__restrict__ w2, const half2 *__restrict__ s2,
                 const int *__restrict__ ids, const float *__restrict__ probs,
                 bf *__restrict__ out) {
    int tile = blockIdx.x;
    int tid = threadIdx.x;
    int r = tid >> 5, lane = tid & 31, gID = lane >> 2, tID = lane & 3;
    int eid = ids[r];
    float pr = probs[r];

    const uint4 *wb = w2 + size_t(eid * 128 + tile) * NG_DN * 32;
    const half2 *sb = s2 + size_t(eid * 128 + tile) * NG_DN * 8;
    const uint2 *xb = mid_q + r * NG_DN * 4;
    const float *xsb = mid_s + r * NG_DN;

    uint4 wv = wb[lane];
    half2 wsh = sb[gID];
    uint2 xv = xb[tID];
    float xsc = xsb[0];
    float acc_lo = 0.f, acc_hi = 0.f;

    #pragma unroll
    for (int g = 0; g < NG_DN; g++) {
        uint4 wv_n;
        half2 wsh_n;
        uint2 xv_n;
        float xsc_n;
        if (g + 1 < NG_DN) {
            int gn = g + 1;
            wv_n = wb[gn * 32 + lane];
            wsh_n = sb[gn * 8 + gID];
            xv_n = xb[gn * 4 + tID];
            xsc_n = xsb[gn];
        }
        int4 z = mma_s8(wv, xv);
        float2 ws = __half22float2(wsh);
        acc_lo = fmaf(float(z.x) * xsc, ws.x, acc_lo);
        acc_hi = fmaf(float(z.z) * xsc, ws.y, acc_hi);
        wv = wv_n;
        wsh = wsh_n;
        xv = xv_n;
        xsc = xsc_n;
    }

    __shared__ float sm_out[R][16];
    if (tID == 0) {
        sm_out[r][gID] = acc_lo * pr;
        sm_out[r][gID + 8] = acc_hi * pr;
    }
    __syncthreads();

    if (tid < 16) {
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < R; j++) y += sm_out[j][tid];
        out[tile * 16 + tid] = __float2bfloat16(y);
    }
}

// Multi-token (t=2..8) grouped Gate/Up MMA + fused SiLU*mul + group-32 INT8 quant.
// Reads each unique expert's w1 ONCE across all matching tokens in the batch.
template <int SK>
__global__ __launch_bounds__(128 * SK)
void grouped_up_fused(const uint2 *__restrict__ xq, const float *__restrict__ xs,
                      const uint4 *__restrict__ w1, const half2 *__restrict__ s1,
                      const Job *__restrict__ jobs,
                      uint2 *__restrict__ mid_q, float *__restrict__ mid_s, int t) {
    constexpr int ITERS = NG_UP / SK;
    Job job = jobs[blockIdx.y];
    int eid = job.eid;
    if (eid < 0) return;

    int g_mid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, gID = lane >> 2, tID = lane & 3;
    int tw = warp / SK, sk = warp % SK;
    int tile = g_mid * 4 + tw;

    const uint4 *wb = w1 + size_t(eid * 64 + tile) * NG_UP * 32;
    const half2 *sb = s1 + size_t(eid * 64 + tile) * NG_UP * 8;
    const float2 *xs2 = reinterpret_cast<const float2 *>(xs);

    int kg0 = sk;
    uint4 wv = wb[kg0 * 32 + lane];
    half2 wsh = sb[kg0 * 8 + gID];
    uint2 xv = xq[kg0 * 32 + lane];
    float2 xsc = xs2[kg0 * 4 + tID];
    float4 acc = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int j = 0; j < ITERS; j++) {
        uint4 wv_n;
        half2 wsh_n;
        uint2 xv_n;
        float2 xsc_n;
        if (j + 1 < ITERS) {
            int kg = sk + (j + 1) * SK;
            wv_n = wb[kg * 32 + lane];
            wsh_n = sb[kg * 8 + gID];
            xv_n = xq[kg * 32 + lane];
            xsc_n = xs2[kg * 4 + tID];
        }
        int4 z = mma_s8(wv, xv);
        float2 ws = __half22float2(wsh);
        acc.x = fmaf(float(z.x) * xsc.x, ws.x, acc.x);
        acc.y = fmaf(float(z.y) * xsc.y, ws.x, acc.y);
        acc.z = fmaf(float(z.z) * xsc.x, ws.y, acc.z);
        acc.w = fmaf(float(z.w) * xsc.y, ws.y, acc.w);
        wv = wv_n;
        wsh = wsh_n;
        xv = xv_n;
        xsc = xsc_n;
    }

    if constexpr (SK > 1) {
        __shared__ float4 sm_sk[4][32];
        if (sk == 1) sm_sk[tw][lane] = acc;
        __syncthreads();
        if (sk == 0) {
            float4 o = sm_sk[tw][lane];
            acc.x += o.x;
            acc.y += o.y;
            acc.z += o.z;
            acc.w += o.w;
        }
    }

    __shared__ float sm_z[8][32];
    if (sk == 0) {
        int c = tw * 8 + gID;
        #pragma unroll
        for (int col = 0; col < 2; col++) {
            int tok = 2 * tID + col;
            if (tok < t && slot(job, tok) != 255) {
                float gv = col ? acc.y : acc.x;
                float uv = col ? acc.w : acc.z;
                sm_z[tok][c] = (gv / (1.f + __expf(-gv))) * uv;
            }
        }
    }
    __syncthreads();

    // First 64 threads (warps 0 & 1) quantize up to 8 tokens in lockstep (no divergent shuffles).
    if (tid < 64) {
        int tok = tid >> 3, lq = tid & 7;
        int dest = (tok < t) ? slot(job, tok) : 255;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (dest != 255) {
            v0 = sm_z[tok][4 * lq + 0];
            v1 = sm_z[tok][4 * lq + 1];
            v2 = sm_z[tok][4 * lq + 2];
            v3 = sm_z[tok][4 * lq + 3];
        }
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
        float denom = fmaxf(m, 1.e-20f);
        u32 p = (__float2int_rn(__fdiv_rn(127.f * v0, denom)) & 255u)
              | ((__float2int_rn(__fdiv_rn(127.f * v1, denom)) & 255u) << 8)
              | ((__float2int_rn(__fdiv_rn(127.f * v2, denom)) & 255u) << 16)
              | ((__float2int_rn(__fdiv_rn(127.f * v3, denom)) & 255u) << 24);
        u32 p_hi = __shfl_xor_sync(~0u, p, 4);
        if (dest != 255) {
            if (lq < 4) mid_q[(dest * NG_DN + g_mid) * 4 + lq] = make_uint2(p, p_hi);
            if (lq == 0) mid_s[dest * NG_DN + g_mid] = __fdiv_rn(m, 127.f);
        }
    }
}

// Multi-token (t=2..8) grouped Down MMA with fused routing probability multiply.
template <int NW>
__global__ __launch_bounds__(32 * NW)
void grouped_dn_mma(const uint2 *__restrict__ mid_q, const float *__restrict__ mid_s,
                    const uint4 *__restrict__ w2, const half2 *__restrict__ s2,
                    const Job *__restrict__ jobs, const float *__restrict__ probs,
                    float *__restrict__ tmp2) {
    Job job = jobs[blockIdx.y];
    int eid = job.eid;
    if (eid < 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, gID = lane >> 2, tID = lane & 3;
    int tile = blockIdx.x * NW + warp;

    int item_b = slot(job, gID);
    if (item_b == 255) item_b = 0;
    int item_c0 = slot(job, 2 * tID);
    if (item_c0 == 255) item_c0 = 0;
    int item_c1 = slot(job, 2 * tID + 1);
    if (item_c1 == 255) item_c1 = 0;

    const uint4 *wb = w2 + size_t(eid * 128 + tile) * NG_DN * 32;
    const half2 *sb = s2 + size_t(eid * 128 + tile) * NG_DN * 8;
    const uint2 *xb = mid_q + item_b * NG_DN * 4;
    const float *xs0 = mid_s + item_c0 * NG_DN;
    const float *xs1 = mid_s + item_c1 * NG_DN;

    uint4 wv = wb[lane];
    half2 wsh = sb[gID];
    uint2 xv = xb[tID];
    float sc0 = xs0[0], sc1 = xs1[0];
    float4 acc = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int g = 0; g < NG_DN; g++) {
        uint4 wv_n;
        half2 wsh_n;
        uint2 xv_n;
        float sc0_n, sc1_n;
        if (g + 1 < NG_DN) {
            int gn = g + 1;
            wv_n = wb[gn * 32 + lane];
            wsh_n = sb[gn * 8 + gID];
            xv_n = xb[gn * 4 + tID];
            sc0_n = xs0[gn];
            sc1_n = xs1[gn];
        }
        int4 z = mma_s8(wv, xv);
        float2 ws = __half22float2(wsh);
        acc.x = fmaf(float(z.x) * sc0, ws.x, acc.x);
        acc.y = fmaf(float(z.y) * sc1, ws.x, acc.y);
        acc.z = fmaf(float(z.z) * sc0, ws.y, acc.z);
        acc.w = fmaf(float(z.w) * sc1, ws.y, acc.w);
        wv = wv_n;
        wsh = wsh_n;
        xv = xv_n;
        sc0 = sc0_n;
        sc1 = sc1_n;
    }

    #pragma unroll
    for (int col = 0; col < 2; col++) {
        int dest = slot(job, 2 * tID + col);
        if (dest != 255) {
            float pr = probs[dest];
            float lo = (col ? acc.y : acc.x) * pr;
            float hi = (col ? acc.w : acc.z) * pr;
            int off = dest * H + tile * 16 + gID;
            tmp2[off] = lo;
            tmp2[off + 8] = hi;
        }
    }
}

__global__ __launch_bounds__(64)
void reduce_fast(const float4 *__restrict__ tmp2, bf2 *__restrict__ out) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int tok = blockIdx.y;
    const float4 *src = tmp2 + tok * R * (H / 4) + idx;
    float4 d = src[0];
    #pragma unroll
    for (int j = 1; j < R; j++) {
        float4 v = src[j * (H / 4)];
        d.x += v.x; d.y += v.y; d.z += v.z; d.w += v.w;
    }
    bf2 *dst = out + tok * (H / 2) + 2 * idx;
    dst[0] = __floats2bfloat162_rn(d.x, d.y);
    dst[1] = __floats2bfloat162_rn(d.z, d.w);
}
} // namespace

extern "C" int draft8(cudaStream_t stream, int t, int r, int mask, int mode, const void *ap) {
    const Args *a = static_cast<const Args *>(ap);
    if (r != R || t < 1 || t > 8 || mode < 0 || mode > 2 || mask != 31) return -1;
    const uint4 *w1 = static_cast<const uint4 *>(a->w1);
    const uint4 *w2 = static_cast<const uint4 *>(a->w2);
    uint2 *in_q = static_cast<uint2 *>(a->in);
    uint2 *mid_q = static_cast<uint2 *>(a->mid);

    if (t == 1) {
        quant_in_t1<<<4, 128, 0, stream>>>(reinterpret_cast<const BF4 *>(a->x), in_q, a->ing);
        if (mode == 0) {
            up_fused_t1<1><<<dim3(NG_DN, R), 128, 0, stream>>>(in_q, a->ing, w1, a->s1, a->ids, mid_q, a->midg);
        } else if (mode == 1) {
            up_fused_t1<2><<<dim3(NG_DN, R), 256, 0, stream>>>(in_q, a->ing, w1, a->s1, a->ids, mid_q, a->midg);
        } else {
            float *mid_f = static_cast<float *>(a->tmp);
            up_t1_split<<<dim3(64, R), 128, 0, stream>>>(in_q, a->ing, w1, a->s1, a->ids, mid_f);
            quant_mid_t1<<<R, 128, 0, stream>>>(mid_f, mid_q, a->midg);
        }
        dn_fused_t1<<<128, 256, 0, stream>>>(mid_q, a->midg, w2, a->s2, a->ids, a->probs, a->out);
    } else {
        Job *jobs = static_cast<Job *>(a->tmp);
        schedule_draft<<<1, 256, 0, stream>>>(a->ids, jobs, t);
        quant_in_mma<<<NG_UP / 4, 256, 0, stream>>>(reinterpret_cast<const BF4 *>(a->x), in_q, a->ing, t);
        if (mode == 0) {
            grouped_up_fused<1><<<dim3(NG_DN, t * R), 128, 0, stream>>>(in_q, a->ing, w1, a->s1, jobs, mid_q, a->midg, t);
            grouped_dn_mma<2><<<dim3(128 / 2, t * R), 64, 0, stream>>>(mid_q, a->midg, w2, a->s2, jobs, a->probs, a->tmp2);
        } else if (mode == 1) {
            grouped_up_fused<2><<<dim3(NG_DN, t * R), 256, 0, stream>>>(in_q, a->ing, w1, a->s1, jobs, mid_q, a->midg, t);
            grouped_dn_mma<4><<<dim3(128 / 4, t * R), 128, 0, stream>>>(mid_q, a->midg, w2, a->s2, jobs, a->probs, a->tmp2);
        } else {
            grouped_up_fused<1><<<dim3(NG_DN, t * R), 128, 0, stream>>>(in_q, a->ing, w1, a->s1, jobs, mid_q, a->midg, t);
            grouped_dn_mma<8><<<dim3(128 / 8, t * R), 256, 0, stream>>>(mid_q, a->midg, w2, a->s2, jobs, a->probs, a->tmp2);
        }
        reduce_fast<<<dim3((H / 4) / 64, t), 64, 0, stream>>>(
            reinterpret_cast<const float4 *>(a->tmp2), reinterpret_cast<bf2 *>(a->out));
    }
    return cudaPeekAtLastError();
}
