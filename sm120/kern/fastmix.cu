// SM120 4-way hyper-connection cluster kernels.
// Supports:
//  - Symmetric INT8 weights with per-output or per-1024-group FP32 scales.
//  - Native BF16 MMA (mode 12..23) eliminating FP16 activation overflow/underflow
//    via exact register INT8->BF16 unpacking, plus legacy FP16 MMA (mode 0..11).
//  - Compact 4-row BF16 injection tile (64 KB total, 8 KB/CTA in Cluster 16,
//    eliminating 12 zero-padded rows and the 2x Cluster 16 critical-path stall).
//  - 1-wave 128-CTA up projection (mode 6..11, 18..23) eliminating the 256-CTA
//    wave tail on 188 SMs while reusing `low` across two output column groups.
//  - 2-stage register prefetch + L1::no_allocate / L2::evict_first weight loads.
//  - Fused hc_combine_norm + down prologue (combine_norm_fastmix) using partner-
//    rank DSMEM RMSNorm reduction, eliminating the separate combine_norm launch.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include "pdl.cuh"

namespace cg = cooperative_groups;
using bf = __nv_bfloat16;
using u = uint32_t;

namespace {
constexpr int D = 8192, R = 256, H = 2048;
constexpr int XN_STRIDE = 1032; // 1024 + 8 bf16 pad -> 516 words (4 mod 32) -> 0 SMEM bank conflicts

#define FI __device__ __forceinline__

FI bf b(float x) { return __float2bfloat16_rn(x); }
FI float roundbf(float x) { return __bfloat162float(b(x)); }
FI float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
FI float4 add(float4 a, float4 v) {
  return {a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w};
}

FI uint64_t evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

FI uint2 ld_u2_ef(const uint2* p, uint64_t pol) {
  uint2 r;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
      : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
  return r;
}

FI u unpack_f16(u x, u selector) {
  // Bytes biased by 128 become exact half values 1024..1279.
  u v = __byte_perm(x, 0x64646464u, selector);
  __half2 z = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
  return *reinterpret_cast<u*>(&z);
}

FI u unpack_bf16(u x, u selector) {
  // Exact INT8->BF16 for biased uint8 b in [0..255] representing (b - 128) in [-128..127]:
  //   mag  = 0x4300 | (b & 0x7f)          == exact BF16(128 + (b & 127))
  //   bias = (b & 0x80) ? 0xC300 : 0xC380 == exact BF16(-128) or BF16(-256)
  //   mag + bias == exact BF16(b - 128) with zero rounding error across all 256 values.
  u v = __byte_perm(x, 0x43434343u, selector);
  u mag = v & 0xFF7FFF7Fu;
  u bias = (v & 0x00800080u) ^ 0xC380C380u;
  __nv_bfloat162 z = __hadd2_rn(*reinterpret_cast<__nv_bfloat162*>(&mag),
                                *reinterpret_cast<__nv_bfloat162*>(&bias));
  return *reinterpret_cast<u*>(&z);
}

FI u half_pair(u x) {
  auto f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&x));
  auto h = __float22half2_rn(f);
  return *reinterpret_cast<u*>(&h);
}

FI float4 mma_f16(uint4 a, uint2 v, float4 z) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(v.x), "r"(v.y));
  return z;
}

FI float4 mma_bf16(uint4 a, uint2 v, float4 z) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(v.x), "r"(v.y));
  return z;
}

template<int KSTRIDE, int ITEMS, bool BF16, bool WAIT_PDL = false>
FI float4 tile(const uint2* __restrict__ w, const bf* __restrict__ x,
               int t, int stride, uint64_t pol) {
  int lane = threadIdx.x & 31;
  auto q = reinterpret_cast<const u*>(x + min(lane >> 2, t - 1) * KSTRIDE) + (lane & 3);
  float4 z = {0.f, 0.f, 0.f, 0.f};
  uint2 r_cur = ld_u2_ef(w + lane, pol);
  if constexpr (WAIT_PDL) pdl_wait();
  uint2 v_cur = {q[0], q[4]};
  #pragma unroll
  for (int i = 0; i < ITEMS; i++) {
    uint2 r_nxt, v_nxt;
    if (i + 1 < ITEMS) {
      r_nxt = ld_u2_ef(w + (i + 1) * 32 * stride + lane, pol);
      v_nxt = {q[(i + 1) * 8 * stride], q[(i + 1) * 8 * stride + 4]};
    }
    if constexpr (BF16) {
      uint4 a = {unpack_bf16(r_cur.x, 0x4140), unpack_bf16(r_cur.x, 0x4342),
                 unpack_bf16(r_cur.y, 0x4140), unpack_bf16(r_cur.y, 0x4342)};
      z = mma_bf16(a, v_cur, z);
    } else {
      uint4 a = {unpack_f16(r_cur.x, 0x4140), unpack_f16(r_cur.x, 0x4342),
                 unpack_f16(r_cur.y, 0x4140), unpack_f16(r_cur.y, 0x4342)};
      uint2 v = {half_pair(v_cur.x), half_pair(v_cur.y)};
      z = mma_f16(a, v, z);
    }
    if (i + 1 < ITEMS) {
      r_cur = r_nxt;
      v_cur = v_nxt;
    }
  }
  return z;
}

template<int KSTRIDE, int ITEMS, bool BF16, bool WAIT_PDL = false>
FI void tile2(const uint2* __restrict__ w0, const uint2* __restrict__ w1,
              const bf* __restrict__ x, int t, int stride, uint64_t pol,
              float4& z0, float4& z1) {
  int lane = threadIdx.x & 31;
  auto q = reinterpret_cast<const u*>(x + min(lane >> 2, t - 1) * KSTRIDE) + (lane & 3);
  z0 = {0.f, 0.f, 0.f, 0.f};
  z1 = {0.f, 0.f, 0.f, 0.f};
  uint2 r0_cur = ld_u2_ef(w0 + lane, pol);
  uint2 r1_cur = ld_u2_ef(w1 + lane, pol);
  if constexpr (WAIT_PDL) pdl_wait();
  uint2 v_cur = {q[0], q[4]};
  #pragma unroll
  for (int i = 0; i < ITEMS; i++) {
    uint2 r0_nxt, r1_nxt, v_nxt;
    if (i + 1 < ITEMS) {
      r0_nxt = ld_u2_ef(w0 + (i + 1) * 32 * stride + lane, pol);
      r1_nxt = ld_u2_ef(w1 + (i + 1) * 32 * stride + lane, pol);
      v_nxt = {q[(i + 1) * 8 * stride], q[(i + 1) * 8 * stride + 4]};
    }
    if constexpr (BF16) {
      uint4 a0 = {unpack_bf16(r0_cur.x, 0x4140), unpack_bf16(r0_cur.x, 0x4342),
                  unpack_bf16(r0_cur.y, 0x4140), unpack_bf16(r0_cur.y, 0x4342)};
      uint4 a1 = {unpack_bf16(r1_cur.x, 0x4140), unpack_bf16(r1_cur.x, 0x4342),
                  unpack_bf16(r1_cur.y, 0x4140), unpack_bf16(r1_cur.y, 0x4342)};
      z0 = mma_bf16(a0, v_cur, z0);
      z1 = mma_bf16(a1, v_cur, z1);
    } else {
      uint2 v = {half_pair(v_cur.x), half_pair(v_cur.y)};
      uint4 a0 = {unpack_f16(r0_cur.x, 0x4140), unpack_f16(r0_cur.x, 0x4342),
                  unpack_f16(r0_cur.y, 0x4140), unpack_f16(r0_cur.y, 0x4342)};
      uint4 a1 = {unpack_f16(r1_cur.x, 0x4140), unpack_f16(r1_cur.x, 0x4342),
                  unpack_f16(r1_cur.y, 0x4140), unpack_f16(r1_cur.y, 0x4342)};
      z0 = mma_f16(a0, v, z0);
      z1 = mma_f16(a1, v, z1);
    }
    if (i + 1 < ITEMS) {
      r0_cur = r0_nxt;
      r1_cur = r1_nxt;
      v_cur = v_nxt;
    }
  }
}

// Compact 4-row BF16 injection tile: only lanes 0..15 hold non-zero rows 0..3
// (a.x and a.z). Lanes 16..31 and a.y/a.w are zero. Reads 8 KB/CTA (4x less
// than the 16-row padded tile) while producing bit-identical m16n8k16 MMA sums.
template<int KSTRIDE, int ITEMS, int STRIDE, bool WAIT_PDL = false>
FI float4 inject_tile4(const uint2* __restrict__ w4, int k_base,
                       const bf* __restrict__ x, int t, uint64_t pol) {
  int lane = threadIdx.x & 31;
  auto q = reinterpret_cast<const u*>(x + min(lane >> 2, t - 1) * KSTRIDE) + (lane & 3);
  float4 z = {0.f, 0.f, 0.f, 0.f};
  const uint2* wp = w4 + k_base * 16 + lane;
  uint2 w_cur = (lane < 16) ? ld_u2_ef(wp, pol) : make_uint2(0u, 0u);
  if constexpr (WAIT_PDL) pdl_wait();
  uint2 v_cur = {q[0], q[4]};
  #pragma unroll
  for (int i = 0; i < ITEMS; i++) {
    uint2 w_nxt, v_nxt;
    if (i + 1 < ITEMS) {
      w_nxt = (lane < 16) ? ld_u2_ef(wp + (i + 1) * 16 * STRIDE, pol) : make_uint2(0u, 0u);
      v_nxt = {q[(i + 1) * 8 * STRIDE], q[(i + 1) * 8 * STRIDE + 4]};
    }
    uint4 a = {w_cur.x, 0u, w_cur.y, 0u};
    z = mma_bf16(a, v_cur, z);
    if (i + 1 < ITEMS) {
      w_cur = w_nxt;
      v_cur = v_nxt;
    }
  }
  return z;
}

FI void store_low(int row, int token, float a, bf* low, bf* inj) {
  if (row < R) {
    float z = roundbf(a) * .25f;
    low[token * R + row] = b(z * sigmoid(z));
  } else if (row < R + 4) {
    inj[token * 4 + row - R] = b(a);
  }
}

template<int NW, bool GROUPED>
FI void down_epilogue(cg::cluster_group& cluster, unsigned rank, unsigned row,
                      int warp, int lane, int t, float4 z,
                      const float* __restrict__ scales,
                      float4 (*partial)[32], bf* low, bf* inj) {
  partial[warp][lane] = z;
  __syncthreads();
  if (warp == 0) {
    #pragma unroll
    for (int j = 1; j < NW; j++) z = add(z, partial[j][lane]);
    if (GROUPED && row < R) {
      float a = scales[rank * R + row + (lane >> 2)];
      float c = scales[rank * R + row + (lane >> 2) + 8];
      z = {z.x * a, z.y * a, z.z * c, z.w * c};
    }
    partial[0][lane] = z;
  }
  cluster.sync();
  if (warp == 0) {
    auto from = cluster.map_shared_rank(&partial[0][0], lane >> 2);
    z = from[rank * 4 + (lane & 3)];
    #pragma unroll
    for (int mask = 16; mask >= 4; mask >>= 1) {
      float4 u = {__shfl_xor_sync(~0u, z.x, mask), __shfl_xor_sync(~0u, z.y, mask),
                  __shfl_xor_sync(~0u, z.z, mask), __shfl_xor_sync(~0u, z.w, mask)};
      z = add(z, u);
    }
    int tok = lane * 2;
    float sl = GROUPED ? 1.f : scales[row + rank];
    float sh = GROUPED ? 1.f : scales[row + rank + 8];
    if (tok < t) {
      store_low(row + rank, tok, z.x * sl, low, inj);
      store_low(row + rank + 8, tok, z.z * sh, low, inj);
    }
    if (tok + 1 < t) {
      store_low(row + rank, tok + 1, z.y * sl, low, inj);
      store_low(row + rank + 8, tok + 1, z.w * sh, low, inj);
    }
    __syncwarp();
    pdl_trigger();
  }
  cluster.sync();
}

template<int NW, bool GROUPED = false, bool BF16 = false>
__global__ __launch_bounds__(32 * NW, NW == 8 ? 2 : 1)
void down(const uint2* __restrict__ w,
    const float* __restrict__ scales, const bf* __restrict__ x,
    bf* __restrict__ low, bf* __restrict__ inj, int t,
    const uint2* __restrict__ exact4) {
  auto cluster = cg::this_cluster();
  unsigned rank = cluster.block_rank(), row = (blockIdx.x >> 3) * 16;
  int i = threadIdx.x, lane = i & 31, warp = i >> 5;
  constexpr int KPART = D / (8 * 16);
  int k = rank * KPART + warp;
  uint64_t pol = evict_first();
  float4 z;
  if constexpr (GROUPED) {
    if (row == R) z = inject_tile4<D, KPART / NW, NW, true>(exact4, k, x + k * 16, t, pol);
    else z = tile<D, KPART / NW, BF16, true>(w + ((row / 16) * (D / 16) + k) * 32, x + k * 16, t, NW, pol);
  } else {
    z = tile<D, KPART / NW, BF16, true>(w + ((row / 16) * (D / 16) + k) * 32, x + k * 16, t, NW, pol);
  }
  __shared__ float4 partial[NW][32];
  down_epilogue<NW, GROUPED>(cluster, rank, row, warp, lane, t, z, scales, partial, low, inj);
}

// Vectorized 2-bf16 / 4-bf16 load/store helpers for fused combine+norm prologue.
template<int ELEMS> struct BFVec;
template<> struct alignas(8) BFVec<4> { bf v[4]; };
template<> struct alignas(4) BFVec<2> { bf v[2]; };

template<int NW, bool GROUPED, bool BF16>
__global__ __launch_bounds__(32 * NW, NW == 8 ? 2 : 1)
void down_fused(
    const uint2* __restrict__ w, const float* __restrict__ scales,
    const bf* __restrict__ x, const bf* __restrict__ block,
    const bf* __restrict__ prev_inj, const bf* __restrict__ shared,
    const bf* __restrict__ gate, const bf* __restrict__ norm,
    bf* __restrict__ res, bf* __restrict__ xn,
    bf* __restrict__ low, bf* __restrict__ inj,
    const uint2* __restrict__ exact4,
    int t, int norm_size, int inj_stride, float eps) {
  auto cluster = cg::this_cluster();
  unsigned rank = cluster.block_rank();
  unsigned cid = blockIdx.x >> 3;
  unsigned row = cid * 16;
  int i = threadIdx.x, lane = i & 31, warp = i >> 5;

  constexpr int ELEMS = 1024 / (NW * 32); // 4 for NW=8, 2 for NW=16
  using Vec = BFVec<ELEMS>;
  int stream = rank >> 1;   // 0..3
  int half_h = rank & 1;    // 0..1
  int col_off = rank * 1024;
  int h_off = half_h * 1024;
  int c0 = i * ELEMS;

  alignas(16) __shared__ bf s_xn[8][XN_STRIDE];
  __shared__ float warp_ss[8][NW];
  __shared__ float ss_cta[8];
  __shared__ float s_inv[8];
  __shared__ float4 partial[NW][32];

  // Load norm weights once into registers before waiting on dynamic activations.
  Vec w_bf = *reinterpret_cast<const Vec*>(norm + (norm_size == H ? 0 : stream * H) + h_off + c0);
  float wn[ELEMS];
  #pragma unroll
  for (int e = 0; e < ELEMS; e++) wn[e] = __bfloat162float(w_bf.v[e]);

  pdl_wait();

  // Phase 1: Residual combine + partial sum-of-squares over this CTA's 1024 dims.
  for (int tok = 0; tok < t; tok++) {
    Vec xv = *reinterpret_cast<const Vec*>(x + tok * D + col_off + c0);
    Vec rv;
    if (block) {
      Vec bv = *reinterpret_cast<const Vec*>(block + tok * H + h_off + c0);
      float inj_v = prev_inj
          ? 2.f * sigmoid(0.25f * __bfloat162float(prev_inj[tok * inj_stride + stream]))
          : 1.f;
      if (shared) {
        float sg = sigmoid(__bfloat162float(gate[tok]));
        Vec shv = *reinterpret_cast<const Vec*>(shared + tok * H + h_off + c0);
        #pragma unroll
        for (int e = 0; e < ELEMS; e++) {
          float z = fmaf(sg, __bfloat162float(shv.v[e]), __bfloat162float(bv.v[e]));
          rv.v[e] = b(fmaf(inj_v, z, __bfloat162float(xv.v[e])));
        }
      } else {
        #pragma unroll
        for (int e = 0; e < ELEMS; e++) {
          rv.v[e] = b(fmaf(inj_v, __bfloat162float(bv.v[e]), __bfloat162float(xv.v[e])));
        }
      }
      if (cid == 0) *reinterpret_cast<Vec*>(res + tok * D + col_off + c0) = rv;
    } else {
      rv = xv;
    }
    *reinterpret_cast<Vec*>(&s_xn[tok][c0]) = rv;
    float sq = 0.f;
    #pragma unroll
    for (int e = 0; e < ELEMS; e++) {
      float fv = __bfloat162float(rv.v[e]);
      sq = fmaf(fv, fv, sq);
    }
    #pragma unroll
    for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(~0u, sq, m);
    if (lane == 0) warp_ss[tok][warp] = sq;
  }
  __syncthreads();
  if (warp == 0 && lane < t) {
    float s = 0.f;
    #pragma unroll
    for (int ww = 0; ww < NW; ww++) s += warp_ss[lane][ww];
    ss_cta[lane] = s;
  }
  // Phase 2: Exchange partner-half sum-of-squares across the 2048-dim stream via DSMEM.
  cluster.sync();
  if (warp == 0 && lane < t) {
    const float* partner = cluster.map_shared_rank(ss_cta, rank ^ 1);
    float full_ss = ss_cta[lane] + partner[lane];
    s_inv[lane] = rsqrtf(full_ss * (1.f / float(H)) + eps);
  }
  __syncthreads();

  // Phase 3: Apply per-stream RMSNorm into SMEM s_xn (and write global xn once from Cluster 0).
  for (int tok = 0; tok < t; tok++) {
    float inv = s_inv[tok];
    Vec rv = *reinterpret_cast<const Vec*>(&s_xn[tok][c0]);
    #pragma unroll
    for (int e = 0; e < ELEMS; e++) {
      float z = __bfloat162float(rv.v[e]) * inv;
      rv.v[e] = b(fmaf(z, wn[e], z));
    }
    *reinterpret_cast<Vec*>(&s_xn[tok][c0]) = rv;
    if (cid == 0) *reinterpret_cast<Vec*>(xn + tok * D + col_off + c0) = rv;
  }
  __syncthreads();

  // Phase 4: Down-projection MMA reading xn directly from bank-conflict-free SMEM.
  constexpr int KPART = D / (8 * 16);
  int k = rank * KPART + warp;
  uint64_t pol = evict_first();
  const bf* x_sm = &s_xn[0][warp * 16];
  float4 z;
  if constexpr (GROUPED) {
    if (row == R) z = inject_tile4<XN_STRIDE, KPART / NW, NW>(exact4, k, x_sm, t, pol);
    else z = tile<XN_STRIDE, KPART / NW, BF16>(w + ((row / 16) * (D / 16) + k) * 32, x_sm, t, NW, pol);
  } else {
    z = tile<XN_STRIDE, KPART / NW, BF16>(w + ((row / 16) * (D / 16) + k) * 32, x_sm, t, NW, pol);
  }
  down_epilogue<NW, GROUPED>(cluster, rank, row, warp, lane, t, z, scales, partial, low, inj);
}

FI void mix(int tok, int col, float a, float b0, float c, float d, const bf* x, bf* out) {
  auto v = x + tok * D + col;
  float q = sigmoid(roundbf(a)) * __bfloat162float(v[0]);
  q = fmaf(sigmoid(roundbf(b0)), __bfloat162float(v[H]), q);
  q = fmaf(sigmoid(roundbf(c)), __bfloat162float(v[2 * H]), q);
  q = fmaf(sigmoid(roundbf(d)), __bfloat162float(v[3 * H]), q);
  out[tok * H + col] = b(q * .25f);
}

template<int NW, bool BF16 = false>
__global__ __launch_bounds__(64 * NW, 8 / NW)
void up(const uint2* __restrict__ w, const float* __restrict__ scales,
        const bf* __restrict__ low, const bf* __restrict__ x,
        bf* __restrict__ out, int t) {
  int i = threadIdx.x, lane = i & 31, warp = i >> 5, part = warp % NW;
  int k = (2 * blockIdx.x + warp / NW) * 16 + part;
  uint64_t pol = evict_first();
  __shared__ float4 partial[2 * NW][32];
  partial[warp][lane] = tile<R, 16 / NW, BF16, true>(w + k * 32, low + part * 16, t, NW, pol);
  __syncthreads();
  if (!warp) {
    float4 z = partial[0][lane], a = partial[NW][lane];
    #pragma unroll
    for (int j = 1; j < NW; j++) {
      z = add(z, partial[j][lane]);
      a = add(a, partial[j + NW][lane]);
    }
    int tok = (lane & 3) * 2, col = blockIdx.x * 8 + (lane >> 2);
    auto sc = scales + blockIdx.x * 32 + (lane >> 2);
    float s0 = sc[0], s1 = sc[8], s2 = sc[16], s3 = sc[24];
    if (tok < t) mix(tok, col, z.x * s0, z.z * s1, a.x * s2, a.z * s3, x, out);
    if (tok + 1 < t) mix(tok + 1, col, z.y * s0, z.w * s1, a.y * s2, a.w * s3, x, out);
    __syncwarp();
    pdl_trigger();
  }
}

// 1-wave 128-CTA up projection on 188 SMs: each CTA owns two 8-col output groups
// (16 columns total), reusing `low` in registers across both groups and running
// the two epilogues in parallel on warp 0 and warp 1.
template<int NW, bool BF16 = false>
__global__ __launch_bounds__(64 * NW, 8 / NW)
void up_1w(const uint2* __restrict__ w, const float* __restrict__ scales,
           const bf* __restrict__ low, const bf* __restrict__ x,
           bf* __restrict__ out, int t) {
  int i = threadIdx.x, lane = i & 31, warp = i >> 5;
  int half = warp / NW, part = warp % NW;
  int b0 = blockIdx.x * 2, b1 = b0 + 1;
  int k0 = (2 * b0 + half) * 16 + part;
  int k1 = (2 * b1 + half) * 16 + part;
  uint64_t pol = evict_first();
  float4 z0, z1;
  tile2<R, 16 / NW, BF16, true>(w + k0 * 32, w + k1 * 32, low + part * 16, t, NW, pol, z0, z1);
  __shared__ float4 p0[2 * NW][32];
  __shared__ float4 p1[2 * NW][32];
  p0[warp][lane] = z0;
  p1[warp][lane] = z1;
  __syncthreads();
  if (warp < 2) {
    auto pp = (warp == 0) ? p0 : p1;
    int blk = (warp == 0) ? b0 : b1;
    float4 z = pp[0][lane], a = pp[NW][lane];
    #pragma unroll
    for (int j = 1; j < NW; j++) {
      z = add(z, pp[j][lane]);
      a = add(a, pp[j + NW][lane]);
    }
    int tok = (lane & 3) * 2, col = blk * 8 + (lane >> 2);
    auto sc = scales + blk * 32 + (lane >> 2);
    float s0 = sc[0], s1 = sc[8], s2 = sc[16], s3 = sc[24];
    if (tok < t) mix(tok, col, z.x * s0, z.z * s1, a.x * s2, a.z * s3, x, out);
    if (tok + 1 < t) mix(tok + 1, col, z.y * s0, z.w * s1, a.y * s2, a.w * s3, x, out);
  }
  __syncthreads();
  pdl_trigger();
}

template<bool BF16>
void launch_up(cudaStream_t s, int up_cfg, bool one_wave,
               const uint2* uw, const float* us, const bf* low,
               const bf* x, bf* out, int t) {
  if (one_wave) {
    if (up_cfg == 0) pdl_launch(128, 128, 0, s, up_1w<2, BF16>, uw, us, low, x, out, t);
    else if (up_cfg == 1) pdl_launch(128, 256, 0, s, up_1w<4, BF16>, uw, us, low, x, out, t);
    else pdl_launch(128, 512, 0, s, up_1w<8, BF16>, uw, us, low, x, out, t);
  } else {
    if (up_cfg == 0) pdl_launch(256, 128, 0, s, up<2, BF16>, uw, us, low, x, out, t);
    else if (up_cfg == 1) pdl_launch(256, 256, 0, s, up<4, BF16>, uw, us, low, x, out, t);
    else pdl_launch(256, 512, 0, s, up<8, BF16>, uw, us, low, x, out, t);
  }
}

template<bool GROUPED, bool BF16>
int run_pair(cudaStream_t s, int t, int mode,
             const uint2* dw, const uint2* uw, const float* ds, const float* us,
             const bf* x, bf* low, bf* inject, bf* out, const uint2* exact4) {
  int base = mode % 6;
  bool one_wave = ((mode / 6) & 1) != 0;
  if ((base & 1) == 0) pdl_launch_cluster<8>(136, 256, 0, s, down<8, GROUPED, BF16>, dw, ds, x, low, inject, t, exact4);
  else pdl_launch_cluster<8>(136, 512, 0, s, down<16, GROUPED, BF16>, dw, ds, x, low, inject, t, exact4);
  launch_up<BF16>(s, base / 2, one_wave, uw, us, low, x, out, t);
  return cudaPeekAtLastError();
}

template<bool GROUPED, bool BF16>
int run_fused(cudaStream_t s, int t, int mode, int norm_size, int inj_stride, float eps,
              const uint2* dw, const uint2* uw, const float* ds, const float* us,
              const uint2* exact4, const bf* x, const bf* block, const bf* prev_inj,
              const bf* shared, const bf* gate, const bf* norm,
              bf* res, bf* xn, bf* low, bf* inject, bf* out) {
  int base = mode % 6;
  bool one_wave = ((mode / 6) & 1) != 0;
  if ((base & 1) == 0) {
    pdl_launch_cluster<8>(136, 256, 0, s, down_fused<8, GROUPED, BF16>,
        dw, ds, x, block, prev_inj, shared, gate, norm, res, xn, low, inject,
        exact4, t, norm_size, inj_stride, eps);
  } else {
    pdl_launch_cluster<8>(136, 512, 0, s, down_fused<16, GROUPED, BF16>,
        dw, ds, x, block, prev_inj, shared, gate, norm, res, xn, low, inject,
        exact4, t, norm_size, inj_stride, eps);
  }
  launch_up<BF16>(s, base / 2, one_wave, uw, us, low, xn, out, t);
  return cudaPeekAtLastError();
}
} // namespace

// Mode encoding (0..23):
//   base     = mode % 6        (base%2: down NW=8/16; base/2: up NW=2/4/8)
//   one_wave = (mode / 6) & 1  (0: 256-CTA up, 1: 1-wave 128-CTA up_1w)
//   bf16     = mode >= 12      (0: FP16 MMA, 1: native BF16 MMA)
extern "C" int fastmix(cudaStream_t s, int t, int mode,
                       const uint2* dw, const uint2* uw, const float* ds, const float* us,
                       const bf* x, bf* low, bf* inject, bf* out) {
  if (t < 1 || t > 8 || mode < 0 || mode > 23) return -1;
  if (mode >= 12) return run_pair<false, true>(s, t, mode, dw, uw, ds, us, x, low, inject, out, nullptr);
  return run_pair<false, false>(s, t, mode, dw, uw, ds, us, x, low, inject, out, nullptr);
}

extern "C" int mixgroup(cudaStream_t s, int t, int mode,
                        const uint2* dw, const uint2* uw, const float* ds, const float* us,
                        const bf* x, bf* low, bf* inject, bf* out, const uint2* exact4) {
  if (t < 1 || t > 8 || mode < 0 || mode > 23 || !exact4) return -1;
  if (mode >= 12) return run_pair<true, true>(s, t, mode, dw, uw, ds, us, x, low, inject, out, exact4);
  return run_pair<true, false>(s, t, mode, dw, uw, ds, us, x, low, inject, out, exact4);
}

extern "C" int combine_norm_fastmix(
    cudaStream_t s, int t, int mode, int grouped,
    int norm_size, int inj_stride, float eps,
    const uint2* dw, const uint2* uw, const float* ds, const float* us,
    const uint2* exact4,
    const bf* x, const bf* block, const bf* prev_inj,
    const bf* shared, const bf* gate, const bf* norm,
    bf* res, bf* xn, bf* low, bf* inject, bf* out) {
  if (t < 1 || t > 8 || mode < 0 || mode > 23) return -1;
  if (norm_size != H && norm_size != D) return -2;
  if (grouped && !exact4) return -3;
  if (block && (!res || res == x)) return -4;
  if (shared && !gate) return -5;
  bool bf16 = mode >= 12;
  if (grouped) {
    if (bf16) return run_fused<true, true>(s, t, mode, norm_size, inj_stride, eps, dw, uw, ds, us, exact4, x, block, prev_inj, shared, gate, norm, res, xn, low, inject, out);
    return run_fused<true, false>(s, t, mode, norm_size, inj_stride, eps, dw, uw, ds, us, exact4, x, block, prev_inj, shared, gate, norm, res, xn, low, inject, out);
  }
  if (bf16) return run_fused<false, true>(s, t, mode, norm_size, inj_stride, eps, dw, uw, ds, us, exact4, x, block, prev_inj, shared, gate, norm, res, xn, low, inject, out);
  return run_fused<false, false>(s, t, mode, norm_size, inj_stride, eps, dw, uw, ds, us, exact4, x, block, prev_inj, shared, gate, norm, res, xn, low, inject, out);
}
