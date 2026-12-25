// Reuse the existing BF16 routing reduction and deterministic tie-breaking.
// t CTAs select the expert rows. The remaining blocks independently quantize
// the activations for all selected experts in this same kernel launch.
#include <cooperative_groups.h>
namespace hr {
#include "../../h200/kern/router.cu"
}
namespace {
namespace route_cg = cooperative_groups;

__device__ __forceinline__ uint4 ld_u4_noalloc_ef(const uint4* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void mma_bf16_route(float4& d, uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// SM120 BF16 Tensor Core cluster router (17 clusters x 8 CTAs = 136 CTAs = 1 wave).
// Consumes row-major [257, 2048] BF16 weights with zero pre-packing via 128-bit
// L1::no_allocate + L2::evict_first loads and K-permuted dual m16n8k16 MMAs per
// 32-element K-block, then reduces across the 8-CTA cluster in DSMEM (zero global atomics).
template<int NW>
__global__ __launch_bounds__(32 * NW, NW == 8 ? 2 : 4)
void scores_mma_cluster(const hr::Vec* __restrict__ x, const hr::Vec* __restrict__ weight,
                        bf* __restrict__ logits, bf* __restrict__ shared, int n) {
    constexpr int KBLK_PER_CTA = (H / 32) / 8; // 64 / 8 = 8 K-blocks of 32 BF16
    constexpr int ITEMS = KBLK_PER_CTA / NW;   // 1 for NW=8, 2 for NW=4
    static_assert((H / 32) % 8 == 0 && KBLK_PER_CTA % NW == 0);

    auto cluster = route_cg::this_cluster();
    const unsigned rank = cluster.block_rank();
    const unsigned tile_id = blockIdx.x >> 3;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int group = lane >> 2;
    const int sub = lane & 3;

    const int row0 = static_cast<int>(tile_id * 16 + group);
    const int row1 = row0 + 8;
    const bool valid0 = (row0 < E + 1);
    const bool valid1 = (row1 < E + 1);
    const int tok_x = min(group, n - 1);

    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint64_t pol = l2_evict_first();

    const uint4* w0_row = w_u4 + row0 * (H / 8);
    const uint4* w1_row = w_u4 + row1 * (H / 8);
    const uint4* x_row = x_u4 + tok_x * (H / 8);

    const int k_base = static_cast<int>(rank) * KBLK_PER_CTA + wp;
    const int u4_off0 = k_base * 4 + sub;

    uint4 w0_cur = valid0 ? ld_u4_noalloc_ef(w0_row + u4_off0, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_cur = valid1 ? ld_u4_noalloc_ef(w1_row + u4_off0, pol) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();
    uint4 x_cur = __ldg(x_row + u4_off0);

    float4 z = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        uint4 w0_nxt, w1_nxt, x_nxt;
        if (it + 1 < ITEMS) {
            const int u4_nxt = (k_base + (it + 1) * NW) * 4 + sub;
            w0_nxt = valid0 ? ld_u4_noalloc_ef(w0_row + u4_nxt, pol) : make_uint4(0u, 0u, 0u, 0u);
            w1_nxt = valid1 ? ld_u4_noalloc_ef(w1_row + u4_nxt, pol) : make_uint4(0u, 0u, 0u, 0u);
            x_nxt = __ldg(x_row + u4_nxt);
        }
        mma_bf16_route(z, make_uint4(w0_cur.x, w1_cur.x, w0_cur.y, w1_cur.y), make_uint2(x_cur.x, x_cur.y));
        mma_bf16_route(z, make_uint4(w0_cur.z, w1_cur.z, w0_cur.w, w1_cur.w), make_uint2(x_cur.z, x_cur.w));
        if (it + 1 < ITEMS) {
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            x_cur = x_nxt;
        }
    }

    __shared__ float4 partial[NW][32];
    partial[wp][lane] = z;
    __syncthreads();
    if (wp == 0) {
        #pragma unroll
        for (int j = 1; j < NW; ++j) {
            const float4 v = partial[j][lane];
            z.x += v.x;
            z.y += v.y;
            z.z += v.z;
            z.w += v.w;
        }
        partial[0][lane] = z;
    }
    cluster.sync();
    if (wp == 0) {
        const float4* from = cluster.map_shared_rank(&partial[0][0], lane >> 2);
        z = from[rank * 4 + (lane & 3)];
        #pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            z.x += __shfl_xor_sync(0xFFFFFFFFu, z.x, mask);
            z.y += __shfl_xor_sync(0xFFFFFFFFu, z.y, mask);
            z.z += __shfl_xor_sync(0xFFFFFFFFu, z.z, mask);
            z.w += __shfl_xor_sync(0xFFFFFFFFu, z.w, mask);
        }
        if (lane < 4) {
            const int tok = lane * 2;
            const int out_r0 = static_cast<int>(tile_id * 16 + rank);
            const int out_r1 = out_r0 + 8;
            if (tok < n) {
                if (out_r0 < E) logits[tok * E + out_r0] = __float2bfloat16_rn(z.x);
                else if (out_r0 == E) shared[tok] = __float2bfloat16_rn(z.x);
                if (out_r1 < E) logits[tok * E + out_r1] = __float2bfloat16_rn(z.z);
                else if (out_r1 == E) shared[tok] = __float2bfloat16_rn(z.z);
            }
            if (tok + 1 < n) {
                if (out_r0 < E) logits[(tok + 1) * E + out_r0] = __float2bfloat16_rn(z.y);
                else if (out_r0 == E) shared[tok + 1] = __float2bfloat16_rn(z.y);
                if (out_r1 < E) logits[(tok + 1) * E + out_r1] = __float2bfloat16_rn(z.w);
                else if (out_r1 == E) shared[tok + 1] = __float2bfloat16_rn(z.w);
            }
        }
        __syncwarp();
        pdl_trigger();
    }
    cluster.sync();
}

// Single-read router projection for up to 8 tokens: reads each [257, 2048] BF16
// row once with L2::evict_first and streams L1-hot tokens one at a time, while
// keeping the exact FP32 FMA order and warp reduction of hr::scores<NT>.
template<int NT>
__global__ __launch_bounds__(256, 4)
void scores_1read(const hr::Vec* __restrict__ x, const hr::Vec* __restrict__ weight,
                  bf* __restrict__ logits, bf* __restrict__ shared, int n) {
    __shared__ float partial[NT][8];
    const int tid = threadIdx.x, row = blockIdx.x, base = blockIdx.y * NT;
    const uint64_t pol = l2_evict_first();
    const uint4 wraw = ld_nc_ef(reinterpret_cast<const uint4*>(weight + row * (H / 8) + tid), pol);
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&wraw.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&wraw.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&wraw.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&wraw.w));
    pdl_wait();
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint4 iraw = __ldg(reinterpret_cast<const uint4*>(x + min(base + j, n - 1) * (H / 8) + tid));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&iraw.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&iraw.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&iraw.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const bf2*>(&iraw.w));
        float v = 0.f;
        v = fmaf(w0.x, x0.x, v);
        v = fmaf(w0.y, x0.y, v);
        v = fmaf(w1.x, x1.x, v);
        v = fmaf(w1.y, x1.y, v);
        v = fmaf(w2.x, x2.x, v);
        v = fmaf(w2.y, x2.y, v);
        v = fmaf(w3.x, x3.x, v);
        v = fmaf(w3.y, x3.y, v);
        v = hr::sum(v);
        if (!(tid & 31)) partial[j][tid >> 5] = v;
    }
    __syncthreads();
    if (tid < NT * 32) {
        const int j = tid >> 5, tok = base + j, l = tid & 31;
        const float v = hr::sum(l < 8 ? partial[j][l] : 0.f);
        if (!l && tok < n) {
            if (row < E) logits[tok * E + row] = __float2bfloat16(v);
            else shared[tok] = __float2bfloat16(v);
        }
    }
    __syncthreads();
    pdl_trigger();
}
__device__ __forceinline__ void select_item(int token,const bf* logits, int* ids, float* prob, int t,
                             const bf* x, float gs, u32* q, u8* s) {
    const int l=threadIdx.x;
    if (token>=t) {
        quant8<true>(x,q,s,gs,(token-t)*blockDim.x+l);
        return;
    }
    if(l>=32)return;
    unsigned keys[8];
    #pragma unroll
    for(int i=0;i<8;i++)keys[i]=hr::key(logits[token*E+i*32+l],i*32+l);
    float largest=0, chosen=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        unsigned best=0;
        #pragma unroll
        for(int i=0;i<8;i++)best=max(best,keys[i]);
        best=__reduce_max_sync(~0u,best);
        #pragma unroll
        for(int i=0;i<8;i++)if(best==keys[i])keys[i]=0;
        if(!j)largest=hr::value(best);
        if(l==j) {
            ids[token*8+j]=255-(best&255);
            chosen=hr::value(best);
        }
    }
    float mass=l<8?__expf(chosen-largest):0.f;
    float total=hr::sum(mass);
    if(l<8)prob[token*8+l]=mass/total;
}
__global__ void select_quant(const bf* logits, int* ids, float* prob, int t,
                             const bf* x, float gs, u32* q, u8* s) {
    // Only token < t CTAs read logits from scores_1read; token >= t CTAs quantize x (already ready).
    if (static_cast<int>(blockIdx.x) < t) pdl_wait();
    select_item(blockIdx.x, logits, ids, prob, t, x, gs, q, s);
    __syncthreads();
    pdl_trigger();
}
}
extern "C" int fused_route(cudaStream_t stream, int t, int mode, float gs,
         const hr::Vec* x, const hr::Vec* w, bf* logits, bf* shared, int* ids, float* prob,
         u32* q, u8* s) {
    if(t<1||t>8||mode<0||mode>10)return -1;
    if (mode == 9) {
        pdl_launch_cluster<8>(dim3(17 * 8), 256, 0, stream, scores_mma_cluster<8>, x, w, logits, shared, t);
    } else if (mode == 10) {
        pdl_launch_cluster<8>(dim3(17 * 8), 128, 0, stream, scores_mma_cluster<4>, x, w, logits, shared, t);
    } else {
        // Default (mode == 0): cover all t tokens in a single pass over [257, 2048] weights.
        if(!mode)mode=t;
        #define PROJECT(N) pdl_launch(dim3(E+1,(t+N-1)/N), 256, 0, stream, scores_1read<N>, x, w, logits, shared, t)
        switch(mode) {
            case 1: PROJECT(1); break;
            case 2: PROJECT(2); break;
            case 3: PROJECT(3); break;
            case 4: PROJECT(4); break;
            case 5: PROJECT(5); break;
            case 6: PROJECT(6); break;
            case 7: PROJECT(7); break;
            case 8: PROJECT(8); break;
        }
        #undef PROJECT
    }
    pdl_launch(5*t, 64, 0, stream, select_quant, logits, ids, prob, t, reinterpret_cast<const bf*>(x), gs, q, s);
    return cudaPeekAtLastError();
}
