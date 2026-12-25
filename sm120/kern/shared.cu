// SM120 BF16 shared expert for a single speculative decode group.
// Pair gate and up rows in one m16n8k16 tile and apply SiLU before the
// intermediate hits global memory. The shared scalar gate stays in vLLM.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "pdl.cuh"
using bf=__nv_bfloat16;
namespace {
template<bool UP,int NW,bool ROUTE=false>
__device__ __forceinline__ void project_rows(const unsigned* __restrict__ x,const uint4* __restrict__ w,
                         bf* __restrict__ y,int t,bf* logits=nullptr,bf* shared=nullptr) {
    constexpr int K=UP?2048:512;
    int i=threadIdx.x,l=i%32,wp=i/32,tile=blockIdx.x;
    int a=min(t-1,l/4);
    float4 z={};
    #pragma unroll
    for(int k=0;k<(K/16)/NW;k++){
        int s=wp+k*NW;
        uint4 u=w[(tile*(K/16)+s)*32+l];
        const unsigned *p=x+a*(K/2)+s*8+l%4;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(z.x),"+f"(z.y),"+f"(z.z),"+f"(z.w)
                     : "r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w),"r"(p[0]),"r"(p[4]));
    }
    __shared__ float4 red[NW][32];
    red[wp][l]=z;
    __syncthreads();
    if constexpr(ROUTE){
        if(tile>=64){
            if(i>=t*16)return;
            int row=i%16,col=i/16;
            int off=(row%8)*4+col/2;
            float sum=0.f;
            #pragma unroll
            for(int j=0;j<NW;j++)
                sum+=reinterpret_cast<float*>(&red[j][off])[2*(row/8)+col%2];
            int dst=(tile-64)*16+row;
            if(dst<256)logits[col*256+dst]=__float2bfloat16_rn(sum);
            if(dst==256)shared[col]=__float2bfloat16_rn(sum);
            return;
        }
    }
    if constexpr(UP){
        if(i>=t*8)return;
        int row=i%8,col=i/8;
        int off=4*row+col/2;
        float gu=0.f,up=0.f;
        #pragma unroll
        for(int j=0;j<NW;j++){
            float2 d0=reinterpret_cast<float2*>(&red[j][off])[0];
            float2 d1=reinterpret_cast<float2*>(&red[j][off])[1];
            gu+=(col&1)?d0.y:d0.x;
            up+=(col&1)?d1.y:d1.x;
        }
        gu=float(__float2bfloat16_rn(gu));
        up=float(__float2bfloat16_rn(up));
        y[col*512+tile*8+row]=__float2bfloat16_rn((gu/(1.f+__expf(-gu)))*up);
    }else{
        if(i>=t*16)return;
        int row=i%16,col=i/16;
        int off=(row%8)*4+col/2;
        float sum=0.f;
        #pragma unroll
        for(int j=0;j<NW;j++)
            sum+=reinterpret_cast<float*>(&red[j][off])[2*(row/8)+col%2];
        y[col*2048+tile*16+row]=__float2bfloat16_rn(sum);
    }
}
template<bool UP,int NW>
__global__ void project(const unsigned* x,const uint4* w, bf* y,int t) {
    pdl_wait();
    project_rows<UP,NW>(x,w,y,t);
    __syncthreads();
    pdl_trigger();
}

// Quantized W8A8 (group-64 symmetric INT8 with FP32 weight scales) shared MLP.
// Quantizes activations online per-warp directly into m16n8k32 B-fragment
// registers while weight loads are in flight with L2::evict_first.
constexpr int sh_min_ctas(int nw) {
    return nw >= 32 ? 1 : nw >= 16 ? 2 : nw >= 8 ? 3 : nw >= 4 ? 6 : 8;
}
__device__ __forceinline__ uint64_t sh_l2_evict_first() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 sh_ld_nc_ef_u4(const uint4* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ float2 sh_ld_nc_ef_f2(const float2* p, uint64_t pol) {
    float2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ int4 sh_mma_s8(uint4 a, uint2 b, int4 z) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(z.x), "+r"(z.y), "+r"(z.z), "+r"(z.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return z;
}
__device__ __forceinline__ unsigned sh_pack4(float v0, float v1, float v2, float v3, float inv) {
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    return (static_cast<unsigned>(q0) & 255u) |
           ((static_cast<unsigned>(q1) & 255u) << 8) |
           ((static_cast<unsigned>(q2) & 255u) << 16) |
           ((static_cast<unsigned>(q3) & 255u) << 24);
}
__device__ __forceinline__ void sh_quant64_warp(const bf* __restrict__ x, int K, int g,
                                                int t, int lane,
                                                uint2& x0, uint2& x1, float2& sx) {
    const int tok = lane >> 2;
    const int rtok = tok < t ? tok : t - 1;
    const int k_lo = lane & 3;
    const uint2* base = reinterpret_cast<const uint2*>(x + rtok * K + g * 64);
    const uint2 r0 = __ldg(base + k_lo);
    const uint2 r1 = __ldg(base + 4 + k_lo);
    const uint2 r2 = __ldg(base + 8 + k_lo);
    const uint2 r3 = __ldg(base + 12 + k_lo);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
    const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.x));
    const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2.y));
    const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.x));
    const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3.y));
    float peak = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                       fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
    float peak2 = fmaxf(fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c1.x), fabsf(c1.y))),
                        fmaxf(fmaxf(fabsf(d0.x), fabsf(d0.y)), fmaxf(fabsf(d1.x), fabsf(d1.y))));
    peak = fmaxf(peak, peak2);
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 2));
    const float inv = __fdiv_rn(127.f, fmaxf(peak, 1.e-20f));
    x0 = make_uint2(sh_pack4(a0.x, a0.y, a1.x, a1.y, inv),
                    sh_pack4(b0.x, b0.y, b1.x, b1.y, inv));
    x1 = make_uint2(sh_pack4(c0.x, c0.y, c1.x, c1.y, inv),
                    sh_pack4(d0.x, d0.y, d1.x, d1.y, inv));
    const float my_s = __fdiv_rn(peak, 127.f);
    sx.x = __shfl_sync(~0u, my_s, (lane & 3) * 8);
    sx.y = __shfl_sync(~0u, my_s, (lane & 3) * 8 + 4);
}
template<bool UP, int NW>
__global__ __launch_bounds__(32 * NW, sh_min_ctas(NW))
void w8_project(const bf* __restrict__ x, const uint4* __restrict__ w,
                const float2* __restrict__ ws, bf* __restrict__ y, int t) {
    constexpr int K = UP ? 2048 : 512;
    constexpr int NG = K / 64;
    constexpr int ITERS = NG / NW;
    static_assert(NG % NW == 0);
    const int i = threadIdx.x, lane = i & 31, wp = i >> 5, tile = blockIdx.x;
    const uint64_t pol = sh_l2_evict_first();
    int b_cur = tile * NG + wp;
    uint4 w0_cur = sh_ld_nc_ef_u4(w + (b_cur * 2) * 32 + lane, pol);
    uint4 w1_cur = sh_ld_nc_ef_u4(w + (b_cur * 2 + 1) * 32 + lane, pol);
    float2 sw_cur = sh_ld_nc_ef_f2(ws + b_cur * 8 + (lane >> 2), pol);
    pdl_wait();
    uint2 x0_cur, x1_cur;
    float2 sx_cur;
    sh_quant64_warp(x, K, wp, t, lane, x0_cur, x1_cur, sx_cur);
    float4 sum = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        uint4 w0_nxt, w1_nxt;
        float2 sw_nxt;
        if (j + 1 < ITERS) {
            const int b_nxt = tile * NG + wp + (j + 1) * NW;
            w0_nxt = sh_ld_nc_ef_u4(w + (b_nxt * 2) * 32 + lane, pol);
            w1_nxt = sh_ld_nc_ef_u4(w + (b_nxt * 2 + 1) * 32 + lane, pol);
            sw_nxt = sh_ld_nc_ef_f2(ws + b_nxt * 8 + (lane >> 2), pol);
        }
        const int4 z = sh_mma_s8(w1_cur, x1_cur, sh_mma_s8(w0_cur, x0_cur, {0, 0, 0, 0}));
        sum.x = fmaf(float(z.x) * sx_cur.x, sw_cur.x, sum.x);
        sum.y = fmaf(float(z.y) * sx_cur.y, sw_cur.x, sum.y);
        sum.z = fmaf(float(z.z) * sx_cur.x, sw_cur.y, sum.z);
        sum.w = fmaf(float(z.w) * sx_cur.y, sw_cur.y, sum.w);
        if (j + 1 < ITERS) {
            sh_quant64_warp(x, K, wp + (j + 1) * NW, t, lane, x0_cur, x1_cur, sx_cur);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            sw_cur = sw_nxt;
        }
    }
    __shared__ float4 red[NW][32];
    red[wp][lane] = sum;
    __syncthreads();
    if constexpr (UP) {
        if (i < t * 8) {
            const int row = i & 7, col = i >> 3;
            const int off = 4 * row + (col >> 1);
            float gu = 0.f, up = 0.f;
            #pragma unroll
            for (int j = 0; j < NW; ++j) {
                const float2 d0 = reinterpret_cast<float2*>(&red[j][off])[0];
                const float2 d1 = reinterpret_cast<float2*>(&red[j][off])[1];
                gu += (col & 1) ? d0.y : d0.x;
                up += (col & 1) ? d1.y : d1.x;
            }
            y[col * 512 + tile * 8 + row] = __float2bfloat16_rn((gu / (1.f + __expf(-gu))) * up);
        }
    } else {
        for (int idx = i; idx < t * 16; idx += 32 * NW) {
            const int row = idx & 15, col = idx >> 4;
            const int off = (row & 7) * 4 + (col >> 1);
            float acc = 0.f;
            #pragma unroll
            for (int j = 0; j < NW; ++j)
                acc += reinterpret_cast<float*>(&red[j][off])[2 * (row >> 3) + (col & 1)];
            y[col * 2048 + tile * 16 + row] = __float2bfloat16_rn(acc);
        }
    }
    __syncthreads();
    pdl_trigger();
}
}
extern "C" int shared_mlp(cudaStream_t stream,int t,int nw1,int nw2,int stage,
              const unsigned* x,const uint4* w1,const uint4* w2,bf* mid,bf* out){
    if(t<1||t>8||stage<0||stage>2)return -1;
    if(stage!=2){
        #define UP(W) pdl_launch(64, 32*W, 0, stream, project<true,W>, x, w1, mid, t)
        switch(nw1){case 4:UP(4);break;case 8:UP(8);break;case 16:UP(16);break;case 32:UP(32);break;default:return -2;}
        #undef UP
    }
    if(stage!=1){
        #define DN(W) pdl_launch(128, 32*W, 0, stream, project<false,W>, reinterpret_cast<const unsigned*>(mid), w2, out, t)
        switch(nw2){case 4:DN(4);break;case 8:DN(8);break;case 16:DN(16);break;default:return -3;}
        #undef DN
    }
    return cudaPeekAtLastError();
}
extern "C" int shared_mlp_w8(cudaStream_t stream, int t, int nw1, int nw2, int stage,
                             const bf* x, const uint4* w1, const float2* s1,
                             const uint4* w2, const float2* s2, bf* mid, bf* out) {
    if (t < 1 || t > 8 || stage < 0 || stage > 2) return -1;
    if (stage != 2) {
        #define W8UP(W) pdl_launch(64, 32 * W, 0, stream, w8_project<true, W>, x, w1, s1, mid, t)
        switch (nw1) {
            case 4: W8UP(4); break;
            case 8: W8UP(8); break;
            case 16: W8UP(16); break;
            case 32: W8UP(32); break;
            default: return -2;
        }
        #undef W8UP
    }
    if (stage != 1) {
        #define W8DN(W) pdl_launch(128, 32 * W, 0, stream, w8_project<false, W>, mid, w2, s2, out, t)
        switch (nw2) {
            case 2: W8DN(2); break;
            case 4: W8DN(4); break;
            case 8: W8DN(8); break;
            default: return -3;
        }
        #undef W8DN
    }
    return cudaPeekAtLastError();
}
