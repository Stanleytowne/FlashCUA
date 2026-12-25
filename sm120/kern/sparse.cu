// Warp-level sparse GQA for the TP=1 Qwen4
// BF16 geometry. A query owns eight heads, and selects complete groups of
// four K/V rows plus a causal tail. No modifications to the indexer.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "pdl.cuh"

namespace {
using bf=__nv_bfloat16;
using u=uint32_t;
#define DF __device__ __forceinline__
DF float4 dot(uint4 a,uint2 b,float4 z){
    asm volatile(
     "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
     : "+f"(z.x),"+f"(z.y),"+f"(z.z),"+f"(z.w)
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
    return z;
}
DF u pair(float x,float y){
    auto p=__floats2bfloat162_rn(x,y);
    return *reinterpret_cast<u*>(&p);
}
DF uint4 transpose(u a,u b,u c,u d) {
    return {__byte_perm(a,b,0x5410),__byte_perm(a,b,0x7632),
            __byte_perm(c,d,0x5410),__byte_perm(c,d,0x7632)};
}
DF u change_lane(u z,int row,int head){
    int i=4*row+head/2;
    u lo=__shfl_sync(~0u,z,i),hi=__shfl_sync(~0u,z,i+16);
    return __byte_perm(lo,hi,(head&1)?0x7632:0x5410);
}
template<bool MAX>
DF float across(float a){
    #pragma unroll
    for(int sh=4;sh<32;sh*=2) {
        float c=__shfl_xor_sync(~0u,a,sh);
        a=MAX?fmaxf(a,c):a+c;
    }
    return a;
}
// x/y represent heads 2*lane%8 and 2*lane%8+1. K fragments may permute
// channels within each 32-element chunk since Q uses the same permutation.
DF void accumulate(float4& z, uint4 a, uint4 b, uint4 q){
    z=dot({a.x,b.x,a.y,b.y},{q.x,q.y},z);
    z=dot({a.z,b.z,a.w,b.w},{q.z,q.w},z);
}
DF int64_t address(int blk,int count,int end,const int* ids,const int* table,
               int pages,int nblocks,int page_size,int vstride,int pstride,int &valid){
    int idx=blk<count?ids[blk]:(blk==count && (end&3)?(end/4):-1);
    int ngrp=page_size/4;
    int page=idx>=0?idx/ngrp:-1;
    int phy=(page>=0 && page<pages)?table[page]:-1;
    valid=(phy>=0 && phy<nblocks)?(blk<count?4:end&3):0;
    return valid ? static_cast<int64_t>(phy)*pstride+(idx%ngrp)*4*vstride : 0;
}
DF bf gated(float val,bf g) {
    return __float2bfloat16_rn(float(__float2bfloat16_rn(val))/(1.f+__expf(-float(g))));
}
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
struct alignas(8) BF4 { bf v[4]; };
} // namespace

namespace {
template <int WARPS, int PAGE>
__global__ void sparse_gqa(const bf *__restrict__ q,const bf *__restrict__ k,
                           const bf *__restrict__ v,const int *__restrict__ ids,
                           const int *__restrict__ table,const int *__restrict__ req,
                           const int64_t *__restrict__ positions,const bf *__restrict__ gate,
                           bf* out,int rows,int pages,int blocks,int page_size,
                           int qstride,int ostride,int istride,int vstride,int hstride,int pstride){
    // The target runner interleaves K/V heads. Only specialize the
    // addressing. Padded page strides still need 64 bits.
    if constexpr(PAGE){page_size=PAGE; vstride=1024; hstride=512;}
    int g=blockIdx.x*WARPS+threadIdx.x/32;
    if(g>=2*rows)return;
    int row=g/2,kv=g%2,lane=threadIdx.x%32,h=lane/4,r=lane%4;
    int length=req[row]==0?max(0,int(positions[row])+1):0;
    int count=min(512,length/4);
    int total=count+((length&3)>0);
    q+=row*qstride+kv*8*256;
    k+=kv*hstride;
    v+=kv*hstride;
    ids+=row*istride;
    gate+=g*8*256;
    out+=row*ostride+kv*8*256;
    uint4 queries[8];
    #pragma unroll
    for(int j=0;j<8;j++)queries[j]=*reinterpret_cast<const uint4*>(q+h*256+j*32+r*8);
    float4 y[16]={};
    float2 peak={-1.e30f,-1.e30f},den={};
    constexpr float scale=1.4426950408889634f/16.f;
    #pragma unroll 1
    for(int blk=0;blk<total;blk+=4) {
        int valid;
        int64_t off=address(blk+h%4,count,length,ids,table,pages,blocks,page_size,vstride,pstride,valid);
        int64_t voff=__shfl_sync(~0u,off,4*r);
        const bf* kp=k+off+(h/4)*vstride+r*8;
        const bf* vp=v+voff+h*8;
        float4 score={};
        #pragma unroll
        for(int j=0;j<8;j++){
            uint4 a=*reinterpret_cast<const uint4*>(kp+j*32);
            uint4 b=*reinterpret_cast<const uint4*>(kp+j*32+2*vstride);
            accumulate(score,a,b,queries[j]);
        }
        bool ok0=(h/4)<valid,ok1=(2+h/4)<valid;
        score.x=ok0?score.x*scale:-1.e30f;
        score.y=ok0?score.y*scale:-1.e30f;
        score.z=ok1?score.z*scale:-1.e30f;
        score.w=ok1?score.w*scale:-1.e30f;
        float px=fmaxf(peak.x,across<true>(fmaxf(score.x,score.z)));
        float py=fmaxf(peak.y,across<true>(fmaxf(score.y,score.w)));
        float ax=exp2f(peak.x-px),ay=exp2f(peak.y-py);
        peak={px,py};
        float4 p={ok0?exp2f(score.x-px):0.f,ok0?exp2f(score.y-py):0.f,
                  ok1?exp2f(score.z-px):0.f,ok1?exp2f(score.w-py):0.f};
        den.x=fmaf(den.x,ax,across<false>(p.x+p.z));
        den.y=fmaf(den.y,ay,across<false>(p.y+p.w));
        uint2 b={change_lane(pair(p.x,p.y),r,h),change_lane(pair(p.z,p.w),r,h)};
        // All threads visit the four V rows of one selected group. Assemble
        // the two 16-bit operands for each pair of output dimensions in registers.
        int take=__shfl_sync(~0u,valid,4*r);
        #pragma unroll
        for(int j=0;j<4;j++){
            uint4 a0=*reinterpret_cast<const uint4*>(vp+j*64);
            uint4 a1=*reinterpret_cast<const uint4*>(vp+j*64+vstride);
            uint4 a2=*reinterpret_cast<const uint4*>(vp+j*64+2*vstride);
            uint4 a3=*reinterpret_cast<const uint4*>(vp+j*64+3*vstride);
            // A physical row outside the tail can contain uninitialized
            // values. Mask the whole row, since 0 * NaN is still NaN.
            if(!take)a0={};
            if(take<2)a1={};
            if(take<3)a2={};
            if(take<4)a3={};
            #define PAIR_DIM(N,F) { int a=4*j+N;float4 z=y[a];z={z.x*ax,z.y*ay,z.z*ax,z.w*ay}; \
               y[a]=dot(transpose(a0.F,a1.F,a2.F,a3.F),b,z); }
            PAIR_DIM(0,x)
            PAIR_DIM(1,y)
            PAIR_DIM(2,z)
            PAIR_DIM(3,w)
            #undef PAIR_DIM
        }
    }
    float ix=den.x>0.f?1.f/den.x:0.f,iy=den.y>0.f?1.f/den.y:0.f;
    #pragma unroll
    for(int j=0;j<16;j++){
        int c=(j/4)*64+h*8+(j%4)*2+2*r*256;
        out[c]=gated(y[j].x*ix,gate[c]);
        out[c+1]=gated(y[j].z*ix,gate[c+1]);
        out[c+256]=gated(y[j].y*iy,gate[c+256]);
        out[c+257]=gated(y[j].w*iy,gate[c+257]);
    }
}
} // namespace
extern "C" int sparse_gqa_warp(cudaStream_t stream,int rows,int pages,int blocks,int page_size,int warps,
                                const bf* q,const bf* k,const bf* v,const int* ids,const int* table,const int* req,
                                const int64_t* pos,const bf* gate,bf* out,int qstride,int ostride,int istride,
                                int vstride,int hstride,int pstride) {
    if(rows<1||pages<1||blocks<1||page_size<4||page_size%4)return -1;
    #define SP(W,F) sparse_gqa<W,F><<<(rows*2+W-1)/W,32*W,0,stream>>>(q,k,v,ids,table,req,pos,gate,out,rows,pages,blocks,page_size,qstride,ostride,istride,vstride,hstride,pstride)
    switch(warps){
        case 1:SP(1,0);break;
        case 2:SP(2,0);break;
        case 4:SP(4,0);break;
        case 11:
            if(vstride!=1024||hstride!=512)return -3;
            switch(page_size){
                case 1088:SP(1,1088);break;
                case 1600:SP(1,1600);break;
                case 1664:SP(1,1664);break;
                default:return -3;
            }
            break;
        default:return -2;
    }
    #undef SP
    return cudaGetLastError();
}

namespace {

// SM120 Split-KV Decode GQA (1 <= rows <= 8, 16 Q heads, 2 KV heads, D=256, compress_ratio=4).
// Grid: (2 * rows, splits), Block: 32 * WARPS threads.
// Each warp accumulates its assigned 4-block (16-token) KV chunks in registers using
// m16n8k16 BF16 MMA + uint4 L2::evict_first loads, then reduces across WARPS in SMEM
// before writing coalesced FP32 partials + LSE.
template <int WARPS, int PAGE>
__global__ __launch_bounds__(32 * WARPS, 2)
void sparse_gqa_decode_split(
    const bf* __restrict__ q,
    const bf* __restrict__ k,
    const bf* __restrict__ v,
    const int* __restrict__ ids,
    const int* __restrict__ table,
    const int* __restrict__ req,
    const int64_t* __restrict__ positions,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int rows, int num_reqs, int pages, int blocks, int page_size, int splits,
    int qstride, int istride, int tstride, int vstride, int hstride, int pstride) {
    if constexpr (PAGE) { page_size = PAGE; vstride = 1024; hstride = 512; }
    const int g = blockIdx.x;
    const int split_id = blockIdx.y;
    const int row = g >> 1;
    const int kv = g & 1;

    const int rid = req[row];
    const bool valid_req = (rid >= 0 && rid < num_reqs);
    const int length = valid_req ? max(0, int(positions[row]) + 1) : 0;
    const int count = min(512, length >> 2);
    const int total = count + ((length & 3) > 0);
    const int total_chunks = (total + 3) >> 2;
    const int start_chunk = (split_id * total_chunks) / splits;
    const int end_chunk = ((split_id + 1) * total_chunks) / splits;

    if (start_chunk >= end_chunk) {
        if (threadIdx.x < 8) {
            partial_lse[(int64_t(split_id) * rows + row) * 16 + kv * 8 + threadIdx.x] = -1.e30f;
        }
        pdl_trigger();
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = lane >> 2;
    const int r = lane & 3;

    const int* rtable = table + int64_t(rid) * tstride;
    q += int64_t(row) * qstride + kv * 8 * 256;
    k += kv * hstride;
    v += kv * hstride;
    ids += int64_t(row) * istride;

    uint4 queries[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        queries[j] = *reinterpret_cast<const uint4*>(q + h * 256 + j * 32 + r * 8);
    }

    const uint64_t pol = l2_evict_first();
    float4 y[16] = {};
    float2 peak = {-1.e30f, -1.e30f}, den = {0.f, 0.f};
    constexpr float scale = 1.4426950408889634f / 16.f;

    #pragma unroll 1
    for (int chunk = start_chunk + warp; chunk < end_chunk; chunk += WARPS) {
        const int blk = chunk << 2;
        int valid;
        int64_t off = address(blk + (h & 3), count, length, ids, rtable, pages, blocks,
                              page_size, vstride, pstride, valid);
        int64_t voff = __shfl_sync(~0u, off, 4 * r);
        const bf* kp = k + off + (h >> 2) * vstride + r * 8;
        const bf* vp = v + voff + h * 8;

        float4 score = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 a = ld_v4_ef(kp + j * 32, pol);
            uint4 b = ld_v4_ef(kp + j * 32 + 2 * vstride, pol);
            accumulate(score, a, b, queries[j]);
        }

        const bool ok0 = (h >> 2) < valid;
        const bool ok1 = (2 + (h >> 2)) < valid;
        score.x = ok0 ? score.x * scale : -1.e30f;
        score.y = ok0 ? score.y * scale : -1.e30f;
        score.z = ok1 ? score.z * scale : -1.e30f;
        score.w = ok1 ? score.w * scale : -1.e30f;

        const float px = fmaxf(peak.x, across<true>(fmaxf(score.x, score.z)));
        const float py = fmaxf(peak.y, across<true>(fmaxf(score.y, score.w)));
        const float ax = exp2f(peak.x - px);
        const float ay = exp2f(peak.y - py);
        peak = {px, py};

        const float4 p = {
            ok0 ? exp2f(score.x - px) : 0.f,
            ok0 ? exp2f(score.y - py) : 0.f,
            ok1 ? exp2f(score.z - px) : 0.f,
            ok1 ? exp2f(score.w - py) : 0.f,
        };
        den.x = fmaf(den.x, ax, across<false>(p.x + p.z));
        den.y = fmaf(den.y, ay, across<false>(p.y + p.w));

        const uint2 b = {change_lane(pair(p.x, p.y), r, h),
                         change_lane(pair(p.z, p.w), r, h)};
        const int take = __shfl_sync(~0u, valid, 4 * r);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 a0 = ld_v4_ef(vp + j * 64, pol);
            uint4 a1 = ld_v4_ef(vp + j * 64 + vstride, pol);
            uint4 a2 = ld_v4_ef(vp + j * 64 + 2 * vstride, pol);
            uint4 a3 = ld_v4_ef(vp + j * 64 + 3 * vstride, pol);
            if (!take) a0 = {};
            if (take < 2) a1 = {};
            if (take < 3) a2 = {};
            if (take < 4) a3 = {};
            #define PAIR_DIM_D(N, F) { \
                int a = 4 * j + N; \
                float4 z = y[a]; \
                z = {z.x * ax, z.y * ay, z.z * ax, z.w * ay}; \
                y[a] = dot(transpose(a0.F, a1.F, a2.F, a3.F), b, z); \
            }
            PAIR_DIM_D(0, x)
            PAIR_DIM_D(1, y)
            PAIR_DIM_D(2, z)
            PAIR_DIM_D(3, w)
            #undef PAIR_DIM_D
        }
    }

    // Trigger dependent merge kernel early so it launches and prefetches gate while
    // this CTA completes its SMEM reduction and coalesced partial_out stores.
    pdl_trigger();

    // Intra-CTA reduction across WARPS in SMEM (padded by 4 floats to avoid bank conflicts).
    __shared__ float sm_y[WARPS][8][260];
    __shared__ float sm_peak[WARPS][8];
    __shared__ float sm_den[WARPS][8];
    __shared__ float sm_alpha[WARPS][8];
    __shared__ float sm_inv_d[8];

    if (h == 0) {
        sm_peak[warp][2 * r]     = (den.x > 0.f) ? peak.x : -1.e30f;
        sm_den[warp][2 * r]      = den.x;
        sm_peak[warp][2 * r + 1] = (den.y > 0.f) ? peak.y : -1.e30f;
        sm_den[warp][2 * r + 1]  = den.y;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c = (j / 4) * 64 + h * 8 + (j % 4) * 2;
        *reinterpret_cast<float2*>(&sm_y[warp][2 * r][c])     = make_float2(y[j].x, y[j].z);
        *reinterpret_cast<float2*>(&sm_y[warp][2 * r + 1][c]) = make_float2(y[j].y, y[j].w);
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 8) {
        const int qh = tid;
        float mp = -1.e30f;
        #pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) {
            if (sm_den[ww][qh] > 0.f) mp = fmaxf(mp, sm_peak[ww][qh]);
        }
        float tot_d = 0.f;
        #pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) {
            const float a = (sm_den[ww][qh] > 0.f) ? exp2f(sm_peak[ww][qh] - mp) : 0.f;
            sm_alpha[ww][qh] = a;
            tot_d = fmaf(sm_den[ww][qh], a, tot_d);
        }
        sm_inv_d[qh] = (tot_d > 0.f) ? (1.f / tot_d) : 0.f;
        partial_lse[(int64_t(split_id) * rows + row) * 16 + kv * 8 + qh] =
            (tot_d > 0.f) ? (mp + log2f(tot_d)) : -1.e30f;
    }
    __syncthreads();

    float* pout_base = partial_out + ((int64_t(split_id) * rows + row) * 16 + kv * 8) * 256;
    #pragma unroll
    for (int idx4 = tid; idx4 < 512; idx4 += 32 * WARPS) {
        const int qh = idx4 >> 6;
        const int d4 = (idx4 & 63) << 2;
        const float inv_d = sm_inv_d[qh];
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        if (inv_d > 0.f) {
            #pragma unroll
            for (int ww = 0; ww < WARPS; ++ww) {
                const float a = sm_alpha[ww][qh];
                if (a > 0.f) {
                    const float4 v4 = *reinterpret_cast<const float4*>(&sm_y[ww][qh][d4]);
                    acc.x = fmaf(a, v4.x, acc.x);
                    acc.y = fmaf(a, v4.y, acc.y);
                    acc.z = fmaf(a, v4.z, acc.z);
                    acc.w = fmaf(a, v4.w, acc.w);
                }
            }
            acc.x *= inv_d;
            acc.y *= inv_d;
            acc.z *= inv_d;
            acc.w *= inv_d;
        }
        *reinterpret_cast<float4*>(pout_base + qh * 256 + d4) = acc;
    }
}

// Fast fused LSE merge + BF16 rounding + sigmoid output gate.
// Grid: (rows * 16), Block: 64 threads (1 float4 = 4 dims per thread, 256 dims/CTA).
template <int SPLITS>
__global__ __launch_bounds__(64, 8)
void sparse_gqa_decode_merge(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const bf* __restrict__ gate,
    bf* __restrict__ out,
    int rows,
    int ostride) {
    const int row = blockIdx.x >> 4;
    const int qh = blockIdx.x & 15;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_w[SPLITS];
    __shared__ float sm_red[2];

    // Prefetch read-only gate before waiting on split-KV partials via PDL.
    const BF4 gp = *reinterpret_cast<const BF4*>(gate + (int64_t(row) * 16 + qh) * 256 + tid * 4);
    pdl_wait();

    const float lse = (tid < SPLITS)
        ? partial_lse[(int64_t(tid) * rows + row) * 16 + qh]
        : -1.e30f;

    float mx = lse;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, sh));
    if (lane == 0) sm_red[warp] = mx;
    __syncthreads();
    mx = fmaxf(sm_red[0], sm_red[1]);

    const float w = (tid < SPLITS && mx > -1.e29f && lse > -1.e29f) ? exp2f(lse - mx) : 0.f;
    float sum = w;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor_sync(~0u, sum, sh);
    if (lane == 0) sm_red[warp] = sum;
    __syncthreads();
    const float tot = sm_red[0] + sm_red[1];
    if (tid < SPLITS) sm_w[tid] = (tot > 0.f) ? (w / tot) : 0.f;
    __syncthreads();

    float4 acc = {0.f, 0.f, 0.f, 0.f};
    const int64_t base_off = (int64_t(row) * 16 + qh) * 256 + tid * 4;
    const int64_t split_stride = int64_t(rows) * 16 * 256;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float ws = sm_w[s];
        if (ws > 0.f) {
            const float4 v = *reinterpret_cast<const float4*>(partial_out + int64_t(s) * split_stride + base_off);
            acc.x = fmaf(ws, v.x, acc.x);
            acc.y = fmaf(ws, v.y, acc.y);
            acc.z = fmaf(ws, v.z, acc.z);
            acc.w = fmaf(ws, v.w, acc.w);
        }
    }

    BF4 op;
    op.v[0] = gated(acc.x, gp.v[0]);
    op.v[1] = gated(acc.y, gp.v[1]);
    op.v[2] = gated(acc.z, gp.v[2]);
    op.v[3] = gated(acc.w, gp.v[3]);
    *reinterpret_cast<BF4*>(out + int64_t(row) * ostride + qh * 256 + tid * 4) = op;
    pdl_trigger();
}

template <int WARPS>
int launch_decode_split(
    cudaStream_t stream, int rows, int num_reqs, int pages, int blocks, int page_size, int splits,
    const bf* q, const bf* k, const bf* v, const int* ids, const int* table, const int* req,
    const int64_t* pos, float* partial_out, float* partial_lse,
    int qstride, int istride, int tstride, int vstride, int hstride, int pstride, int static_page) {
    const dim3 grid(rows * 2, splits);
    const dim3 block(32 * WARPS);
    #define SP_DEC(P) sparse_gqa_decode_split<WARPS, P><<<grid, block, 0, stream>>>( \
        q, k, v, ids, table, req, pos, partial_out, partial_lse, \
        rows, num_reqs, pages, blocks, page_size, splits, \
        qstride, istride, tstride, vstride, hstride, pstride)
    if (static_page && vstride == 1024 && hstride == 512) {
        switch (static_page) {
            case 1088: SP_DEC(1088); return 0;
            case 1600: SP_DEC(1600); return 0;
            case 1664: SP_DEC(1664); return 0;
            default: break;
        }
    }
    SP_DEC(0);
    #undef SP_DEC
    return 0;
}

} // namespace

extern "C" int sparse_gqa_decode(
    cudaStream_t stream,
    int rows, int num_reqs, int pages, int blocks, int page_size, int splits, int warps,
    const bf* q, const bf* k, const bf* v, const int* ids, const int* table, const int* req,
    const int64_t* pos, const bf* gate, bf* out,
    float* partial_out, float* partial_lse,
    int qstride, int ostride, int istride, int tstride, int vstride, int hstride, int pstride,
    int static_page) {
    if (rows < 1 || rows > 8 || num_reqs < 1 || pages < 1 || blocks < 1 ||
        page_size < 4 || (page_size % 4) != 0) {
        return -1;
    }
    int rc = 0;
    switch (warps) {
        case 2:
            rc = launch_decode_split<2>(
                stream, rows, num_reqs, pages, blocks, page_size, splits,
                q, k, v, ids, table, req, pos, partial_out, partial_lse,
                qstride, istride, tstride, vstride, hstride, pstride, static_page);
            break;
        case 4:
            rc = launch_decode_split<4>(
                stream, rows, num_reqs, pages, blocks, page_size, splits,
                q, k, v, ids, table, req, pos, partial_out, partial_lse,
                qstride, istride, tstride, vstride, hstride, pstride, static_page);
            break;
        default:
            return -2;
    }
    if (rc) return rc;

    cudaError_t err = cudaSuccess;
    switch (splits) {
        case 16:
            err = pdl_launch(dim3(rows * 16), dim3(64), 0, stream,
                sparse_gqa_decode_merge<16>,
                partial_out, partial_lse, gate, out, rows, ostride);
            break;
        case 32:
            err = pdl_launch(dim3(rows * 16), dim3(64), 0, stream,
                sparse_gqa_decode_merge<32>,
                partial_out, partial_lse, gate, out, rows, ostride);
            break;
        case 64:
            err = pdl_launch(dim3(rows * 16), dim3(64), 0, stream,
                sparse_gqa_decode_merge<64>,
                partial_out, partial_lse, gate, out, rows, ostride);
            break;
        default:
            return -3;
    }
    return static_cast<int>(err != cudaSuccess ? err : cudaGetLastError());
}
