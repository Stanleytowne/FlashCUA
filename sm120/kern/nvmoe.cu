// Single-request NVFP4 routed expert step on SM120. See also the B300 reference
// b_nv in q4/kern/mk.cu. Same 16-value scales and expert coefficients.
// The checkpoint and the prefill backend have separate layouts.
#include "fp4.cuh"
#include "pdl.cuh"
using namespace fc;
namespace {
constexpr int E=256, H=2048, M=512, R=8;
struct alignas(16) BF8 { bf v[8]; };
struct alignas(16) F8 { float v[8]; };
template<bool FromBF>
__device__ __forceinline__ void quant8(const void *__restrict__ src, u32 *q, u8 *scale, float gs, int i) {
    float x[8];
    if constexpr (FromBF) {
        const BF8 a=static_cast<const BF8*>(src)[i];
        #pragma unroll
        for(int t=0;t<8;t++) x[t]=float(a.v[t]);
    } else {
        const F8 a=static_cast<const F8*>(src)[i];
        #pragma unroll
        for(int t=0;t<8;t++) x[t]=a.v[t];
    }
    float am=0.0f;
    #pragma unroll
    for(int t=0;t<8;t++) am=fmaxf(am,fabsf(x[t]));
    am=fmaxf(am,__shfl_xor_sync(~0u,am,1));
    const u8 code=e4(am*gs*(1.f/6.f));
    const float sc=e4val(code), inv=sc>0?gs/sc:0.f;
    if(!(i&1)) scale[i/2]=code;
    q[i]=cvt8(x[0]*inv,x[1]*inv,x[2]*inv,x[3]*inv,x[4]*inv,x[5]*inv,x[6]*inv,x[7]*inv);
}
template<bool FromBF>
__global__ void to_fp4(const void *__restrict__ src, u32 *q, u8 *scale, float gs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    pdl_wait();
    quant8<FromBF>(src, q, scale, gs, idx);
    __syncthreads();
    pdl_trigger();
}

// Each warp consumes a contiguous slice of a gate/up or down-projection tile.
// For small M, several warps within a CTA split K and sum their partial results.
template<bool First,int Split,int NW>
__global__ void mv(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                   const WTile *__restrict__ w, const float *__restrict__ alpha,
                   const int *__restrict__ ids, const float *__restrict__ prob,
                   float *__restrict__ out) {
    constexpr int KK = (First?H:M)/64, NT = (First?M*2:H)/16, I = KK/Split;
    static_assert(NW%Split==0 && KK%Split==0);
    const int lane=threadIdx.x&31, wp=threadIdx.x>>5, part=wp%Split;
    const int item=blockIdx.y, n=blockIdx.x*(NW/Split)+wp/Split;
    const int token=(First ? item/R : item), eid=ids[item];
    const int z=token*KK+part*I;
    const WTile *a=w+(eid*NT+n)*KK+part*I;
    float4 acc={0.f,0.f,0.f,0.f};
    #pragma unroll 8
    for(int p=0;p<I;p++) {
        const uint4 wt=a[p].w[lane];
        const uint2 act=load_b(x+8*(z+p),lane&3);
        mma(acc,wt,act,a[p].sf[sf_lane(lane)],xs[z+p]);
    }
    float lo=acc.x, hi=acc.z;
    if constexpr(Split>1) {
        __shared__ float2 partial[NW][8];
        if((lane&3)==0) partial[wp][lane>>2]=make_float2(lo,hi);
        __syncthreads();
        if(part!=0) return;
        #pragma unroll
        for(int i=1;i<Split;i++){
            float2 d=partial[wp+i][lane>>2];
            lo+=d.x; hi+=d.y;
        }
    }
    if((lane&3)==0) {
        if constexpr(First){
            float g=lo*alpha[eid], u=hi*alpha[eid];
            out[item*M+n*8+(lane>>2)] = (g/(1.0f+__expf(-g)))*u;
        }else{
            float m=alpha[eid]*prob[item];
            int off=item*H+n*16+(lane>>2);
            out[off]=lo*m;
            out[off+8]=hi*m;
        }
    }
}

__global__ void reduce(const float4 *__restrict__ x, bf2 *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, t=i/(H/4);
    x+=i+t*(R-1)*(H/4);
    float4 d=x[0];
    #pragma unroll
    for(int j=1;j<R;j++){
        float4 v=x[j*(H/4)];
        d.x+=v.x; d.y+=v.y; d.z+=v.z; d.w+=v.w;
    }
    out[2*i]=__floats2bfloat162_rn(d.x,d.y);
    out[2*i+1]=__floats2bfloat162_rn(d.z,d.w);
}

// Fused ungrouped gate/up projection + SiLU*mul + NVFP4 quantization.
// Two adjacent 8-channel tiles (16 consecutive M channels) share one exact NVFP4
// scale block in SMEM, eliminating FP32 mid and the to_fp4<false> launch.
// Also zeroes the compact [t, H] FP32 accumulation buffer for mv_down_reduce.
template<int Split, int NW>
__global__ __launch_bounds__(32 * NW, min_ctas_sm120(NW))
void mv_up_quant(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                 const WTile *__restrict__ w, const float *__restrict__ alpha,
                 const int *__restrict__ ids, float gs2,
                 u32 *__restrict__ q2, u8 *__restrict__ s2,
                 float *__restrict__ acc_buf, int t) {
    constexpr int KK = H / 64, NT = (M * 2) / 16, I = KK / Split, NW_M = NW / Split;
    static_assert(NW % Split == 0 && KK % Split == 0 && NW_M % 2 == 0);
    if (blockIdx.y < static_cast<unsigned>(t)) {
        const int n_f4 = (H / 4) / gridDim.x;
        if (threadIdx.x < static_cast<unsigned>(n_f4)) {
            reinterpret_cast<float4*>(acc_buf)[blockIdx.y * (H / 4) + blockIdx.x * n_f4 + threadIdx.x] =
                make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int part = wp % Split, m_idx = wp / Split;
    const int item = blockIdx.y, n = blockIdx.x * NW_M + m_idx;
    const int token = item / R;
    const uint64_t pol = l2_evict_first();
    const int sfl = sf_lane(lane);
    pdl_wait();
    const int eid = ids[item];
    const int z = token * KK + part * I;
    const WTile *a = w + (eid * NT + n) * KK + part * I;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    WFrag cur = load_wtile_ef(a, lane, sfl, pol);
    uint2 act_cur = load_b(x + 8 * z, lane & 3);
    u32 xs_cur = xs[z];
    #pragma unroll 4
    for (int p = 0; p < I; ++p) {
        WFrag nxt;
        uint2 act_nxt;
        u32 xs_nxt;
        if (p + 1 < I) {
            nxt = load_wtile_ef(a + p + 1, lane, sfl, pol);
            act_nxt = load_b(x + 8 * (z + p + 1), lane & 3);
            xs_nxt = xs[z + p + 1];
        }
        mma(acc, cur.w, act_cur, cur.sf, xs_cur);
        cur = nxt;
        act_cur = act_nxt;
        xs_cur = xs_nxt;
    }
    float lo = acc.x, hi = acc.z;
    if constexpr (Split > 1) {
        __shared__ float2 partial[NW][8];
        if ((lane & 3) == 0) partial[wp][lane >> 2] = make_float2(lo, hi);
        __syncthreads();
        if (part == 0 && (lane & 3) == 0) {
            #pragma unroll
            for (int k = 1; k < Split; ++k) {
                const float2 d = partial[wp + k][lane >> 2];
                lo += d.x;
                hi += d.y;
            }
        }
    }
    __shared__ float sval[NW_M][8];
    if (part == 0 && (lane & 3) == 0) {
        const float al = alpha[eid];
        const float g = lo * al, u = hi * al;
        sval[m_idx][lane >> 2] = (g / (1.0f + __expf(-g))) * u;
    }
    __syncthreads();
    if (wp == 0) {
        const bool active = lane < NW_M;
        float v[8];
        float am = 0.f;
        if (active) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = sval[lane][k];
                am = fmaxf(am, fabsf(v[k]));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
        if (active) {
            const u8 code = e4(am * gs2 * (1.f / 6.f));
            const float sc = e4val(code);
            const float inv = sc > 0.f ? gs2 / sc : 0.f;
            const int pair = lane >> 1, half = lane & 1;
            const int g = blockIdx.x * (NW_M / 2) + pair;
            if (!half) s2[item * (M / 16) + g] = code;
            q2[item * (M / 8) + 2 * g + half] =
                cvt8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                     v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
        }
        __syncwarp();
        pdl_trigger();
    }
}

// Fused ungrouped down-projection + relaxed FP32 reduction into [t, H] L2 buffer.
template<int SplitZ, int NW>
__global__ __launch_bounds__(32 * NW, min_ctas_sm120(NW))
void mv_down_reduce(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                    const WTile *__restrict__ w, const float *__restrict__ alpha,
                    const int *__restrict__ ids, const float *__restrict__ prob,
                    float *__restrict__ acc_buf) {
    constexpr int KK = M / 64, NT = H / 16, I = KK / SplitZ;
    static_assert(KK % SplitZ == 0);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int item = blockIdx.y, n = blockIdx.x * NW + wp;
    const int k0 = blockIdx.z * I;
    const int eid = ids[item];
    const int z = item * KK + k0;
    const WTile *a = w + (eid * NT + n) * KK + k0;
    const uint64_t pol = l2_evict_first();
    const int sfl = sf_lane(lane);
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    WFrag cur = load_wtile_ef(a, lane, sfl, pol);
    uint2 act_cur = load_b(x + 8 * z, lane & 3);
    u32 xs_cur = xs[z];
    #pragma unroll
    for (int p = 0; p < I; ++p) {
        WFrag nxt;
        uint2 act_nxt;
        u32 xs_nxt;
        if (p + 1 < I) {
            nxt = load_wtile_ef(a + p + 1, lane, sfl, pol);
            act_nxt = load_b(x + 8 * (z + p + 1), lane & 3);
            xs_nxt = xs[z + p + 1];
        }
        mma(acc, cur.w, act_cur, cur.sf, xs_cur);
        cur = nxt;
        act_cur = act_nxt;
        xs_cur = xs_nxt;
    }
    if ((lane & 3) == 0) {
        const float m = alpha[eid] * prob[item];
        const int off = (item / R) * H + n * 16 + (lane >> 2);
        red_add_f32(acc_buf + off, acc.x * m);
        red_add_f32(acc_buf + off + 8, acc.z * m);
    }
}

__global__ void f32_to_bf16(const float4 *__restrict__ src, bf2 *__restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    pdl_wait();
    const float4 d = src[i];
    out[2 * i] = __floats2bfloat162_rn(d.x, d.y);
    out[2 * i + 1] = __floats2bfloat162_rn(d.z, d.w);
    __syncthreads();
    pdl_trigger();
}
} // namespace

extern "C" int pack(cudaStream_t stream,const u32 *w,const u32 *s,WTile *p,int up,int e){
    if(up) pack_kernel<true><<<e*(2*M/16)*(H/64)/4,128,0,stream>>>(w,s,p,2*M,H);
    else pack_kernel<false><<<e*(H/16)*(M/64)/4,128,0,stream>>>(w,s,p,H,M);
    return cudaGetLastError();
}

extern "C" int run(cudaStream_t stream,int t,int mode,int stage,float gs1,float gs2,
                   const bf *x,const int *ids,const float *pr,const WTile *w13,const WTile *w2,
                   const float *a13,const float *a2,u32 *q1,u8 *s1,u32 *q2,u8 *s2,float *mid,float *tmp,bf2 *out) {
    if(t<1||t>8) return -1;
    if(stage!=6 && (!stage || stage==1))
        pdl_launch(t*(H/8)/64, 64, 0, stream, to_fp4<true>, x, q1, s1, gs1);
    // Stage 6 provides the exact same q/s buffers in the routing launch.
    if(stage==6)stage=0;
    if(mode & 512) {
        if(!stage || stage==2){
            #define FUP(S,N) pdl_launch(dim3((M/8)/(N/S),t*R), 32*N, 0, stream, mv_up_quant<S,N>, q1, (u32*)s1, w13, a13, ids, gs2, q2, s2, tmp, t)
            switch(mode&15){
                case 1: FUP(1,2); break;
                case 2: FUP(1,4); break;
                case 3: FUP(2,4); break;
                case 4: FUP(4,8); break;
                case 5: FUP(2,8); break;
                default: if(t<=2) { FUP(4,8); } else { FUP(1,2); }
            }
            #undef FUP
        }
        if(stage==4) cudaMemsetAsync(tmp, 0, size_t(t) * H * sizeof(float), stream);
        if(!stage || stage==4){
            #define FDN(SZ,N) pdl_launch(dim3((H/16)/N,t*R,SZ), 32*N, 0, stream, mv_down_reduce<SZ,N>, q2, (u32*)s2, w2, a2, ids, pr, tmp)
            switch((mode>>4)&15){
                case 1: FDN(1,1); break;
                case 2: FDN(1,2); break;
                case 3: FDN(1,4); break;
                case 4: FDN(2,2); break;
                case 5: FDN(2,4); break;
                case 6: FDN(4,4); break;
                default: if(t<=2) { FDN(1,2); } else { FDN(1,4); }
            }
            #undef FDN
        }
        if(!stage || stage==5)
            pdl_launch(t*(H/4)/64, 64, 0, stream, f32_to_bf16, (const float4*)tmp, out);
        return cudaGetLastError();
    }
    if(!stage || stage==2){
        #define UP(S,N) mv<true,S,N><<<dim3((M/8)*S/N,t*R),32*N,0,stream>>>(q1,(u32*)s1,w13,a13,ids,pr,mid)
        switch(mode&15){
            case 1: UP(1,1); break;
            case 2: UP(1,2); break;
            case 3: UP(1,4); break;
            case 4: UP(2,2); break;
            case 5: UP(2,4); break;
            case 6: UP(4,4); break;
            case 7: UP(8,8); break;
            case 8: UP(4,8); break;
            default: if(t<=2) { UP(4,4); } else { UP(1,2); }
        }
        #undef UP
    }
    if(!stage || stage==3)
        to_fp4<false><<<t*R,64,0,stream>>>(mid,q2,s2,gs2);
    if(!stage || stage==4){
        #define DN(S,N) mv<false,S,N><<<dim3((H/16)*S/N,t*R),32*N,0,stream>>>(q2,(u32*)s2,w2,a2,ids,pr,tmp)
        switch((mode>>4)&15){
            case 1: DN(1,1); break;
            case 2: DN(1,2); break;
            case 3: DN(1,4); break;
            case 4: DN(2,2); break;
            case 5: DN(2,4); break;
            case 6: DN(4,4); break;
            default: if(t<=2) { DN(1,2); } else { DN(1,4); }
        }
        #undef DN
    }
    if(!stage || stage==5)
        reduce<<<t*(H/4)/64,64,0,stream>>>((const float4*)tmp,out);
    return cudaGetLastError();
}

#include "nvgroup.cuh"
#include "route_fp4.cuh"
#include "shared.cu"
#include "joint.cuh"
