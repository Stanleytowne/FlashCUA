// One WTile read per *distinct* expert, shared by all matching tokens.
// A job packs the input/output routing slots in the eight bytes of rows.
// Each slot has a unique owner, since the router selects distinct experts
// within a token. Absent slots use 0xff. There is no CPU readback of the count.
struct alignas(16) Job { int eid, padding; unsigned long long rows; };
namespace {

__global__ void schedule(const int *ids, Job *jobs, int t){
    __shared__ int leader[E];
    __shared__ unsigned long long rows[E];
    int i=threadIdx.x;
    leader[i]=R*8;
    rows[i]=~0ull;
    __syncthreads();
    int e=i<t*R?ids[i]:0;
    if(i<t*R){
        atomicMin(leader+e,i);
        reinterpret_cast<uint8_t*>(rows+e)[i/R]=static_cast<uint8_t>(i);
    }
    __syncthreads();
    if(i<t*R)jobs[i]=Job{i==leader[e]?e:-1,0,rows[e]};
}
__device__ __forceinline__ int slot(Job j,int tok){
    return int(j.rows>>(8*tok))&255;
}
template<bool First, int NW>
__global__ void grouped_mv(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                   const WTile *__restrict__ w, const float *__restrict__ alpha,
                   const Job *__restrict__ jobs, const float *__restrict__ prob,
                   float *__restrict__ out, int t) {
    constexpr int KK=(First?H:M)/64, NT=(First?M*2:H)/16;
    const Job job=jobs[blockIdx.y];
    const int eid=job.eid;
    if(eid<0)return;
    const int lane=threadIdx.x&31, wp=threadIdx.x>>5;
    const int n=blockIdx.x*NW+wp;
    int tok=lane>>2;
    int item=First ? (tok<t?tok:0) : slot(job,tok);
    if(item==255)item=0;
    const int z=item*KK;
    const WTile* a=w+(eid*NT+n)*KK;
    float4 acc={};
    #pragma unroll 8
    for(int p=0;p<KK;p++){
        uint4 wt=a[p].w[lane];
        uint2 act=load_b(x+8*(z+p),lane&3);
        mma(acc,wt,act,a[p].sf[sf_lane(lane)],xs[z+p]);
    }
    #pragma unroll
    for(int col=0;col<2;col++){
        int dest=slot(job,2*(lane&3)+col);
        if(dest!=255){
            float lo=col?acc.y:acc.x, hi=col?acc.w:acc.z;
            if constexpr(First){
                float g=lo*alpha[eid], u=hi*alpha[eid];
                out[dest*M+n*8+(lane>>2)] = (g/(1.0f+__expf(-g)))*u;
            }else{
                float m=alpha[eid]*prob[dest];
                int off=dest*H+n*16+(lane>>2);
                out[off]=lo*m;
                out[off+8]=hi*m;
            }
        }
    }
}

// Compact distinct active experts into contiguous jobs[0..U-1] in ascending
// expert-ID order via an 8-word bitmask + __popc, storing U in Job::padding
// and marking jobs[U..t*R-1].eid = -1 so dead CTAs exit on instruction 1.
__global__ __launch_bounds__(256, 1)
void schedule_compact(const int *__restrict__ ids, Job *__restrict__ jobs, int t) {
    __shared__ u32 mask[8];
    __shared__ unsigned long long rows[E];
    const int i = threadIdx.x;
    if (i < 8) mask[i] = 0u;
    rows[i] = ~0ull;
    __syncthreads();
    const int total = t * R;
    if (i < total) {
        const int e = ids[i];
        atomicOr(&mask[e >> 5], 1u << (e & 31));
        reinterpret_cast<uint8_t*>(rows + e)[i / R] = static_cast<uint8_t>(i);
    }
    __syncthreads();
    const u32 word = mask[i >> 5];
    const bool active = (word >> (i & 31)) & 1u;
    int pos = 0, n_unique = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const u32 m = mask[w];
        const int c = __popc(m);
        n_unique += c;
        if (w < (i >> 5)) pos += c;
        else if (w == (i >> 5)) pos += __popc(m & ((1u << (i & 31)) - 1u));
    }
    if (active) jobs[pos] = Job{i, n_unique, rows[i]};
    if (i >= n_unique && i < total) jobs[i] = Job{-1, n_unique, ~0ull};
}

// Compacted grouped UP projection with intra-CTA Split-K, 2-stage register
// prefetch, L2::evict_first, and fused SiLU*mul + NVFP4 quantization for up
// to 8 tokens sharing each unique expert weight load.
template<int Split, int NW>
__global__ __launch_bounds__(32 * NW, min_ctas_sm120(NW))
void grouped_mv_up_quant(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                         const WTile *__restrict__ w, const float *__restrict__ alpha,
                         const Job *__restrict__ jobs, float gs2,
                         u32 *__restrict__ q2, u8 *__restrict__ s2,
                         float *__restrict__ acc_buf, int t) {
    constexpr int KK = H / 64, NT = (M * 2) / 16, I = KK / Split, NW_M = NW / Split;
    static_assert(NW % Split == 0 && KK % Split == 0 && NW_M % 2 == 0);
    // Zero compact [t, H] FP32 output buffer before dead-job early exit.
    if (blockIdx.y < static_cast<unsigned>(t)) {
        const int n_f4 = (H / 4) / gridDim.x;
        if (threadIdx.x < static_cast<unsigned>(n_f4)) {
            reinterpret_cast<float4*>(acc_buf)[blockIdx.y * (H / 4) + blockIdx.x * n_f4 + threadIdx.x] =
                make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const Job job = jobs[blockIdx.y];
    const int eid = job.eid;
    if (eid < 0) return;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int part = wp % Split, m_idx = wp / Split;
    const int n = blockIdx.x * NW_M + m_idx;
    const int tok = lane >> 2;
    const int item = tok < t ? tok : 0;
    const int z = item * KK + part * I;
    const WTile *a = w + (eid * NT + n) * KK + part * I;
    const uint64_t pol = l2_evict_first();
    const int sfl = sf_lane(lane);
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
    if constexpr (Split > 1) {
        __shared__ float4 kpartial[NW][32];
        kpartial[wp][lane] = acc;
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int k = 1; k < Split; ++k) {
                const float4 d = kpartial[wp + k][lane];
                acc.x += d.x; acc.y += d.y; acc.z += d.z; acc.w += d.w;
            }
        }
    }
    __shared__ float sval[NW_M / 2][8][16];
    if (part == 0) {
        const float al = alpha[eid];
        const int pair = m_idx >> 1;
        const int c16 = ((m_idx & 1) << 3) + (lane >> 2);
        #pragma unroll
        for (int col = 0; col < 2; ++col) {
            const int dtok = 2 * (lane & 3) + col;
            if (slot(job, dtok) != 255) {
                const float g = (col ? acc.y : acc.x) * al;
                const float u = (col ? acc.w : acc.z) * al;
                sval[pair][dtok][c16] = (g / (1.0f + __expf(-g))) * u;
            }
        }
    }
    __syncthreads();
    if (wp == 0) {
        const bool active_lane = lane < (NW_M / 2) * 16;
        const int pair = lane >> 4;
        const int dtok = (lane >> 1) & 7;
        const int half = lane & 1;
        const int dest = active_lane ? slot(job, dtok) : 255;
        float x8[8];
        float am = 0.f;
        if (dest != 255) {
            const float *src = &sval[pair][dtok][half * 8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x8[k] = src[k];
                am = fmaxf(am, fabsf(x8[k]));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
        if (dest != 255) {
            const u8 code = e4(am * gs2 * (1.f / 6.f));
            const float sc = e4val(code);
            const float inv = sc > 0.f ? gs2 / sc : 0.f;
            const int g = blockIdx.x * (NW_M / 2) + pair;
            if (!half) s2[dest * (M / 16) + g] = code;
            q2[dest * (M / 8) + 2 * g + half] =
                cvt8(x8[0] * inv, x8[1] * inv, x8[2] * inv, x8[3] * inv,
                     x8[4] * inv, x8[5] * inv, x8[6] * inv, x8[7] * inv);
        }
    }
}

// Compacted grouped DOWN projection with inter-CTA Split-K (grid.z = SplitZ),
// 2-stage register prefetch, L2::evict_first, and relaxed FP32 reduction.
template<int SplitZ, int NW>
__global__ __launch_bounds__(32 * NW, min_ctas_sm120(NW))
void grouped_mv_down_reduce(const u32 *__restrict__ x, const u32 *__restrict__ xs,
                            const WTile *__restrict__ w, const float *__restrict__ alpha,
                            const Job *__restrict__ jobs, const float *__restrict__ prob,
                            float *__restrict__ acc_buf) {
    constexpr int KK = M / 64, NT = H / 16, I = KK / SplitZ;
    static_assert(KK % SplitZ == 0);
    const Job job = jobs[blockIdx.y];
    const int eid = job.eid;
    if (eid < 0) return;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int n = blockIdx.x * NW + wp;
    const int k0 = blockIdx.z * I;
    const int tok = lane >> 2;
    int item = slot(job, tok);
    if (item == 255) item = 0;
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
    const float al = alpha[eid];
    const int row_base = n * 16 + (lane >> 2);
    #pragma unroll
    for (int col = 0; col < 2; ++col) {
        const int dtok = 2 * (lane & 3) + col;
        const int dest = slot(job, dtok);
        if (dest != 255) {
            const float m = al * prob[dest];
            const float lo = col ? acc.y : acc.x;
            const float hi = col ? acc.w : acc.z;
            const int off = dtok * H + row_base;
            red_add_f32(acc_buf + off, lo * m);
            red_add_f32(acc_buf + off + 8, hi * m);
        }
    }
}
} // namespace

extern "C" int grouped(cudaStream_t stream,int t,int mode,int stage,float gs1,float gs2,
                   const bf *x,const int *ids,const float *pr,const WTile *w13,const WTile *w2,
                   const float *a13,const float *a2,u32 *q1,u8 *s1,u32 *q2,u8 *s2,
                   float *mid,float *tmp,bf2 *out, Job *jobs) {
    if(t<1||t>8||!jobs)return -1;
    if(mode & 512) {
        if(stage!=0 && stage!=1 && stage!=2 && stage!=4 && stage!=5 && stage!=6) return -1;
        if(stage!=6 && (!stage || stage==1))
            to_fp4<true><<<t*(H/8)/64,64,0,stream>>>(x,q1,s1,gs1);
        if(stage==6) stage=0;
        if(!stage || stage==2 || stage==4)
            schedule_compact<<<1,256,0,stream>>>(ids,jobs,t);
        if(!stage || stage==2) {
            #define GFUP(S,N) grouped_mv_up_quant<S,N><<<dim3((M/8)/(N/S),t*R),32*N,0,stream>>>(q1,(u32*)s1,w13,a13,jobs,gs2,q2,s2,tmp,t)
            switch(mode&15){
                case 1: GFUP(1,2); break;
                case 2: GFUP(1,4); break;
                case 3: GFUP(2,4); break;
                case 4: GFUP(4,8); break;
                case 5: GFUP(2,8); break;
                default: if(t<=2) { GFUP(4,8); } else { GFUP(2,4); }
            }
            #undef GFUP
        }
        if(stage==4) cudaMemsetAsync(tmp, 0, size_t(t) * H * sizeof(float), stream);
        if(!stage || stage==4) {
            #define GFDN(SZ,N) grouped_mv_down_reduce<SZ,N><<<dim3((H/16)/N,t*R,SZ),32*N,0,stream>>>(q2,(u32*)s2,w2,a2,jobs,pr,tmp)
            switch((mode>>4)&15){
                case 1: GFDN(1,1); break;
                case 2: GFDN(1,2); break;
                case 3: GFDN(1,4); break;
                case 4: GFDN(2,2); break;
                case 5: GFDN(2,4); break;
                case 6: GFDN(4,4); break;
                case 7: GFDN(2,8); break;
                default: if(t<=2) { GFDN(2,2); } else { GFDN(2,4); }
            }
            #undef GFDN
        }
        if(!stage || stage==5)
            f32_to_bf16<<<t*(H/4)/64,64,0,stream>>>((const float4*)tmp,out);
        return cudaGetLastError();
    }
    if(stage && stage!=6)return -1;
    schedule<<<1,256,0,stream>>>(ids,jobs,t);
    if(stage!=6) to_fp4<true><<<t*(H/8)/64,64,0,stream>>>(x,q1,s1,gs1);
    #define GUP(N) grouped_mv<true,N><<<dim3((M/8)/N,t*R),32*N,0,stream>>>(q1,(u32*)s1,w13,a13,jobs,pr,mid,t)
    switch(mode&15){
        case 1: GUP(1); break;
        case 3: GUP(4); break;
        case 4: GUP(8); break;
        default: GUP(2);
    }
    #undef GUP
    to_fp4<false><<<t*R,64,0,stream>>>(mid,q2,s2,gs2);
    #define GDN(N) grouped_mv<false,N><<<dim3((H/16)/N,t*R),32*N,0,stream>>>(q2,(u32*)s2,w2,a2,jobs,pr,tmp,t)
    switch((mode>>4)&15){
        case 1: GDN(1); break;
        case 2: GDN(2); break;
        case 4: GDN(8); break;
        default: GDN(4);
    }
    #undef GDN
    reduce<<<t*(H/4)/64,64,0,stream>>>((const float4*)tmp,out);
    return cudaGetLastError();
}
