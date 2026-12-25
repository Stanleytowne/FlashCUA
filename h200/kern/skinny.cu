// Batch 1..8 Hopper GEMM. Per-128 symmetric s8 weights and activations.
// MMA instruction layout: each warp computes 16 output neurons x 8 tokens.
// K partitioning across NW warps keeps the output reduction local to the CTA.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
using u32=uint32_t;
constexpr int G=128;
struct __align__(8) BF4 { bf v[4]; };
__device__ __forceinline__ u32 pack4(float *f,float inv) {
  u32 a=0;
  #pragma unroll
  for(int i=0;i<4;i++) a |= (__float2int_rn(inv*f[i])&255u)<<(8*i);
  return a;
}
// xq: [group, 4 x k32, x8 tokens, 4 lanes, 8 bytes] stored in MMA B order.
// Pads upper token lanes by replicating the last valid row.
__global__ void quant(const BF4 *__restrict__ x, int2 *xq,float* xscale,int ng,int t) {
  int g=blockIdx.x, tok=threadIdx.x/32, lane=threadIdx.x%32;
  BF4 vec=x[(min(tok,t-1)*ng+g)*32+lane];
  float f[4],m=0.f;
  #pragma unroll
  for(int i=0;i<4;i++){f[i]=__bfloat162float(vec.v[i]);m=fmaxf(m,fabsf(f[i]));}
  #pragma unroll
  for(int i=16;i;i>>=1)m=fmaxf(m,__shfl_xor_sync(~0u,m,i));
  u32 a=pack4(f,127.f/fmaxf(m,1.e-20f));
  u32 b=__shfl_xor_sync(~0u,a,4);
  if(!(lane&4)) xq[(g*4+lane/8)*32+tok*4+lane%4]=make_int2(a,b);
  if(!lane)xscale[g*8+tok]=m*(1.f/127.f);
}

__device__ __forceinline__ int4 dot(int4 a,int2 b,int4 z) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},"
    "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    : "+r"(z.x),"+r"(z.y),"+r"(z.z),"+r"(z.w)
    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
  return z;
}

// Scale per 128 input elements protects channels with outliers. Accumulate
// each group's four MMAs exactly in INT32 before multiplying by both scales.
template<int K,int NW,int CTAS>
__global__ void narrow(const int2* __restrict__ xq,const float* __restrict__ xs,
    const int4* __restrict__ w,const float* __restrict__ ws,
    bf* y,float* scratch,int n,int t) {
  constexpr int NG=K/G, REPS=NG/(NW*CTAS);
  __shared__ float4 sm[NW][32];
  int tid=threadIdx.x, lane=tid%32, warp=tid/32;
  int tile=blockIdx.x, part=blockIdx.y;
  int row=tile*16+lane/4, tok=lane%4*2;
  float4 accum={0,0,0,0};
  #pragma unroll
  for(int j=0;j<REPS;j++) {
    int g=warp+NW*(part*REPS+j);
    int base=(tile*NG+g);
    int4 v[4]; int2 a[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
      v[i]=w[(base*4+i)*32+lane];
      a[i]=xq[(g*4+i)*32+lane];
    }
    float2 scale=*reinterpret_cast<const float2*>(xs+g*8+tok);
    float lo=ws[base*16+lane/4],hi=ws[base*16+lane/4+8];
    int4 z={0,0,0,0};
    #pragma unroll
    for(int i=0;i<4;i++) z=dot(v[i],a[i],z);
    accum.x=fmaf(float(z.x)*scale.x,lo,accum.x);
    accum.y=fmaf(float(z.y)*scale.y,lo,accum.y);
    accum.z=fmaf(float(z.z)*scale.x,hi,accum.z);
    accum.w=fmaf(float(z.w)*scale.y,hi,accum.w);
  }
  sm[warp][lane]=accum;
  __syncthreads();
  // Reducing via two/four warps keeps the final stores coalesced.
  if(tid<128) {
    int c=tid%16, r=tid/16;
    if(r<t) {
      int index=(c%8)*4+r/2;
      float val=0.f;
      #pragma unroll
      for(int j=0;j<NW;j++) val+=reinterpret_cast<float*>(sm[j]+index)[(c/8)*2+r%2];
      if(CTAS==1) y[r*n+tile*16+c]=__float2bfloat16(val);
      else scratch[(part*t+r)*n+tile*16+c]=val;
    }
  }
}
template<int CTAS> __global__ void combine(const float* __restrict__ src,bf* y,int elems) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<elems) {
    float v=0.f;
    #pragma unroll
    for(int j=0;j<CTAS;j++)v+=src[j*elems+i];
    y[i]=__float2bfloat16(v);
  }
}

struct MatArgs {
  const BF4* x;
  const int4* w;
  const float* ws;
  int2* xq;
  float* xs;
  bf *y;
  float *scratch;
};
template<int K,int NW,int CTAS>
void run(cudaStream_t stream,int t,int n,const MatArgs& a){
  static_assert(K%(G*NW*CTAS)==0 && NW>=4);
  narrow<K,NW,CTAS><<<dim3(n/16,CTAS),32*NW,0,stream>>>(a.xq,a.xs,a.w,a.ws,a.y,a.scratch,n,t);
  if(CTAS>1)combine<CTAS><<<(n*t+255)/256,256,0,stream>>>(a.scratch,a.y,n*t);
}

extern "C" int skinny(cudaStream_t stream,int t,int n,int k,int mode,const MatArgs* a) {
  if(t<1||t>8||n%16) return -1;
  quant<<<k/G,256,0,stream>>>(a->x,a->xq,a->xs,k/G,t);
  #define SWITCH(K) switch(mode){ \
    case 0:run<K,4,1>(stream,t,n,*a);break;\
    case 1:run<K,8,1>(stream,t,n,*a);break;\
    case 2:run<K,16,1>(stream,t,n,*a);break;\
    case 3:run<K,4,2>(stream,t,n,*a);break;\
    case 4:run<K,8,2>(stream,t,n,*a);break;\
    case 5:run<K,4,4>(stream,t,n,*a);break;\
    default:return -2; }
  if(k==2048){SWITCH(2048)}
  else if(k==4096){SWITCH(4096)}
  else return -3;
  return cudaPeekAtLastError();
}
