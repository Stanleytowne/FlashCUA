// Router for Qwen4-35B-A3B on Hopper. A CTA computes one row for up to four tokens.
// Top-8 uses a warp per token. Break equal BF16 scores by expert ID.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

using bf = __nv_bfloat16;
struct __align__(16) Vec { bf val[8]; };
namespace {
constexpr int H = 2048, E = 256;
__device__ __forceinline__ float sum(float v) {
  #pragma unroll
  for (int i=16;i;i/=2) v += __shfl_xor_sync(0xffffffffu,v,i);
  return v;
}

template<int NT> __global__ void scores(const Vec* __restrict__ x,
        const Vec* __restrict__ weight, bf *logits, bf *shared, int n) {
  // Eight warps x eight elements per thread cover the entire hidden dimension.
  __shared__ float partial[NT][8];
  int tid = threadIdx.x, row = blockIdx.x, base = blockIdx.y * NT;
  Vec w = weight[row*(H/8)+tid], inputs[NT];
  #pragma unroll
  for (int j=0;j<NT;++j)
    inputs[j] = x[min(base+j,n-1)*(H/8)+tid];
  #pragma unroll
  for (int j=0;j<NT;++j) {
    float v=0.f;
    #pragma unroll
    for (int i=0;i<8;++i)
      v=fmaf(__bfloat162float(w.val[i]),__bfloat162float(inputs[j].val[i]),v);
    v=sum(v);
    if (!(tid%32)) partial[j][tid/32]=v;
  }
  __syncthreads();
  if (tid < NT*32) {
    int j=tid/32, t=base+j, l=tid%32;
    float v=sum(l<8 ? partial[j][l] : 0.f);
    if (!l && t<n) {
      if (row<E) logits[t*E+row]=__float2bfloat16(v);
      else shared[t]=__float2bfloat16(v);
    }
  }
}

// Increasing unsigned keys with reverse ID in the low bits for deterministic ties.
__device__ __forceinline__ unsigned key(bf b, int i) {
  unsigned v=__bfloat16_as_ushort(b);
  v ^= (v&0x8000) ? 0xffffu : 0x8000u;
  return (v<<8) | (255-i);
}
__device__ __forceinline__ float value(unsigned k) {
  unsigned v=k>>8;
  v ^= (v&0x8000) ? 0x8000u : 0xffffu;
  return __bfloat162float(__ushort_as_bfloat16(v));
}
__global__ void select8(const bf* __restrict__ logits, int* ids, float* prob,
        const bf* shared, int r) {
  const int l=threadIdx.x, t=blockIdx.x;
  unsigned x[8];
  #pragma unroll
  for (int i=0;i<8;i++) x[i]=key(logits[t*E+i*32+l],i*32+l);
  float chosen=0.f, largest=0.f;
  #pragma unroll
  for (int j=0;j<8;j++) {
    unsigned best=0;
    #pragma unroll
    for (int i=0;i<8;i++) best=max(best,x[i]);
    best=__reduce_max_sync(~0u,best);
    #pragma unroll
    for (int i=0;i<8;i++) if (best==x[i]) x[i]=0;
    if (!j) largest=value(best);
    if (j==l) {
      ids[t*r+j]=255-(best&255);
      chosen=value(best);
    }
  }
  float mass=l<8 ? __expf(chosen-largest) : 0.f;
  float z=sum(mass);
  if (l<8) prob[t*r+l]=mass/z;
  if (l==8 && r==9) {
    ids[t*r+8]=E;
    prob[t*r+8]=1.f/(1.f+__expf(-__bfloat162float(shared[t])));
  }
}
} // namespace

extern "C" int route(cudaStream_t stream, int t,int r, const Vec* x,const Vec* w,
                     bf* logits, bf* shared, int* ids, float* prob) {
  if (t<=0 || (r!=8 && r!=9)) return -1;
  if (w) {
    #define RUN(N) scores<N><<<dim3(257,(t+N-1)/N),256,0,stream>>>(x,w,logits,shared,t)
    if (t==1) {RUN(1);} else if (t%3==0 && t<=6) {RUN(3);}
    else if (t%4==0) {RUN(4);} else {RUN(2);}
  }
  select8<<<t,32,0,stream>>>(logits,ids,prob,shared,r);
  return cudaPeekAtLastError();
}
