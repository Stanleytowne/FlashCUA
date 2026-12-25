// Optional MTP refinement. Re-score one draft winner per 256*NR-row bucket
// against the original BF16 output embedding. Never prunes target logits.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
using u64=unsigned long long;
struct alignas(16) V8 { bf v[8]; };
namespace {
__device__ __forceinline__ u64 key(float v,unsigned row) {
  unsigned bits=__float_as_uint(v==0.f?0.f:v);
  bits^=bits&0x80000000u?0xffffffffu:0x80000000u;
  return (u64(bits)<<32)|~row;
}
__device__ __forceinline__ float sum(float v) {
  #pragma unroll
  for(int i=16;i>0;i/=2) v+=__shfl_xor_sync(0xffffffffu,v,i);
  return v;
}
__device__ __forceinline__ u64 best(u64 v) {
  #pragma unroll
  for(int i=16;i>0;i/=2) v=max(v,__shfl_xor_sync(0xffffffffu,v,i));
  return v;
}

__global__ void dot(const V8* __restrict__ x, const V8* __restrict__ w,
  const int64_t* __restrict__ ids,const u64* __restrict__ picks,u64* out) {
  __shared__ float partial[8];
  int i=threadIdx.x,lane=i%32;
  unsigned row=~unsigned(picks[blockIdx.x]);
  V8 a=x[i],b=w[ids[row]*256+i];
  float s=0.f;
  #pragma unroll
  for(int k=0;k<8;k++) s=fmaf(__bfloat162float(a.v[k]),__bfloat162float(b.v[k]),s);
  s=sum(s);
  if(!lane)partial[i/32]=s;
  __syncthreads();
  if(i<32){
    s=sum(i<8?partial[i]:0.f);
    if(!i)out[blockIdx.x]=key(__bfloat162float(__float2bfloat16_rn(s)),row);
  }
}
__global__ void choose(const u64* __restrict__ x,int n,const int64_t* __restrict__ ids,int64_t* out) {
  __shared__ u64 tmp[8];
  int i=threadIdx.x,lane=i%32;
  u64 cand=0;
  for(int j=i;j<n;j+=256)cand=max(cand,x[j]);
  cand=best(cand);
  if(!lane)tmp[i/32]=cand;
  __syncthreads();
  if(i<32) {
    cand=best(i<8?tmp[i]:0);
    if(!i)*out=ids[~unsigned(cand)];
  }
}
}
extern "C" int rerank(cudaStream_t stream,int n,const V8* x,const V8* w,const int64_t* ids,
                     const u64* picks,u64* scores,int64_t* out) {
  if(n<1||n>1024)return -1;
  dot<<<n,256,0,stream>>>(x,w,ids,picks,scores);
  choose<<<1,256,0,stream>>>(scores,n,ids,out);
  return cudaPeekAtLastError();
}
