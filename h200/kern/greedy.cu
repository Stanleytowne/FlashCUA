// Full vocabulary, one unpadded request. No proposal shortlist or approximate target.
// Return only the longest matched prefix and its bonus token.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
using u64=unsigned long long;
namespace {
__device__ __forceinline__ u64 key(float value,int i){
  unsigned v=__float_as_uint(value);
  if((v&0x7fffffffu)>0x7f800000u)v=0xff800000u;  // NaN -> -inf
  if((v&0x7fffffffu)==0)v=0;
  v^=(v&0x80000000u)?0xffffffffu:0x80000000u;
  return (u64(v)<<32)|~unsigned(i);
}
__device__ __forceinline__ u64 best(u64 v) {
  #pragma unroll
  for(int m=16;m;m>>=1)v=max(v,__shfl_xor_sync(~0u,v,m));
  return v;
}
template<typename T> __global__ void maximum(const T* __restrict__ logits,int stride,int n,u64* top){
  __shared__ u64 block[8];
  int i=blockIdx.x*1024+threadIdx.x;
  int t=blockIdx.y, tid=threadIdx.x;
  u64 v=0;
  #pragma unroll
  for(int j=0;j<4;j++,i+=256)if(i<n)v=max(v,key(float(logits[t*stride+i]),i));
  v=best(v);
  if(!(tid%32))block[tid/32]=v;
  __syncthreads();
  if(tid<32){
    v=best(tid<8?block[tid]:0);
    if(!tid)top[t*gridDim.x+blockIdx.x]=v;
  }
}
__global__ void verify(const u64 *top,int parts,int t,const int* ids,int64_t* out,int* num,int* rej){
  __shared__ int predicted[8];
  int warp=threadIdx.x/32, lane=threadIdx.x%32;
  u64 v=0;
  if(warp<t){
    for(int i=lane;i<parts;i+=32)v=max(v,top[warp*parts+i]);
    v=best(v);
    if(!lane)predicted[warp]=int(~unsigned(v));
  }
  __syncthreads();
  if(!threadIdx.x){
    int limit=t;
    for(int k=0;k<t-1;k++)if(predicted[k]!=ids[k+1]){limit=k+1;break;}
    for(int k=0;k<t;k++)out[k]=k<limit?predicted[k]:0;
    num[0]=limit;rej[0]=t-limit;
  }
}
}
extern "C" int greedy(cudaStream_t stream,int t,int n,int stride,int isbf,
    const void *logits,const int *ids,u64* tmp,int64_t *out,int *num,int *rejected){
  if(t<2||t>8||n<1||n>262144||stride<n)return -1;
  int parts=(n+1023)/1024;
  if(isbf) maximum<<<dim3(parts,t),256,0,stream>>>(static_cast<const __nv_bfloat16*>(logits),stride,n,tmp);
  else maximum<<<dim3(parts,t),256,0,stream>>>(static_cast<const float*>(logits),stride,n,tmp);
  verify<<<1,256,0,stream>>>(tmp,parts,t,ids,out,num,rejected);
  return cudaPeekAtLastError();
}
