// One-time 4-bit weight fit for small-batch routed MLPs and the draft head.
// The same decoder format represents [-8, 7] with either sign of the FP16 scale.
// Maximal positive vs negative magnitude chooses the sign. Test a few radii
// and two iterations of least squares, retaining the best error per group.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
using bf = __nv_bfloat16;
namespace {
__device__ __forceinline__ float total(float x) {
  #pragma unroll
  for (int i=16; i; i>>=1) x+=__shfl_xor_sync(0xffffffffu,x,i);
  return x;
}
__device__ __forceinline__ float radius(float x) {
  #pragma unroll
  for (int i=16;i;i>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,i));
  return x;
}
__device__ __forceinline__ float integer(float x,float s) {
  return nearbyintf(fmaxf(-8.f,fminf(7.f,x/s)));
}
__device__ __forceinline__ void test_scale(float x,float sc,
                    float &best,float &err) {
  float s=__half2float(__float2half_rn(fmaxf(1.e-7f,sc)));
  float r=fmaf(-integer(x,s),s,x);
  float loss=total(r*r);
  if (loss<err) {best=s;err=loss;}
}
// Each warp packs 32 weights into one uint4 in decoder order.
__global__ void scale_fit(bf *w,unsigned char *out,half *scales,long long n,bool update) {
  int lane=threadIdx.x&31;
  long long g=(static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x)/32;
  if (g>=n) return;
  float v=__bfloat162float(w[g*32+lane]);
  float pos=radius(v),neg=radius(-v);
  float sign=pos>neg?-1.f:1.f;
  float x=sign*v, mx=fmaxf(pos,neg);
  float best=0.f,err=CUDART_INF_F;
  // Always include the conventional absolute maximum divided by seven.
  #pragma unroll
  for (int i=-6;i<=2;i++) test_scale(x,(mx/7.f)*(1.f+i*.03125f),best,err);
  #pragma unroll
  for (int i=0;i<2;i++) {
    float q=integer(x,best);
    float choice=total(x*q)/fmaxf(total(q*q),1.f);
    test_scale(x,choice,best,err);
  }
  float q=integer(x,best);
  if (update) w[g*32+lane]=__float2bfloat16_rn(q*best*sign);
  unsigned low=unsigned(int(q)+8),high=__shfl_xor_sync(0xffffffffu,low,4);
  if (!(lane&4)) out[g*16+(lane/8)*4+lane%4]=low|(high<<4);
  if (!lane) scales[g]=__float2half_rn(best*sign);
}
}
extern "C" int fit(cudaStream_t stream,bf *w,unsigned char *out,half *s,long long n,int update) {
  if (n<=0 || n>2147483647LL) return -1;
  scale_fit<<<(n+7)/8,256,0,stream>>>(w,out,s,n,update);
  return cudaPeekAtLastError();
}
