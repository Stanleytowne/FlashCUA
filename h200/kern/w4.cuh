#pragma once
// Small-batch scalar-expert kernels for SM90. T rows have distinct routing lists.
// A group is 32 integers. Each int packs 4 low-nibble weights followed by 4 high-nibble weights.
// The activation side subtracts the 8 * sum(x) correction once per group, shared by every output row.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
struct alignas(16) Act {
  int4 lo, hi;
};
struct Gain { float scale; int correction; };
constexpr int H=2048, I=512;
#define FI __forceinline__ __device__
FI int pack(float a, float b, float c, float d, float scale) {
  return (__float2int_rn(a*scale)&255) | ((__float2int_rn(b*scale)&255)<<8) |
         ((__float2int_rn(c*scale)&255)<<16) | ((__float2int_rn(d*scale)&255)<<24);
}
FI int ones(int x) { return __dp4a(x,0x01010101,0); }
FI float sum(float f, int w=32) {
  for(int s=w/2;s;s>>=1) f+=__shfl_xor_sync(~0u,f,s);
  return f;
}
FI void quant4(float a,float b,float c,float d,int lane,Act *out,Gain *gain) {
  float m=fmaxf(fmaxf(fabsf(a),fabsf(b)),fmaxf(fabsf(c),fabsf(d)));
  #pragma unroll
  for(int i=1;i<8;i*=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,i));
  int p=pack(a,b,c,d,127.f/fmaxf(m,1.e-20f));
  int s=ones(p);
  #pragma unroll
  for(int i=1;i<8;i*=2)s+=__shfl_xor_sync(~0u,s,i);
  reinterpret_cast<int*>(out)[(lane&1)*4+((lane&7)>>1)]=p;
  if(!(lane&7)) *gain={m*(1.f/127.f),-8*s};
}
__global__ void quant_in(const bf *__restrict__ x, Act *q, Gain *gain) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  union { uint2 v; unsigned short b[4]; } u;
  u.v=reinterpret_cast<const uint2*>(x)[i];
  quant4(__bfloat162float(__ushort_as_bfloat16(u.b[0])),__bfloat162float(__ushort_as_bfloat16(u.b[1])),
         __bfloat162float(__ushort_as_bfloat16(u.b[2])),__bfloat162float(__ushort_as_bfloat16(u.b[3])),
         i,q+i/8,gain+i/8);
}
FI int dot(int a,int l,int h,int acc) {
  return __dp4a((a>>4)&0x0f0f0f0f,h,__dp4a(a&0x0f0f0f0f,l,acc));
}
FI int madd(const int4 v,const Act &x,int s) {
  s=dot(v.x,x.lo.x,x.hi.x,s);s=dot(v.y,x.lo.y,x.hi.y,s);
  s=dot(v.z,x.lo.z,x.hi.z,s);s=dot(v.w,x.lo.w,x.hi.w,s);
  return s;
}
