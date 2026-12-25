// SM90 experiment for 4-way gated hyperconnections. Split the rank-256
// down projection over eight CTAs with cluster shared memory; consume the
// four gates in registers in the up projection. No quantization of weights.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg=cooperative_groups;
using bf=__nv_bfloat16;
using u=uint32_t;
namespace {
constexpr int D=8192,R=256,H=2048;
#define FI __device__ __forceinline__
FI bf b(float x){return __float2bfloat16_rn(x);}
FI float roundbf(float x){return __bfloat162float(b(x));}
FI float sigmoid(float x){return 1.f/(1.f+__expf(-x));}
FI float4 add(float4 a,float4 v){
  return {a.x+v.x,a.y+v.y,a.z+v.z,a.w+v.w};
}
FI float4 mma(uint4 a,uint2 v,float4 z){
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    : "+f"(z.x),"+f"(z.y),"+f"(z.z),"+f"(z.w)
    : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(v.x),"r"(v.y));
  return z;
}
template<int K,int ITEMS>
FI float4 tile(const uint4* __restrict__ w,const bf* __restrict__ x,int t,int stride){
  int lane=threadIdx.x%32;
  auto q=reinterpret_cast<const u*>(x+min(lane/4,t-1)*K)+(lane%4);
  float4 z={0,0,0,0};
  #pragma unroll
  for(int i=0;i<ITEMS;i++) {
    uint4 a=w[i*32*stride+lane];
    uint2 v={q[i*8*stride],q[i*8*stride+4]};
    z=mma(a,v,z);
  }
  return z;
}
FI void store_low(int row,int token,float a,bf* low,bf* inj){
  if(row<R){
    float z=roundbf(a)*.25f;
    low[token*R+row]=b(z*sigmoid(z));
  } else if(row<R+4) inj[token*4+row-R]=b(a);
}
template<int NW>
__global__ void __cluster_dims__(8,1,1) down(const uint4 *__restrict__ w,
    const bf *__restrict__ x,bf *low,bf *inj,int t) {
  auto cluster=cg::this_cluster();
  unsigned rank=cluster.block_rank(),row=blockIdx.x/8*16;
  int i=threadIdx.x,lane=i%32,warp=i/32;
  constexpr int KPART=D/(8*16);
  int k=rank*KPART+warp;
  float4 z=tile<D,KPART/NW>(w+((row/16)*(D/16)+k)*32,x+k*16,t,NW);
  __shared__ float4 partial[NW][32];
  partial[warp][lane]=z;
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int j=1;j<NW;j++) z=add(z,partial[j][lane]);
    partial[0][lane]=z;
  }
  cluster.sync();
  if(warp==0){
    auto from=cluster.map_shared_rank(&partial[0][0],lane/4);
    z=from[rank*4+lane%4];
    #pragma unroll
    for(int mask=16;mask>=4;mask/=2) {
      float4 u={__shfl_xor_sync(~0u,z.x,mask),__shfl_xor_sync(~0u,z.y,mask),
                __shfl_xor_sync(~0u,z.z,mask),__shfl_xor_sync(~0u,z.w,mask)};
      z=add(z,u);
    }
    int tok=lane*2;
    if(tok<t) {
      store_low(row+rank,tok,z.x,low,inj);
      store_low(row+rank+8,tok,z.z,low,inj);
    }
    if(tok+1<t){
      store_low(row+rank,tok+1,z.y,low,inj);
      store_low(row+rank+8,tok+1,z.w,low,inj);
    }
  }
  cluster.sync();
}
FI void mix(int tok,int col,float a,float b0,float c,float d,const bf* x,bf* out){
  auto v=x+tok*D+col;
  float q=sigmoid(roundbf(a))*__bfloat162float(v[0]);
  q=fmaf(sigmoid(roundbf(b0)),__bfloat162float(v[H]),q);
  q=fmaf(sigmoid(roundbf(c)),__bfloat162float(v[2*H]),q);
  q=fmaf(sigmoid(roundbf(d)),__bfloat162float(v[3*H]),q);
  out[tok*H+col]=b(q*.25f);
}
template<int NW>
__global__ void up(const uint4 *__restrict__ w,const bf *__restrict__ low,
                   const bf *__restrict__ x,bf* out,int t){
  int i=threadIdx.x,lane=i%32,warp=i/32,part=warp%NW;
  int k=(2*blockIdx.x+warp/NW)*16+part;
  __shared__ float4 partial[2*NW][32];
  partial[warp][lane]=tile<R,16/NW>(w+k*32,low+part*16,t,NW);
  __syncthreads();
  if(!warp){
    float4 z=partial[0][lane],a=partial[NW][lane];
    #pragma unroll
    for(int j=1;j<NW;j++){z=add(z,partial[j][lane]);a=add(a,partial[j+NW][lane]);}
    int tok=(lane%4)*2,col=blockIdx.x*8+lane/4;
    if(tok<t)mix(tok,col,z.x,z.z,a.x,a.z,x,out);
    if(tok+1<t)mix(tok+1,col,z.y,z.w,a.y,a.w,x,out);
  }
}
}
extern "C" int hcmma(cudaStream_t s,int t,int mode,const uint4* dw,const uint4* uw,
                     const bf* x,bf* low,bf* inject,bf* out){
  if(t<1||t>8||mode<0||mode>5)return -1;
  if(mode%2==0)down<8><<<136,256,0,s>>>(dw,x,low,inject,t);
  else down<16><<<136,512,0,s>>>(dw,x,low,inject,t);
  if(mode/2==0)up<2><<<256,128,0,s>>>(uw,low,x,out,t);
  if(mode/2==1)up<4><<<256,256,0,s>>>(uw,low,x,out,t);
  if(mode/2==2)up<8><<<256,512,0,s>>>(uw,low,x,out,t);
  return cudaPeekAtLastError();
}
