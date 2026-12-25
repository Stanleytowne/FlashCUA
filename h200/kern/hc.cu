// Experimental Hopper hyper-connection megakernel. All 260 CTAs must be resident.
// In one cooperative grid: residual + gate, branch RMSNorm, down + SiLU,
// injection logits, up projection and the four-way gated mean.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf=__nv_bfloat16;
using namespace cooperative_groups;
struct __align__(16) V8 { bf v[8]; };
struct HArgs {
  const bf *x,*block,*inject,*shared,*gate,*norm,*down,*up;
  bf *res,*xn,*low,*out,*new_inject;
};
namespace {
constexpr int H=2048,C=4,D=C*H,R=256,B=256,CTA=260;
#define FI __device__ __forceinline__
FI float f(bf x) {return __bfloat162float(x);}
FI bf b(float x) {return __float2bfloat16(x);}
FI float sig(float x){return 1.f/(1.f+__expf(-x));}
FI float warpsum(float x){
  #pragma unroll
  for(int m=16;m;m/=2)x+=__shfl_xor_sync(~0u,x,m);
  return x;
}
FI V8 read(const bf *p){return *reinterpret_cast<const V8*>(p);}
FI void write(bf *p,V8 x){*reinterpret_cast<V8*>(p)=x;}

FI void normalize(const HArgs& a,int norm_size,int is, float eps, float *scratch) {
  int i=threadIdx.x, j=blockIdx.x;
  int start=j*H+i*8;
  V8 res=read(a.x+start);
  if(a.block) {
    V8 z=read(a.block+(j/C)*H+i*8);
    float inj=a.inject?2.f*sig(.25f*f(a.inject[(j/C)*is+j%C])):1.f;
    if(a.shared) {
      float sg=sig(f(a.gate[j/C]));
      V8 sh=read(a.shared+(j/C)*H+i*8);
      #pragma unroll
      for(int k=0;k<8;k++)res.v[k]=b(f(res.v[k])+inj*fmaf(sg,f(sh.v[k]),f(z.v[k])));
    } else {
      #pragma unroll
      for(int k=0;k<8;k++)res.v[k]=b(f(res.v[k])+inj*f(z.v[k]));
    }
    write(a.res+start,res);
  }
  V8 w=read(a.norm+(norm_size==H?0:(j%C)*H)+i*8);
  float v=0;
  #pragma unroll
  for(int k=0;k<8;k++)v=fmaf(f(res.v[k]),f(res.v[k]),v);
  v=warpsum(v);
  if(i%32==0)scratch[i/32]=v;
  __syncthreads();
  float ss=warpsum(i%32<8?scratch[i%32]:0.f);
  float inv=rsqrtf(ss*(1.f/H)+eps);
  #pragma unroll
  for(int k=0;k<8;k++){
    float z=f(res.v[k])*inv;
    res.v[k]=b(fmaf(z,f(w.v[k]),z));
  }
  write(a.xn+start,res);
}
template<int T,bool FUSE,bool PREFETCH>
__global__ __launch_bounds__(B,2) void hc(HArgs a,int norm_size,int is,float eps) {
  auto grid=this_grid();
  const int i=threadIdx.x, cta=blockIdx.x, warp=i/32, lane=i%32;
  const int out_col=(cta%256)*8+warp, stream=lane/8, up_row=stream*H+out_col;
  __shared__ float partial[T][8];
  V8 down[4],up[4];
  #pragma unroll
  for(int j=0;j<4;j++){
    down[j]=read(a.down+cta*D+j*B*8+i*8);
    if(PREFETCH)up[j]=read(a.up+up_row*R+j*64+lane%8*8);
  }
  if(FUSE){
    if(cta<T*C)normalize(a,norm_size,is,eps,&partial[0][0]);
    grid.sync();
  }
  float acc[T]={};
  #pragma unroll
  for(int j=0;j<4;j++){
    #pragma unroll
    for(int t=0;t<T;t++) {
      V8 v=read(a.xn+t*D+j*B*8+i*8);
      #pragma unroll
      for(int k=0;k<8;k++)acc[t]=fmaf(f(down[j].v[k]),f(v.v[k]),acc[t]);
    }
  }
  #pragma unroll
  for(int t=0;t<T;t++) {
    acc[t]=warpsum(acc[t]);
    if(!lane)partial[t][warp]=acc[t];
  }
  __syncthreads();
  if(warp<T) {
    float z=warpsum(lane<8?partial[warp][lane]:0.f);
    if(!lane){
      if(cta<R){
        z=f(b(z))*.25f;
        a.low[warp*R+cta]=b(z*sig(z));
      }else a.new_inject[warp*C+cta-R]=b(z);
    }
  }
  if(!PREFETCH) {
    #pragma unroll
    for(int j=0;j<4;j++)up[j]=read(a.up+up_row*R+j*64+lane%8*8);
  }
  grid.sync();
  if(cta>=R)return;
  #pragma unroll
  for(int t=0;t<T;t++) {
    float z=0.f;
    #pragma unroll
    for(int j=0;j<4;j++) {
      V8 v=read(a.low+t*R+j*64+lane%8*8);
      #pragma unroll
      for(int k=0;k<8;k++) z=fmaf(f(up[j].v[k]),f(v.v[k]),z);
    }
    #pragma unroll
    for(int s=4;s;s/=2)z+=__shfl_xor_sync(~0u,z,s);
    z=sig(f(b(z)))*f(a.xn[t*D+up_row]);
    z+=__shfl_xor_sync(~0u,z,16);
    z+=__shfl_xor_sync(~0u,z,8);
    if(!lane)a.out[t*H+out_col]=b(z*.25f);
  }
}
template<int T,bool FUSE,bool PREFETCH>
int run(cudaStream_t s,HArgs a,int norm_size,int is,float eps) {
  using namespace cooperative_groups;
  void* args[]={&a,&norm_size,&is,&eps};
  return cudaLaunchCooperativeKernel((void*)hc<T,FUSE,PREFETCH>,dim3(CTA),dim3(B),args,0,s);
}
} // namespace
extern "C" int run_hc(cudaStream_t s,int t,int mode,int norm_size,int stride,float eps,HArgs* a) {
  #define DO(T,F,P) run<T,F,P>(s,*a,norm_size,stride,eps)
  #define CASE(T) case T: switch(mode){case 0:return DO(T,true,false);case 1:return DO(T,true,true);case 2:return DO(T,false,false);case 3:return DO(T,false,true);default:return -2;}
  switch(t) {CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) default:return -1;}
}
