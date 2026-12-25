// Single-token draft only. DP4A over 32-channel W4 groups. Each warp
// evaluates multiple rows, then reduces candidates to one dictionary ID.
// The target LM head always verifies proposals independently.
#include "w4.cuh"
#include <stdint.h>
using u64 = unsigned long long;
namespace {
constexpr int G=H/32;
FI u64 key(float x,int i) {
  unsigned u=__float_as_uint(x);
  u^=(u&0x80000000u)?0xffffffffu:0x80000000u;
  return (u64(u)<<32)|(~unsigned(i));
}
FI u64 best(u64 v) {
  #pragma unroll
  for(int m=16;m;m>>=1) v=max(v,__shfl_xor_sync(~0u,v,m));
  return v;
}

template<int NR>
__global__ void predict_rows(const Act *__restrict__ x, const Gain *__restrict__ gain,
                      const int4 *__restrict__ weight,const half *__restrict__ scale,
                      u64 *partials,float *scores) {
  constexpr int W=4;
  int tid=threadIdx.x, lane=tid%32, warp=tid/32;
  int row=blockIdx.x*W*NR+warp;
  int4 packed[NR][2];half sc[NR][2];
  #pragma unroll
  for(int k=0;k<NR;k++) {
    #pragma unroll
    for(int j=0;j<2;j++) {
      int index=(row+W*k)*G+j*32+lane;
      packed[k][j]=weight[index];
      sc[k][j]=scale[index];
    }
  }
  Act lo=x[lane], hi=x[lane+32];
  Gain g=gain[lane],h=gain[lane+32];
  u64 top=0;
  #pragma unroll
  for(int k=0;k<NR;k++){
    float v=float(madd(packed[k][0],lo,g.correction))*g.scale*__half2float(sc[k][0]);
    v=fmaf(float(madd(packed[k][1],hi,h.correction))*h.scale,__half2float(sc[k][1]),v);
    v=sum(v);
    if(!lane){
      if(scores)scores[row+W*k]=v;
      top=max(top,key(v,row+W*k));
    }
  }
  if(!lane)partials[blockIdx.x*W+warp]=top;
}
__global__ void argmax(const u64* in,int n,u64* out,const int64_t* vocab,int64_t* ids) {
  int tid=threadIdx.x, lane=tid%32;
  __shared__ u64 buf[8];
  int i=blockIdx.x*256+tid;
  u64 k=best(i<n?in[i]:0);
  if(!lane)buf[tid/32]=k;
  __syncthreads();
  if(tid<32){
    k=best(lane<8?buf[lane]:0);
    if(!lane){
      if(ids)ids[0]=vocab[~unsigned(k)];
      else out[blockIdx.x]=k;
    }
  }
}
}
struct Predict {
  const bf *x;
  const int4 *w;
  const half *s;
  const int64_t *vocab;
  Act *q;
  Gain *g;
  u64 *top,*temp;
  int64_t *ids;
  float *scores;
};
extern "C" int predict(cudaStream_t stream,int rows,int nr,const Predict* a) {
  if(rows<=0||rows%128||rows>262144||!(nr==1||nr==2||nr==4))return -1;
  quant_in<<<4,128,0,stream>>>(a->x,a->q,a->g);
  #define PREDICT(N) predict_rows<N><<<rows/(4*N),128,0,stream>>>(a->q,a->g,a->w,a->s,a->top,a->scores)
  if(nr==4) {PREDICT(4);}else if(nr==2){PREDICT(2);}else{PREDICT(1);}
  int size=rows/nr;
  int blocks=(size+255)/256;
  argmax<<<blocks,256,0,stream>>>(a->top,size,a->temp,nullptr,nullptr);
  if(blocks>256) {
    argmax<<<(blocks+255)/256,256,0,stream>>>(a->temp,blocks,a->top,nullptr,nullptr);
    argmax<<<1,256,0,stream>>>(a->top,(blocks+255)/256,nullptr,a->vocab,a->ids);
  } else {
    argmax<<<1,256,0,stream>>>(a->temp,blocks,nullptr,a->vocab,a->ids);
  }
  return cudaPeekAtLastError();
}
