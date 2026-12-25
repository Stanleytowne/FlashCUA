#include "w4.cuh"
// Group size=32, W layout [expert, row, K/32, 16 bytes].
template<int K,int N,int R,int B,int WIDTH,int NR,bool UP>
__global__ void routed(const Act *__restrict__ x, const Gain *__restrict__ g,
                       const int4 *__restrict__ w, const half *__restrict__ s,
                       const int *__restrict__ ids, float *__restrict__ out) {
  constexpr int G=K/32, REP=G/WIDTH, TILE=B/WIDTH*NR;
  int r=blockIdx.y, e=ids[r], tid=threadIdx.x, lane=tid%WIDTH;
  int row=blockIdx.x*TILE+(tid/WIDTH);
  int xi=(UP?r/R:r)*G+lane;
  int base=(e*N+row)*G+lane;
  int4 v[NR][REP]; half sc[NR][REP];
  Act a[REP]; Gain gain[REP];
  #pragma unroll
  for(int j=0;j<NR;j++) {
    #pragma unroll
    for(int k=0;k<REP;k++) {
      int off=base+(j*(B/WIDTH))*G+k*WIDTH;
      v[j][k]=w[off]; sc[j][k]=s[off];
    }
  }
  #pragma unroll
  for(int k=0;k<REP;k++) {a[k]=x[xi+k*WIDTH]; gain[k]=g[xi+k*WIDTH];}
  #pragma unroll
  for(int j=0;j<NR;j++){
    float z=0.f;
    #pragma unroll
    for(int k=0;k<REP;k++) {
      int q=madd(v[j][k],a[k],gain[k].correction);
      z=fmaf(float(q)*gain[k].scale,__half2float(sc[j][k]),z);
    }
    z=sum(z,WIDTH);
    if(!lane) out[r*N+row+j*(B/WIDTH)]=z;
  }
}
__global__ void activate(const float *__restrict__ in,Act *q,Gain *g) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  int idx=blockIdx.x*I*2+threadIdx.x*4;
  float4 a=*reinterpret_cast<const float4*>(in+idx);
  float4 b=*reinterpret_cast<const float4*>(in+idx+I);
  quant4(a.x*b.x/(1.f+__expf(-a.x)),a.y*b.y/(1.f+__expf(-a.y)),
         a.z*b.z/(1.f+__expf(-a.z)),a.w*b.w/(1.f+__expf(-a.w)),i,q+i/8,g+i/8);
}
template<int R> __global__ void reduce(const float* __restrict__ a,const float* __restrict__ p,bf* out){
  int t=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
  float y=0.f;
  #pragma unroll
  for(int j=0;j<R;j++)y=fmaf(p[t*R+j],a[(t*R+j)*H+i],y);
  out[t*H+i]=__float2bfloat16(y);
}
struct Args {
  const bf* x;
  const int *ids;
  const float *probs;
  const int4 *w1,*w2;
  const half *s1,*s2;
  Act *in,*mid;
  Gain *ing,*midg;
  float *tmp,*tmp2;
  bf *out;
};
template<int R,int NUP,int NDOWN>
void launch(cudaStream_t stream,int t,int mask,const Args& a) {
  if(mask&1) quant_in<<<t*4,128,0,stream>>>(a.x,a.in,a.ing);
  if(mask&2) routed<H,2*I,R,128,32,NUP,true><<<dim3(2*I/(4*NUP),t*R),128,0,stream>>>(a.in,a.ing,a.w1,a.s1,a.ids,a.tmp);
  if(mask&4) activate<<<t*R,128,0,stream>>>(a.tmp,a.mid,a.midg);
  if(mask&8) routed<I,H,R,128,16,NDOWN,false><<<dim3(H/(8*NDOWN),t*R),128,0,stream>>>(a.mid,a.midg,a.w2,a.s2,a.ids,a.tmp2);
  if(mask&16) reduce<R><<<dim3(H/256,t),256,0,stream>>>(a.tmp2,a.probs,a.out);
}
extern "C" int moe(cudaStream_t stream, int t,int r,int mask,int mode,const Args *a) {
  #define RUN(R) switch(mode){case 0: launch<R,1,1>(stream,t,mask,*a);break;case 1:launch<R,2,2>(stream,t,mask,*a);break;case 2:launch<R,4,4>(stream,t,mask,*a);break;case 3:launch<R,2,4>(stream,t,mask,*a);break;default:return -1;}
  if(r==8){RUN(8)} else if(r==9){RUN(9)} else return -2;
  return cudaPeekAtLastError();
}
