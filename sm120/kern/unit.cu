#include "fp4.cuh"
using namespace fc;
__global__ void tile_test(const WTile *w,const u32 *b,const u32 *bs,float *d,int k) {
    int lane=threadIdx.x, i=lane/4, j=lane%4;
    float4 u={0,0,0,0};
    for(int p=0;p<k;p++){
        mma(u,w[p].w[lane],load_b(b+(i*k+p)*8,j),w[p].sf[sf_lane(lane)],bs[i*k+p]);
    }
    ((float2*)d)[lane]=make_float2(u.x,u.y);
    ((float2*)d)[32+lane]=make_float2(u.z,u.w);
}
extern "C" int test(cudaStream_t stream,const u32 *a, const u32 *as, WTile *p,const u32 *b, const u32 *bs,float *d,int k){
    pack_kernel<false><<<k/64,32,0,stream>>>(a,as,p,16,k);
    tile_test<<<1,32,0,stream>>>(p,b,bs,d,k/64);
    return cudaGetLastError();
}
