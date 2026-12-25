// Warp tiles for the SM120 NVFP4 block-scaled MMA instruction.
// A is a weight matrix. Each lane owns eight nibbles in each quadrant.
// B is one or more activation vectors, stored as pairs of 32-bit words.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
namespace fc {
using u32 = unsigned;
using u8 = unsigned char;
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
struct alignas(16) WTile {
    uint4 w[32];
    u32 sf[16];
};
static_assert(sizeof(WTile)==576);
__device__ __forceinline__ void mma(float4 &d, uint4 a, uint2 b, u32 as, u32 bs) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(as),"r"(bs));
}
__device__ __forceinline__ u32 sf_lane(int lane) {
    return (lane>>2)*2+(lane&1);
}
// Streaming global loads with L2 evict-first policy so single-use weights do
// not evict hot GDN recurrent state / KV / MTP tables from the SM120 L2 cache.
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ld_nc_ef(const uint4 *p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ u32 ld_nc_ef(const u32 *p, uint64_t pol) {
    u32 v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 ld_nc_ef(const uint4 *p) {
    return ld_nc_ef(p, l2_evict_first());
}
__device__ __forceinline__ u32 ld_nc_ef(const u32 *p) {
    return ld_nc_ef(p, l2_evict_first());
}
struct WFrag {
    uint4 w;
    u32 sf;
};
__device__ __forceinline__ WFrag load_wtile_ef(const WTile *tile, int lane, int sfl, uint64_t pol) {
    return WFrag{ld_nc_ef(&tile->w[lane], pol), ld_nc_ef(&tile->sf[sfl], pol)};
}
__device__ __forceinline__ void red_add_f32(float *p, float v) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}
constexpr int min_ctas_sm120(int nw) {
    return nw >= 32 ? 1 : nw >= 16 ? 2 : nw >= 8 ? 3 : nw >= 4 ? 6 : nw >= 2 ? 8 : 12;
}
// Map one 16xK tile per warp into the instruction's register order.
// In paired mode, rows 0..7 and 8..15 are the gate and up rows for the same channel.
template <bool Paired>
__global__ void pack_kernel(const u32 *__restrict__ w, const u32 *__restrict__ s,
                            WTile *__restrict__ packed, int n, int k) {
    const int lane=threadIdx.x&31;
    const int t=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    const int kk=k/64, m=t/kk, p=t%kk;
    const int row0 = Paired ? (m/(n/16))*n + 8*(m%(n/16)) : m*16;
    const int row1 = row0+(Paired ? n/2 : 8);
    const int j=(lane>>2)*kk*8 + p*8 + (lane&3);
    const u32 *x=w+row0*kk*8+j, *y=w+row1*kk*8+j;
    packed[t].w[lane]=make_uint4(x[0],y[0],x[4],y[4]);
    if(lane<16) packed[t].sf[lane]=s[((lane&1 ? row1:row0)+(lane>>1))*kk+p];
}
__device__ __forceinline__ uint2 load_b(const u32 *b,int tid) {
    return make_uint2(b[tid],b[tid+4]);
}
__device__ __forceinline__ u32 cvt8(float v0,float v1,float v2,float v3,float v4,float v5,float v6,float v7){
    u32 r;
    asm volatile(
        "{.reg .b8 x0,x1,x2,x3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 x0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 x1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 x2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 x3, %8, %7;\n"
        "mov.b32 %0,{x0,x1,x2,x3};}"
        :"=r"(r):"f"(v0),"f"(v1),"f"(v2),"f"(v3),"f"(v4),"f"(v5),"f"(v6),"f"(v7));
    return r;
}
__device__ __forceinline__ u8 e4(float s) {
    return __nv_cvt_float_to_fp8(s,__NV_SATFINITE,__NV_E4M3);
}
__device__ __forceinline__ float e4val(u8 s){
    return __half2float(__nv_cvt_fp8_to_halfraw(s,__NV_E4M3));
}
} // namespace fc
