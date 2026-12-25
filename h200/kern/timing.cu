// Diagnostic probe only. Read local SM cycles and the device timebase
// around a short sampling window. Does not adjust the device clock.
#include <cuda_runtime.h>
using U = unsigned long long;
__device__ __forceinline__ U timer() {
  U t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void sample(U* dst) {
  U t0=timer(),c0=clock64(),t;
  do { t=timer(); } while(t-t0<1500);
  U c=clock64();
  dst[0]=t0;dst[1]=t;dst[2]=c-c0;
}
extern "C" int stamp(cudaStream_t stream,U* dst) {
  sample<<<1,1,0,stream>>>(dst);
  return cudaPeekAtLastError();
}
