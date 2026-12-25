// Single sequence, one sampled token plus K speculative candidates.
// Only enabled after a complete prefill and unpadded slot-zero verification.
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void prepare(const int* computed, const int64_t* sampled, const int64_t* draft,
    int *ids, int64_t *positions, int *seq_len, int *query_start, bool *padding, int n) {
  int i=threadIdx.x;
  if(i>=n)return;
  int base=computed[0];
  positions[i]=base+i;
  ids[i]=int(i==0 ? sampled[0] : draft[i-1]);
  padding[i]=false;
  if(!i) {
    seq_len[0]=base+n;
    query_start[0]=0;query_start[1]=n;
  }
}
extern "C" int prepare_one(cudaStream_t stream, int n,
    const int* computed,const int64_t* sampled,const int64_t* draft,
    int *ids,int64_t *positions,int *seq_len,int *query_start,bool *padding) {
  if(n<2||n>8)return -1;
  prepare<<<1,32,0,stream>>>(computed,sampled,draft,ids,positions,seq_len,query_start,padding,n);
  return cudaPeekAtLastError();
}
