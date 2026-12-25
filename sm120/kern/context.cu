// Single-slot, decode-only PLE metadata for Qwen4. Request offsets refer to
// committed tokens, including rollback after speculative rejection.
#include <cuda_runtime.h>
namespace {
__global__ void fill(const int *end, const int *ids, const int *starts,
                     int *context, int *query, int eos) {
    if (threadIdx.x < 2) {
        int i = threadIdx.x;
        int at = *end - 2 + i;
        context[i] = at < 0 ? eos : ids[at];
        query[i] = starts[i];
    }
}
}
extern "C" int stage_context(cudaStream_t stream, const int *end, const int *ids,
                             const int *starts, int *context, int *query, int eos) {
    fill<<<1, 32, 0, stream>>>(end, ids, starts, context, query, eos);
    return cudaPeekAtLastError();
}
