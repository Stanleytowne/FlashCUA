// Optional output projection refinement. All vocab rows are scored first.
// Recompute likely active logits from the original BF16 rows, in place.
// Vectorized uint4 __ldcs loads with 2-stage register prefetch and SMEM-cached x.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace fc_head {
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
struct alignas(16) Vector { bf2 a[4]; };
constexpr int K = 2048, V = 248320, LaneCount = 32;

template <class Index, int NW>
__global__ __launch_bounds__(32 * NW)
void correct(const Vector *__restrict__ x, const Vector *__restrict__ w,
             const Index *__restrict__ ids, bf *__restrict__ out, int n) {
    __shared__ uint4 sx[K / 8];
    const int tid = threadIdx.x;
    const int token = blockIdx.y;
    const uint4 *x_tok = reinterpret_cast<const uint4 *>(x) + size_t(token) * (K / 8);

    // Cooperatively load x[token] (4 KB) into SMEM once per CTA.
    #pragma unroll
    for (int k = tid; k < K / 8; k += 32 * NW) {
        sx[k] = x_tok[k];
    }
    __syncthreads();

    const int rank = blockIdx.x * NW + (tid >> 5);
    const int lane = tid & 31;
    if (rank >= n) return;
    const int id = int(ids[token * n + rank]);
    if (static_cast<unsigned>(id) >= V) return;

    const uint4 *w_row = reinterpret_cast<const uint4 *>(w) + size_t(id) * (K / 8);
    uint4 raw = __ldcs(w_row + lane);
    float2 acc[4] = {};

    #pragma unroll
    for (int j = 0; j < K / 256; j++) {
        uint4 next_raw;
        if (j + 1 < K / 256) {
            next_raw = __ldcs(w_row + (j + 1) * 32 + lane);
        }
        const Vector u = *reinterpret_cast<const Vector *>(&sx[j * 32 + lane]);
        const Vector v = *reinterpret_cast<const Vector *>(&raw);
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            const float2 a = __bfloat1622float2(u.a[l]);
            const float2 b = __bfloat1622float2(v.a[l]);
            acc[l].x = fmaf(a.x, b.x, acc[l].x);
            acc[l].y = fmaf(a.y, b.y, acc[l].y);
        }
        raw = next_raw;
    }

    float sum = (acc[0].x + acc[0].y) + (acc[1].x + acc[1].y)
              + (acc[2].x + acc[2].y) + (acc[3].x + acc[3].y);
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) sum += __shfl_xor_sync(~0u, sum, j);
    if (!lane) out[size_t(token) * V + id] = __float2bfloat16(sum);
}
} // namespace fc_head
using namespace fc_head;

extern "C" int refine(cudaStream_t stream, int t, int n, int itemsize,
                      const Vector *x, const Vector *w, const void *idx, bf *out) {
    if (t < 1 || t > 16 || n < 1 || n > 4096) return -1;
    const bool large = (n * t > 512);
    if (large) {
        dim3 g((n + 7) / 8, t);
        if (itemsize == 8)
            correct<int64_t, 8><<<g, 256, 0, stream>>>(x, w, static_cast<const int64_t *>(idx), out, n);
        else if (itemsize == 4)
            correct<int32_t, 8><<<g, 256, 0, stream>>>(x, w, static_cast<const int32_t *>(idx), out, n);
        else
            return -2;
    } else {
        dim3 g((n + 3) / 4, t);
        if (itemsize == 8)
            correct<int64_t, 4><<<g, 128, 0, stream>>>(x, w, static_cast<const int64_t *>(idx), out, n);
        else if (itemsize == 4)
            correct<int32_t, 4><<<g, 128, 0, stream>>>(x, w, static_cast<const int32_t *>(idx), out, n);
        else
            return -2;
    }
    return cudaGetLastError();
}
