// SM90+/SM120 Programmatic Dependent Launch (PDL) helpers.
// Enables overlapping producer kernel epilogue/tail waves with consumer kernel
// launch, prologue address math, and read-only static weight prefetches.
// Set FC_NO_PDL=1 in the environment to disable PDL for A/B benchmarking
// without recompiling.
#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <utility>

namespace fc_pdl {

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

inline bool pdl_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("FC_NO_PDL");
        return !(v && v[0] != '\0' && v[0] != '0');
    }();
    return enabled;
}

template <typename Kernel, typename... Args>
inline cudaError_t pdl_launch(dim3 grid, dim3 block, size_t smem,
                              cudaStream_t stream, Kernel k, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl_enabled()) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...);
}

template <int ClusterX, typename Kernel, typename... Args>
inline cudaError_t pdl_launch_cluster(dim3 grid, dim3 block, size_t smem,
                                      cudaStream_t stream, Kernel k, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int n = 0;
    if constexpr (ClusterX > 1) {
        attr[n].id = cudaLaunchAttributeClusterDimension;
        attr[n].val.clusterDim.x = ClusterX;
        attr[n].val.clusterDim.y = 1;
        attr[n].val.clusterDim.z = 1;
        ++n;
    }
    if (pdl_enabled()) {
        attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cfg.attrs = n > 0 ? attr : nullptr;
    cfg.numAttrs = n;
    return cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...);
}

}  // namespace fc_pdl

using fc_pdl::pdl_trigger;
using fc_pdl::pdl_wait;
using fc_pdl::pdl_enabled;
using fc_pdl::pdl_launch;
using fc_pdl::pdl_launch_cluster;
