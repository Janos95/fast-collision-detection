// Only observe the host allocator in the detector translation unit. Kernels,
// pair buffers and the production implementation are unchanged.
#include <cuda_runtime.h>
#include <cstdlib>
#include <unordered_map>

namespace {
std::unordered_map<void*, size_t> buffers;
size_t live = 0, peak = 0;
template<class T> cudaError_t allocate(T** p, size_t bytes) {
    auto status = cudaMalloc(p, bytes);
    if (status == cudaSuccess) {
        if (!buffers.emplace(*p, bytes).second) std::abort();
        live += bytes;
        if (live > peak) peak = live;
    }
    return status;
}
cudaError_t trackedFree(void* p) {
    if (p) {
        live -= buffers.at(p);
        buffers.erase(p);
    }
    return cudaFree(p);
}
}
extern "C" size_t peakDeviceBytes() { return peak; }
extern "C" size_t liveDeviceBytes() { return live; }

#define cudaMalloc(p, n) ::allocate(p, n)
#define cudaFree(p) ::trackedFree(p)
#include "../../cuda/src/fast_collision_engine.cu"
#undef cudaMalloc
#undef cudaFree
