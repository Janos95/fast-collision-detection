// Only linked by the diagnostic executable. A single detector runs synchronously.
// Watch all members of each EE reference tie group, including cutoff ties.
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

struct Watch {
    const uint32_t* offsets;
    const uint32_t* targets;
    uint32_t* seen;
};
static __device__ Watch watch;

static __device__ __forceinline__ void observe(uint32_t query, uint32_t candidate) {
    if (!watch.offsets) return;
    for (uint32_t i = watch.offsets[query]; i < watch.offsets[query + 1]; ++i) {
        if (watch.targets[i] == candidate) atomicExch(watch.seen + i, 1u);
    }
}

#define FCD_EE_OBSERVE(e, oe) observe(e, oe)
// clang-format off
#include "../../cuda/src/st_knn.cu"
// clang-format on
static_assert(fcd::CAND_STRIDE == 4, "the observer covers the four-slot path only");
static_assert(!fcd::EE_BOTH_SIDES, "expected canonical ownership");

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

static uint32_t* buffer = nullptr;

void beginTrace(uint32_t edges, const uint32_t* offsets, const uint32_t* targets) {
    size_t n = offsets[edges];
    if (!n) return;
    check(cudaMalloc(&buffer, (edges + 1 + 2 * n) * sizeof(uint32_t)));
    auto* ids = buffer + edges + 1;
    check(cudaMemcpy(buffer, offsets, (edges + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(ids, targets, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    check(cudaMemset(ids + n, 0, n * sizeof(uint32_t)));
    Watch w{buffer, ids, ids + n};
    check(cudaMemcpyToSymbol(watch, &w, sizeof(w)));
}

void endTrace(uint32_t edges, size_t n, uint32_t* flags) {
    if (!n) return;
    Watch empty{};
    check(cudaMemcpyToSymbol(watch, &empty, sizeof(empty)));
    check(cudaMemcpy(flags, buffer + edges + 1 + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(cudaFree(buffer));
    buffer = nullptr;
}
