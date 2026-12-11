#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Standalone benchmark only. One topology per process, fixed for the full trajectory.
struct Lookup {
    const uint32_t *offsets;
    const uint32_t *targets;
    bool guard;
};
static __device__ __constant__ Lookup neighborhood;

static __device__ __forceinline__ bool redirectEdge(uint32_t a, uint32_t b, float d2) {
    if (neighborhood.guard && d2 < 0.0024f * 0.0024f) return false;
    uint32_t q = min(a, b), target = max(a, b);
    uint32_t lo = neighborhood.offsets[q], end = neighborhood.offsets[q + 1];
    if (lo == end || target < neighborhood.targets[lo] || target > neighborhood.targets[end - 1]) return false;
    while (lo < end) {
        uint32_t i = lo + (end - lo) / 2;
        uint32_t id = neighborhood.targets[i];
        if (target == id) return true;
        if (id < target)
            lo = i + 1;
        else
            end = i;
    }
    return false;
}
#define FCD_EE_REDIRECT(a, b, d2) redirectEdge(a, b, d2)
