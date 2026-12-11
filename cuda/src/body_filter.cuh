#pragma once

#ifdef BODY_CROSS
#include "body.cuh" // Fixed-label benchmark specialization
#endif

namespace fcd {
struct BodyFilter {
#ifdef FCD_SPLIT
    const uint32_t* ids;
    bool external;
    __device__ bool accepts(uint32_t a, uint32_t b) const {
        return (ids[a] != ids[b]) == external;
    }
#elif defined(BODY_CROSS)
    static constexpr bool external = BODY_CROSS;
    __device__ bool accepts(uint32_t a, uint32_t b) const { return acceptBody(a, b); }
#else
    static constexpr bool external = false;
    __device__ bool accepts(uint32_t, uint32_t) const { return true; }
#endif
};

__device__ inline BodyFilter bodyFilter(const StCudaParams& u) {
#ifdef FCD_SPLIT
    return {u.bodyIds, u.external};
#else
    return {};
#endif
}
} // namespace fcd
