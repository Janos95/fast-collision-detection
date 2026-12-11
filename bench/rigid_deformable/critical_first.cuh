#pragma once

// Benchmark variant only. Body vertices occupy up to three contiguous ranges.
// Set once per scene before creating the detector. This is module-wide state,
// so the benchmark runs one detector per library and never mixes scenes.
__device__ __constant__ uint2 bodyEnds;
extern "C" __declspec(dllexport) int fcd_budget_bodies(unsigned end0, unsigned end1) {
    const uint2 ends = make_uint2(end0,end1);
    return static_cast<int>(cudaMemcpyToSymbol(bodyEnds,&ends,sizeof(ends)));
}

struct CriticalFirst {
    float critical;
    uint32_t priority = 0u;

    __device__ __forceinline__ bool cross(uint32_t a, uint32_t b) const {
        return ((a < bodyEnds.x) != (b < bodyEnds.x)) ||
               ((a < bodyEnds.y) != (b < bodyEnds.y));
    }
    __device__ __forceinline__ bool preferred(float d2, uint32_t a, uint32_t b) const {
        return d2 < critical && cross(a,b);
    }
    __device__ __forceinline__ void mark(uint32_t i, bool value) {
        priority = (priority & ~(1u << i)) | (uint32_t(value) << i);
    }
    __device__ __forceinline__ bool beats(uint32_t w, float old, float d2, bool p) const {
        const bool oldPreferred = ((priority >> w) & 1u) != 0;
        return p == oldPreferred ? d2 < old : p;
    }
    template<int K>
    __device__ __forceinline__ uint32_t worst(const float (&d)[K], float& cutoff) const {
        uint32_t w = 0;
        #pragma unroll
        for (uint32_t i = 1; i < K; ++i) {
            const bool oldPreferred = ((priority >> w) & 1u) != 0;
            const bool preferred = ((priority >> i) & 1u) != 0;
            if (oldPreferred != preferred ? oldPreferred : d[i] > d[w]) w = i;
        }
        // While any ordinary contact remains, a more distant critical contact
        // can still replace it. Never shrink the traversal past that frontier.
        cutoff = ((priority >> w) & 1u) ? d[w] : fmaxf(critical,d[w]);
        return w;
    }
};
