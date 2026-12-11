#include "redirect.cuh"
#include "topology.hpp"
#include "fcd_internal.cuh"

cudaError_t set_hash_lookup(Lookup);
cudaError_t set_meshlet_lookup(Lookup);

namespace {
uint32_t *storage = nullptr;
const uint2 *ends = nullptr;
const uint32_t *owners = nullptr, *targets = nullptr, *direct = nullptr;
uint32_t total = 0;

__global__ void appendLocal(const float3 *pos, const uint2 *edges, const uint32_t *from, const uint32_t *to,
                            const uint32_t *one, uint32_t n, float radius2, uint32_t *a, uint32_t *b,
                            uint32_t *counts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t e = from[i], f = to[i];
    const uint2 p = edges[e], q = edges[f];
    const float3 p0 = pos[p.x], p1 = pos[p.y], q0 = pos[q.x], q1 = pos[q.y];
    float limit = one[i] ? fminf(fcd::LOCAL_CREASE_R2, radius2) : radius2;
    using namespace fcd;
    if (fcd_box_dist_sq(f3_min(p0, p1), f3_max(p0, p1), f3_min(q0, q1), f3_max(q0, q1)) >= limit) return;
    float3 d = f3_sub(p1, p0);
    float len = f3_dot(d, d);
    float dist = fcd_edge_dist_sq_branchless(p0, d, len, len > 1.e-12f ? 1.0f / len : 0.0f, q0, f3_sub(q1, q0));
    if (dist < limit) {
        uint32_t slot = atomicAdd(counts + 1, 1u);
        a[slot] = e;
        b[slot] = f;
    }
}
} // namespace

// Single GPU and one active detector. Replace the lookup only between trajectories.
// 1,2 split. 3 removes two-ring candidates except those within the crease distance.
extern "C" int configure_rings(uint32_t vertices, uint32_t n, const uint32_t *edges, int policy) try {
    if (policy < 1 || policy > 3 || !edges) return -1;
    if (cudaDeviceSynchronize() != cudaSuccess || cudaFree(storage) != cudaSuccess) return -1;
    storage = nullptr;
    rings::Neighborhood t(vertices, n, edges, policy == 1 ? 1 : 2);
    auto count = uint32_t(t.targets.size());
    std::vector<uint32_t> data(edges, edges + 2ull * n);
    for (auto p : {&t.offsets, &t.targets, &t.owners, &t.direct})
        data.insert(data.end(), p->begin(), p->end());
    if (cudaMalloc(&storage, data.size() * 4) != cudaSuccess ||
        cudaMemcpy(storage, data.data(), data.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;
    ends = reinterpret_cast<const uint2 *>(storage);
    const auto offsets = storage + 2ull * n;
    targets = offsets + n + 1;
    owners = targets + count;
    direct = owners + count;
    Lookup table{offsets, targets, policy == 3};
    if (set_hash_lookup(table) != cudaSuccess || set_meshlet_lookup(table) != cudaSuccess) return -1;
    total = policy == 3 ? 0u : count;
    return int(total);
} catch (...) {
    return -1;
}

// The caller reserves one extra slot per static pair beyond the main detector's maximum.
extern "C" int append_rings(const float *positions, float radius, uint32_t *a, uint32_t *b, uint32_t *counters,
                            uint32_t extra, cudaStream_t stream) {
    if (!total) return 0;
    if (extra < total) return -1;
    appendLocal<<<(total + 127) / 128, 128, 0, stream>>>(reinterpret_cast<const float3 *>(positions), ends,
                                                         owners, targets, direct, total, radius * radius, a, b,
                                                         counters);
    return int(cudaGetLastError());
}
