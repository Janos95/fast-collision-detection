#include "fast_collision_segments.h"
#include <algorithm>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <memory>

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace {
using U = uint32_t;
constexpr U block = 128;
constexpr U fanout = 4;
constexpr U maxLevels = 17; // ceil(log4(INT_MAX)) + leaves
struct Box {
    float3 low, high;
};
struct UnionBox {
    __host__ __device__ Box operator()(Box a, Box b) const {
        return {{fminf(a.low.x, b.low.x), fminf(a.low.y, b.low.y), fminf(a.low.z, b.low.z)},
                {fmaxf(a.high.x, b.high.x), fmaxf(a.high.y, b.high.y), fmaxf(a.high.z, b.high.z)}};
    }
};

struct Tree {
    Box *level[maxLevels];
    U size[maxLevels];
    U root;
};

__device__ bool overlaps(Box a, Box b) {
    return a.low.x <= b.high.x && a.high.x >= b.low.x && a.low.y <= b.high.y && a.high.y >= b.low.y &&
           a.low.z <= b.high.z && a.high.z >= b.low.z;
}

__device__ float3 load(const float *x, U i) {
    x += 3ull * i;
    return {x[0], x[1], x[2]};
}

__global__ void bounds(U n, const float *x, const U *edges, const float *radius, Box *boxes) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float3 a = load(x, edges[2 * i]), b = load(x, edges[2 * i + 1]);
    float r = radius[i];
    boxes[i] = {
        {__fsub_rd(fminf(a.x, b.x), r), __fsub_rd(fminf(a.y, b.y), r), __fsub_rd(fminf(a.z, b.z), r)},
        {__fadd_ru(fmaxf(a.x, b.x), r), __fadd_ru(fmaxf(a.y, b.y), r), __fadd_ru(fmaxf(a.z, b.z), r)}};
}

__device__ U spread(float a, float b, float lo, float hi) {
    if (!(hi > lo))
        return 0;
    double t = (0.5 * (double(a) + b) - lo) / (double(hi) - lo);
    U v = U(fmin(1023., fmax(0., 1024. * t)));
    v = (v | (v << 16)) & 0x030000ffu;
    v = (v | (v << 8)) & 0x0300f00fu;
    v = (v | (v << 4)) & 0x030c30c3u;
    return (v | (v << 2)) & 0x09249249u;
}

__global__ void keys(U n, const Box *boxes, const Box *world, U *codes, U *ids) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Box b = boxes[i], w = *world;
    codes[i] = spread(b.low.x, b.high.x, w.low.x, w.high.x) |
               (spread(b.low.y, b.high.y, w.low.y, w.high.y) << 1) |
               (spread(b.low.z, b.high.z, w.low.z, w.high.z) << 2);
    ids[i] = i;
}

__global__ void build(U n, const Box *src, Box *dst, const U *order) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * fanout >= n)
        return;
    U first = i * fanout;
    Box box = src[order ? order[first] : first];
    for (U j = first + 1; j < min(n, first + fanout); ++j)
        box = UnionBox{}(box, src[order ? order[j] : j]);
    dst[i] = box;
}

__device__ double3 sub(double3 a, double3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ double3 asDouble(float3 a) { return {a.x, a.y, a.z}; }
__device__ double dot(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ double3 cross(double3 a, double3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// Compare squared distances without reconstructing a projected point.
// A rounded projection parameter can lose even an exact collinear hit.
__device__ bool endpointWithin(double3 w, double3 u, double rr) {
    double t = dot(w, u);
    if (t <= 0.)
        return dot(w, w) <= rr;
    double uu = dot(u, u);
    if (t >= uu) {
        double3 d = sub(w, u);
        return dot(d, d) <= rr;
    }
    double3 area = cross(w, u);
    return dot(area, area) <= rr * uu;
}

// The constrained minimum lies on one of the four parameter boundaries
// or at the interior closest points. Boundary tests cover parallel lines
// and zero-length segments without dividing by their lengths.
__device__ bool closeEnough(float3 a, float3 b, float3 c, float3 d, double radius) {
    double3 u = sub(asDouble(b), asDouble(a)), v = sub(asDouble(d), asDouble(c));
    double3 w = sub(asDouble(c), asDouble(a));
    double rr = radius * radius;
    if (endpointWithin(w, u, rr) || endpointWithin(sub(asDouble(d), asDouble(a)), u, rr) ||
        endpointWithin(sub(asDouble(a), asDouble(c)), v, rr) ||
        endpointWithin(sub(asDouble(b), asDouble(c)), v, rr))
        return true;
    double3 normal = cross(u, v);
    double den = dot(normal, normal);
    if (den == 0.)
        return false;
    double s = dot(cross(w, v), normal), t = dot(cross(w, u), normal);
    if (s < 0. || s > den || t < 0. || t > den)
        return false;
    double h = dot(w, normal);
    return h * h <= rr * den;
}

__global__ void traverse(Tree tree, const U *order, const U *edges, const float *radii, const U *labels,
                         const float *x, U *pairs, U capacity, uint64_t *count) {
    U rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= tree.size[0])
        return;
    U i = order[rank], a = edges[2 * i], b = edges[2 * i + 1];
    Box query = tree.level[0][i];
    // Traverse the implicit 4-ary tree without a per-thread stack.
    // Each unordered pair belongs to its earlier Morton rank.
    U level = tree.root, node = 0;
    for (;;) {
        if (level > 0) {
            U firstRank = uint64_t(rank) >> (2 * level);
            if (node >= firstRank && overlaps(query, tree.level[level][node])) {
                node *= fanout;
                --level;
                continue;
            }
        } else if (node > rank) {
            U j = order[node], c = edges[2 * j], d = edges[2 * j + 1];
            if (a != c && a != d && b != c && b != d && (!labels || labels[i] != labels[j]) &&
                overlaps(query, tree.level[0][j]) &&
                closeEnough(load(x, a), load(x, b), load(x, c), load(x, d), double(radii[i]) + radii[j])) {
                auto slot = atomicAdd(reinterpret_cast<unsigned long long *>(count), 1ull);
                if (slot < capacity) {
                    pairs[2ull * slot] = min(i, j);
                    pairs[2ull * slot + 1ull] = max(i, j);
                }
            }
        }
        while (level < tree.root && ((node + 1) % fanout == 0 || node + 1 == tree.size[level])) {
            node /= fanout;
            ++level;
        }
        if (level == tree.root)
            return;
        ++node;
    }
}

template <class T> bool alloc(T *&dst, size_t n) { return cudaMalloc(&dst, sizeof(T) * n) == cudaSuccess; }
template <class T> bool upload(T *&dst, const T *src, size_t n) {
    return alloc(dst, n) && cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}
} // namespace

struct FcdSegments {
    Tree tree{};
    U *edges = nullptr, *labels = nullptr, *codes = nullptr, *sorted = nullptr, *ids = nullptr,
      *order = nullptr;
    float *radii = nullptr;
    Box *world = nullptr;
    void *scratch = nullptr;
    size_t bytes = 0;
    int device = -1;
    ~FcdSegments() {
        for (auto p : tree.level)
            if (p)
                cudaFree(p);
        for (auto p : {edges, labels, codes, sorted, ids, order})
            if (p)
                cudaFree(p);
        if (radii)
            cudaFree(radii);
        if (world)
            cudaFree(world);
        if (scratch)
            cudaFree(scratch);
    }
    cudaError_t reduce(void *temp, size_t &size, cudaStream_t stream) {
        Box empty = {{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
        return cub::DeviceReduce::Reduce(temp, size, tree.level[0], world, int(tree.size[0]), UnionBox{},
                                         empty, stream);
    }
    cudaError_t sort(void *temp, size_t &size, cudaStream_t stream) {
        return cub::DeviceRadixSort::SortPairs(temp, size, codes, sorted, ids, order, int(tree.size[0]), 0,
                                               30, stream);
    }
};

EXPORT FcdSegments *fcd_cuda_segments_create(U vertices, U n, const U *edges, const float *radii,
                                             const U *labels) {
    if (!vertices || !n || !edges || !radii || n > (1u << 30))
        return nullptr;
    for (U i = 0; i < n; ++i)
        if (edges[2 * i] >= vertices || edges[2 * i + 1] >= vertices || !std::isfinite(radii[i]) ||
            radii[i] < 0)
            return nullptr;
    std::unique_ptr<FcdSegments> det(new (std::nothrow) FcdSegments);
    if (!det || cudaGetDevice(&det->device) != cudaSuccess || !upload(det->edges, edges, 2ull * n) ||
        !upload(det->radii, radii, n) || (labels && !upload(det->labels, labels, n)) ||
        !alloc(det->codes, n) || !alloc(det->sorted, n) || !alloc(det->ids, n) || !alloc(det->order, n) ||
        !alloc(det->world, 1))
        return nullptr;
    Tree &t = det->tree;
    U m = n;
    for (;;) {
        t.size[t.root] = m;
        if (!alloc(t.level[t.root], m))
            return nullptr;
        if (m == 1)
            break;
        m = (m + fanout - 1) / fanout;
        ++t.root;
    }
    size_t a = 0, b = 0;
    if (det->reduce(nullptr, a, nullptr) != cudaSuccess || det->sort(nullptr, b, nullptr) != cudaSuccess)
        return nullptr;
    det->bytes = std::max(a, b);
    if (cudaMalloc(&det->scratch, det->bytes) != cudaSuccess)
        return nullptr;
    // Pageable uploads may return before DMA completes. The first encode
    // may use an unrelated nonblocking stream.
    if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        return nullptr;
    return det.release();
}

EXPORT int fcd_cuda_segments_encode(FcdSegments *d, const float *x, U *pairs, U capacity, uint64_t *count,
                                    cudaStream_t stream) {
    int device;
    if (!d || !x || !count || (capacity && !pairs) || cudaGetDevice(&device) != cudaSuccess ||
        d->device != device)
        return -1;
    Tree &t = d->tree;
    U n = t.size[0], blocks = (n + block - 1) / block;
    if (cudaMemsetAsync(count, 0, sizeof(*count), stream) != cudaSuccess)
        return -1;
    bounds<<<blocks, block, 0, stream>>>(n, x, d->edges, d->radii, t.level[0]);
    size_t bytes = d->bytes;
    if (d->reduce(d->scratch, bytes, stream) != cudaSuccess)
        return -1;
    keys<<<blocks, block, 0, stream>>>(n, t.level[0], d->world, d->codes, d->ids);
    bytes = d->bytes;
    if (d->sort(d->scratch, bytes, stream) != cudaSuccess)
        return -1;
    for (U l = 1; l <= t.root; ++l)
        build<<<(t.size[l] + block - 1) / block, block, 0, stream>>>(t.size[l - 1], t.level[l - 1],
                                                                     t.level[l], l == 1 ? d->order : nullptr);
    traverse<<<blocks, block, 0, stream>>>(t, d->order, d->edges, d->radii, d->labels, x, pairs, capacity,
                                           count);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

EXPORT void fcd_cuda_segments_destroy(FcdSegments *det) { delete det; }
