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

namespace {
struct Temporal {
    U groups = 0, budget = 0;
    float padding = 0;
    Box *loose = nullptr, *groupBox = nullptr;
    uint64_t *stamp = nullptr, *clock = nullptr;
    U *degree = nullptr;
    FcdSegmentTile *rows = nullptr, *active = nullptr;
    U *numActive = nullptr;
    ~Temporal() {
        if (loose)
            cudaFree(loose);
        if (groupBox)
            cudaFree(groupBox);
        if (stamp)
            cudaFree(stamp);
        if (clock)
            cudaFree(clock);
        if (degree)
            cudaFree(degree);
        if (rows)
            cudaFree(rows);
        if (active)
            cudaFree(active);
        if (numActive)
            cudaFree(numActive);
    }
};
} // namespace

struct FcdSegments {
    std::unique_ptr<Temporal> temporal;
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

namespace {
struct Cache {
    U n, groups, budget;
    float padding;
    Box *loose, *groupBox;
    uint64_t *stamp, *clock;
    U *degree;
    FcdSegmentTile *rows;
};
__global__ void tick(uint64_t *clock) { ++*clock; }

__device__ bool contains(Box a, Box b) {
    return a.low.x <= b.low.x && a.low.y <= b.low.y && a.low.z <= b.low.z && a.high.x >= b.high.x &&
           a.high.y >= b.high.y && a.high.z >= b.high.z;
}

// Refresh all eight bounds together. Every live segment stays within its
// cached envelope even when the next sample jumps arbitrarily far.
__global__ void refresh(Cache c, const Box *tight) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U g = i / 8;
    if (g >= c.groups)
        return;
    bool valid = i < c.n;
    Box b = tight[min(i, c.n - 1)];
    U lanes = 0xffu << (threadIdx.x % 32 / 8 * 8);
    if (!__any_sync(lanes, !c.stamp[g] || (valid && !contains(c.loose[i], b))))
        return;
    float p = c.padding;
    Box r = {{__fsub_rd(b.low.x, p), __fsub_rd(b.low.y, p), __fsub_rd(b.low.z, p)},
             {__fadd_ru(b.high.x, p), __fadd_ru(b.high.y, p), __fadd_ru(b.high.z, p)}};
    if (valid)
        c.loose[i] = r;
    for (int d = 4; d; d /= 2) {
        Box other = {{__shfl_down_sync(lanes, r.low.x, d, 8), __shfl_down_sync(lanes, r.low.y, d, 8),
                      __shfl_down_sync(lanes, r.low.z, d, 8)},
                     {__shfl_down_sync(lanes, r.high.x, d, 8), __shfl_down_sync(lanes, r.high.y, d, 8),
                      __shfl_down_sync(lanes, r.high.z, d, 8)}};
        r = UnionBox{}(r, other);
    }
    if (i % 8 == 0) {
        c.groupBox[g] = r;
        c.stamp[g] = *c.clock;
    }
}

// The meshlet refreshed most recently owns the pair. A tie goes to the
// lower ID. A refresh thus invalidates stale entries in other rows without
// modifying those rows or relying on a host-side update counter.
__device__ bool owns(Cache c, U g, U h) {
    return c.stamp[g] > c.stamp[h] || (c.stamp[g] == c.stamp[h] && g <= h);
}
__global__ void discover(Cache c, const U *edges, const U *labels) {
    U g = blockIdx.x;
    if (c.stamp[g] != *c.clock)
        return;
    __shared__ U size;
    if (!threadIdx.x)
        size = 0;
    __syncthreads();
    FcdSegmentTile *row = c.rows + g * c.budget;
    Box box = c.groupBox[g];
    for (U h = threadIdx.x; h < c.groups; h += blockDim.x) {
        if (overlaps(box, c.groupBox[h]) && owns(c, g, h)) {
            U slot = atomicAdd(&size, 1u);
            if (slot < c.budget)
                row[slot].second = 8 * h;
        }
    }
    __syncthreads();
    if (!threadIdx.x)
        c.degree[g] = size;
    // Two warps cover one tile. Store their bit masks separately in
    // shared memory, then publish a single 64-bit mask.
    __shared__ U bits[block / 32];
    for (U base = 0; base < min(size, c.budget); base += block / 64) {
        U slot = base + threadIdx.x / 64;
        bool live = slot < min(size, c.budget);
        U first = 8 * g, second = live ? row[slot].second : 0;
        U i = first + (threadIdx.x % 64) / 8, j = second + threadIdx.x % 8;
        bool keep = live && i < c.n && j < c.n && (first != second || i < j);
        if (keep) {
            U a = edges[2 * i], b = edges[2 * i + 1], u = edges[2 * j], v = edges[2 * j + 1];
            keep = a != u && a != v && b != u && b != v && (!labels || labels[i] != labels[j]) &&
                   overlaps(c.loose[i], c.loose[j]);
        }
        U mask = __ballot_sync(0xffffffffu, keep);
        if (threadIdx.x % 32 == 0)
            bits[threadIdx.x / 32] = mask;
        __syncthreads();
        if (live && threadIdx.x % 64 == 0) {
            U w = threadIdx.x / 32;
            row[slot].first = first;
            row[slot].mask = bits[w] | (uint64_t(bits[w + 1]) << 32);
        }
        __syncthreads();
    }
}

__global__ void compact(Cache c, FcdSegmentTile *dst, U capacity, U *count) {
    U g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (g >= c.groups)
        return;
    U n = c.degree[g];
    if (n > c.budget)
        return;
    for (U base = 0; base < n; base += 32) {
        U k = base + lane;
        FcdSegmentTile tile{};
        if (k < n)
            tile = c.rows[g * c.budget + k];
        bool valid = tile.mask && owns(c, g, tile.second / 8);
        U ballot = __ballot_sync(0xffffffffu, valid);
        if (!ballot)
            continue;
        U start = 0;
        if (!lane)
            start = atomicAdd(count, __popc(ballot));
        U slot = __shfl_sync(0xffffffffu, start, 0) + __popc(ballot & ((1u << lane) - 1u));
        if (valid && slot < capacity)
            dst[slot] = tile;
    }
}

__global__ void recheck(const FcdSegmentTile *tiles, const U *nTiles, const float *x, const U *edges,
                        const float *radii, U *pairs, U capacity, uint64_t *count) {
    // Assign a quarter warp to a tile and visit only populated bits.
    // Most tiles are sparse. Repack the hits across the whole warp.
    U lane = threadIdx.x % 32;
    for (uint64_t base = uint64_t(blockIdx.x * blockDim.x + (threadIdx.x / 32) * 32) / 8; base < *nTiles;
         base += gridDim.x * blockDim.x / 8) {
        uint64_t k = base + lane / 8;
        FcdSegmentTile tile{};
        if (k < *nTiles)
            tile = tiles[k];
        U low = U(tile.mask), high = U(tile.mask >> 32), nlow = __popc(low);
        U n = nlow + __popc(high);
        for (U r = lane % 8; __any_sync(0xffffffffu, r < n); r += 8) {
            U i = 0, j = 0;
            bool hit = false;
            if (r < n) {
                U bit = r < nlow ? __fns(low, 0, r + 1) : 32 + __fns(high, 0, r - nlow + 1);
                i = tile.first + bit / 8;
                j = tile.second + bit % 8;
                hit = closeEnough(load(x, edges[2 * i]), load(x, edges[2 * i + 1]), load(x, edges[2 * j]),
                                  load(x, edges[2 * j + 1]), double(radii[i]) + radii[j]);
            }
            U ballot = __ballot_sync(0xffffffffu, hit);
            if (!ballot)
                continue;
            unsigned long long start = 0;
            if (!lane)
                start = atomicAdd(reinterpret_cast<unsigned long long *>(count),
                                  static_cast<unsigned long long>(__popc(ballot)));
            auto slot = __shfl_sync(0xffffffffu, start, 0) + __popc(ballot & ((1u << lane) - 1));
            if (hit && slot < capacity) {
                pairs[2 * slot] = min(i, j);
                pairs[2 * slot + 1] = max(i, j);
            }
        }
    }
}

__global__ void checkOverflow(Cache c, U *tileCount, uint64_t *pairCount) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.groups && c.degree[i] > c.budget) {
        if (pairCount)
            atomicExch(reinterpret_cast<unsigned long long *>(pairCount), ~0ull);
        else
            atomicExch(tileCount, UINT32_MAX);
    }
}
} // namespace

EXPORT int fcd_cuda_segments_enable_temporal(FcdSegments *d, float padding, U budget) {
    int dev;
    if (!d || d->temporal || padding < 0 || !std::isfinite(padding) || !budget ||
        cudaGetDevice(&dev) != cudaSuccess || dev != d->device)
        return -1;
    std::unique_ptr<Temporal> t(new (std::nothrow) Temporal);
    if (!t)
        return -1;
    U n = d->tree.size[0], groups = (n + 7) / 8;
    budget = std::min(groups, budget);
    if (budget >= (UINT32_MAX / groups))
        return -1;
    t->groups = groups;
    t->budget = budget;
    t->padding = padding;
    if (!alloc(t->loose, n) || !alloc(t->groupBox, groups) || !alloc(t->stamp, groups) ||
        !alloc(t->clock, 1) || !alloc(t->degree, groups) || !alloc(t->numActive, 1) ||
        !alloc(t->rows, groups * budget) || !alloc(t->active, groups * budget) ||
        cudaMemset(t->clock, 0, sizeof(uint64_t)) != cudaSuccess ||
        cudaMemset(t->stamp, 0, groups * sizeof(uint64_t)) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        return -1;
    d->temporal = std::move(t);
    return 0;
}

static int encodeCached(FcdSegments *d, const float *x, FcdSegmentTile *tiles, U *pairs, U cap, U *tileCount,
                        uint64_t *pairCount, cudaStream_t stream) {
    int dev;
    if (!d || !d->temporal || !x || cudaGetDevice(&dev) != cudaSuccess || dev != d->device)
        return -1;
    Temporal &t = *d->temporal;
    Cache c{d->tree.size[0], t.groups, t.budget, t.padding, t.loose,
            t.groupBox,      t.stamp,  t.clock,  t.degree,  t.rows};
    if (pairCount) {
        tileCount = t.numActive;
        tiles = t.active;
        if (cudaMemsetAsync(pairCount, 0, sizeof(*pairCount), stream) != cudaSuccess)
            return -1;
    }
    if (cudaMemsetAsync(tileCount, 0, sizeof(*tileCount), stream) != cudaSuccess)
        return -1;
    tick<<<1, 1, 0, stream>>>(t.clock);
    U blocks = (c.n + block - 1) / block;
    bounds<<<blocks, block, 0, stream>>>(c.n, x, d->edges, d->radii, d->tree.level[0]);
    refresh<<<blocks, block, 0, stream>>>(c, d->tree.level[0]);
    discover<<<c.groups, block, 0, stream>>>(c, d->edges, d->labels);
    compact<<<(c.groups + block / 32 - 1) / (block / 32), block, 0, stream>>>(
        c, tiles, pairCount ? c.groups * c.budget : cap, tileCount);
    if (pairCount)
        recheck<<<std::min(4096u, c.groups), block, 0, stream>>>(tiles, tileCount, x, d->edges, d->radii,
                                                                 pairs, cap, pairCount);
    checkOverflow<<<(c.groups + block - 1) / block, block, 0, stream>>>(c, tileCount, pairCount);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

EXPORT int fcd_cuda_segments_candidates(FcdSegments *d, const float *x, FcdSegmentTile *tiles, U cap,
                                        U *count, cudaStream_t stream) {
    if (!count || (cap && !tiles))
        return -1;
    return encodeCached(d, x, tiles, nullptr, cap, count, nullptr, stream);
}
EXPORT int fcd_cuda_segments_encode_temporal(FcdSegments *d, const float *x, U *pairs, U cap, uint64_t *count,
                                             cudaStream_t stream) {
    if (!count || (cap && !pairs))
        return -1;
    return encodeCached(d, x, nullptr, pairs, cap, nullptr, count, stream);
}
