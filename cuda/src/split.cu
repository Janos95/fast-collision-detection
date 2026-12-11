#include "split_search.cuh"
#include <algorithm>
#include <cmath>

#define EXPORT extern "C" __attribute__((visibility("default")))

struct FcdSplitDetector {
    fcd::CollisionMesh mesh;
    std::vector<uint32_t> ids;
    std::unique_ptr<SplitSearch> self, external;
    cudaEvent_t ready = nullptr, done = nullptr;
    int device = -1;

    FcdSplitDetector(const float *p, unsigned v, const unsigned *f, unsigned n, const unsigned *labels)
        : mesh(p, v, f, n), ids(labels, labels + v) {}
    ~FcdSplitDetector() {
        if (ready)
            cudaEventDestroy(ready);
        if (done)
            cudaEventDestroy(done);
    }

    bool current() const {
        int id;
        return cudaGetDevice(&id) == cudaSuccess && id == device;
    }

    bool init(std::unique_ptr<SplitSearch> &search, const FcdContactSearch *spec, bool cross) {
        if (!spec)
            return true;
        if (spec->meshlet_high_recall > 1 ||
            (spec->meshlet_high_recall && spec->backend != FCD_BACKEND_MESHLET_KNN) ||
            (spec->backend != FCD_BACKEND_ST_KNN && spec->backend != FCD_BACKEND_MESHLET_KNN) ||
            (spec->k != 4 && spec->k != 8) || !spec->stride || !std::isfinite(spec->query_radius) ||
            spec->query_radius <= 0)
            return false;
        FcdConfig cfg{spec->backend,
                      spec->query_radius,
                      mesh.vertexCount * spec->k,
                      mesh.edgeCount * spec->k,
                      spec->stride,
                      1,
                      spec->meshlet_high_recall};
        search = (spec->k == 4 ? makeSearch4 : makeSearch8)(mesh, ids, cross, cfg);
        return bool(search);
    }
};

EXPORT FcdSplitDetector *fcd_cuda_split_create(const float *rest, uint32_t v, const uint32_t *faces,
                                               uint32_t n, const uint32_t *ids, const FcdContactSearch *self,
                                               const FcdContactSearch *external) {
    if (!rest || !v || !n || !faces || !ids || (!self && !external) || v > UINT32_MAX / 8 ||
        n > UINT32_MAX / 24 || !fcd::CollisionMesh::facesAreInRange(faces, n, v) ||
        !fcd::CollisionMesh::positionsAreFinite(rest, v))
        return nullptr;
    for (uint32_t i = 0; i < 3 * n; i += 3) {
        if (ids[faces[i]] != ids[faces[i + 1]] || ids[faces[i]] != ids[faces[i + 2]])
            return nullptr;
    }
    try {
        auto d = std::make_unique<FcdSplitDetector>(rest, v, faces, n, ids);
        if (cudaGetDevice(&d->device) != cudaSuccess || !d->init(d->self, self, false) ||
            !d->init(d->external, external, true))
            return nullptr;
        if (self && external &&
            (cudaEventCreateWithFlags(&d->ready, cudaEventDisableTiming) != cudaSuccess ||
             cudaEventCreateWithFlags(&d->done, cudaEventDisableTiming) != cudaSuccess))
            return nullptr;
        return d.release();
    } catch (...) {
        return nullptr;
    }
}

EXPORT uint32_t fcd_cuda_split_edges(const FcdSplitDetector *d, uint32_t *edges) {
    if (!d)
        return 0;
    if (edges)
        std::copy(d->mesh.edges.begin(), d->mesh.edges.end(), edges);
    return d->mesh.edgeCount;
}

static bool valid(const std::unique_ptr<SplitSearch> &search, const FcdContactPairs *o) {
    return search ? o && o->vt_v && o->vt_f && o->ee_0 && o->ee_1 && o->counts : !o;
}

EXPORT int fcd_cuda_split_detect(FcdSplitDetector *d, const float *p, FcdContactPairs *a,
                                 FcdContactPairs *b) {
    if (!d || !p || !d->current() || !valid(d->self, a) || !valid(d->external, b))
        return -1;
    if (a && !d->self->detect(p, *a))
        return -1;
    if (b && !d->external->detect(p, *b))
        return -1;
    return 0;
}

EXPORT int fcd_cuda_split_encode(FcdSplitDetector *d, const float *p, FcdContactPairs *a, FcdContactPairs *b,
                                 cudaStream_t primary, cudaStream_t other) {
    if (!d || !p || !d->current() || !valid(d->self, a) || !valid(d->external, b))
        return -1;
    const bool fork = a && b && primary != other;
    if (fork && (cudaEventRecord(d->ready, primary) != cudaSuccess ||
                 cudaStreamWaitEvent(other, d->ready, 0) != cudaSuccess))
        return -1;
    if (a && !d->self->encode(p, *a, primary))
        return -1;
    if (b && !d->external->encode(p, *b, fork ? other : primary))
        return -1;
    if (fork && (cudaEventRecord(d->done, other) != cudaSuccess ||
                 cudaStreamWaitEvent(primary, d->done, 0) != cudaSuccess))
        return -1;
    return 0;
}

EXPORT int fcd_cuda_split_reset(FcdSplitDetector *d) {
    if (!d || !d->current())
        return -1;
    if (d->self && !d->self->reset())
        return -1;
    if (d->external && !d->external->reset())
        return -1;
    return 0;
}

EXPORT void fcd_cuda_split_destroy(FcdSplitDetector *d) { delete d; }
