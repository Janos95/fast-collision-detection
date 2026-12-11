// Included after the width-specific FastCollisionCudaEngine definition.
#include "split_search.cuh"
namespace fcd {
struct Search final : SplitSearch {
    FastCollisionCudaEngine engine;
    Search(const CollisionMesh &mesh, const std::vector<uint32_t> &ids, bool external, const FcdConfig &cfg)
        : engine(mesh, ids, external, cfg) {}
    bool reset() override { return engine.reset(); }
    bool detect(const float *p, FcdContactPairs &o) override {
        FcdDetectStats stats{};
        if (engine.detectRaw(p, 0, o.vt_v, o.vt_f, o.ee_0, o.ee_1, &stats))
            return false;
        o.counts[0] = stats.vt_count;
        o.counts[1] = stats.ee_count;
        return true;
    }
    bool encode(const float *p, FcdContactPairs &o, cudaStream_t stream) override {
        return engine.encodeDetect(p, 0, o.vt_v, o.vt_f, o.ee_0, o.ee_1, o.counts, 0, 0, stream) == 1;
    }
};
} // namespace fcd
#if FCD_ST_KNN_SLOTS == 4
std::unique_ptr<SplitSearch> makeSearch4(
#else
std::unique_ptr<SplitSearch> makeSearch8(
#endif
    const fcd::CollisionMesh &mesh, const std::vector<uint32_t> &ids, bool external, const FcdConfig &cfg) {
    auto search = std::make_unique<fcd::Search>(mesh, ids, external, cfg);
    if (!search->engine.valid)
        return nullptr;
    return search;
}
