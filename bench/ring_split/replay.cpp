// Replay the same positions in stock and experimental libraries. Each executable
// uses a single device. Setup, validation and oracle work are outside GPU events.
#include "reference.hpp"
#include "fast_collision_cuda.h"
#include <iostream>
#include <map>
#include <memory>

#ifdef SPLIT_REPLAY
extern "C" int configure_rings(uint32_t, uint32_t, const uint32_t *, int);
extern "C" int append_rings(const float *, float, uint32_t *, uint32_t *, uint32_t *, uint32_t, cudaStream_t);
#endif

using namespace rings;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    Ids read(size_t n) const {
        Ids v(n);
        if (n) check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Match {
    size_t hits = 0, slots = 0;
    Match(const std::vector<TieGroup> &groups, const audit::Keys &found) {
        for (auto &g : groups) {
            int n = 0;
            for (auto k : g.members)
                n += int(found.count(k));
            slots += g.slots;
            hits += std::min(g.slots, n);
        }
    }
};

void replay(const Scenario &s, const fcd::CollisionMesh &m, const char *arm, int policy,
            const std::map<int, Reference> &refs, const float *frames) {
    unsigned extra = 0;
#ifdef SPLIT_REPLAY
    int count = configure_rings(m.vertexCount, m.edgeCount, m.edges.data(), policy == Tight2 ? Split2 : policy);
    require(count >= 0, "setup failed");
    extra = unsigned(count);
#endif
    FcdConfig cfg{};
    fcd_default_config(std::string(arm) == "hash" ? FCD_BACKEND_ST_KNN : FCD_BACKEND_MESHLET_KNN, s.queryRadius,
                       &cfg);
    cfg.meshlet_high_recall = std::string(arm) == "meshlet-high";
    cfg.hash_stride = 2;
    std::unique_ptr<FcdDetector, decltype(&fcd_destroy)> det(
        fcd_create(m.restPositions.data(), m.vertexCount, m.faces.data(), m.faceCount, &cfg), fcd_destroy);
    require(det != nullptr && fcd_edge_count(det.get()) == m.edgeCount, "bad detector");
    Ids edges(m.edges.size());
    fcd_get_edges(det.get(), edges.data());
    require(edges == m.edges, "edge order changed");
    uint32_t vt, ee;
    fcd_get_pair_capacity(det.get(), &vt, &ee);
    require(ee >= m.edgeCount * FCD_ST_KNN_SLOTS && vt >= m.vertexCount * FCD_ST_KNN_SLOTS, "output capacity");
    Device<uint32_t> v(vt), f(vt), a(ee + extra), b(ee + extra), counts(2);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto step = [&](int t) {
        const float *pos = frames + size_t(t) * s.restPos.size();
        require(fcd_cuda_encode_detect(det.get(), pos, s.queryRadius, v.p, f.p, a.p, b.p, counts.p, 0, 0,
                                       stream) == 1,
                "encode failed");
#ifdef SPLIT_REPLAY
        if (extra)
            require(append_rings(pos, policy == Tight2 ? std::min(s.queryRadius, 0.0024f) : s.queryRadius, a.p,
                                 b.p, counts.p, extra, stream) == 0,
                    "local pass failed");
#endif
    };
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    std::vector<double> ms;
    for (int repeat = 0; repeat < 6; ++repeat) {
        fcd_reset(det.get());
        check(cudaDeviceSynchronize());
        for (int t = 0; t < s.steps; ++t) {
            if (t == 5) check(cudaEventRecord(begin, stream));
            step(t);
        }
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, begin, end));
        if (repeat) ms.push_back(elapsed / (s.steps - 5));
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    std::sort(ms.begin(), ms.end());
    fcd_reset(det.get());
    check(cudaDeviceSynchronize());
    for (int t = 0; t < s.steps; ++t) {
        step(t);
        auto it = refs.find(t);
        if (it == refs.end()) continue;
        check(cudaStreamSynchronize(stream));
        auto &ref = it->second;
        auto n = counts.read(2);
        require(n[0] <= vt && n[1] <= ee + extra, "truncated output");
        auto lo = a.read(n[1]), hi = b.read(n[1]);
        audit::Keys pairs;
        pairs.reserve(n[1]);
        size_t local = 0, direct = 0;
        for (size_t i = 0; i < lo.size(); ++i) {
            uint32_t e = lo[i], g = hi[i];
            require(e < g && g < m.edgeCount, "bad owner");
            for (int u : {0, 1})
                for (int w : {0, 1})
                    require(m.edges[2 * e + u] != m.edges[2 * g + w], "incident pair");
            uint64_t key = oracle::packKey(e, g);
            require(pairs.insert(key).second, "duplicate pair");
            local += ref.local.count(key);
            direct += ref.direct.count(key);
        }
        auto orig = Match(ref.original, pairs), far = Match(ref.distant, pairs);
        std::cout << s.name << ',' << t << ',' << FCD_ST_KNN_SLOTS << ',' << arm << ',' << names[policy] << ','
                  << n[1] << ',' << orig.slots << ',' << orig.hits << ',' << far.slots << ',' << far.hits << ','
                  << ref.local.size() << ',' << local << ',' << ref.direct.size() << ',' << direct << ','
                  << ms.front() << ',' << ms[2] << ',' << ms.back() << '\n';
    }
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    std::cout.flush();
}

int main() try {
    std::cout << "scene,step,k,arm,policy,emitted,original,original_hits,far,far_hits,local,local_hits,direct,"
                 "direct_hits,min_ms,median_ms,max_ms\n";
    for (const auto &s : makeScenarios())
        if (selected(s)) {
            auto m =
                fcd::CollisionMesh(s.restPos.data(), s.restPos.size() / 3, s.faces.data(), s.faces.size() / 3);
            const auto size = s.restPos.size();
            Device<float> frames(size * s.steps);
            std::map<int, Reference> refs;
            {
                Neighborhood two(m.vertexCount, m.edgeCount, m.edges.data(), 2);
                audit::Topology top(m, s.queryRadius);
                for (int i = 0; i < s.steps; ++i) {
                    auto frame = s.makeFrame(i);
                    check(cudaMemcpy(frames.p + size_t(i) * size, frame.data(), size * sizeof(float),
                                     cudaMemcpyHostToDevice));
                    if (std::find(s.evalSteps.begin(), s.evalSteps.end(), i) != s.evalSteps.end())
                        refs.try_emplace(i, top, two, frame, s.queryRadius);
                }
            }
            for (auto arm : {"hash", "meshlet", "meshlet-high"}) {
#ifdef SPLIT_REPLAY
                for (int policy : {Split1, Split2, Guard2, Tight2})
#else
                for (int policy : {Stock})
#endif
                    replay(s, m, arm, policy, refs, frames.p);
            }
        }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
