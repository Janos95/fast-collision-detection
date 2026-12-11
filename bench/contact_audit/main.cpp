// No timing. Feed each detector the same sequence via the public synchronous API.
#include "audit.hpp"
#include "../scenes.hpp"
#include "fast_collision.h"
#include <deque>
#include <iostream>
#include <memory>

using namespace audit;
#ifdef FCD_TRACE
void beginTrace(uint32_t, const uint32_t*, const uint32_t*);
void endTrace(uint32_t, size_t, uint32_t*);
#endif

struct Mode {
    const char* name;
    FcdBackend backend;
    unsigned stride;
};
struct Frame {
    Keys vt, ee, offered;
};

struct Detector {
    Mode mode;
    const fcd::CollisionMesh& mesh;
    std::unique_ptr<FcdDetector, decltype(&fcd_destroy)> det{nullptr, fcd_destroy};
    Ids v, f, a, b;
    std::deque<Frame> history;

    Detector(Mode config, const fcd::CollisionMesh& m, float r) : mode(config), mesh(m) {
        FcdConfig cfg{};
        fcd_default_config(mode.backend, r, &cfg);
        cfg.hash_stride = mode.stride;
        det.reset(fcd_create(m.restPositions.data(), m.vertexCount, m.faces.data(), m.faceCount, &cfg));
        require(det != nullptr, "detector creation failed");
        if (mode.backend == FCD_BACKEND_ST_KNN && mode.stride == 6) fcd_set_fast_budget(det.get(), 1);
        require(fcd_edge_count(det.get()) == m.edgeCount, "edge count mismatch");
        Ids edges(m.edges.size());
        fcd_get_edges(det.get(), edges.data());
        require(edges == m.edges, "edge ID mismatch");
        uint32_t vt, ee;
        fcd_get_pair_capacity(det.get(), &vt, &ee);
        v.resize(vt);
        f.resize(vt);
        a.resize(ee);
        b.resize(ee);
        fcd_reset(det.get());
    }

    bool tracing() const {
#ifdef FCD_TRACE
        return mode.backend == FCD_BACKEND_ST_KNN;
#else
        return false;
#endif
    }

    void step(const std::vector<float>& pos, float r, [[maybe_unused]] const ExactOracleResult* ref) {
        history.emplace_back();
        if (history.size() > 4) history.pop_front();
        auto& frame = history.back();
#ifdef FCD_TRACE
        Ids offsets, targets;
        if (tracing() && ref) {
            offsets.resize(mesh.edgeCount + 1);
            uint32_t last = 0;
            for (const auto& g : ref->eeTopKGroups)
                for (auto key : g.members) {
                    uint32_t owner = key >> 32;
                    require(last <= owner && owner < mesh.edgeCount, "reference order changed");
                    last = owner;
                    ++offsets[owner + 1];
                    targets.push_back(uint32_t(key));
                }
            for (size_t i = 1; i < offsets.size(); ++i)
                offsets[i] += offsets[i - 1];
            beginTrace(mesh.edgeCount, offsets.data(), targets.data());
        }
#endif
        FcdDetectStats stats{};
        int rc = fcd_detect(det.get(), pos.data(), r, v.data(), f.data(), a.data(), b.data(), &stats);
        require(rc == 0, "detection failed");
#ifdef FCD_TRACE
        if (tracing() && ref) {
            Ids seen(targets.size());
            endTrace(mesh.edgeCount, seen.size(), seen.data());
            for (uint32_t e = 0; e < mesh.edgeCount; ++e)
                for (auto i = offsets[e]; i < offsets[e + 1]; ++i)
                    if (seen[i]) frame.offered.insert(oracle::packKey(e, targets[i]));
        }
#endif
        uint32_t vt, ee;
        fcd_get_found_counts(det.get(), &vt, &ee);
        require(vt == stats.vt_count && ee == stats.ee_count, "truncated pair list");
        for (uint32_t i = 0; i < vt; ++i) {
            require(v[i] < mesh.vertexCount && f[i] < mesh.faceCount, "invalid VT id");
            frame.vt.insert(oracle::packKey(v[i], f[i]));
        }
        for (uint32_t i = 0; i < ee; ++i) {
            require(a[i] < mesh.edgeCount && b[i] < mesh.edgeCount && a[i] != b[i], "invalid EE id");
            frame.ee.insert(oracle::packKey(std::min(a[i], b[i]), std::max(a[i], b[i])));
        }
    }

    void report(const Scenario& sc, int t, const ExactOracleResult& ref, const Topology& top) const {
        bool follow = t + 1 < sc.steps;
        size_t idx = history.size() - 1 - follow;
        require(idx >= 2, "need the full scoring window");
        for (bool ee : {false, true}) {
            auto keys = [&](size_t i) -> const Keys& { return ee ? history[i].ee : history[i].vt; };
            Keys past = keys(idx - 1);
            past.insert(keys(idx - 2).begin(), keys(idx - 2).end());
            const Keys* offers = ee && tracing() ? &history[idx].offered : nullptr;
            for (bool crit : {false, true}) {
                const auto& groups = ee ? (crit ? ref.eeCritGroups : ref.eeTopKGroups)
                                        : (crit ? ref.vtCritGroups : ref.vtTopKGroups);
                auto bins = count(
                    groups, [&](uint64_t k) { return top.structural(k, ee); }, keys(idx), past,
                    follow ? &keys(idx + 1) : nullptr, offers);
                for (size_t i = 0; i < bins.size(); ++i) {
                    auto row = bins[i];
                    std::cout << sc.name << ',' << t << ',' << mode.name << ',' << (ee ? "ee" : "vt")
                              << (crit ? "_crit" : "_top4") << ',' << labels[i] << ',' << row.slots << ','
                              << row.current << ',' << row.window << ',';
                    if (follow) std::cout << row.next;
                    std::cout << ',';
                    if (offers) std::cout << row.offered;
                    std::cout << '\n';
                }
            }
        }
    }
};

void run(const Scenario& sc) {
    fcd::CollisionMesh m(sc.restPos.data(), sc.restPos.size() / 3, sc.faces.data(), sc.faces.size() / 3);
    Topology top(m, sc.queryRadius);
    std::vector<Detector> detectors;
    for (Mode mode : {Mode{"bvh8", FCD_BACKEND_BVH8, 1}, Mode{"hash", FCD_BACKEND_ST_KNN, 2},
                      Mode{"fast", FCD_BACKEND_ST_KNN, 6}, Mode{"meshlet", FCD_BACKEND_MESHLET_KNN, 1}})
        detectors.emplace_back(mode, m, sc.queryRadius);

    std::unique_ptr<ExactOracleResult> prev;
    for (int t = 0; t < sc.steps; ++t) {
        auto pos = sc.makeFrame(t);
        std::unique_ptr<ExactOracleResult> current;
        if (std::find(sc.evalSteps.begin(), sc.evalSteps.end(), t) != sc.evalSteps.end())
            current = std::make_unique<ExactOracleResult>(oracle::evaluate(m, pos, sc.queryRadius, 4));
        for (auto& d : detectors) {
            d.step(pos, sc.queryRadius, current.get());
            if (prev) d.report(sc, t - 1, *prev, top);
        }
        prev = std::move(current);
    }
    if (prev)
        for (auto& d : detectors)
            d.report(sc, sc.steps - 1, *prev, top);
    std::cout.flush();
}

int main(int argc, char** argv) try {
    require(argc <= 2, "expected zero or one scene name");
    std::cout << "scene,step,mode,metric,class,slots,current,window,additional_next,offered\n";
    bool found = false;
    for (const auto& sc : makeScenarios()) {
        if (argc == 2 && sc.name != argv[1]) continue;
        run(sc);
        found = true;
    }
    require(found, "unknown scene");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
