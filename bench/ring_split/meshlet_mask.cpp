// Counterfactual VT masking only. Could a whole-meshlet veto preserve the
// in-radius nonlocal Top-K targets of a primitive-level mask?
#include "reference.hpp"
#include "fcd_core.h"
#include <iostream>
#include <memory>
using namespace rings;

Ids partition(const fcd::CollisionMesh &m, float r, bool high) {
    std::unique_ptr<FcdCoreMeshletData, decltype(&fcd_core_meshlet_destroy)> data(
        fcd_core_meshlet_build(m.restPositions.data(), m.vertexCount, m.faces.data(), m.faceCount,
                               m.edges.data(), m.edgeCount, m.faceEdges.data(), m.vertAdj8.data(),
                               m.edgeAdj8.data(), m.compIds.data(), m.avgEdgeLen, r, high, 0),
        fcd_core_meshlet_destroy);
    require(bool(data), "meshlet build failed");
    auto v = fcd_core_meshlet_view(data.get());
    Ids assignment(m.faceCount, UINT32_MAX);
    for (uint32_t i = 0; i < v.slot_count; ++i) {
        auto f = v.meshlet_face_reord_verts[4 * i + 3];
        if (f == UINT32_MAX) continue;
        require(f < m.faceCount && assignment[f] == UINT32_MAX, "duplicate face");
        assignment[f] = i / 32;
    }
    require(std::find(assignment.begin(), assignment.end(), UINT32_MAX) == assignment.end(), "missing face");
    return assignment;
}

int main() {
    std::cout << "scene,step,hops,k,nonlocal_vt,lost_by_tile_veto\n";
    for (const auto &s : makeScenarios()) {
        fcd::CollisionMesh m(s.restPos.data(), s.restPos.size() / 3, s.faces.data(), s.faces.size() / 3);
        auto tile = partition(m, s.queryRadius, false);
        require(tile == partition(m, s.queryRadius, true), "different partitions for high recall");
        audit::Topology top(m, s.queryRadius);
        std::vector<Ids> incident(m.vertexCount);
        for (uint32_t f = 0; f < m.faceCount; ++f)
            for (int j = 0; j < 3; ++j)
                incident[m.faces[3 * f + j]].push_back(f);
        for (auto t : s.evalSteps) {
            auto p = s.makeFrame(t);
            auto ref = oracle::evaluate(m, p, s.queryRadius, int(m.faceCount));
            require(ref.vtTopK.size() == size_t(ref.vtAllCount), "incomplete VT");
            for (int hops : {1, 2}) {
                Ids faces(m.faceCount, UINT32_MAX), tiles(m.faceCount, UINT32_MAX);
                uint64_t total[2]{}, lost[2]{};
                size_t i = 0;
                for (uint32_t v = 0; v < m.vertexCount; ++v) {
                    auto mark = [&](uint32_t u) {
                        for (auto f : incident[u]) {
                            faces[f] = v;
                            tiles[tile[f]] = v;
                        }
                    };
                    mark(v);
                    for (auto u : top.neighbors[v]) {
                        mark(u);
                        if (hops == 2)
                            for (auto w : top.neighbors[u])
                                mark(w);
                    }
                    std::vector<std::pair<float, uint32_t>> hits;
                    auto xyz = [&](uint32_t idx) { return oracle::readV3(p, idx); };
                    while (i < ref.vtTopKGroups.size() && ref.vtTopKGroups[i].members.front() >> 32 == v) {
                        for (uint64_t key : ref.vtTopKGroups[i].members) {
                            uint32_t f = uint32_t(key);
                            if (faces[f] == v) continue;
                            auto a = &m.faces[3 * f];
                            hits.emplace_back(oracle::triDistSq(xyz(a[0]), xyz(a[1]), xyz(a[2]), xyz(v)), f);
                        }
                        ++i;
                    }
                    std::sort(hits.begin(), hits.end());
                    for (int k = 0; k < 2; ++k) {
                        std::vector<TieGroup> groups, unused;
                        oracle::appendTieGroups(v, hits, std::min(int(hits.size()), 4 << k), 0, groups, unused);
                        for (auto &g : groups) {
                            int allowed = 0;
                            for (auto key : g.members)
                                allowed += tiles[tile[uint32_t(key)]] != v;
                            total[k] += g.slots;
                            lost[k] += std::max(0, g.slots - allowed);
                        }
                    }
                }
                require(i == ref.vtTopKGroups.size(), "group order");
                for (int k = 0; k < 2; ++k)
                    std::cout << s.name << ',' << t << ',' << hops << ',' << (4 << k) << ',' << total[k] << ','
                              << lost[k] << '\n';
            }
            std::cout.flush();
        }
    }
}
