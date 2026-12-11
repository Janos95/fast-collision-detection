#pragma once
#include "topology.hpp"
#include "../contact_audit/audit.hpp"
#include "../scenes.hpp"

namespace rings {
using namespace fcd_bench;
using audit::require;
enum Policy { Stock, Split1, Split2, Guard2, Tight2 };
constexpr const char *names[] = {"stock", "split1", "split2", "guard2", "tight2"};

inline bool selected(const Scenario &s) {
    return s.name == "8K Single-Layer Fold" || s.name == "32K Single-Layer Fold" ||
           s.name == "12K Irregular Sleeve";
}

struct Capacity {
    uint64_t slots = 0, far = 0, restNonlocal = 0;
};

struct Reference {
    Capacity capacity[4][2]{};
    std::vector<TieGroup> original, distant;
    audit::Keys local, direct;
    uint64_t farEligible = 0, localTight = 0, restEligible = 0;

    // Score all arms against the same two targets. Sort exactly by (d^2, id) for
    // capacity. Use the frozen oracle's tie groups for recall, including ties at K.
    Reference(const audit::Topology &topology, const Neighborhood &two, const std::vector<float> &p, float r) {
        const auto &m = topology.m;
        auto ref = oracle::evaluate(m, p, r, int(m.edgeCount));
        require(ref.eeTopK.size() == size_t(ref.eeAllCount), "incomplete reference");
        using Hits = std::vector<std::pair<float, uint32_t>>;
        Hits hits, far;
        std::vector<TieGroup> unused;
        size_t index = 0;
        for (uint32_t e = 0; e < m.edgeCount; ++e) {
            hits.clear();
            far.clear();
            while (index < ref.eeTopKGroups.size() && (ref.eeTopKGroups[index].members.front() >> 32) == e) {
                for (auto key : ref.eeTopKGroups[index].members)
                    hits.emplace_back(topology.eeDist2(p, e, uint32_t(key)), uint32_t(key));
                ++index;
            }
            std::sort(hits.begin(), hits.end());
            int rank[4]{};
            for (auto [distance, f] : hits) {
                auto key = oracle::packKey(e, f);
                auto first = two.targets.begin() + two.offsets[e],
                     end = two.targets.begin() + two.offsets[e + 1];
                auto it = std::lower_bound(first, end, f);
                bool near = it != end && *it == f;
                bool one = near && two.direct[it - two.targets.begin()];
                bool tight = distance < oracle::CREASE_R2;
                if (near) {
                    local.insert(key);
                    localTight += tight;
                    if (one) direct.insert(key);
                } else {
                    far.emplace_back(distance, f);
                    ++farEligible;
                }
                const bool other = !topology.structural(key, true);
                restEligible += other;
                bool keep[] = {true, !one, !near, !near || tight};
                for (int i = 0; i < 4; ++i)
                    if (keep[i]) {
                        ++rank[i];
                        for (int k = 0; k < 2; ++k)
                            if (rank[i] <= (4 << k)) {
                                auto &c = capacity[i][k];
                                ++c.slots;
                                c.far += !near;
                                c.restNonlocal += other;
                            }
                    }
            }
            oracle::appendTieGroups(e, hits, std::min(4, int(hits.size())), 0, original, unused);
            oracle::appendTieGroups(e, far, std::min(4, int(far.size())), 0, distant, unused);
        }
        require(index == ref.eeTopKGroups.size() && local.size() + farEligible == ref.eeTopK.size(),
                "inconsistent reference");
    }
};
} // namespace rings
