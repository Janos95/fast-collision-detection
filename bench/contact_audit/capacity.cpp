// CPU-only accounting. How much of the nonstructural set is outside the
// benchmark's target definition before any approximate detector runs?
#include "audit.hpp"
#include "../scenes.hpp"
#include <iostream>

using namespace audit;

void run(const Scenario& sc) {
    fcd::CollisionMesh m(sc.restPos.data(), sc.restPos.size() / 3, sc.faces.data(), sc.faces.size() / 3);
    Topology top(m, sc.queryRadius);
    for (auto t : sc.evalSteps) {
        auto pos = sc.makeFrame(t);
        auto ref = oracle::evaluate(m, pos, sc.queryRadius, 4);
        auto all = oracle::evaluate(m, pos, sc.queryRadius, int(m.edgeCount));
        require(all.eeTopK.size() == size_t(ref.eeAllCount), "uncapped oracle lost a pair");
        Ids n(m.edgeCount, 0);
        for (auto k : all.eeTopK)
            if (!top.structural(k, true)) ++n[k >> 32];
        uint64_t eligible = 0, budget = 0;
        for (auto x : n) {
            eligible += x;
            budget += std::min(4u, x);
        }
        // Where a group ties across classes, any subset of g.slots is legal.
        // Its contribution is bounded by exhausting one class first.
        uint64_t minKept = 0, maxKept = 0;
        for (const auto& g : ref.eeTopKGroups) {
            int structural = 0;
            for (auto k : g.members)
                structural += top.structural(k, true);
            minKept += std::max(0, g.slots - structural);
            maxKept += std::min(g.slots, int(g.members.size()) - structural);
        }
        require(minKept <= maxKept && maxKept <= budget && budget <= eligible, "bad rank bounds");
        std::cout << sc.name << ',' << t << ',' << top.excluded(pos) << ',' << eligible << ','
                  << eligible - budget << ',' << budget - maxKept << ',' << budget - minKept << ',' << minKept
                  << ',' << maxKept << '\n';
    }
    std::cout.flush();
}

int main() try {
    std::cout << "scene,step,local_exclusions,eligible,over_four,competition_min,competition_max,kept_min,"
                 "kept_max\n";
    for (const auto& sc : makeScenarios())
        run(sc);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
