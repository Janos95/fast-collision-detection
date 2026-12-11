#include "reference.hpp"
#include <iostream>
using namespace rings;
int main() {
    std::cout << "scene,step,k,policy,edges,static1,static2,eligible1,eligible2,tight2,eligible_far,eligible_"
                 "nonstructural,slots,beyond2,nonstructural\n";
    for (const auto &s : makeScenarios()) {
        fcd::CollisionMesh m(s.restPos.data(), s.restPos.size() / 3, s.faces.data(), s.faces.size() / 3);
        Neighborhood two(m.vertexCount, m.edgeCount, m.edges.data(), 2);
        auto one = std::count(two.direct.begin(), two.direct.end(), 1u);
        audit::Topology topology(m, s.queryRadius);
        for (auto t : s.evalSteps) {
            Reference ref(topology, two, s.makeFrame(t), s.queryRadius);
            for (int i = 0; i < 4; ++i)
                for (int k = 0; k < 2; ++k) {
                    auto &c = ref.capacity[i][k];
                    std::cout << s.name << ',' << t << ',' << (4 << k) << ',' << names[i] << ',' << m.edgeCount
                              << ',' << one << ',' << two.targets.size() << ',' << ref.direct.size() << ','
                              << ref.local.size() << ',' << ref.localTight << ',' << ref.farEligible << ','
                              << ref.restEligible << ',' << c.slots << ',' << c.far << ',' << c.restNonlocal
                              << '\n';
                }
            std::cout.flush();
        }
    }
}
