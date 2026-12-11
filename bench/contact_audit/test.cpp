#include "audit.hpp"
#include <iostream>

using namespace audit;

int main() {
    // Two tied slots, three valid alternatives. Repeated emissions count once.
    std::vector<TieGroup> groups{{2, {1, 2, 3}}, {1, {4}}, {1, {5, 6}}};
    auto local = [](uint64_t x) { return x == 3 || x == 4; };
    Keys now{1, 5, 6}, past{1}, next{2, 3, 4}, offered{1, 2, 5, 6};
    auto rows = count(groups, local, now, past, &next, &offered);
    require(rows[0].slots == 1 && !rows[0].window && rows[0].next == 1, "one step later");
    require(rows[1].current == 1 && rows[1].offered == 1, "capped ties");
    require(rows[2].slots == 2 && rows[2].current == 1 && rows[2].window == 1 && rows[2].offered == 2 &&
                rows[2].next == 1,
            "mixed ties and distinct members");
    require(count(groups, local, now, Keys{2}, nullptr, nullptr)[2].window == 2, "past fills tie");
    bool caught = false;
    try {
        count(groups, local, now, past, nullptr, &past);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "trace must include emitted members");

    // Two triangles with a shared diagonal. Only the horizontal opposite edges
    // are in range after compression, and all endpoint routes find the same pair.
    std::vector<float> rest{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
    Ids faces{0, 1, 2, 1, 3, 2};
    fcd::CollisionMesh mesh(rest.data(), 4, faces.data(), 2);
    Topology top(mesh, 0.01f);
    require(top.excluded(rest) == 0, "outside radius");
    rest[7] = rest[10] = 0.005f;
    require(top.excluded(rest) == 1, "count once per pair");
    rest[7] = rest[10] = 0.001f;
    require(top.excluded(rest) == 0, "crease exception");
    std::cout << "contact audit tests passed\n";
}
