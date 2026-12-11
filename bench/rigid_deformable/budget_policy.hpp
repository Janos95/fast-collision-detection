#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rigid_deformable {
struct Partner {
    float d2;
    uint32_t id;
    bool cross;
};

struct Policy {
    const char* name;
    unsigned k, reserve;
    bool criticalOnly;
};

inline constexpr Policy policies[] = {
    {"global4",4,0,false}, {"global8",8,0,false},
    {"reserve1",4,1,false}, {"reserve2",4,2,false},
    {"reserve3",4,3,false}, {"reserve4",4,4,false},
    {"critical1",4,1,true}, {"critical2",4,2,true},
    {"critical3",4,3,true}, {"critical4",4,4,true},
};

// Ranked input. Take at most R cross-body candidates first, then fill
// unused slots from the original global order. A reserved slot is a floor
// when eligible partners exist, never a ceiling on cross-body contacts.
template<class Emit>
void choose(const std::vector<Partner>& ranked, Policy rule, float crit, Emit emit) {
    unsigned count = 0;
    if (rule.reserve) {
        for (const auto& hit : ranked) {
            if (rule.criticalOnly && !(hit.d2 < crit)) break;
            if (hit.cross) {
                emit(hit);
                if (++count == rule.reserve) break;
            }
        }
    }
    unsigned already = count;
    for (const auto& hit : ranked) {
        if (count == rule.k) break;
        if (hit.cross && already) { --already; continue; }
        emit(hit);
        ++count;
    }
    if (count != std::min<std::size_t>(rule.k, ranked.size()))
        throw std::runtime_error("unfilled or over-budget cache");
}

} // namespace rigid_deformable
