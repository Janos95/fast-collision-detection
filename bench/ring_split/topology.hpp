#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rings {
using Ids = std::vector<uint32_t>;
struct Neighborhood {
    Ids offsets{0}, owners, targets, direct;

    // Each row owns the higher-numbered partners within h endpoint hops.
    // Incidence is always forbidden. Build from all neighbors, including poles.
    Neighborhood(uint32_t vertices, uint32_t count, const uint32_t *edges, int h) {
        if (h != 1 && h != 2) throw std::invalid_argument("invalid ring depth");
        std::vector<Ids> incident(vertices), adj(vertices);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t a = edges[2 * i], b = edges[2 * i + 1];
            if (a >= vertices || b >= vertices || a == b) throw std::invalid_argument("invalid edge");
            incident[a].push_back(i);
            incident[b].push_back(i);
            adj[a].push_back(b);
            adj[b].push_back(a);
        }
        Ids seen(count, UINT32_MAX), one(count, UINT32_MAX), queried(vertices, UINT32_MAX);
        for (uint32_t e = 0; e < count; ++e) {
            uint32_t a = edges[2 * e], b = edges[2 * e + 1];
            auto visit = [&](uint32_t u, bool first) {
                if (queried[u] == e) return;
                queried[u] = e;
                for (auto f : incident[u]) {
                    if (f <= e || seen[f] == e) continue;
                    seen[f] = e;
                    uint32_t c = edges[2 * f], d = edges[2 * f + 1];
                    if (a == c || a == d || b == c || b == d) continue;
                    if (first) one[f] = e;
                    targets.push_back(f);
                }
            };
            for (auto v : {a, b})
                for (auto u : adj[v])
                    visit(u, true);
            if (h == 2)
                for (auto v : {a, b})
                    for (auto u : adj[v])
                        for (auto w : adj[u])
                            visit(w, false);
            std::sort(targets.begin() + offsets.back(), targets.end());
            if (targets.size() > INT32_MAX) throw std::overflow_error("too many pairs");
            for (size_t j = offsets.back(); j < targets.size(); ++j) {
                owners.push_back(e);
                direct.push_back(one[targets[j]] == e);
            }
            offsets.push_back(uint32_t(targets.size()));
        }
    }
};
} // namespace rings
