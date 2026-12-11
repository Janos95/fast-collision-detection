#pragma once
#include "../../cuda/bench/oracle.hpp"
#include <array>
#include <stdexcept>

namespace audit {
using namespace fcd_bench;
using Keys = std::unordered_set<uint64_t>;
using Ids = std::vector<uint32_t>;

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// The #61 diagnostic uses graph distance AND rest distance. This is a
// partition of the original score. Mixed tie groups have their own bin.
struct Topology {
    const fcd::CollisionMesh& m;
    float r2;
    std::vector<Ids> neighbors, incident, balls;

    Topology(const fcd::CollisionMesh& mesh, float r)
        : m(mesh), r2(r * r), neighbors(m.vertexCount), incident(m.vertexCount), balls(m.vertexCount) {
        for (uint32_t i = 0; i < m.edgeCount; ++i) {
            auto a = m.edges[2 * i], b = m.edges[2 * i + 1];
            neighbors[a].push_back(b);
            neighbors[b].push_back(a);
            incident[a].push_back(i);
            incident[b].push_back(i);
        }
        Ids mark(m.vertexCount, UINT32_MAX);
        for (uint32_t v = 0; v < m.vertexCount; ++v) {
            auto& ball = balls[v];
            ball.push_back(v);
            mark[v] = v;
            size_t begin = 0;
            for (int hop = 0; hop < 4; ++hop) {
                const size_t end = ball.size();
                for (; begin < end; ++begin) {
                    for (auto u : neighbors[ball[begin]]) {
                        if (mark[u] == v) continue;
                        mark[u] = v;
                        ball.push_back(u);
                    }
                }
            }
            std::sort(ball.begin(), ball.end());
        }
    }

    bool near(uint32_t a, uint32_t b) const {
        return std::binary_search(balls[a].begin(), balls[a].end(), b);
    }

    float eeDist2(const std::vector<float>& p, uint32_t e, uint32_t f) const {
        auto point = [&](uint32_t i) { return oracle::readV3(p, m.edges[i]); };
        return oracle::edgeDistSq(point(2 * e), point(2 * e + 1), point(2 * f), point(2 * f + 1));
    }

    bool structural(uint64_t key, bool ee) const {
        uint32_t q = key >> 32, t = uint32_t(key);
        if (ee) {
            auto a = m.edges[2 * q], b = m.edges[2 * q + 1], c = m.edges[2 * t], d = m.edges[2 * t + 1];
            return (near(a, c) || near(a, d) || near(b, c) || near(b, d)) &&
                   eeDist2(m.restPositions, q, t) < r2;
        }
        auto a = m.faces[3 * t], b = m.faces[3 * t + 1], c = m.faces[3 * t + 2];
        if (!near(q, a) && !near(q, b) && !near(q, c)) return false;
        auto p = [&](uint32_t i) { return oracle::readV3(m.restPositions, i); };
        return oracle::triDistSq(p(a), p(b), p(c), p(q)) < r2;
    }

    // The frozen oracle cannot see rejected pairs. Enumerate exactly the
    // local neighborhood where that rejection can occur, once per pair.
    uint64_t excluded(const std::vector<float>& pos) const {
        uint64_t count = 0;
        Ids seen(m.edgeCount, UINT32_MAX);
        for (uint32_t e = 0; e < m.edgeCount; ++e) {
            auto a = m.edges[2 * e], b = m.edges[2 * e + 1];
            for (auto u : {a, b})
                for (auto v : neighbors[u])
                    for (auto f : incident[v]) {
                        if (f <= e || seen[f] == e) continue;
                        seen[f] = e;
                        auto c = m.edges[2 * f], d = m.edges[2 * f + 1];
                        if (a == c || a == d || b == c || b == d) continue;
                        float d2 = eeDist2(pos, e, f);
                        if (d2 >= oracle::CREASE_R2 && d2 < r2 && eeDist2(m.restPositions, e, f) >= r2)
                            ++count;
                    }
        }
        return count;
    }
};

struct Counts {
    uint64_t slots = 0, current = 0, window = 0, next = 0, offered = 0;
};

using Split = std::array<Counts, 3>;
constexpr const char* labels[] = {"structural", "nonstructural", "mixed"};

// Every union is over distinct pair IDs. A member present in multiple
// substeps can fill only one slot. Cap each union before differencing.
template <class Classify>
Split count(const std::vector<TieGroup>& groups, Classify structural, const Keys& now, const Keys& past,
            const Keys* next, const Keys* offered) {
    Split result{};
    for (const auto& g : groups) {
        unsigned classes = 0;
        int current = 0, window = 0, extended = 0, proposals = 0;
        for (auto k : g.members) {
            classes |= structural(k) ? 1u : 2u;
            bool hit = now.count(k), recent = hit || past.count(k);
            current += hit;
            window += recent;
            extended += recent || (next && next->count(k));
            if (offered) {
                require(!hit || offered->count(k), "emitted target missing from trace");
                proposals += offered->count(k);
            }
        }
        require(classes && g.slots > 0 && size_t(g.slots) <= g.members.size(), "bad reference group");
        auto& row = result[classes - 1];
        row.slots += g.slots;
        row.current += std::min(current, g.slots);
        row.window += std::min(window, g.slots);
        row.next += std::min(extended, g.slots) - std::min(window, g.slots);
        row.offered += std::min(proposals, g.slots);
    }
    return result;
}
} // namespace audit
