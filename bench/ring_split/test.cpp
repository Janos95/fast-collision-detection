#include "topology.hpp"
#include <iostream>
#include <random>
#include <utility>
using namespace rings;

// Compare the two BFS shells with independently computed all-pairs graph distances.
void verify(uint32_t n, const Ids &edges) {
    std::vector<Ids> distance(n, Ids(n, n + 1));
    for (uint32_t i = 0; i < n; ++i)
        distance[i][i] = 0;
    for (size_t i = 0; i < edges.size(); i += 2) {
        auto a = edges[i], b = edges[i + 1];
        distance[a][b] = distance[b][a] = 1;
    }
    for (uint32_t k = 0; k < n; ++k)
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < n; ++j)
                distance[i][j] = std::min(distance[i][j], distance[i][k] + distance[k][j]);
    for (uint32_t h : {1u, 2u}) {
        Neighborhood t(n, edges.size() / 2, edges.data(), h);
        size_t expected = 0;
        for (uint32_t i = 0; i < edges.size() / 2; ++i) {
            if (t.offsets.at(i) != expected) throw std::runtime_error("offset");
            for (uint32_t j = i + 1; j < edges.size() / 2; ++j) {
                uint32_t d = n + 1;
                for (auto u : {0, 1})
                    for (auto v : {0, 1})
                        d = std::min(d, distance[edges[i * 2 + u]][edges[j * 2 + v]]);
                if (d == 0 || d > h) continue;
                if (t.owners.at(expected) != i || t.targets.at(expected) != j ||
                    t.direct.at(expected) != (d == 1))
                    throw std::runtime_error("wrong ring");
                ++expected;
            }
        }
        if (expected != t.targets.size() || t.offsets.back() != expected)
            throw std::runtime_error("extra pairs");
    }
}

int main() {
    verify(0, {});
    verify(8, {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7});
    std::mt19937 gen(731);
    for (int iter = 0; iter < 40; ++iter) {
        std::vector<std::pair<unsigned, unsigned>> graph;
        for (unsigned i = 0; i < 22; ++i)
            for (unsigned j = i + 1; j < 22; ++j)
                if (i == 0 || gen() % 9 == 0) graph.emplace_back(i, j);
        std::shuffle(graph.begin(), graph.end(), gen);
        Ids edges;
        for (auto [a, b] : graph) {
            if (gen() % 2) std::swap(a, b);
            edges.insert(edges.end(), {a, b});
        }
        verify(22, edges);
    }
    std::cout << "Ring enumeration checks passed\n";
}
