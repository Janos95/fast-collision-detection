#include "fast_collision_segments.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <utility>
#include <vector>

using U = uint32_t;
using Pair = std::pair<U, U>;
using Pairs = std::set<Pair>;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

struct Input {
    std::vector<float> xyz;
    std::vector<U> edges;
    std::vector<float> radii;
    std::vector<U> labels;
};

// Independent scalar reference: clamp line parameters, then recompute the
// other parameter if the closest projection fell beyond a segment end.
struct Vec {
    double x, y, z;
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double t) const { return {x * t, y * t, z * t}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
};
static double distance2(Vec p, Vec q, Vec a, Vec b) {
    Vec u = q - p, v = b - a, w = p - a;
    double A = u.dot(u), B = u.dot(v), C = v.dot(v), D = u.dot(w), E = v.dot(w);
    double det = A * C - B * B;
    double s = det > 0 ? std::clamp((B * E - C * D) / det, 0., 1.) : 0.;
    double t = C > 0 ? (B * s + E) / C : 0.;
    if (t < 0 || t > 1 || C == 0) {
        t = std::clamp(t, 0., 1.);
        s = A > 0 ? std::clamp((B * t - D) / A, 0., 1.) : 0.;
    }
    Vec r = w - u * (-s) - v * t;
    return r.dot(r);
}
static Pairs oracle(const Input &in) {
    auto point = [&](U i) {
        auto v = in.xyz.data() + 3 * i;
        return Vec{v[0], v[1], v[2]};
    };
    Pairs result;
    for (U i = 0; i < in.radii.size(); ++i)
        for (U j = i + 1; j < in.radii.size(); ++j) {
            U a = in.edges[2 * i], b = in.edges[2 * i + 1], c = in.edges[2 * j], d = in.edges[2 * j + 1];
            if (a == c || a == d || b == c || b == d || (!in.labels.empty() && in.labels[i] == in.labels[j]))
                continue;
            double r = double(in.radii[i]) + in.radii[j];
            if (distance2(point(a), point(b), point(c), point(d)) <= r * r)
                result.emplace(i, j);
        }
    return result;
}

static void verifyPath(Input in, bool temporal) {
    auto encode = temporal ? fcd_cuda_segments_encode_temporal : fcd_cuda_segments_encode;
    const U n = in.radii.size();
    auto det = fcd_cuda_segments_create(in.xyz.size() / 3, n, in.edges.data(), in.radii.data(),
                                        in.labels.empty() ? nullptr : in.labels.data());
    assert(det);
    if (temporal)
        assert(fcd_cuda_segments_enable_temporal(det, .0625f, (n + 7) / 8) == 0);
    U *tilesCount;
    FcdSegmentTile *tiles;
    check(cudaMalloc(&tilesCount, sizeof(U)));
    check(cudaMalloc(&tiles, sizeof(FcdSegmentTile) * n * n));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float *x;
    U *pairs;
    uint64_t *count;
    check(cudaMalloc(&x, sizeof(float) * in.xyz.size()));
    check(cudaMalloc(&pairs, sizeof(U) * (2 * n * n + 2)));
    check(cudaMalloc(&count, sizeof(*count)));
    assert(encode(det, x, nullptr, 1, count, stream) == -1);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    assert(encode(det, x, pairs, n * n, count, stream) == 0);
    if (temporal)
        assert(fcd_cuda_segments_candidates(det, x, tiles, n * n, tilesCount, stream) == 0);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int frame = 0; frame < 6; ++frame) {
        if (frame == 1)
            in.xyz[0] += .03125f;
        if (frame == 2 || frame == 3)
            for (size_t k = 0; k < in.xyz.size(); k += 3)
                in.xyz[k] += float(int(k % 7) - 3) * .125f;
        // Move just one meshlet, then move part of the input within
        // the envelope. Unchanged rows must ignore stale entries.
        if (frame == 4)
            in.xyz.back() += 2;
        if (frame == 5)
            in.xyz[0] += 4.f;
        auto expected = oracle(in);
        check(
            cudaMemcpyAsync(x, in.xyz.data(), in.xyz.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(pairs, 0xff, (2 * n * n + 2) * sizeof(U), stream));
        check(cudaGraphLaunch(exec, stream));
        if (temporal) {
            check(cudaStreamSynchronize(stream));
            U used;
            check(cudaMemcpy(&used, tilesCount, sizeof(U), cudaMemcpyDeviceToHost));
            assert(used <= n * n);
            std::vector<FcdSegmentTile> rows(used);
            if (used)
                check(cudaMemcpy(rows.data(), tiles, used * sizeof(FcdSegmentTile), cudaMemcpyDeviceToHost));
            Pairs seen;
            for (auto tile : rows) {
                assert(tile.mask && tile.first % 8 == 0 && tile.second % 8 == 0);
                for (U bit = 0; bit < 64; ++bit)
                    if (tile.mask & (uint64_t(1) << bit)) {
                        U i = tile.first + bit / 8, j = tile.second + bit % 8;
                        assert(i < n && j < n && i != j);
                        assert(in.labels.empty() || in.labels[i] != in.labels[j]);
                        for (U a = 0; a < 2; ++a)
                            for (U b = 0; b < 2; ++b)
                                assert(in.edges[2 * i + a] != in.edges[2 * j + b]);
                        assert(seen.insert(std::minmax(i, j)).second);
                    }
            }
            for (auto p : expected)
                assert(seen.count(p));
            assert(fcd_cuda_segments_candidates(det, x, nullptr, 0, tilesCount, stream) == 0);
            check(cudaStreamSynchronize(stream));
            U required;
            check(cudaMemcpy(&required, tilesCount, sizeof(U), cudaMemcpyDeviceToHost));
            assert(required == used);
        }
        for (U cap : {n * n, 1u, 0u}) {
            if (cap != n * n) {
                check(cudaMemsetAsync(pairs, 0xff, (2 * n * n + 2) * sizeof(U), stream));
                assert(encode(det, x, cap ? pairs : nullptr, cap, count, stream) == 0);
            }
            check(cudaStreamSynchronize(stream));
            uint64_t found;
            check(cudaMemcpy(&found, count, sizeof(found), cudaMemcpyDeviceToHost));
            if (found != expected.size())
                std::fprintf(stderr, "n=%u frame=%d cap=%u found=%llu expected=%zu\n", n, frame, cap,
                             (unsigned long long)found, expected.size());
            assert(found == expected.size());
            U written = std::min<uint64_t>(cap, found);
            std::vector<U> host(2 * written + 2);
            check(cudaMemcpy(host.data(), pairs, host.size() * sizeof(U), cudaMemcpyDeviceToHost));
            Pairs unique;
            for (U k = 0; k < written; ++k) {
                Pair p{host[2 * k], host[2 * k + 1]};
                assert(expected.count(p) && unique.insert(p).second);
            }
            assert(host[2 * written] == UINT32_MAX && host[2 * written + 1] == UINT32_MAX);
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaFree(tiles));
    check(cudaFree(tilesCount));
    check(cudaFree(x));
    check(cudaFree(pairs));
    check(cudaFree(count));
    check(cudaStreamDestroy(stream));
    fcd_cuda_segments_destroy(det);
}

static void verify(const Input &in) {
    verifyPath(in, false);
    verifyPath(in, true);
}

static void overflowTest() {
    constexpr U n = 19;
    U edges[n * 2];
    for (U i = 0; i < 2 * n; ++i)
        edges[i] = i;
    float radii[n]{};
    auto det = fcd_cuda_segments_create(2 * n, n, edges, radii, nullptr);
    assert(det);
    float *x;
    U *tiles;
    uint64_t *count;
    check(cudaMalloc(&x, 6 * n * sizeof(float)));
    check(cudaMemset(x, 0, 6 * n * sizeof(float)));
    check(cudaMalloc(&count, sizeof(*count)));
    check(cudaMalloc(&tiles, sizeof(*tiles)));
    assert(fcd_cuda_segments_candidates(det, x, nullptr, 0, tiles, nullptr) == -1);
    assert(fcd_cuda_segments_enable_temporal(det, -1.f, 3) == -1);
    assert(fcd_cuda_segments_enable_temporal(det, 0, 0) == -1);
    assert(fcd_cuda_segments_enable_temporal(det, 0, 1) == 0);
    assert(fcd_cuda_segments_candidates(det, x, nullptr, 0, tiles, nullptr) == 0);
    assert(fcd_cuda_segments_encode_temporal(det, x, nullptr, 0, count, nullptr) == 0);
    U a;
    uint64_t b;
    check(cudaMemcpy(&a, tiles, sizeof(a), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&b, count, sizeof(b), cudaMemcpyDeviceToHost));
    assert(a == UINT32_MAX && b == UINT64_MAX);
    assert(fcd_cuda_segments_encode(det, x, nullptr, 0, count, nullptr) == 0);
    check(cudaMemcpy(&b, count, sizeof(b), cudaMemcpyDeviceToHost));
    assert(b == n * (n - 1) / 2);
    check(cudaFree(count));
    check(cudaFree(tiles));
    check(cudaFree(x));
    fcd_cuda_segments_destroy(det);
}

int main() {
    overflowTest();
    // Same pair enters contact inside the envelope, leaves on a large
    // displacement, then switches ownership on a one-sided refresh.
    Input motion;
    for (U i = 0; i < 17; ++i) {
        motion.xyz.insert(motion.xyz.end(), {float(i * 4), 0.f, 0.f});
        motion.edges.insert(motion.edges.end(), {i, i});
        motion.radii.push_back(.125f);
    }
    motion.xyz[16 * 3] = .265625f;
    verify(motion);
    U edge[] = {0, 1};
    float r = 0;
    assert(!fcd_cuda_segments_create(1, 1, edge, &r, nullptr));
    for (float bad : {-1.f, NAN, INFINITY})
        assert(!fcd_cuda_segments_create(2, 1, edge, &bad, nullptr));
    verify({{0, 0, 0, 1, 0, 0}, {0, 1}, {0}, {}});
    // Midpoint crossing, shared endpoint, parallel tangency and collapsed edge.
    Input cases{{-1, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1, 0, -1, .25f, 0, 1, .25f, 0, 0, 0, 0},
                {0, 1, 2, 3, 1, 3, 4, 5, 6, 6},
                {0, 0, 0, .25f, 0},
                {}};
    auto all = oracle(cases);
    assert(all.count({0, 1}) && all.count({0, 3}) && all.count({0, 4}) && !all.count({0, 2}));
    verify(cases);
    cases.labels = {0, 0, 1, 1, 2};
    assert(!oracle(cases).count({0, 1}));
    verify(cases);

    std::mt19937 rng(1729);
    std::uniform_real_distribution<float> rand(-1, 1);
    for (U n : {3, 4, 5, 16, 17, 65, 257, 513}) {
        Input in;
        for (U i = 0; i < n; ++i) {
            for (int k = 0; k < 6; ++k)
                in.xyz.push_back(rand(rng));
            in.edges.insert(in.edges.end(), {2 * i, 2 * i + 1});
            in.radii.push_back(.05f * (1 + rand(rng)));
            in.labels.push_back(i % 5);
        }
        verify(in);
        in.labels.clear();
        std::fill(in.xyz.begin(), in.xyz.end(), 0.f);
        verify(in);
    }
    std::puts("Segment pairs match CPU reference; capacity and graph replay checks passed.");
}
