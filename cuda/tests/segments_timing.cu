// Optional microbenchmark. An indexed set of crossing pairs on a lattice
// has an analytic answer even when a row moves along the third axis.
#include "fast_collision_segments.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using U = uint32_t;
constexpr U width = 120;
constexpr U height = 96;
constexpr U n = 2 * width * height;
constexpr U frames = 120;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

enum class Mode { Stateless, Temporal, Candidates };

__global__ void move(float *xyz, U step) {
    U i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= n)
        return;
    U row = i / (2 * width);
    float z = (row + step) % height == 0 ? 1.f : 0.f;
    xyz[6 * i + 2] = xyz[6 * i + 5] = z;
}

void measure(FcdSegments *det, float *xyz, U *pairs, FcdSegmentTile *tiles, uint64_t *counts, U *sizes,
             Mode mode) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (U step = 0; step <= frames; ++step) {
        if (step == 1)
            check(cudaEventRecord(start));
        move<<<(n + 127) / 128, 128>>>(xyz, step);
        int status;
        if (mode == Mode::Candidates) {
            status = fcd_cuda_segments_candidates(det, xyz, tiles, n, sizes + step, nullptr);
        } else {
            auto encode =
                mode == Mode::Temporal ? fcd_cuda_segments_encode_temporal : fcd_cuda_segments_encode;
            status = encode(det, xyz, pairs, n / 2, counts + step, nullptr);
        }
        if (status != 0)
            std::exit(1);
    }
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    std::vector<U> sizesHost(frames + 1);
    std::vector<uint64_t> countsHost(frames + 1);
    if (mode == Mode::Candidates)
        check(cudaMemcpy(sizesHost.data(), sizes, sizeof(U) * (frames + 1), cudaMemcpyDeviceToHost));
    else
        check(cudaMemcpy(countsHost.data(), counts, sizeof(uint64_t) * (frames + 1), cudaMemcpyDeviceToHost));
    for (U step = 0; step <= frames; ++step) {
        if (mode == Mode::Candidates ? sizesHost[step] != n / 8 : countsHost[step] != n / 2) {
            std::fprintf(stderr, "Unexpected count at step %u\n", step);
            std::exit(1);
        }
    }
    const char *name = mode == Mode::Stateless  ? "stateless pairs"
                       : mode == Mode::Temporal ? "temporal pairs"
                                                : "candidate tiles";
    std::printf("%s: %.4f ms/step\n", name, ms / frames);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
} // namespace

int main() {
    std::vector<U> edges(2 * n);
    std::vector<float> positions(6 * n), radii(n, .01f);
    for (U i = 0; i < n; ++i) {
        float x = 3.f * ((i / 2) % width), y = 3.f * (i / (2 * width));
        for (U k = 0; k < 2; ++k) {
            edges[2 * i + k] = 2 * i + k;
            float sign = k ? 1.f : -1.f;
            positions[6 * i + 3 * k] = x + (i % 2 ? 0.f : sign);
            positions[6 * i + 3 * k + 1] = y + (i % 2 ? sign : 0.f);
        }
    }
    auto det = fcd_cuda_segments_create(2 * n, n, edges.data(), radii.data(), nullptr);
    if (!det || fcd_cuda_segments_enable_temporal(det, .125f, 4))
        return 1;
    float *xyz;
    U *pairs, *sizes;
    uint64_t *counts;
    FcdSegmentTile *tiles;
    check(cudaMalloc(&xyz, positions.size() * sizeof(float)));
    check(cudaMalloc(&pairs, n * sizeof(U)));
    check(cudaMalloc(&tiles, n * sizeof(FcdSegmentTile)));
    check(cudaMalloc(&counts, (frames + 1) * sizeof(uint64_t)));
    check(cudaMalloc(&sizes, (frames + 1) * sizeof(U)));
    check(cudaMemcpy(xyz, positions.data(), positions.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::printf("%u segments, %u steps after warmup\n", n, frames);
    for (auto mode : {Mode::Stateless, Mode::Temporal, Mode::Candidates})
        measure(det, xyz, pairs, tiles, counts, sizes, mode);
    fcd_cuda_segments_destroy(det);
    check(cudaFree(xyz));
    check(cudaFree(pairs));
    check(cudaFree(tiles));
    check(cudaFree(counts));
    check(cudaFree(sizes));
}
