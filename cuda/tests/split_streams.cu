// Compare device submission with the synchronous API on the same frames.
#include "fast_collision_split.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

constexpr unsigned n = 12;
struct Output {
    unsigned v[n * 8], f[n * 8], a[n * 8], b[n * 8], counts[2];
    FcdContactPairs view() { return {v, f, a, b, counts}; }
    auto pairs(bool ee) const {
        assert(counts[ee] <= n * 8);
        std::set<std::pair<unsigned, unsigned>> result;
        for (unsigned i = 0; i < counts[ee]; ++i)
            result.emplace(ee ? a[i] : v[i], ee ? b[i] : f[i]);
        assert(result.size() == counts[ee]);
        return result;
    }
};

int main() {
    float p[3 * n]{};
    unsigned faces[n], ids[n];
    for (unsigned i = 0; i < n; ++i) {
        p[3 * i] = i % 3 == 1 ? .003f : 0;
        p[3 * i + 1] = i % 3 == 2 ? .003f : 0;
        p[3 * i + 2] = (i / 3) * .0003f;
        faces[i] = i;
        ids[i] = (i / 3) % 2;
    }
    cudaStream_t primary, other;
    check(cudaStreamCreateWithFlags(&primary, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    float *input;
    Output *gpu, *read;
    check(cudaMalloc(&input, sizeof(p)));
    check(cudaMalloc(&gpu, 2 * sizeof(Output)));
    check(cudaMallocHost(&read, 2 * sizeof(Output)));
    FcdContactPairs a = gpu[0].view(), b = gpu[1].view();
    FcdContactSearch self{FCD_BACKEND_MESHLET_KNN, 4, 3, .0075f, 1};
    FcdContactSearch cross{FCD_BACKEND_ST_KNN, 8, 1, .0075f, 0};
    auto create = [&] { return fcd_cuda_split_create(p, n, faces, n / 3, ids, &self, &cross); };
    ids[0] = 99;
    assert(!create());
    ids[0] = 0;
    auto d = create(), ref = create();
    assert(d && ref && fcd_cuda_split_edges(d, nullptr) == n);
    assert(fcd_cuda_split_encode(d, input, &a, nullptr, primary, other) < 0);
    for (auto stream : {primary, other}) {
        assert(!fcd_cuda_split_reset(d));
        assert(!fcd_cuda_split_reset(ref));
        for (int frame = 0; frame < 8; ++frame) {
            // Alternate close and separated bodies. The secondary stream must
            // observe this frame's input and finish before the primary's copy.
            for (int i = 0; i < n; ++i)
                p[3 * i + 2] = (i / 3) * .0003f + ((frame % 4 >= 2 && ids[i]) ? .05f : 0.f);
            Output host[2];
            auto h0 = host[0].view(), h1 = host[1].view();
            assert(!fcd_cuda_split_detect(ref, p, &h0, &h1));
            check(cudaMemcpyAsync(input, p, sizeof(p), cudaMemcpyHostToDevice, primary));
            assert(!fcd_cuda_split_encode(d, input, &a, &b, primary, stream));
            check(cudaMemcpyAsync(read, gpu, 2 * sizeof(Output), cudaMemcpyDeviceToHost, primary));
            check(cudaStreamSynchronize(primary));
            for (bool ee : {false, true}) {
                assert(read[0].pairs(ee) == host[0].pairs(ee));
                assert(read[1].pairs(ee) == host[1].pairs(ee));
                assert(read[1].pairs(ee).empty() == (frame % 4 >= 2));
            }
        }
    }
    fcd_cuda_split_destroy(d);
    fcd_cuda_split_destroy(ref);
    check(cudaFree(input));
    check(cudaFree(gpu));
    check(cudaFreeHost(read));
    check(cudaStreamDestroy(primary));
    check(cudaStreamDestroy(other));
    std::puts("split streams passed");
}
