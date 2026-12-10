// Link against FastCollisionC (Metal) or FastCollisionCUDA and core/src/collision_mesh.cpp, e.g. on macOS:
//   swift build -c release
//   clang++ -std=c++17 -O2 -Iinclude scripts/test_meshlet_far_origin.cpp core/src/collision_mesh.cpp \
//     -L.build/release -lFastCollisionC -Wl,-rpath,$PWD/.build/release -o /tmp/t && /tmp/t
//
// meshlet-knn far from the origin (#79). A 180x180 cloth (32,400 V) folded back onto itself 3 mm apart
// is translated by +0, +64, +512, +16,384 and +70,000 m along x, y and z, in both meshlet modes. At every
// offset:
//  - the pairs of a 3-step window are graded against the frozen CPU oracle on the same translated input
//    (FP32 positions lose precision far out, so the origin run is not the reference there). VT recall
//    must match the origin's, with no invalid pairs;
//  - the discovery step (the first one after a reset) must cost at most 1.5x the origin's. FP16 boxes in
//    world space lose their culling once the FP16 spacing passes the query radius (62.5 mm at +64 m,
//    8x r) and overflow past 65,504 m.
// Optional arguments: grid size (default 180) and timing rounds (default 7).
#include "fast_collision.h"
#include "../cuda/bench/oracle.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using Detector = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;
constexpr float kRadius = 0.0075f;
constexpr float kSize = 0.6f;
constexpr float kBend = 0.0015f;  // fold radius: the two layers end up 3 mm apart
constexpr double kOffsets[] = {0.0, 64.0, 512.0, 16384.0, 70000.0};
constexpr double kMaxSlowdown = 1.5;
// Allowed drop below the origin's recall, in percentage points. VT is held exactly. Far out the FP32
// positions themselves snap to a coarse grid (1.95 mm at 16 km), so EE ranks many exact ties that the
// oracle orders differently: its Top-4 is reported but not held, and its critical recall gets a margin
// while FP32 still separates the layers (at 70 km its 7.8 mm grid merges them).
constexpr double kMaxVtDrop = 0.01;
constexpr double kMaxEeCritDrop = 5.0;

struct Pairs {
    std::vector<uint32_t> vtV, vtF, ee0, ee1;
};

struct Grade {
    double vtTop4 = 0, eeTop4 = 0, vtCrit = 0, eeCrit = 0;
    long vtMissing = 0, eeMissing = 0, vtExtra = 0, eeExtra = 0, invalid = 0;
};

void makeCloth(int n, std::vector<float>& rest, std::vector<float>& folded, std::vector<uint32_t>& faces) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const float x = (static_cast<float>(i) / static_cast<float>(n - 1) - 0.5f) * kSize;
            const float z = (static_cast<float>(j) / static_cast<float>(n - 1) - 0.5f) * kSize;
            rest.insert(rest.end(), {x, 0.0f, z});
            float fx, fy;
            if (x < -kBend) {
                fx = -x - kBend;
                fy = 0.0f;
            } else if (x <= kBend) {
                const float ang = (x + kBend) / (2.0f * kBend) * 3.14159265f;
                fx = -std::sin(ang) * kBend;
                fy = (1.0f - std::cos(ang)) * kBend;
            } else {
                fx = x - kBend;
                fy = 2.0f * kBend;
            }
            folded.insert(folded.end(), {fx, fy, z});
        }
    }
    for (int j = 0; j + 1 < n; ++j) {
        for (int i = 0; i + 1 < n; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * n + i), b = a + 1, c = a + static_cast<uint32_t>(n), d = c + 1;
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
}

std::vector<float> translated(const std::vector<float>& p, double offset) {
    std::vector<float> out(p.size());
    for (size_t k = 0; k < p.size(); ++k) out[k] = p[k] + static_cast<float>(offset);
    return out;
}

// Output buffers at the detector's pair capacity, allocated once per detector so that timed calls follow
// each other without host-side allocation in between.
struct Buffers {
    std::vector<uint32_t> vtV, vtF, ee0, ee1;
    explicit Buffers(FcdDetector* det) {
        uint32_t maxVt = 0, maxEe = 0;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        vtV.resize(maxVt); vtF.resize(maxVt); ee0.resize(maxEe); ee1.resize(maxEe);
    }
};

// Runs `steps` frames on the same positions from a reset detector and, if `out` is given, appends their
// pairs to it, as fcd-bench grades a 3-step window. `ms` is the first (discovery) step.
bool detect(FcdDetector* det, Buffers& buf, const std::vector<float>& pos, int steps, Pairs* out, double& ms) {
    fcd_reset(det);
    for (int s = 0; s < steps; ++s) {
        FcdDetectStats stats{};
        if (fcd_detect(det, pos.data(), kRadius, buf.vtV.data(), buf.vtF.data(), buf.ee0.data(), buf.ee1.data(),
                       &stats) != 0) {
            return false;
        }
        if (s == 0) ms = stats.gpu_ms;
        if (!out) continue;
        out->vtV.insert(out->vtV.end(), buf.vtV.begin(), buf.vtV.begin() + stats.vt_count);
        out->vtF.insert(out->vtF.end(), buf.vtF.begin(), buf.vtF.begin() + stats.vt_count);
        out->ee0.insert(out->ee0.end(), buf.ee0.begin(), buf.ee0.begin() + stats.ee_count);
        out->ee1.insert(out->ee1.end(), buf.ee1.begin(), buf.ee1.begin() + stats.ee_count);
    }
    return true;
}

// Fraction of oracle Top-K slots filled (any member of a tie group fills its slots), as fcd-bench scores it.
double recall(const std::vector<fcd_bench::TieGroup>& groups, const std::unordered_set<uint64_t>& found, long* missing) {
    long slots = 0, hit = 0;
    for (const auto& g : groups) {
        int got = 0;
        for (uint64_t key : g.members) {
            if (got < g.slots && found.count(key)) ++got;
        }
        slots += g.slots;
        hit += got;
    }
    if (missing) *missing = slots - hit;
    return slots == 0 ? 100.0 : 100.0 * static_cast<double>(hit) / static_cast<double>(slots);
}

Grade grade(const fcd::CollisionMesh& mesh, const fcd_bench::ExactOracleResult& ref, const Pairs& p) {
    using fcd_bench::oracle::packKey;
    Grade g;
    std::unordered_set<uint64_t> vt, ee, vtMembers, eeMembers;
    for (size_t k = 0; k < p.vtV.size(); ++k) {
        const uint32_t v = p.vtV[k], f = p.vtF[k];
        const bool valid = v < mesh.vertexCount && f < mesh.faceCount && mesh.faces[f * 3] != v &&
                           mesh.faces[f * 3 + 1] != v && mesh.faces[f * 3 + 2] != v;
        if (valid) vt.insert(packKey(v, f)); else ++g.invalid;
    }
    for (size_t k = 0; k < p.ee0.size(); ++k) {
        const uint32_t a = std::min(p.ee0[k], p.ee1[k]), b = std::max(p.ee0[k], p.ee1[k]);
        bool valid = a != b && b < mesh.edgeCount;
        if (valid) {
            const uint32_t a0 = mesh.edges[a * 2], a1 = mesh.edges[a * 2 + 1];
            const uint32_t b0 = mesh.edges[b * 2], b1 = mesh.edges[b * 2 + 1];
            valid = a0 != b0 && a0 != b1 && a1 != b0 && a1 != b1;
        }
        if (valid) ee.insert(packKey(a, b)); else ++g.invalid;
    }
    g.vtTop4 = recall(ref.vtTopKGroups, vt, &g.vtMissing);
    g.eeTop4 = recall(ref.eeTopKGroups, ee, &g.eeMissing);
    g.vtCrit = recall(ref.vtCritGroups, vt, nullptr);
    g.eeCrit = recall(ref.eeCritGroups, ee, nullptr);
    for (const auto& grp : ref.vtTopKGroups) vtMembers.insert(grp.members.begin(), grp.members.end());
    for (const auto& grp : ref.eeTopKGroups) eeMembers.insert(grp.members.begin(), grp.members.end());
    for (uint64_t key : vt) g.vtExtra += !vtMembers.count(key);
    for (uint64_t key : ee) g.eeExtra += !eeMembers.count(key);
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 180;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 7;
    if (n < 8 || rounds < 1) return 2;
    std::vector<float> rest, folded;
    std::vector<uint32_t> faces;
    makeCloth(n, rest, folded, faces);
    const uint32_t vCount = static_cast<uint32_t>(n * n), fCount = static_cast<uint32_t>(faces.size() / 3);
    constexpr size_t kCount = sizeof kOffsets / sizeof kOffsets[0];

    // The oracle runs once per offset, on the mesh with the detector's own edge numbering.
    std::vector<std::vector<float>> rests, frames;
    std::vector<fcd::CollisionMesh> meshes;
    std::vector<fcd_bench::ExactOracleResult> refs;
    for (double offset : kOffsets) {
        rests.push_back(translated(rest, offset));
        frames.push_back(translated(folded, offset));
        FcdConfig config;
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, kRadius, &config);
        Detector det(fcd_create(rests.back().data(), vCount, faces.data(), fCount, &config), fcd_destroy);
        if (!det) return 2;
        std::vector<uint32_t> edges(2 * static_cast<size_t>(fcd_edge_count(det.get())));
        fcd_get_edges(det.get(), edges.data());
        meshes.emplace_back(rests.back().data(), vCount, faces.data(), fCount, edges.data(),
                            static_cast<uint32_t>(edges.size() / 2), true);
        refs.push_back(fcd_bench::oracle::evaluate(meshes.back(), frames.back(), kRadius));
    }

    unsigned failed = 0;
    for (uint32_t high : {0u, 1u}) {
        std::vector<Detector> dets;
        std::vector<Grade> grades;
        std::vector<std::vector<double>> times(kCount);
        std::vector<Buffers> bufs;
        for (size_t i = 0; i < kCount; ++i) {
            FcdConfig config;
            fcd_default_config(FCD_BACKEND_MESHLET_KNN, kRadius, &config);
            config.meshlet_high_recall = high;
            dets.emplace_back(fcd_create(rests[i].data(), vCount, faces.data(), fCount, &config), fcd_destroy);
            if (!dets.back()) return 2;
            bufs.emplace_back(dets.back().get());
        }
        // Round 0 is graded over a 3-step window. Rounds 1-3 warm the GPU clocks up, and the rest time the
        // discovery step alone, in bursts of kBurst back-to-back calls per offset: a GPU that idles between
        // short dispatches lowers its clock (a T4 drops to a third), which would bill a fast offset for the
        // idle time before it. Offsets are interleaved so background GPU load hits them alike, and the
        // fastest call counts.
        constexpr int kBurst = 4;
        {   // Steady work first: an idle T4 sits at 300-375 MHz and needs about 1.2 s of load to reach 1,590 MHz.
            const auto t0 = std::chrono::steady_clock::now();
            double ms = 0;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2000)) {
                for (size_t i = 0; i < kCount; ++i) {
                    if (!detect(dets[i].get(), bufs[i], frames[i], 1, nullptr, ms)) return 2;
                }
            }
        }
        for (int r = 0; r < 4 + rounds; ++r) {
            for (size_t i = 0; i < kCount; ++i) {
                Pairs pairs;
                double ms = 0;
                if (r == 0) {
                    if (!detect(dets[i].get(), bufs[i], frames[i], 3, &pairs, ms)) return 2;
                    grades.push_back(grade(meshes[i], refs[i], pairs));
                    continue;
                }
                for (int b = 0; b < (r >= 4 ? kBurst : 1); ++b) {
                    if (!detect(dets[i].get(), bufs[i], frames[i], 1, nullptr, ms)) return 2;
                    if (r >= 4) times[i].push_back(ms);
                }
            }
        }
        std::printf("meshlet-knn (%s), %dx%d folded cloth, r = %.1f mm, discovery step best of %d\n",
                    high ? "high" : "fast", n, n, 1000.0 * kRadius, rounds * kBurst);
        std::printf("| offset | disc. ms | vs +0 | VT Top-4 | EE Top-4 | VT crit | EE crit | VT miss/extra | EE miss/extra | invalid |\n");
        std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        double base = 0;
        for (size_t i = 0; i < kCount; ++i) {
            const double med = *std::min_element(times[i].begin(), times[i].end());
            if (i == 0) base = med;
            const Grade& g = grades[i];
            const Grade& g0 = grades[0];
            const double slow = med / base;
            const float at = static_cast<float>(kOffsets[i]);
            const bool layersApart = std::nextafter(at, 2.0f * at + 1.0f) - at < 2.0f * kBend;
            const bool bad = slow > kMaxSlowdown || g.invalid != 0 || g.vtTop4 < g0.vtTop4 - kMaxVtDrop ||
                             g.vtCrit < g0.vtCrit - kMaxVtDrop ||
                             (layersApart && g.eeCrit < g0.eeCrit - kMaxEeCritDrop);
            failed += bad;
            std::printf("| +%.0f m | %.3f | %.2fx | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %ld / %ld | %ld / %ld | %ld |%s\n",
                        kOffsets[i], med, slow, g.vtTop4, g.eeTop4, g.vtCrit, g.eeCrit,
                        g.vtMissing, g.vtExtra, g.eeMissing, g.eeExtra, g.invalid, bad ? " FAIL" : "");
        }
    }
    std::printf("%u offset(s) failed\n", failed);
    return failed != 0;
}
