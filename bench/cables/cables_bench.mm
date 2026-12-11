// Standalone Closed-Loop Multi-Cable Metal XPBD Benchmark (Paper RFC #114 §1 & #115)
// 100% of self- and inter-cable contact resolution is driven SOLELY by FastCollision's
// emitted VT + EE pairs via `self_vt_ee_from_pairs` (zero fallback / zero local crease guard).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fast_collision.h"
#include "cables_types.h"
#include "cables_mesh.hpp"

struct BackendSpec {
    std::string id;
    std::string label;
    FcdBackend  backend;
    uint32_t    hash_stride;
    uint32_t    bvh_stride;
    uint32_t    meshlet_high_recall;
    int         fast_budget;
};

static const std::vector<BackendSpec> kAllBackends = {
    {"bvh8_exact",   "bvh8 (exact, s=1)",       FCD_BACKEND_BVH8,        2u, 1u, 0u, 0},
    {"bvh8_amort",   "bvh8 (amort, s=2)",       FCD_BACKEND_BVH8,        2u, 2u, 0u, 0},
    {"st_knn_hash",  "st-knn (hash, s=2)",      FCD_BACKEND_ST_KNN,      2u, 1u, 0u, 0},
    {"st_knn_fast",  "st-knn (fast, s=6)",      FCD_BACKEND_ST_KNN,      6u, 1u, 0u, 1},
    {"meshlet_high", "meshlet-knn (s=6, high)", FCD_BACKEND_MESHLET_KNN, 1u, 1u, 1u, 0},
    {"meshlet_fast", "meshlet-knn (s=6)",       FCD_BACKEND_MESHLET_KNN, 1u, 1u, 0u, 0},
    {"grid_hash",    "grid-hash (exact)",       FCD_BACKEND_GRID_HASH,   1u, 1u, 0u, 0},
};

struct ScenarioConfig {
    std::string name;
    bool        is_nist_tb3 = true;
    uint32_t    tb3_tier    = 1u;     // 0=4K, 1=16K, 2=32K
    uint32_t    substeps    = 6u;
    uint32_t    iterations  = 6u;
    float       damping_s   = 0.0032f;
    float       query_r     = 0.0075f;
    float       obs_skin    = 0.00058f;
    uint32_t    self_passes = 3u;
};

static bool loadObstaclesAndTb3Specs(
    const std::string &obsJsonPath,
    uint32_t detailTier,
    std::vector<ObstacleBox> &outObstacles,
    std::vector<CableSpec> &outSpecs
) {
    outObstacles.clear();
    outSpecs.clear();
    NSString *nsPath = [NSString stringWithUTF8String:obsJsonPath.c_str()];
    NSData *data = [NSData dataWithContentsOfFile:nsPath];
    if (!data) {
        fprintf(stderr, "ERROR: Cannot read obstacles JSON: %s\n", obsJsonPath.c_str());
        return false;
    }
    NSError *jerr = nil;
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
    if (![root isKindOfClass:[NSDictionary class]]) {
        fprintf(stderr, "ERROR: Invalid obstacles JSON: %s\n", jerr ? jerr.localizedDescription.UTF8String : "not dict");
        return false;
    }
    NSDictionary *d = (NSDictionary *)root;

    NSMutableArray *items = [NSMutableArray array];
    if ([d[@"obstacles"] isKindOfClass:[NSArray class]]) [items addObjectsFromArray:d[@"obstacles"]];
    if ([d[@"boxes"] isKindOfClass:[NSArray class]])     [items addObjectsFromArray:d[@"boxes"]];
    if ([d[@"cylinders"] isKindOfClass:[NSArray class]]) {
        for (NSDictionary *c in d[@"cylinders"]) {
            NSMutableDictionary *mc = [c mutableCopy];
            if (!mc[@"type"] && !mc[@"kind"]) mc[@"type"] = @"cylinder";
            [items addObject:mc];
        }
    }

    for (id obj in items) {
        if (![obj isKindOfClass:[NSDictionary class]]) continue;
        if (outObstacles.size() >= CB_MAX_OBSTACLES) break;
        NSDictionary *od = (NSDictionary *)obj;
        NSString *kindStr = [od[@"type"] isKindOfClass:[NSString class]] ? [od[@"type"] lowercaseString]
                          : ([od[@"kind"] isKindOfClass:[NSString class]] ? [od[@"kind"] lowercaseString] : @"box");
        float mu = od[@"mu"] ? [od[@"mu"] floatValue] : 0.0f;
        ObstacleBox ob{};
        if ([kindStr containsString:@"cyl"] || [kindStr containsString:@"post"] || od[@"radius"] != nil || od[@"r"] != nil) {
            float cx = od[@"cx"] ? [od[@"cx"] floatValue] : (od[@"x"] ? [od[@"x"] floatValue] : 0.0f);
            float cy = od[@"cy"] ? [od[@"cy"] floatValue] : (od[@"y"] ? [od[@"y"] floatValue] : 0.0f);
            float z0 = od[@"z0"] ? [od[@"z0"] floatValue] : 0.0f;
            float z1 = od[@"z1"] ? [od[@"z1"] floatValue] : 0.025f;
            float r  = od[@"radius"] ? [od[@"radius"] floatValue] : (od[@"r"] ? [od[@"r"] floatValue] : 0.005f);
            if (r <= 1e-6f || z1 <= z0 + 1e-6f) continue;
            ob.p0_kind = simd_make_float4(cx, cy, z0, 1.0f);
            ob.p1_mu   = simd_make_float4(r, 0.0f, z1, mu);
            outObstacles.push_back(ob);
        } else {
            if (od[@"x0"] == nil || od[@"x1"] == nil) continue;
            float x0 = [od[@"x0"] floatValue], y0 = [od[@"y0"] floatValue], z0 = [od[@"z0"] floatValue];
            float x1 = [od[@"x1"] floatValue], y1 = [od[@"y1"] floatValue], z1 = [od[@"z1"] floatValue];
            if (x1 < x0) std::swap(x0, x1);
            if (y1 < y0) std::swap(y0, y1);
            if (z1 < z0) std::swap(z0, z1);
            if (z1 <= 0.00015f) continue;
            if ((x1 - x0) < 1e-5f || (y1 - y0) < 1e-5f || (z1 - z0) < 1e-5f) continue;
            ob.p0_kind = simd_make_float4(x0, y0, z0, 0.0f);
            ob.p1_mu   = simd_make_float4(x1, y1, z1, mu);
            outObstacles.push_back(ob);
        }
    }

    const uint32_t leftNx  = (detailTier == 2u) ? 641u  : ((detailTier == 1u) ? 401u  : 161u);
    const uint32_t leftNy  = (detailTier == 2u) ? 25u   : ((detailTier == 1u) ? 21u   : 11u);
    const uint32_t roundNx = (detailTier == 2u) ? 2700u : ((detailTier == 1u) ? 1300u : 380u);
    const uint32_t roundNy = 3u;

    NSDictionary *lanes = [d[@"lanes"] isKindOfClass:[NSDictionary class]] ? d[@"lanes"] : nil;
    if (!lanes) {
        fprintf(stderr, "ERROR: Missing 'lanes' in %s\n", obsJsonPath.c_str());
        return false;
    }

    auto loadVec3Array = [](NSArray *arr) -> std::vector<simd_float3> {
        std::vector<simd_float3> pts;
        if (![arr isKindOfClass:[NSArray class]]) return pts;
        for (NSArray *p in arr) {
            if ([p isKindOfClass:[NSArray class]] && p.count >= 3) {
                pts.push_back(simd_make_float3([p[0] floatValue], [p[1] floatValue], [p[2] floatValue]));
            }
        }
        return pts;
    };

    // 1. Left Lane: 26-pin 33x1.0 mm flat gray IDC ribbon
    if (NSDictionary *ld = lanes[@"left_flat_ribbon"]; [ld isKindOfClass:[NSDictionary class]]) {
        CableSpec sp{};
        sp.nx = leftNx; sp.ny = leftNy;
        sp.width_m = ld[@"width_m"] ? [ld[@"width_m"] floatValue] : 0.033f;
        sp.t_flex = ld[@"thickness_m"] ? [ld[@"thickness_m"] floatValue] : 0.0010f;
        sp.is_round = false;
        sp.pin_tail = true; sp.pin_tip = true;
        sp.e_mem_scale = 1.50f;
        sp.e_bend_scale = 0.45f;
        sp.waypoints = loadVec3Array(ld[@"waypoints_m"]);
        auto wdirs = loadVec3Array(ld[@"width_dirs"]);
        if (wdirs.size() == sp.waypoints.size()) sp.width_dirs = std::move(wdirs);
        outSpecs.push_back(std::move(sp));
    }

    // 2. Middle Lane: Ø6.0 mm red Cat 6 cable
    if (NSDictionary *md = lanes[@"middle_red_ethernet"]; [md isKindOfClass:[NSDictionary class]]) {
        CableSpec sp{};
        sp.nx = roundNx; sp.ny = roundNy;
        float diam = md[@"diameter_m"] ? [md[@"diameter_m"] floatValue] : 0.0060f;
        sp.t_flex = diam;
        sp.width_m = diam * 0.24f;
        sp.is_round = true;
        sp.pin_tail = true; sp.pin_tip = true;
        sp.e_mem_scale = 3.50f;
        sp.e_bend_scale = 2.80f;
        sp.slack_scale = 1.005f;
        sp.waypoints = loadVec3Array(md[@"waypoints_m"]);
        outSpecs.push_back(std::move(sp));
    }

    // 3. Right Lane: Ø3.5 mm black audio cable
    if (NSDictionary *rd = lanes[@"right_black_audio"]; [rd isKindOfClass:[NSDictionary class]]) {
        CableSpec sp{};
        sp.nx = roundNx; sp.ny = roundNy;
        float diam = rd[@"diameter_m"] ? [rd[@"diameter_m"] floatValue] : 0.0035f;
        sp.t_flex = diam;
        sp.width_m = diam * 0.26f;
        sp.is_round = true;
        sp.pin_tail = true; sp.pin_tip = true;
        sp.e_mem_scale = 3.50f;
        sp.e_bend_scale = 0.90f;
        sp.slack_scale = 1.005f;
        sp.waypoints = loadVec3Array(rd[@"waypoints_m"]);
        outSpecs.push_back(std::move(sp));
    }

    return !outSpecs.empty();
}

static void buildObstacleGrid(
    const std::vector<ObstacleBox> &obstacles,
    ObsGridHeader &outHeader,
    std::vector<uint32_t> &outOffsets,
    std::vector<uint16_t> &outIndices
) {
    std::memset(&outHeader, 0, sizeof(outHeader));
    const uint32_t res = CB_OBS_GRID_RES;
    const uint32_t numCells = CB_OBS_GRID_CELLS;
    outOffsets.assign(numCells + 1u, 0u);
    outIndices.clear();

    if (obstacles.empty()) return;

    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    for (const auto &ob : obstacles) {
        if (ob.p0_kind.w >= 0.5f) {
            float cx = ob.p0_kind.x, cy = ob.p0_kind.y, R = ob.p1_mu.x;
            minX = std::min(minX, cx - R); maxX = std::max(maxX, cx + R);
            minY = std::min(minY, cy - R); maxY = std::max(maxY, cy + R);
        } else {
            minX = std::min(minX, ob.p0_kind.x); maxX = std::max(maxX, ob.p1_mu.x);
            minY = std::min(minY, ob.p0_kind.y); maxY = std::max(maxY, ob.p1_mu.y);
        }
    }
    const float margin = 0.030f;
    minX -= margin; minY -= margin; maxX += margin; maxY += margin;
    float spanX = std::max(maxX - minX, 0.05f);
    float spanY = std::max(maxY - minY, 0.05f);
    float invX = float(res) / spanX;
    float invY = float(res) / spanY;
    const float padXY = 0.016f;

    std::vector<std::vector<uint16_t>> cells(numCells);
    const uint32_t nObs = uint32_t(std::min<size_t>(obstacles.size(), CB_MAX_OBSTACLES));
    for (uint32_t oi = 0u; oi < nObs; ++oi) {
        const auto &ob = obstacles[oi];
        float ox0, oy0, ox1, oy1;
        if (ob.p0_kind.w >= 0.5f) {
            float cx = ob.p0_kind.x, cy = ob.p0_kind.y, R = ob.p1_mu.x;
            ox0 = cx - R; ox1 = cx + R; oy0 = cy - R; oy1 = cy + R;
        } else {
            ox0 = ob.p0_kind.x; ox1 = ob.p1_mu.x; oy0 = ob.p0_kind.y; oy1 = ob.p1_mu.y;
        }
        int gx0 = std::clamp(int(std::floor(((ox0 - padXY) - minX) * invX)), 0, int(res) - 1);
        int gx1 = std::clamp(int(std::floor(((ox1 + padXY) - minX) * invX)), 0, int(res) - 1);
        int gy0 = std::clamp(int(std::floor(((oy0 - padXY) - minY) * invY)), 0, int(res) - 1);
        int gy1 = std::clamp(int(std::floor(((oy1 + padXY) - minY) * invY)), 0, int(res) - 1);
        for (int gy = gy0; gy <= gy1; ++gy) {
            for (int gx = gx0; gx <= gx1; ++gx) {
                cells[size_t(gy) * res + size_t(gx)].push_back(uint16_t(oi));
            }
        }
    }
    for (uint32_t c = 0u; c < numCells; ++c) {
        outOffsets[c] = uint32_t(outIndices.size());
        outIndices.insert(outIndices.end(), cells[c].begin(), cells[c].end());
    }
    outOffsets[numCells] = uint32_t(outIndices.size());

    outHeader.min_inv  = simd_make_float4(minX, minY, invX, invY);
    outHeader.max_pad  = simd_make_float4(maxX, maxY, padXY, 0.0f);
    outHeader.grid_res = res;
    outHeader.num_obs  = nObs;
}

static void updateScenarioAPins(
    const MultiCableMesh &mesh,
    float t,
    simd_float4 *pins
) {
    std::memset(pins, 0, mesh.num_verts * sizeof(simd_float4));
    const float uEase = std::clamp(t / 0.55f, 0.0f, 1.0f);
    const float env   = uEase * uEase * (3.0f - 2.0f * uEase);

    for (size_t ci = 0; ci < mesh.cables.size(); ++ci) {
        const CableDesc &cb = mesh.cables[ci];
        const float phase = float(ci) * 1.18f;
        const float breath = 0.74f + 0.26f * std::sin(t * 0.61f + phase * 1.3f);
        const float w1 = (0.64f * std::sin(t * 2.55f + phase) +
                          0.36f * std::sin(t * 4.23f + 1.7f * phase + 0.6f)) * env * breath;
        const float w2 = (0.60f * std::sin(t * 1.97f + phase + 1.2f) +
                          0.40f * std::cos(t * 3.51f + 0.9f * phase)) * env * breath;
        const uint32_t spanA = (cb.nx * ((ci == 0u) ? 45u : 48u)) / 100u;
        const uint32_t spanB = (cb.nx * ((ci == 0u) ? 67u : 66u)) / 100u;
        const float ampXY = (ci == 0u) ? 0.0110f : 0.0085f;
        const float ampZ  = (ci == 0u) ? 0.0065f : 0.0060f;
        const uint32_t refNx = (ci == 0u) ? 161u : 380u;
        const float totalK   = (ci == 0u) ? (11.0f * 11.0f) : (18.0f * 3.0f);
        const int halfSpan   = std::max(0, int(std::lround(0.5f * (float(cb.nx) / float(refNx) - 1.0f))));

        for (uint32_t spanCenter : {spanA, spanB}) {
            if (spanCenter <= uint32_t(halfSpan + 4) || spanCenter + uint32_t(halfSpan + 4) >= cb.nx) continue;
            const bool isA = (spanCenter == spanA);
            simd_float3 delta = isA
                ? simd_make_float3(ampXY * w1, ampXY * (0.45f * env + 0.55f * std::fabs(w2)), ampZ * w2)
                : simd_make_float3(ampXY * (-w2), -ampXY * (0.35f * env + 0.45f * std::fabs(w1)), ampZ * w1);
            float wSum = 0.0f;
            for (int d = -halfSpan; d <= halfSpan; ++d) {
                float wRow = (halfSpan == 0)
                    ? 1.0f
                    : (0.5f * (1.0f + std::cos(float(M_PI) * float(d) / float(halfSpan + 1))));
                wSum += wRow * float(cb.ny);
            }
            const float invWSum = 1.0f / std::max(wSum, 1e-6f);
            for (int d = -halfSpan; d <= halfSpan; ++d) {
                uint32_t ix = uint32_t(int(spanCenter) + d);
                float wRow = (halfSpan == 0)
                    ? 1.0f
                    : (0.5f * (1.0f + std::cos(float(M_PI) * float(d) / float(halfSpan + 1))));
                float kVert = totalK * wRow * invWSum;
                for (uint32_t iy = 0; iy < cb.ny; ++iy) {
                    uint32_t vid = cb.vert_offset + ix * cb.ny + iy;
                    simd_float3 r0 = mesh.rest_positions[vid].xyz;
                    simd_float3 tgt = r0 + delta;
                    pins[vid] = simd_make_float4(tgt.x, tgt.y, tgt.z, kVert);
                }
            }
        }
    }
}

// Scenario B: Deterministic ±270 deg axial twist + cross-pressing + lateral sliding boundary clamps
static void updateScenarioBPins(
    const MultiCableMesh &mesh,
    float t,
    simd_float4 *pins
) {
    std::memset(pins, 0, mesh.num_verts * sizeof(simd_float4));
    const float uEase = std::clamp(t / 1.20f, 0.0f, 1.0f);
    const float env   = uEase * uEase * (3.0f - 2.0f * uEase);
    const float uPress = std::clamp(t / 1.50f, 0.0f, 1.0f);
    const float envP  = uPress * uPress * (3.0f - 2.0f * uPress);

    const float L = 0.360f;
    const float halfL = 0.5f * L;
    const float W = 0.036f;
    const float dxRow = L / float(200u);

    for (uint32_t ci = 0; ci < uint32_t(mesh.cables.size()); ++ci) {
        const CableDesc &cb = mesh.cables[ci];
        const bool isUpper = (ci >= 2u);
        const float pairSign = ((ci & 1u) == 0u) ? -1.0f : +1.0f;

        // Vertical anchor clamping (suspended cleanly at z~110 mm, never hitting floor!):
        // Lower pair rises (110 -> 114 mm) while upper pair drops (116 -> 107.5 mm), pressing upper ribbons
        // firmly across lower ribbons over all 4 crossing zones with sustained contact.
        float zAnchor = 0.110f;
        if (!isUpper) {
            zAnchor = 0.110f + envP * (0.0040f + 0.0022f * std::sin(1.05f * t + float(ci) * 0.70f));
        } else {
            zAnchor = 0.116f + envP * (-0.0085f - 0.0022f * std::cos(1.20f * t + float(ci) * 0.90f));
        }

        // Lateral scissor/sliding: bring parallel pairs close (42-50 mm centers > 36 mm width) so twisted flanks slide cleanly
        float latBase = pairSign * 0.030f;
        float latShift = -pairSign * env * (0.0055f + 0.0030f * std::sin(0.95f * t + float(ci) * 0.65f));
        float latPos = latBase + latShift;

        // Axial twist: reaches full ±270 deg (±1.5*pi rad) differential between tail and tip!
        float twistTotal = env * (1.5f * float(M_PI)) * std::sin(0.65f * t + float(ci) * 0.85f);

        // Axial inward compression (slack) accommodating helical outer-edge path + inducing gentle self-folding
        float twistNorm = std::fabs(twistTotal) / (1.5f * float(M_PI));
        float slackEachEnd = env * (0.0025f + 0.0050f * twistNorm +
                                    0.0018f * (0.5f + 0.5f * std::sin(1.25f * t + float(ci) * 1.1f)));

        auto writeEndRow = [&](uint32_t ix, bool isTip) {
            float sgn = isTip ? +1.0f : -1.0f;
            float rowInset = isTip ? float(cb.nx - 1u - ix) * dxRow : float(ix) * dxRow;
            float axial = sgn * (halfL - slackEachEnd - rowInset);
            // Smooth linear twist gradient across the 2 pinned clamp rows so exit derivative matches helical ribbon!
            float rowU = float(ix) / float(cb.nx - 1u);
            float theta = (0.5f - rowU) * twistTotal;
            float ct = std::cos(theta);
            float st = std::sin(theta);

            for (uint32_t iy = 0; iy < cb.ny; ++iy) {
                float yLoc = (float(iy) / float(cb.ny - 1u) - 0.5f) * W;
                float lat = latPos + yLoc * ct;
                float z   = zAnchor + yLoc * st;
                simd_float3 tgt = (!isUpper)
                    ? simd_make_float3(axial, lat, z)
                    : simd_make_float3(lat, axial, z);
                uint32_t vid = cb.vert_offset + ix * cb.ny + iy;
                // pt.w = -1.0f signals hard kinematic anchor update in cable_predict_inertia
                pins[vid] = simd_make_float4(tgt.x, tgt.y, tgt.z, -1.0f);
            }
        };

        writeEndRow(0u, false);
        writeEndRow(1u, false);
        writeEndRow(cb.nx - 2u, true);
        writeEndRow(cb.nx - 1u, true);
    }
}

class CableMetalRunner {
public:
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> psoPredict = nil;
    id<MTLComputePipelineState> psoXpbdInit = nil;
    id<MTLComputePipelineState> psoXpbdEdge = nil;
    id<MTLComputePipelineState> psoXpbdEdgeObs = nil;
    id<MTLComputePipelineState> psoXpbdHinge = nil;
    id<MTLComputePipelineState> psoXpbdContactPin = nil;
    id<MTLComputePipelineState> psoSelfClear = nil;
    id<MTLComputePipelineState> psoSelfVtEe = nil;
    id<MTLComputePipelineState> psoSelfApply = nil;
    id<MTLComputePipelineState> psoFinalize = nil;

    // Mesh & GPU buffers
    MultiCableMesh mesh;
    std::vector<ObstacleBox> obstacles;
    ObsGridHeader obsGridHeader{};
    std::vector<uint32_t> obsGridOffsets;
    std::vector<uint16_t> obsGridIndices;

    id<MTLBuffer> posBuf = nil, velBuf = nil, posPrevBuf = nil;
    id<MTLBuffer> metaBuf = nil, triBuf = nil, hingeBuf = nil, cableBuf = nil;
    id<MTLBuffer> gEdgeBuf = nil, gEdgeOffBuf = nil, elamBuf = nil;
    id<MTLBuffer> gHingeIdBuf = nil, gHingeOffBuf = nil, hlamBuf = nil, hprevBuf = nil;
    id<MTLBuffer> tetherBuf = nil, tetherOffBuf = nil;
    id<MTLBuffer> pinTargetBuf = nil, pinLamBuf = nil;
    id<MTLBuffer> obsBuf = nil, obsOffBuf = nil, obsIdxBuf = nil;
    id<MTLBuffer> selfCorrBuf = nil, selfOverlapBuf = nil, selfDeltaBuf = nil, activeCountsBuf = nil;

    // FastCollision state
    FcdDetector *fcdDet = nullptr;
    uint32_t fcdMaxVt = 0, fcdMaxEe = 0, fcdEdgeCount = 0;
    std::vector<float> fcdPosScratch;
    id<MTLBuffer> fcdEdgesBuf = nil, fcdVtVBuf = nil, fcdVtFBuf = nil, fcdEe0Buf = nil, fcdEe1Buf = nil;

    ~CableMetalRunner() { destroyFcd(); }

    bool initMetal(const std::string &kernelPath) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "ERROR: No Metal GPU device available.\n");
            return false;
        }
        queue = [device newCommandQueue];
        NSString *path = [NSString stringWithUTF8String:kernelPath.c_str()];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "ERROR: Cannot read Metal kernels %s: %s\n",
                    kernelPath.c_str(), err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        // Inline cables_types.h directly so Metal compilation needs no extra include path
        NSString *dir = [path stringByDeletingLastPathComponent];
        NSString *hdrPath = [dir stringByAppendingPathComponent:@"cables_types.h"];
        NSString *hdr = [NSString stringWithContentsOfFile:hdrPath encoding:NSUTF8StringEncoding error:&err];
        if (!hdr) {
            fprintf(stderr, "ERROR: Cannot read cables_types.h at %s\n", hdrPath.UTF8String);
            return false;
        }
        NSString *combined = [src stringByReplacingOccurrencesOfString:@"#include \"cables_types.h\"" withString:hdr];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:combined options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: Metal shader compile failed:\n%s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        auto mkPso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                fprintf(stderr, "ERROR: Missing kernel %s\n", name.UTF8String);
                return nil;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                fprintf(stderr, "ERROR: PSO failed for %s: %s\n", name.UTF8String,
                        perr ? perr.localizedDescription.UTF8String : "unknown");
            }
            return pso;
        };
        psoPredict        = mkPso(@"cable_predict_inertia");
        psoXpbdInit       = mkPso(@"xpbd_global_init_step");
        psoXpbdEdge       = mkPso(@"xpbd_edge_color_step");
        psoXpbdEdgeObs    = mkPso(@"xpbd_edge_obs_global");
        psoXpbdHinge      = mkPso(@"xpbd_hinge_color_step");
        psoXpbdContactPin = mkPso(@"xpbd_contact_pin_step");
        psoSelfClear      = mkPso(@"self_clear_corr_only");
        psoSelfVtEe       = mkPso(@"self_vt_ee_from_pairs");
        psoSelfApply      = mkPso(@"self_apply_pass");
        psoFinalize       = mkPso(@"cable_finalize_vel");
        return psoPredict && psoXpbdInit && psoXpbdEdge && psoXpbdEdgeObs &&
               psoXpbdHinge && psoXpbdContactPin && psoSelfClear &&
               psoSelfVtEe && psoSelfApply && psoFinalize;
    }

    id<MTLBuffer> mkShared(const void *data, size_t bytes) {
        size_t alloc = std::max<size_t>(bytes, 64);
        id<MTLBuffer> b = [device newBufferWithLength:alloc options:MTLResourceStorageModeShared];
        if (data && bytes > 0) std::memcpy(b.contents, data, bytes);
        else std::memset(b.contents, 0, alloc);
        return b;
    }

    void uploadMesh(const MultiCableMesh &m, const std::vector<ObstacleBox> &obs) {
        mesh = m;
        obstacles = obs;
        buildObstacleGrid(obstacles, obsGridHeader, obsGridOffsets, obsGridIndices);

        const uint32_t V = mesh.num_verts;
        posBuf         = mkShared(mesh.rest_positions.data(), V * sizeof(simd_float4));
        velBuf         = mkShared(nullptr, V * sizeof(simd_float4));
        posPrevBuf     = mkShared(mesh.rest_positions.data(), V * sizeof(simd_float4));
        metaBuf        = mkShared(mesh.vert_meta.data(), V * sizeof(VertexMeta));
        triBuf         = mkShared(mesh.tris.data(), mesh.tris.size() * sizeof(TriElem));
        hingeBuf       = mkShared(mesh.hinges.data(), mesh.hinges.size() * sizeof(HingeElem));
        cableBuf       = mkShared(mesh.cables.data(), mesh.cables.size() * sizeof(CableDesc));
        gEdgeBuf       = mkShared(mesh.global_xpbd_edges.data(), mesh.global_xpbd_edges.size() * sizeof(XpbdEdge));
        gEdgeOffBuf    = mkShared(mesh.global_xpbd_edge_offsets.data(), mesh.global_xpbd_edge_offsets.size() * sizeof(uint32_t));
        elamBuf        = mkShared(nullptr, std::max<size_t>(mesh.num_xpbd_edges, 1u) * sizeof(float));
        gHingeIdBuf    = mkShared(mesh.global_hinge_ids.data(), mesh.global_hinge_ids.size() * sizeof(uint32_t));
        gHingeOffBuf   = mkShared(mesh.global_hinge_offsets.data(), mesh.global_hinge_offsets.size() * sizeof(uint32_t));
        hlamBuf        = mkShared(nullptr, std::max<size_t>(mesh.num_hinges, 1u) * sizeof(float));
        hprevBuf       = mkShared(nullptr, std::max<size_t>(mesh.num_hinges, 1u) * sizeof(float));
        tetherBuf      = mkShared(mesh.tether_edges.data(), mesh.tether_edges.size() * sizeof(XpbdEdge));
        tetherOffBuf   = mkShared(mesh.tether_edge_offsets.data(), mesh.tether_edge_offsets.size() * sizeof(uint32_t));
        pinTargetBuf   = mkShared(nullptr, V * sizeof(simd_float4));
        pinLamBuf      = mkShared(nullptr, V * sizeof(simd_float4));
        obsBuf         = mkShared(obstacles.empty() ? nullptr : obstacles.data(),
                                  std::max<size_t>(obstacles.size(), 1u) * sizeof(ObstacleBox));
        obsOffBuf      = mkShared(obsGridOffsets.data(), obsGridOffsets.size() * sizeof(uint32_t));
        obsIdxBuf      = mkShared(obsGridIndices.empty() ? nullptr : obsGridIndices.data(),
                                  std::max<size_t>(obsGridIndices.size(), 1u) * sizeof(uint16_t));
        selfCorrBuf    = mkShared(nullptr, 4 * size_t(V) * sizeof(int32_t));
        selfOverlapBuf = mkShared(nullptr, 64);
        selfDeltaBuf   = mkShared(nullptr, V * sizeof(simd_float4));
        activeCountsBuf = mkShared(nullptr, 64);
    }

    void resetToPositions(const std::vector<simd_float4> &positions) {
        const uint32_t V = mesh.num_verts;
        std::memcpy(posBuf.contents, positions.data(), V * sizeof(simd_float4));
        std::memcpy(posPrevBuf.contents, positions.data(), V * sizeof(simd_float4));
        std::memset(velBuf.contents, 0, V * sizeof(simd_float4));
        std::memset(pinTargetBuf.contents, 0, V * sizeof(simd_float4));
        std::memset(selfDeltaBuf.contents, 0, V * sizeof(simd_float4));
        if (fcdDet) fcd_reset(fcdDet);
    }

    void destroyFcd() {
        if (fcdDet) {
            fcd_destroy(fcdDet);
            fcdDet = nullptr;
        }
    }

    bool initFcd(const BackendSpec &spec, float queryRadius, const std::vector<simd_float4> &restPos) {
        destroyFcd();
        const uint32_t V = mesh.num_verts;
        const uint32_t F = mesh.num_tris;
        fcdPosScratch.resize(size_t(V) * 3u);
        for (uint32_t v = 0; v < V; ++v) {
            fcdPosScratch[v * 3 + 0] = restPos[v].x;
            fcdPosScratch[v * 3 + 1] = restPos[v].y;
            fcdPosScratch[v * 3 + 2] = restPos[v].z;
        }
        FcdConfig cfg{};
        fcd_default_config(spec.backend, queryRadius, &cfg);
        cfg.hash_stride = spec.hash_stride;
        cfg.bvh_stride = spec.bvh_stride;
        cfg.meshlet_high_recall = spec.meshlet_high_recall;
        // Generous capacities so exact grid-hash never drops pairs on dense bundles
        cfg.max_vt_pairs = std::max(V * 32u, 131072u);
        cfg.max_ee_pairs = std::max(F * 32u, 262144u);

        fcdDet = fcd_create(fcdPosScratch.data(), V, mesh.tri_indices.data(), F, &cfg);
        if (!fcdDet) {
            fprintf(stderr, "ERROR: fcd_create failed for backend %s\n", spec.label.c_str());
            return false;
        }
        if (spec.backend == FCD_BACKEND_ST_KNN) {
            fcd_set_fast_budget(fcdDet, spec.fast_budget);
        }
        fcd_get_result_capacity(fcdDet, &fcdMaxVt, &fcdMaxEe);
        fcdEdgeCount = fcd_edge_count(fcdDet);
        std::vector<uint32_t> edges(size_t(fcdEdgeCount) * 2u, 0u);
        if (fcdEdgeCount > 0u) fcd_get_edges(fcdDet, edges.data());

        fcdEdgesBuf = mkShared(edges.data(), edges.size() * sizeof(uint32_t));
        fcdEdgesHost = std::move(edges);
        fcdVtVBuf   = mkShared(nullptr, std::max<uint32_t>(fcdMaxVt, 16u) * sizeof(uint32_t));
        fcdVtFBuf   = mkShared(nullptr, std::max<uint32_t>(fcdMaxVt, 16u) * sizeof(uint32_t));
        fcdEe0Buf   = mkShared(nullptr, std::max<uint32_t>(fcdMaxEe, 16u) * sizeof(uint32_t));
        fcdEe1Buf   = mkShared(nullptr, std::max<uint32_t>(fcdMaxEe, 16u) * sizeof(uint32_t));
        return true;
    }

    std::vector<uint32_t> fcdEdgesHost;

    struct SubstepTiming {
        double solver_gpu_ms = 0.0;
        double det_gpu_ms    = 0.0;
        double resolve_gpu_ms = 0.0;
        uint32_t emitted_vt  = 0;
        uint32_t emitted_ee  = 0;
        uint32_t active_vt   = 0;
        uint32_t active_ee   = 0;
        uint32_t dropped     = 0;
    };

    SubstepTiming stepSubstep(const ScenarioConfig &sc, float subDt, bool runSelfColl) {
        SubstepTiming st{};
        const uint32_t V = mesh.num_verts;
        const uint32_t iters = sc.iterations;
        const uint32_t gEC = mesh.global_num_edge_colors;
        const uint32_t gHC = mesh.global_num_hinge_colors;
        const uint32_t edgeSweeps = (V > 8000u) ? 2u : 1u;

        SimParams params{};
        params.dt               = subDt;
        params.gravity_z        = -9.81f;
        params.damping          = sc.damping_s;
        params.e_mem            = CB_E_MEM_DEFAULT;
        params.e_bend           = CB_E_BEND_DEFAULT;
        params.nu               = CB_NU_DEFAULT;
        params.friction_mu      = 0.35f;
        params.obs_skin         = sc.obs_skin;
        params.num_verts        = V;
        params.num_tris         = mesh.num_tris;
        params.num_hinges       = mesh.num_hinges;
        params.num_xpbd_edges   = mesh.num_xpbd_edges;
        params.num_iters        = iters;
        params.num_obstacles    = uint32_t(obstacles.size());
        params.num_cables       = uint32_t(mesh.cables.size());
        params.enable_obstacles = (sc.is_nist_tb3 && !obstacles.empty()) ? 1u : 0u;

        // 1. Solver command buffer (predict + global XPBD edges/hinges/tethers/obstacles)
        id<MTLCommandBuffer> cbSolver = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cbSolver computeCommandEncoder];

        auto dispatchEdgeSweep = [&](bool revOrder, uint32_t padFlags) {
            for (uint32_t ci = 0u; ci < gEC; ++ci) {
                uint32_t c = revOrder ? (gEC - 1u - ci) : ci;
                uint32_t cnt = mesh.global_xpbd_edge_offsets[c + 1u] - mesh.global_xpbd_edge_offsets[c];
                if (cnt == 0u) continue;
                SimParams ep = params;
                ep.active_color = c;
                ep.xpbd_pad0 = padFlags;
                [enc setComputePipelineState:psoXpbdEdge];
                [enc setBuffer:posBuf offset:0 atIndex:0];
                [enc setBuffer:metaBuf offset:0 atIndex:1];
                [enc setBuffer:gEdgeBuf offset:0 atIndex:2];
                [enc setBuffer:gEdgeOffBuf offset:0 atIndex:3];
                [enc setBuffer:elamBuf offset:0 atIndex:4];
                [enc setBuffer:selfOverlapBuf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(cnt, 64u), 1, 1)];
            }
        };

        auto dispatchEdgeObsSweep = [&](bool revOrder, uint32_t padFlags) {
            if (params.enable_obstacles == 0u || obsGridHeader.grid_res == 0u) return;
            for (uint32_t ci = 0u; ci < gEC; ++ci) {
                uint32_t c = revOrder ? (gEC - 1u - ci) : ci;
                uint32_t cnt = mesh.global_xpbd_edge_offsets[c + 1u] - mesh.global_xpbd_edge_offsets[c];
                if (cnt == 0u) continue;
                SimParams ep = params;
                ep.active_color = c;
                ep.xpbd_pad0 = padFlags;
                [enc setComputePipelineState:psoXpbdEdgeObs];
                [enc setBuffer:posBuf offset:0 atIndex:0];
                [enc setBuffer:posPrevBuf offset:0 atIndex:1];
                [enc setBuffer:metaBuf offset:0 atIndex:2];
                [enc setBuffer:gEdgeBuf offset:0 atIndex:3];
                [enc setBuffer:gEdgeOffBuf offset:0 atIndex:4];
                [enc setBuffer:obsBuf offset:0 atIndex:5];
                [enc setBytes:&obsGridHeader length:sizeof(obsGridHeader) atIndex:6];
                [enc setBuffer:obsOffBuf offset:0 atIndex:7];
                [enc setBuffer:obsIdxBuf offset:0 atIndex:8];
                [enc setBuffer:cableBuf offset:0 atIndex:9];
                [enc setBuffer:selfOverlapBuf offset:0 atIndex:10];
                [enc setBytes:&ep length:sizeof(ep) atIndex:11];
                [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(cnt, 64u), 1, 1)];
            }
        };

        auto dispatchContactPin = [&](uint32_t iterIdx, uint32_t padFlags) {
            SimParams cp = params;
            cp.iter_idx = iterIdx;
            cp.xpbd_pad0 = padFlags;
            [enc setComputePipelineState:psoXpbdContactPin];
            [enc setBuffer:posBuf offset:0 atIndex:0];
            [enc setBuffer:posPrevBuf offset:0 atIndex:1];
            [enc setBuffer:metaBuf offset:0 atIndex:2];
            [enc setBuffer:pinTargetBuf offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc setBuffer:obsBuf offset:0 atIndex:5];
            [enc setBuffer:pinLamBuf offset:0 atIndex:6];
            [enc setBytes:&obsGridHeader length:sizeof(obsGridHeader) atIndex:7];
            [enc setBuffer:obsOffBuf offset:0 atIndex:8];
            [enc setBuffer:obsIdxBuf offset:0 atIndex:9];
            [enc setBuffer:selfOverlapBuf offset:0 atIndex:10];
            [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        // Predict inertia
        [enc setComputePipelineState:psoPredict];
        [enc setBuffer:posBuf offset:0 atIndex:0];
        [enc setBuffer:velBuf offset:0 atIndex:1];
        [enc setBuffer:posPrevBuf offset:0 atIndex:2];
        [enc setBuffer:metaBuf offset:0 atIndex:3];
        [enc setBuffer:pinTargetBuf offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc setBuffer:obsBuf offset:0 atIndex:6];
        [enc setBytes:&obsGridHeader length:sizeof(obsGridHeader) atIndex:7];
        [enc setBuffer:obsOffBuf offset:0 atIndex:8];
        [enc setBuffer:obsIdxBuf offset:0 atIndex:9];
        [enc setBuffer:selfDeltaBuf offset:0 atIndex:10];
        [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // XPBD init
        uint32_t initCount = std::max({V, mesh.num_xpbd_edges, mesh.num_hinges, 1u});
        [enc setComputePipelineState:psoXpbdInit];
        [enc setBuffer:posPrevBuf offset:0 atIndex:0];
        [enc setBuffer:hingeBuf offset:0 atIndex:1];
        [enc setBuffer:elamBuf offset:0 atIndex:2];
        [enc setBuffer:hlamBuf offset:0 atIndex:3];
        [enc setBuffer:hprevBuf offset:0 atIndex:4];
        [enc setBuffer:pinLamBuf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(initCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        for (uint32_t it = 0u; it < iters; ++it) {
            params.iter_idx = it;
            bool rev = ((it & 1u) != 0u);

            // Dihedral bending
            for (uint32_t ci = 0u; ci < gHC; ++ci) {
                uint32_t c = rev ? (gHC - 1u - ci) : ci;
                uint32_t cnt = mesh.global_hinge_offsets[c + 1u] - mesh.global_hinge_offsets[c];
                if (cnt == 0u) continue;
                params.active_color = c;
                [enc setComputePipelineState:psoXpbdHinge];
                [enc setBuffer:posBuf offset:0 atIndex:0];
                [enc setBuffer:metaBuf offset:0 atIndex:1];
                [enc setBuffer:hingeBuf offset:0 atIndex:2];
                [enc setBuffer:gHingeIdBuf offset:0 atIndex:3];
                [enc setBuffer:gHingeOffBuf offset:0 atIndex:4];
                [enc setBuffer:hlamBuf offset:0 atIndex:5];
                [enc setBuffer:hprevBuf offset:0 atIndex:6];
                [enc setBuffer:cableBuf offset:0 atIndex:7];
                [enc setBytes:&params length:sizeof(params) atIndex:8];
                [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(cnt, 64u), 1, 1)];
            }

            // Skip-edge tethers every other iter
            if (mesh.tether_num_colors > 0u && ((it & 1u) == 0u || it + 1u == iters)) {
                for (uint32_t ti = 0u; ti < mesh.tether_num_colors; ++ti) {
                    uint32_t c = rev ? (mesh.tether_num_colors - 1u - ti) : ti;
                    uint32_t cnt = mesh.tether_edge_offsets[c + 1u] - mesh.tether_edge_offsets[c];
                    if (cnt == 0u) continue;
                    SimParams tp = params;
                    tp.active_color = c;
                    tp.xpbd_pad0 = 1u;
                    [enc setComputePipelineState:psoXpbdEdge];
                    [enc setBuffer:posBuf offset:0 atIndex:0];
                    [enc setBuffer:metaBuf offset:0 atIndex:1];
                    [enc setBuffer:tetherBuf offset:0 atIndex:2];
                    [enc setBuffer:tetherOffBuf offset:0 atIndex:3];
                    [enc setBuffer:elamBuf offset:0 atIndex:4];
                    [enc setBuffer:selfOverlapBuf offset:0 atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(cnt, 64u), 1, 1)];
                }
            }

            // Edge inextensibility
            for (uint32_t ep = 0u; ep < edgeSweeps; ++ep) {
                dispatchEdgeSweep(((it + ep) & 1u) != 0u, 0u);
            }
            if (it + 1u == iters) {
                dispatchEdgeObsSweep(false, 4u);
            }

            // Scripted pins + obstacles strictly after pins
            dispatchContactPin(it, 0u);
        }

        // Final pre-self edge-obstacle polish
        if (params.enable_obstacles != 0u) {
            dispatchEdgeObsSweep(false, 0u);
            dispatchContactPin(iters, 1u);
            dispatchEdgeObsSweep(false, 0u);
            dispatchContactPin(iters, 1u | 4u);
        } else {
            dispatchEdgeSweep(false, 1u);
            dispatchContactPin(iters, 1u | 4u);
        }

        [enc endEncoding];
        [cbSolver commit];
        [cbSolver waitUntilCompleted];
        st.solver_gpu_ms = std::max(0.0, (cbSolver.GPUEndTime - cbSolver.GPUStartTime) * 1000.0);

        // 2. FastCollision GPU detection (100% of self & inter-cable candidate pairs)
        if (runSelfColl && fcdDet) {
            const simd_float4 *pos = static_cast<const simd_float4 *>(posBuf.contents);
            for (uint32_t v = 0; v < V; ++v) {
                fcdPosScratch[v * 3 + 0] = pos[v].x;
                fcdPosScratch[v * 3 + 1] = pos[v].y;
                fcdPosScratch[v * 3 + 2] = pos[v].z;
            }
            FcdDetectStats fcdSt{};
            uint32_t *vtV = static_cast<uint32_t *>(fcdVtVBuf.contents);
            uint32_t *vtF = static_cast<uint32_t *>(fcdVtFBuf.contents);
            uint32_t *ee0 = static_cast<uint32_t *>(fcdEe0Buf.contents);
            uint32_t *ee1 = static_cast<uint32_t *>(fcdEe1Buf.contents);
            fcd_detect_sized(fcdDet, fcdPosScratch.data(), sc.query_r,
                             vtV, vtF, ee0, ee1, fcdMaxVt, fcdMaxEe, &fcdSt);
            uint32_t foundVt = 0, foundEe = 0;
            fcd_get_found_counts(fcdDet, &foundVt, &foundEe);
            st.det_gpu_ms = fcdSt.gpu_ms;
            st.emitted_vt = fcdSt.vt_count;
            st.emitted_ee = fcdSt.ee_count;
            if (foundVt > fcdSt.vt_count) st.dropped += (foundVt - fcdSt.vt_count);
            if (foundEe > fcdSt.ee_count) st.dropped += (foundEe - fcdSt.ee_count);
        }

        // 3. Pair-driven self/inter-cable resolution + post-self polish + velocity finalize
        uint32_t *acPtr = static_cast<uint32_t *>(activeCountsBuf.contents);
        acPtr[0] = 0u;
        acPtr[1] = 0u;

        id<MTLCommandBuffer> cbSelf = [queue commandBuffer];
        enc = [cbSelf computeCommandEncoder];

        const uint32_t totalPairs = st.emitted_vt + st.emitted_ee;
        if (runSelfColl && totalPairs > 0u) {
            for (uint32_t sp = 0u; sp < sc.self_passes; ++sp) {
                SimParams spParams = params;
                spParams.iter_idx = sp;
                FcdPairParams pp{};
                pp.vt_count = st.emitted_vt;
                pp.ee_count = st.emitted_ee;
                pp.count_active = (sp == 0u) ? 1u : 0u;

                [enc setComputePipelineState:psoSelfClear];
                [enc setBuffer:selfCorrBuf offset:0 atIndex:0];
                [enc setBuffer:selfOverlapBuf offset:0 atIndex:1];
                [enc setBytes:&spParams length:sizeof(spParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(4u * V, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:psoSelfVtEe];
                [enc setBuffer:posBuf offset:0 atIndex:0];
                [enc setBuffer:posPrevBuf offset:0 atIndex:1];
                [enc setBuffer:metaBuf offset:0 atIndex:2];
                [enc setBuffer:triBuf offset:0 atIndex:3];
                [enc setBuffer:fcdEdgesBuf offset:0 atIndex:4];
                [enc setBuffer:fcdVtVBuf offset:0 atIndex:5];
                [enc setBuffer:fcdVtFBuf offset:0 atIndex:6];
                [enc setBuffer:fcdEe0Buf offset:0 atIndex:7];
                [enc setBuffer:fcdEe1Buf offset:0 atIndex:8];
                [enc setBuffer:cableBuf offset:0 atIndex:9];
                [enc setBuffer:selfCorrBuf offset:0 atIndex:10];
                [enc setBuffer:activeCountsBuf offset:0 atIndex:11];
                [enc setBytes:&spParams length:sizeof(spParams) atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreads:MTLSizeMake(totalPairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:psoSelfApply];
                [enc setBuffer:posBuf offset:0 atIndex:0];
                [enc setBuffer:posPrevBuf offset:0 atIndex:1];
                [enc setBuffer:metaBuf offset:0 atIndex:2];
                [enc setBuffer:selfCorrBuf offset:0 atIndex:3];
                [enc setBuffer:selfOverlapBuf offset:0 atIndex:4];
                [enc setBytes:&spParams length:sizeof(spParams) atIndex:5];
                [enc setBuffer:selfDeltaBuf offset:0 atIndex:6];
                [enc setBuffer:obsBuf offset:0 atIndex:7];
                [enc setBytes:&obsGridHeader length:sizeof(obsGridHeader) atIndex:8];
                [enc setBuffer:obsOffBuf offset:0 atIndex:9];
                [enc setBuffer:obsIdxBuf offset:0 atIndex:10];
                [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Interleaved post-self edge & obstacle polish (gated on active overlap!)
                if (sp == 1u) {
                    dispatchEdgeSweep(false, 1u | 2u);
                    if (params.enable_obstacles != 0u) {
                        dispatchContactPin(iters, 1u | 2u);
                        dispatchEdgeObsSweep(false, 2u);
                        dispatchContactPin(iters, 1u | 2u | 4u);
                    } else {
                        dispatchContactPin(iters, 1u | 2u | 4u);
                    }
                }
            }
        }

        // Finalize velocities
        [enc setComputePipelineState:psoFinalize];
        [enc setBuffer:posBuf offset:0 atIndex:0];
        [enc setBuffer:posPrevBuf offset:0 atIndex:1];
        [enc setBuffer:velBuf offset:0 atIndex:2];
        [enc setBuffer:metaBuf offset:0 atIndex:3];
        [enc setBuffer:selfDeltaBuf offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cbSelf commit];
        [cbSelf waitUntilCompleted];

        st.resolve_gpu_ms = std::max(0.0, (cbSelf.GPUEndTime - cbSelf.GPUStartTime) * 1000.0);
        st.active_vt = acPtr[0];
        st.active_ee = acPtr[1];
        return st;
    }
};

// Exact PR #162 (bench/contact_audit) structural-pair classifier:
// A pair is structural iff at least one pair of constituent vertices lies within 4 mesh
// graph hops AND rest-pose primitive distance is strictly below queryRadius.
struct StructPairClassifier {
    uint32_t numVerts = 0;
    float r2 = 0.0f;
    std::vector<simd_float3> restPos;
    std::vector<std::vector<uint32_t>> balls;

    static inline double pointSegDistSq(simd_double3 p, simd_double3 a, simd_double3 b) {
        simd_double3 e = b - a, o = p - a;
        double l2 = simd_dot(e, e);
        if (l2 == 0.0) return simd_dot(o, o);
        double t = std::clamp(simd_dot(o, e) / l2, 0.0, 1.0);
        simd_double3 d = o - t * e;
        return simd_dot(d, d);
    }

    static inline float triDistSq(simd_float3 a, simd_float3 b, simd_float3 c, simd_float3 p) {
        if (simd_equal(a, b) || simd_equal(b, c) || simd_equal(c, a)) {
            simd_double3 pd = simd_make_double3(p.x, p.y, p.z);
            simd_double3 ad = simd_make_double3(a.x, a.y, a.z);
            simd_float3 other = simd_equal(a, c) ? b : c;
            simd_double3 od = simd_make_double3(other.x, other.y, other.z);
            return float(pointSegDistSq(pd, ad, od));
        }
        simd_float3 ab = b - a, ac = c - a, ap = p - a;
        float d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) return simd_dot(ap, ap);
        simd_float3 bp = p - b;
        float d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) return simd_dot(bp, bp);
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            simd_float3 q = ap - (d1 / (d1 - d3)) * ab;
            return simd_dot(q, q);
        }
        simd_float3 cp = p - c;
        float d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp);
        if (d6 >= 0.0f && d5 <= d6) return simd_dot(cp, cp);
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
            simd_float3 q = ap - (d2 / (d2 - d6)) * ac;
            return simd_dot(q, q);
        }
        float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            simd_float3 q = bp - w * (c - b);
            return simd_dot(q, q);
        }
        float denom = 1.0f / (va + vb + vc);
        simd_float3 q = ap - ab * (vb * denom) - ac * (vc * denom);
        return simd_dot(q, q);
    }

    static inline float edgeDistSq(simd_float3 p1, simd_float3 q1, simd_float3 p2, simd_float3 q2) {
        simd_double3 a = simd_make_double3(p1.x, p1.y, p1.z);
        simd_double3 b = simd_make_double3(q1.x, q1.y, q1.z);
        simd_double3 c = simd_make_double3(p2.x, p2.y, p2.z);
        simd_double3 d = simd_make_double3(q2.x, q2.y, q2.z);
        simd_double3 u = b - a, v = d - c, w = c - a;
        simd_double3 n = simd_cross(u, v);
        double n2 = simd_dot(n, n);
        if (n2 > 0.0) {
            double s = simd_dot(simd_cross(w, v), n);
            double t = simd_dot(simd_cross(w, u), n);
            if (s >= 0.0 && s <= n2 && t >= 0.0 && t <= n2) {
                double h = simd_dot(w, n);
                return float((h * h) / n2);
            }
        }
        return float(std::min({pointSegDistSq(a, c, d), pointSegDistSq(b, c, d),
                               pointSegDistSq(c, a, b), pointSegDistSq(d, a, b)}));
    }

    void build(const std::vector<simd_float4> &rest, const std::vector<uint32_t> &edges, float queryRadius) {
        numVerts = uint32_t(rest.size());
        r2 = queryRadius * queryRadius;
        restPos.resize(numVerts);
        for (uint32_t v = 0; v < numVerts; ++v) restPos[v] = rest[v].xyz;
        std::vector<std::vector<uint32_t>> nbr(numVerts);
        const size_t nEdges = edges.size() / 2u;
        for (size_t e = 0; e < nEdges; ++e) {
            uint32_t a = edges[2u * e], b = edges[2u * e + 1u];
            if (a < numVerts && b < numVerts) {
                nbr[a].push_back(b);
                nbr[b].push_back(a);
            }
        }
        balls.assign(numVerts, {});
        std::vector<uint32_t> mark(numVerts, UINT32_MAX);
        for (uint32_t v = 0; v < numVerts; ++v) {
            auto &ball = balls[v];
            ball.push_back(v);
            mark[v] = v;
            size_t begin = 0;
            for (int hop = 0; hop < 4; ++hop) {
                const size_t end = ball.size();
                for (; begin < end; ++begin) {
                    for (uint32_t u : nbr[ball[begin]]) {
                        if (mark[u] == v) continue;
                        mark[u] = v;
                        ball.push_back(u);
                    }
                }
            }
            std::sort(ball.begin(), ball.end());
        }
    }

    inline bool near(uint32_t a, uint32_t b) const {
        const auto &ba = balls[a];
        return std::binary_search(ba.begin(), ba.end(), b);
    }

    inline bool isStructuralVT(uint32_t q, uint32_t a, uint32_t b, uint32_t c) const {
        if (!near(q, a) && !near(q, b) && !near(q, c)) return false;
        return triDistSq(restPos[a], restPos[b], restPos[c], restPos[q]) < r2;
    }

    inline bool isStructuralEE(uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
        if (!near(a, c) && !near(a, d) && !near(b, c) && !near(b, d)) return false;
        return edgeDistSq(restPos[a], restPos[b], restPos[c], restPos[d]) < r2;
    }
};

static void writeTopoFile(const std::string &path, const MultiCableMesh &m) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot write topology file %s\n", path.c_str());
        return;
    }
    uint32_t hdr[4] = {0x43425450u, m.num_verts, m.num_tris, uint32_t(m.cables.size())}; // 'CBTP'
    std::fwrite(hdr, sizeof(uint32_t), 4, fp);
    std::fwrite(m.tri_indices.data(), sizeof(uint32_t), size_t(m.num_tris) * 3u, fp);
    std::vector<uint32_t> cid(m.num_verts), ix(m.num_verts), iy(m.num_verts);
    std::vector<float> thick(m.num_verts);
    for (uint32_t v = 0; v < m.num_verts; ++v) {
        cid[v]   = m.vert_meta[v].cable_id;
        ix[v]    = m.vert_meta[v].ix;
        iy[v]    = m.vert_meta[v].iy;
        thick[v] = m.vert_meta[v].thickness;
    }
    std::fwrite(cid.data(), sizeof(uint32_t), m.num_verts, fp);
    std::fwrite(ix.data(), sizeof(uint32_t), m.num_verts, fp);
    std::fwrite(iy.data(), sizeof(uint32_t), m.num_verts, fp);
    std::fwrite(thick.data(), sizeof(float), m.num_verts, fp);
    for (const auto &cb : m.cables) {
        uint32_t cinfo[4] = {cb.vert_offset, cb.nx, cb.ny, cb.flags};
        float cflt[3] = {cb.length_m, cb.width_m, cb.t_flex};
        std::fwrite(cinfo, sizeof(uint32_t), 4, fp);
        std::fwrite(cflt, sizeof(float), 3, fp);
    }
    std::fclose(fp);
}

static ScenarioConfig makeScenarioConfig(const std::string &name) {
    ScenarioConfig sc{};
    sc.name = name;
    if (name == "nist_tb3_4k") {
        sc.is_nist_tb3 = true; sc.tb3_tier = 0u; sc.substeps = 8u; sc.iterations = 6u;
        sc.damping_s = 0.0032f; sc.query_r = 0.0075f; sc.obs_skin = 0.00058f; sc.self_passes = 2u;
    } else if (name == "nist_tb3_16k") {
        sc.is_nist_tb3 = true; sc.tb3_tier = 1u; sc.substeps = 8u; sc.iterations = 6u;
        sc.damping_s = 0.0032f; sc.query_r = 0.0075f; sc.obs_skin = 0.00058f; sc.self_passes = 3u;
    } else if (name == "nist_tb3_32k") {
        sc.is_nist_tb3 = true; sc.tb3_tier = 2u; sc.substeps = 8u; sc.iterations = 6u;
        sc.damping_s = 0.0032f; sc.query_r = 0.0075f; sc.obs_skin = 0.00058f; sc.self_passes = 3u;
    } else if (name == "cable_twist_bundle_16k") {
        sc.is_nist_tb3 = false; sc.tb3_tier = 0u; sc.substeps = 6u; sc.iterations = 6u;
        sc.damping_s = 0.0025f; sc.query_r = 0.0055f; sc.obs_skin = 0.0f; sc.self_passes = 4u;
    } else {
        fprintf(stderr, "ERROR: Unknown scenario '%s'\n", name.c_str());
        std::exit(2);
    }
    return sc;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string kernelPath   = "bench/cables/cables_kernels.metal";
        std::string obsPath      = "bench/cables/data/nist_tb3_obstacles.json";
        std::string scenarioName = "nist_tb3_16k";
        std::string backendArg   = "all";
        std::string traceDir     = "/tmp/fcd_cables_traces";
        std::string summaryOut   = "";
        uint32_t    frames       = 1000u;
        uint32_t    snapEvery    = 100u;
        bool        skipEnergy   = false;
        bool        quiet        = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nextArg = [&]() -> std::string {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
                return argv[++i];
            };
            if (a == "--kernels")        kernelPath   = nextArg();
            else if (a == "--obstacles") obsPath      = nextArg();
            else if (a == "--scenario")  scenarioName = nextArg();
            else if (a == "--backend")   backendArg   = nextArg();
            else if (a == "--trace-dir") traceDir     = nextArg();
            else if (a == "--summary")   summaryOut   = nextArg();
            else if (a == "--frames")    frames       = uint32_t(std::stoul(nextArg()));
            else if (a == "--snap-every") snapEvery   = uint32_t(std::stoul(nextArg()));
            else if (a == "--skip-energy") skipEnergy = true;
            else if (a == "--quiet")     quiet        = true;
            else {
                fprintf(stderr, "Unknown arg: %s\n", a.c_str());
                return 2;
            }
        }

        // Select backends (supports "all", single id, or comma-separated list e.g. bvh8_exact,st_knn_hash,meshlet_fast)
        std::vector<BackendSpec> selectedBackends;
        if (backendArg == "all") {
            selectedBackends = kAllBackends;
        } else {
            size_t pos = 0;
            while (pos <= backendArg.size()) {
                size_t comma = backendArg.find(',', pos);
                std::string tok = (comma == std::string::npos)
                    ? backendArg.substr(pos)
                    : backendArg.substr(pos, comma - pos);
                if (!tok.empty()) {
                    bool found = false;
                    for (const auto &b : kAllBackends) {
                        if (b.id == tok || b.label == tok) {
                            selectedBackends.push_back(b);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        fprintf(stderr, "ERROR: Unknown backend '%s'\n", tok.c_str());
                        return 2;
                    }
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (selectedBackends.empty()) {
                fprintf(stderr, "ERROR: Empty backend list\n");
                return 2;
            }
        }

        ScenarioConfig sc = makeScenarioConfig(scenarioName);

        CableMetalRunner runner;
        if (!runner.initMetal(kernelPath)) return 1;
        if (!quiet) {
            fprintf(stderr, "[cables] GPU: %s | Scenario: %s | Frames: %u (substeps=%u, iters=%u, qR=%.4f m)\n",
                    runner.device.name.UTF8String, sc.name.c_str(), frames, sc.substeps, sc.iterations, sc.query_r);
        }

        // Build mesh & obstacles
        std::vector<ObstacleBox> obstacles;
        std::vector<CableSpec> specs;
        if (sc.is_nist_tb3) {
            if (!loadObstaclesAndTb3Specs(obsPath, sc.tb3_tier, obstacles, specs)) return 1;
        } else {
            specs = makeScenarioBSpecs();
        }
        MultiCableMesh mesh = buildMultiCableMesh(specs);
        runner.uploadMesh(mesh, obstacles);

        if (!quiet) {
            fprintf(stderr, "[cables] Mesh: %u verts, %u tris, %u hinges, %u xpbd_edges, %zu obstacles\n",
                    mesh.num_verts, mesh.num_tris, mesh.num_hinges, mesh.num_xpbd_edges, obstacles.size());
        }

        // Deterministic reference initial state:
        // For NIST TB3, relax spline waypoints ONCE on exact bvh8 (s=1) so ALL 7 backends start bit-for-bit identically!
        std::vector<simd_float4> initRestPos = mesh.rest_positions;
        if (sc.is_nist_tb3) {
            ScenarioConfig settleSc = sc;
            settleSc.substeps   = (sc.tb3_tier == 2u) ? 14u : ((sc.tb3_tier == 1u) ? 12u : 8u);
            settleSc.iterations = (sc.tb3_tier == 2u) ? 10u : ((sc.tb3_tier == 1u) ? 8u  : 6u);
            const uint32_t settleFrames = (sc.tb3_tier == 2u) ? 72u : ((sc.tb3_tier == 1u) ? 60u : 48u);
            if (!runner.initFcd(kAllBackends[0], sc.query_r, initRestPos)) return 1;
            runner.resetToPositions(initRestPos);
            const float settleSubDt = (1.0f / 60.0f) / float(settleSc.substeps);
            for (uint32_t sf = 0u; sf < settleFrames; ++sf) {
                for (uint32_t s = 0u; s < settleSc.substeps; ++s) {
                    runner.stepSubstep(settleSc, settleSubDt, true);
                }
            }
            const simd_float4 *settled = static_cast<const simd_float4 *>(runner.posBuf.contents);
            std::memcpy(initRestPos.data(), settled, size_t(mesh.num_verts) * sizeof(simd_float4));
            runner.mesh.rest_positions = initRestPos;
            runner.destroyFcd();
            if (!quiet) {
                fprintf(stderr, "[cables] NIST TB3 settled reference equilibrium (%u frames) ready.\n", settleFrames);
            }
        }

        // Ensure traceDir exists and write topology file
        [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:traceDir.c_str()]
                                  withIntermediateDirectories:YES attributes:nil error:nil];
        writeTopoFile(traceDir + "/" + sc.name + "_topo.bin", runner.mesh);

        FILE *sumFp = nullptr;
        if (!summaryOut.empty()) {
            bool exists = [[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:summaryOut.c_str()]];
            sumFp = std::fopen(summaryOut.c_str(), "a");
            if (sumFp && !exists) {
                std::fprintf(sumFp,
                    "scenario,verts,tris,backend_id,backend_label,frames,substeps,"
                    "det_gpu_ms,resolve_gpu_ms,coll_total_ms,solver_ms,frame_gpu_ms,frame_wall_ms,fps,"
                    "avg_emitted_vt,avg_emitted_ee,avg_active_vt,avg_active_ee,total_dropped,"
                    "struct_pct,vt_struct_pct,ee_struct_pct,avg_nonstruct_vt,avg_nonstruct_ee,"
                    "mean_energy_j,mean_stretch_pct,max_stretch_pct,has_nan\n");
            }
        }

        const float frameDt = 1.0f / 60.0f;
        const float subDt = frameDt / float(sc.substeps);
        const uint32_t V = runner.mesh.num_verts;

        StructPairClassifier structCls;
        bool structClsBuilt = false;

        for (const auto &bs : selectedBackends) {
            if (!runner.initFcd(bs, sc.query_r, initRestPos)) return 1;
            if (!structClsBuilt) {
                structCls.build(initRestPos, runner.fcdEdgesHost, sc.query_r);
                structClsBuilt = true;
            }
            runner.resetToPositions(initRestPos);

            std::string tracePath = traceDir + "/" + sc.name + "_" + bs.id + "_trace.csv";
            std::string snapPath  = traceDir + "/" + sc.name + "_" + bs.id + "_snaps.bin";
            FILE *tfp = std::fopen(tracePath.c_str(), "wb");
            FILE *sfp = (snapEvery > 0u) ? std::fopen(snapPath.c_str(), "wb") : nullptr;

            if (tfp) {
                std::fprintf(tfp,
                    "frame,step_det_ms,frame_ms,solver_ms,coll_total_ms,"
                    "emitted_vt_pairs,emitted_ee_pairs,active_vt_contacts,active_ee_contacts,"
                    "dropped_pairs,elastic_energy_j,mean_stretch_pct,max_stretch_pct,has_nan,"
                    "sampled_vt_struct,sampled_vt_total,sampled_ee_struct,sampled_ee_total\n");
            }

            std::vector<uint32_t> snapFrames;
            std::vector<float> snapBuffer;
            auto recordSnap = [&](uint32_t fidx) {
                if (!sfp) return;
                snapFrames.push_back(fidx);
                const simd_float4 *pos = static_cast<const simd_float4 *>(runner.posBuf.contents);
                size_t oldSz = snapBuffer.size();
                snapBuffer.resize(oldSz + size_t(V) * 3u);
                for (uint32_t v = 0; v < V; ++v) {
                    snapBuffer[oldSz + v * 3 + 0] = pos[v].x;
                    snapBuffer[oldSz + v * 3 + 1] = pos[v].y;
                    snapBuffer[oldSz + v * 3 + 2] = pos[v].z;
                }
            };

            // Record checkpoint frame 0 before stepping
            if (snapEvery > 0u) recordSnap(0u);

            // Warm up Metal pipeline state / FCD buffers on a dummy check? No — keep exact cold-start-free timing by
            // excluding frame 1 from scaling averages or reporting full 1000-frame mean (1000 frames averages out frame 1!).
            double sumStepDetMs = 0.0;
            double sumFrameWallMs = 0.0;
            double sumFrameGpuMs = 0.0;
            double sumSolverMs = 0.0;
            double sumResolveMs = 0.0;
            double sumCollTotalMs = 0.0;
            double sumEmittedVt = 0.0, sumEmittedEe = 0.0;
            double sumActiveVt = 0.0, sumActiveEe = 0.0;
            uint64_t totalDropped = 0;
            double sumEnergy = 0.0;
            double sumMeanStretch = 0.0;
            double peakMaxStretch = 0.0;
            bool anyNan = false;

            const uint32_t timingStartFrame = (frames >= 30u) ? 5u : 1u;
            uint32_t timedFrames = 0u;
            const uint32_t structSampleEvery = std::max(1u, frames / 20u);
            uint64_t sumStructVt = 0, sumSampleVt = 0;
            uint64_t sumStructEe = 0, sumSampleEe = 0;
            uint32_t structSamples = 0;

            for (uint32_t f = 1u; f <= frames; ++f) {
                auto t0 = std::chrono::steady_clock::now();

                double fDetMs = 0.0, fSolverMs = 0.0, fResolveMs = 0.0;
                uint64_t fEmitVt = 0, fEmitEe = 0, fActVt = 0, fActEe = 0, fDrop = 0;
                uint32_t lastEmitVt = 0, lastEmitEe = 0;

                for (uint32_t s = 0u; s < sc.substeps; ++s) {
                    float tSub = (float(f - 1u) + float(s + 1u) / float(sc.substeps)) * frameDt;
                    simd_float4 *pins = static_cast<simd_float4 *>(runner.pinTargetBuf.contents);
                    if (sc.is_nist_tb3) {
                        updateScenarioAPins(runner.mesh, tSub, pins);
                    } else {
                        updateScenarioBPins(runner.mesh, tSub, pins);
                    }
                    auto st = runner.stepSubstep(sc, subDt, true);
                    fDetMs     += st.det_gpu_ms;
                    fSolverMs  += st.solver_gpu_ms;
                    fResolveMs += st.resolve_gpu_ms;
                    fEmitVt    += st.emitted_vt;
                    fEmitEe    += st.emitted_ee;
                    fActVt     += st.active_vt;
                    fActEe     += st.active_ee;
                    fDrop      += st.dropped;
                    lastEmitVt  = st.emitted_vt;
                    lastEmitEe  = st.emitted_ee;
                }

                auto t1 = std::chrono::steady_clock::now();
                double frameWallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double stepDetMs   = fDetMs / double(sc.substeps);
                double collTotalMs = fDetMs + fResolveMs;
                double frameGpuMs  = fSolverMs + collTotalMs;

                // Off-timer structural vs non-structural classification (PR #162 definition)
                int64_t sVtStruct = -1, sVtTot = -1, sEeStruct = -1, sEeTot = -1;
                if (f == frames || (f >= timingStartFrame && (f % structSampleEvery) == 0u)) {
                    const uint32_t *vtV = static_cast<const uint32_t *>(runner.fcdVtVBuf.contents);
                    const uint32_t *vtF = static_cast<const uint32_t *>(runner.fcdVtFBuf.contents);
                    const uint32_t *ee0 = static_cast<const uint32_t *>(runner.fcdEe0Buf.contents);
                    const uint32_t *ee1 = static_cast<const uint32_t *>(runner.fcdEe1Buf.contents);
                    const uint32_t *trisIdx = runner.mesh.tri_indices.data();
                    const uint32_t *edgesIdx = runner.fcdEdgesHost.data();
                    uint64_t vtS = 0, eeS = 0;
                    for (uint32_t k = 0; k < lastEmitVt; ++k) {
                        uint32_t q = vtV[k], fi = vtF[k];
                        if (q < V && fi < runner.mesh.num_tris) {
                            uint32_t a = trisIdx[3u * fi], b = trisIdx[3u * fi + 1u], c = trisIdx[3u * fi + 2u];
                            if (structCls.isStructuralVT(q, a, b, c)) ++vtS;
                        }
                    }
                    for (uint32_t k = 0; k < lastEmitEe; ++k) {
                        uint32_t eA = ee0[k], eB = ee1[k];
                        if (eA < runner.fcdEdgeCount && eB < runner.fcdEdgeCount) {
                            uint32_t a = edgesIdx[2u * eA], b = edgesIdx[2u * eA + 1u];
                            uint32_t c = edgesIdx[2u * eB], d = edgesIdx[2u * eB + 1u];
                            if (structCls.isStructuralEE(a, b, c, d)) ++eeS;
                        }
                    }
                    sVtStruct = int64_t(vtS);
                    sVtTot    = int64_t(lastEmitVt);
                    sEeStruct = int64_t(eeS);
                    sEeTot    = int64_t(lastEmitEe);
                    sumStructVt += vtS;
                    sumSampleVt += lastEmitVt;
                    sumStructEe += eeS;
                    sumSampleEe += lastEmitEe;
                    structSamples++;
                }

                FrameMetrics fm{};
                if (!skipEnergy) {
                    const simd_float4 *pos = static_cast<const simd_float4 *>(runner.posBuf.contents);
                    fm = computeFrameMetrics(runner.mesh, pos, CB_E_MEM_DEFAULT, CB_E_BEND_DEFAULT, CB_NU_DEFAULT);
                } else {
                    const simd_float4 *pos = static_cast<const simd_float4 *>(runner.posBuf.contents);
                    for (uint32_t v = 0; v < V; ++v) {
                        if (!std::isfinite(pos[v].x) || !std::isfinite(pos[v].y) || !std::isfinite(pos[v].z)) {
                            fm.has_nan = true; break;
                        }
                    }
                }
                if (fm.has_nan) anyNan = true;

                if (f >= timingStartFrame) {
                    sumStepDetMs   += stepDetMs;
                    sumFrameWallMs += frameWallMs;
                    sumFrameGpuMs  += frameGpuMs;
                    sumSolverMs    += fSolverMs;
                    sumResolveMs   += fResolveMs;
                    sumCollTotalMs += collTotalMs;
                    sumEmittedVt   += double(fEmitVt) / double(sc.substeps);
                    sumEmittedEe   += double(fEmitEe) / double(sc.substeps);
                    sumActiveVt    += double(fActVt)  / double(sc.substeps);
                    sumActiveEe    += double(fActEe)  / double(sc.substeps);
                    timedFrames++;
                }
                totalDropped += fDrop;
                sumEnergy += fm.elastic_energy_j;
                sumMeanStretch += fm.mean_stretch_pct;
                if (fm.max_stretch_pct > peakMaxStretch) peakMaxStretch = fm.max_stretch_pct;

                if (tfp) {
                    std::fprintf(tfp,
                        "%u,%.6f,%.6f,%.6f,%.6f,%.1f,%.1f,%.1f,%.1f,%llu,%.8e,%.6f,%.6f,%d,%lld,%lld,%lld,%lld\n",
                        f, stepDetMs, frameWallMs, fSolverMs, collTotalMs,
                        double(fEmitVt) / double(sc.substeps),
                        double(fEmitEe) / double(sc.substeps),
                        double(fActVt)  / double(sc.substeps),
                        double(fActEe)  / double(sc.substeps),
                        (unsigned long long)fDrop,
                        fm.elastic_energy_j, fm.mean_stretch_pct, fm.max_stretch_pct,
                        fm.has_nan ? 1 : 0,
                        (long long)sVtStruct, (long long)sVtTot, (long long)sEeStruct, (long long)sEeTot);
                }

                if (snapEvery > 0u && ((f % snapEvery) == 0u || f == frames)) {
                    if (snapFrames.empty() || snapFrames.back() != f) {
                        recordSnap(f);
                    }
                }
            }

            if (tfp) std::fclose(tfp);
            if (sfp) {
                uint32_t shdr[4] = {0x4342534Eu, V, uint32_t(snapFrames.size()), 0u}; // 'CBSN'
                std::fwrite(shdr, sizeof(uint32_t), 4, sfp);
                std::fwrite(snapFrames.data(), sizeof(uint32_t), snapFrames.size(), sfp);
                std::fwrite(snapBuffer.data(), sizeof(float), snapBuffer.size(), sfp);
                std::fclose(sfp);
            }

            double tf = double(std::max(timedFrames, 1u));
            double avgDet     = sumStepDetMs   / tf;
            double avgWall    = sumFrameWallMs / tf;
            double avgGpu     = sumFrameGpuMs  / tf;
            double avgSolver  = sumSolverMs    / tf;
            double avgResolve = sumResolveMs   / tf;
            double avgColl    = sumCollTotalMs / tf;
            double fps        = (avgWall > 1e-6) ? (1000.0 / avgWall) : 0.0;
            double avgEVt     = sumEmittedVt   / tf;
            double avgEEe     = sumEmittedEe   / tf;
            double avgAVt     = sumActiveVt    / tf;
            double avgAEe     = sumActiveEe    / tf;
            double avgE       = sumEnergy      / double(std::max(frames, 1u));
            double avgStr     = sumMeanStretch / double(std::max(frames, 1u));
            double vtStructPct = (sumSampleVt > 0) ? (100.0 * double(sumStructVt) / double(sumSampleVt)) : 0.0;
            double eeStructPct = (sumSampleEe > 0) ? (100.0 * double(sumStructEe) / double(sumSampleEe)) : 0.0;
            double structPct   = ((sumSampleVt + sumSampleEe) > 0)
                ? (100.0 * double(sumStructVt + sumStructEe) / double(sumSampleVt + sumSampleEe)) : 0.0;
            double avgNsVt     = (structSamples > 0) ? (double(sumSampleVt - sumStructVt) / double(structSamples)) : 0.0;
            double avgNsEe     = (structSamples > 0) ? (double(sumSampleEe - sumStructEe) / double(structSamples)) : 0.0;

            printf("SUMMARY | %-22s | %-24s | det=%.4f ms/step | coll=%.3f ms/f | solv=%.3f ms/f | frame=%.3f ms (%.1f FPS) | actVT=%.1f actEE=%.1f | struct=%.1f%% ns=%.0f | E=%.5f J | str=%.3f%%/%.3f%% | drop=%llu | nan=%d\n",
                   sc.name.c_str(), bs.label.c_str(),
                   avgDet, avgColl, avgSolver, avgWall, fps,
                   avgAVt, avgAEe, structPct, avgNsVt + avgNsEe, avgE, avgStr, peakMaxStretch,
                   (unsigned long long)totalDropped, anyNan ? 1 : 0);
            fflush(stdout);

            if (sumFp) {
                std::fprintf(sumFp,
                    "%s,%u,%u,%s,\"%s\",%u,%u,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.2f,%.2f,%.2f,%.2f,%llu,%.3f,%.3f,%.3f,%.2f,%.2f,%.8e,%.6f,%.6f,%d\n",
                    sc.name.c_str(), V, mesh.num_tris, bs.id.c_str(), bs.label.c_str(),
                    frames, sc.substeps,
                    avgDet, avgResolve, avgColl, avgSolver, avgGpu, avgWall, fps,
                    avgEVt, avgEEe, avgAVt, avgAEe,
                    (unsigned long long)totalDropped,
                    structPct, vtStructPct, eeStructPct, avgNsVt, avgNsEe,
                    avgE, avgStr, peakMaxStretch, anyNan ? 1 : 0);
                fflush(sumFp);
            }
        }

        if (sumFp) std::fclose(sumFp);
        return 0;
    }
}
