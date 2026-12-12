#ifndef FCD_CABLES_MESH_HPP
#define FCD_CABLES_MESH_HPP

#include "cables_types.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

struct CableSpec {
    uint32_t nx = 161;
    uint32_t ny = 11;
    float    width_m = 0.024f;
    float    t_flex = 0.0010f;
    float    rho = 1600.0f;
    float    e_mem_scale = 1.0f;
    float    e_bend_scale = 0.45f;
    float    slack_scale = 1.0f;
    bool     is_round = false;
    bool     pin_tail = true;
    bool     pin_tip = true;
    std::vector<simd_float3> waypoints;
    std::vector<simd_float3> width_dirs;
};

struct MultiCableMesh {
    uint32_t num_verts = 0;
    uint32_t num_tris = 0;
    uint32_t num_hinges = 0;
    uint32_t num_xpbd_edges = 0;
    uint32_t global_num_edge_colors = 0;
    uint32_t global_num_hinge_colors = 0;
    uint32_t tether_num_colors = 0;

    std::vector<simd_float4> rest_positions;
    std::vector<VertexMeta>  vert_meta;
    std::vector<TriElem>     tris;
    std::vector<uint32_t>    tri_indices;
    std::vector<HingeElem>   hinges;
    std::vector<CableDesc>   cables;

    // Global merged conflict-free color CSR across all cables
    std::vector<XpbdEdge>    global_xpbd_edges;
    std::vector<uint32_t>    global_xpbd_edge_offsets;
    std::vector<uint32_t>    global_hinge_ids;
    std::vector<uint32_t>    global_hinge_offsets;
    std::vector<XpbdEdge>    tether_edges;
    std::vector<uint32_t>    tether_edge_offsets;

    // Structural edges (X + Y) for exact stretch % & membrane energy
    std::vector<XpbdEdge>    structural_edges;
};

inline std::vector<simd_float3> sampleCatmullRomArcLength(
    const std::vector<simd_float3> &pts,
    uint32_t outN,
    float &outTotalLen,
    std::vector<float> *outWpParams = nullptr
) {
    outTotalLen = 0.0f;
    std::vector<simd_float3> res(outN, simd_make_float3(0, 0, 0));
    if (outWpParams) outWpParams->assign(outN, 0.0f);
    if (pts.empty() || outN == 0u) return res;
    if (pts.size() == 1u) {
        std::fill(res.begin(), res.end(), pts[0]);
        return res;
    }

    const int subPerSeg = 24;
    std::vector<simd_float3> dense;
    std::vector<float> denseWp;
    dense.reserve((pts.size() - 1u) * size_t(subPerSeg) + 1u);
    denseWp.reserve((pts.size() - 1u) * size_t(subPerSeg) + 1u);
    auto ptAt = [&](int idx) -> simd_float3 {
        if (idx < 0) return pts[0] + (pts[0] - pts[1]);
        if (idx >= int(pts.size())) return pts.back() + (pts.back() - pts[pts.size() - 2]);
        return pts[size_t(idx)];
    };

    for (size_t seg = 0; seg + 1 < pts.size(); ++seg) {
        simd_float3 p0 = ptAt(int(seg) - 1);
        simd_float3 p1 = ptAt(int(seg));
        simd_float3 p2 = ptAt(int(seg) + 1);
        simd_float3 p3 = ptAt(int(seg) + 2);
        int steps = (seg + 2 == pts.size()) ? (subPerSeg + 1) : subPerSeg;
        for (int k = 0; k < steps; ++k) {
            float t = float(k) / float(subPerSeg);
            float t2 = t * t;
            float t3 = t2 * t;
            simd_float3 m1 = 0.35f * (p2 - p0);
            simd_float3 m2 = 0.35f * (p3 - p1);
            float h00 =  2.0f * t3 - 3.0f * t2 + 1.0f;
            float h10 =         t3 - 2.0f * t2 + t;
            float h01 = -2.0f * t3 + 3.0f * t2;
            float h11 =         t3 -        t2;
            dense.push_back(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2);
            denseWp.push_back(float(seg) + t);
        }
    }

    std::vector<float> cum(dense.size(), 0.0f);
    for (size_t i = 1; i < dense.size(); ++i) {
        cum[i] = cum[i - 1] + simd_length(dense[i] - dense[i - 1]);
    }
    outTotalLen = cum.back();
    if (outTotalLen < 1e-6f) {
        std::fill(res.begin(), res.end(), pts[0]);
        return res;
    }

    size_t cur = 0;
    for (uint32_t i = 0; i < outN; ++i) {
        float targetS = (outN > 1u) ? (float(i) / float(outN - 1u)) * outTotalLen : 0.0f;
        while (cur + 2 < dense.size() && cum[cur + 1] < targetS) ++cur;
        float segLen = std::max(cum[cur + 1] - cum[cur], 1e-9f);
        float a = std::clamp((targetS - cum[cur]) / segLen, 0.0f, 1.0f);
        res[i] = dense[cur] * (1.0f - a) + dense[cur + 1] * a;
        if (outWpParams) {
            (*outWpParams)[i] = denseWp[cur] * (1.0f - a) + denseWp[cur + 1] * a;
        }
    }
    return res;
}

inline MultiCableMesh buildMultiCableMesh(const std::vector<CableSpec> &specs) {
    MultiCableMesh m;
    uint32_t totalVerts = 0u;
    for (const auto &sp : specs) totalVerts += sp.nx * sp.ny;
    m.num_verts = totalVerts;
    m.rest_positions.resize(totalVerts);
    m.vert_meta.resize(totalVerts);

    std::vector<XpbdEdge> perCableEdges;
    std::vector<uint32_t> perCableEdgeOffsets;
    std::vector<uint32_t> perCableHingeIds;
    std::vector<uint32_t> perCableHingeOffsets;

    uint32_t vOff = 0u;
    for (uint32_t cid = 0u; cid < uint32_t(specs.size()); ++cid) {
        const CableSpec &sp = specs[cid];
        const uint32_t nx = std::max(sp.nx, 3u);
        const uint32_t ny = std::max(sp.ny, 3u);
        const float W = sp.width_m;
        const float t_flex = sp.t_flex;

        float totalL = 0.0f;
        std::vector<float> wpParams;
        std::vector<simd_float3> center = sampleCatmullRomArcLength(sp.waypoints, nx, totalL, &wpParams);
        totalL = std::max(totalL, 0.010f);

        std::vector<simd_float3> tangents(nx);
        std::vector<simd_float3> widthAxes(nx);
        for (uint32_t ix = 0; ix < nx; ++ix) {
            uint32_t i0 = (ix > 0u) ? (ix - 1u) : 0u;
            uint32_t i1 = (ix + 1u < nx) ? (ix + 1u) : (nx - 1u);
            simd_float3 d = center[i1] - center[i0];
            float dl = simd_length(d);
            tangents[ix] = (dl > 1e-8f) ? (d / dl) : simd_make_float3(1, 0, 0);
        }
        {
            simd_float3 refUp = (std::fabs(tangents[0].z) < 0.92f)
                ? simd_make_float3(0, 0, 1)
                : simd_make_float3(1, 0, 0);
            if (!sp.width_dirs.empty()) {
                simd_float3 w0 = sp.width_dirs[0] - simd_dot(sp.width_dirs[0], tangents[0]) * tangents[0];
                widthAxes[0] = (simd_length(w0) > 1e-6f) ? simd_normalize(w0) : simd_normalize(simd_cross(refUp, tangents[0]));
            } else {
                widthAxes[0] = simd_normalize(simd_cross(refUp, tangents[0]));
            }
            for (uint32_t ix = 1; ix < nx; ++ix) {
                simd_float3 t = tangents[ix];
                simd_float3 b;
                if (sp.width_dirs.size() >= 2u) {
                    float fIdx = (sp.width_dirs.size() == sp.waypoints.size() && ix < wpParams.size())
                        ? wpParams[ix]
                        : (float(ix) / float(nx - 1u)) * float(sp.width_dirs.size() - 1u);
                    fIdx = std::clamp(fIdx, 0.0f, float(sp.width_dirs.size() - 1u));
                    size_t k0 = std::min(size_t(std::floor(fIdx)), sp.width_dirs.size() - 1u);
                    size_t k1 = std::min(k0 + 1u, sp.width_dirs.size() - 1u);
                    float a = fIdx - float(k0);
                    simd_float3 wRaw = sp.width_dirs[k0] * (1.0f - a) + sp.width_dirs[k1] * a;
                    b = wRaw - simd_dot(wRaw, t) * t;
                    if (simd_length(b) < 1e-4f) {
                        b = widthAxes[ix - 1] - simd_dot(widthAxes[ix - 1], t) * t;
                    }
                    simd_float3 prevB = widthAxes[ix - 1] - simd_dot(widthAxes[ix - 1], t) * t;
                    if (simd_length(prevB) > 1e-5f) {
                        prevB = simd_normalize(prevB);
                        float bl0 = simd_length(b);
                        if (bl0 > 1e-5f) {
                            b /= bl0;
                            if (simd_dot(b, prevB) < -0.25f) b = -b;
                            b = prevB * 0.25f + b * 0.75f;
                        } else {
                            b = prevB;
                        }
                    }
                } else {
                    b = widthAxes[ix - 1] - simd_dot(widthAxes[ix - 1], t) * t;
                }
                float bl = simd_length(b);
                widthAxes[ix] = (bl > 1e-6f) ? (b / bl) : widthAxes[ix - 1];
            }
        }

        auto vidOf = [vOff, ny](uint32_t ix, uint32_t iy) -> uint32_t { return vOff + ix * ny + iy; };

        for (uint32_t ix = 0; ix < nx; ++ix) {
            float u = float(ix) / float(nx - 1u);
            bool is_pin = (sp.pin_tail && ix <= 1u) || (sp.pin_tip && ix >= nx - 2u);
            for (uint32_t iy = 0; iy < ny; ++iy) {
                float vc = float(iy) / float(ny - 1u);
                float yOff = (vc - 0.5f) * W;
                simd_float3 p = center[ix] + widthAxes[ix] * yOff;
                uint32_t vid = vidOf(ix, iy);
                m.rest_positions[vid] = simd_make_float4(p.x, p.y, p.z, 0.0f);

                VertexMeta vm{};
                vm.mass = 0.0f;
                vm.inv_mass = 0.0f;
                vm.thickness = t_flex;
                vm.half_r = 0.5f * t_flex;
                vm.pin_flag = is_pin ? 1u : 0u;
                vm.ix = ix;
                vm.iy = iy;
                vm.cable_id = cid;
                vm.u_coord = u;
                vm.v_coord = vc;
                m.vert_meta[vid] = vm;
            }
        }

        const uint32_t triOff = uint32_t(m.tris.size());
        const uint32_t hingeOff = uint32_t(m.hinges.size());
        std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> edge_to_opp;

        auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t cell_ix, uint32_t cell_iy) {
            float s0 = m.vert_meta[i0].u_coord * totalL, y0 = (m.vert_meta[i0].v_coord - 0.5f) * W;
            float s1 = m.vert_meta[i1].u_coord * totalL, y1 = (m.vert_meta[i1].v_coord - 0.5f) * W;
            float s2 = m.vert_meta[i2].u_coord * totalL, y2 = (m.vert_meta[i2].v_coord - 0.5f) * W;
            float det = (s1 - s0) * (y2 - y0) - (s2 - s0) * (y1 - y0);
            float area = 0.5f * std::fabs(det);

            TriElem t{};
            t.i0 = i0; t.i1 = i1; t.i2 = i2;
            t.cell_ix = cell_ix; t.cell_iy = cell_iy;
            t.area = area;
            t.thickness = t_flex;

            uint32_t tid = uint32_t(m.tris.size());
            m.tris.push_back(t);
            m.tri_indices.push_back(i0);
            m.tri_indices.push_back(i1);
            m.tri_indices.push_back(i2);

            float effThickForMass = sp.is_round
                ? (float(M_PI) * 0.25f * t_flex * t_flex / std::max(W, 1e-5f))
                : t.thickness;
            float triMass = sp.rho * effThickForMass * area;
            m.vert_meta[i0].mass += triMass / 3.0f;
            m.vert_meta[i1].mass += triMass / 3.0f;
            m.vert_meta[i2].mass += triMass / 3.0f;

            auto regE = [&](uint32_t a, uint32_t b, uint32_t opp) {
                auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
                edge_to_opp[key].push_back({tid, opp});
            };
            regE(i0, i1, i2);
            regE(i1, i2, i0);
            regE(i2, i0, i1);
        };

        for (uint32_t ix = 0; ix + 1 < nx; ++ix) {
            for (uint32_t iy = 0; iy + 1 < ny; ++iy) {
                uint32_t v00 = vidOf(ix, iy);
                uint32_t v10 = vidOf(ix + 1, iy);
                uint32_t v11 = vidOf(ix + 1, iy + 1);
                uint32_t v01 = vidOf(ix, iy + 1);
                addTri(v00, v10, v11, ix, iy);
                addTri(v00, v11, v01, ix, iy);
            }
        }
        const uint32_t triCount = uint32_t(m.tris.size()) - triOff;

        for (uint32_t lv = 0; lv < nx * ny; ++lv) {
            uint32_t vid = vOff + lv;
            float mass = std::max(m.vert_meta[vid].mass, 1e-8f);
            m.vert_meta[vid].mass = mass;
            m.vert_meta[vid].inv_mass = (m.vert_meta[vid].pin_flag != 0u) ? 0.0f : (1.0f / mass);
        }

        // Dihedral hinges
        for (const auto &kv : edge_to_opp) {
            const auto &adj = kv.second;
            if (adj.size() != 2u) continue;
            uint32_t a = kv.first.first, b = kv.first.second;
            uint32_t tidA = adj[0].first, oppA = adj[0].second;
            uint32_t tidB = adj[1].first, oppB = adj[1].second;

            float sa = m.vert_meta[a].u_coord * totalL, ya = (m.vert_meta[a].v_coord - 0.5f) * W;
            float sb = m.vert_meta[b].u_coord * totalL, yb = (m.vert_meta[b].v_coord - 0.5f) * W;
            float s2 = m.vert_meta[oppA].u_coord * totalL, y2 = (m.vert_meta[oppA].v_coord - 0.5f) * W;
            float crossZ = (sb - sa) * (y2 - ya) - (yb - ya) * (s2 - sa);
            uint32_t i0 = a, i1 = b, i2 = oppA, i3 = oppB;
            if (crossZ < 0.0f) std::swap(i0, i1);

            HingeElem h{};
            h.i0 = i0; h.i1 = i1; h.i2 = i2; h.i3 = i3;
            h.rest_theta = 0.0f;
            h.edge_len = std::hypot(sb - sa, yb - ya);
            h.area_sum = m.tris[tidA].area + m.tris[tidB].area;
            h.thickness = 0.5f * (m.tris[tidA].thickness + m.tris[tidB].thickness);
            m.hinges.push_back(h);
        }
        const uint32_t hingeEnd = uint32_t(m.hinges.size());

        // 8-color XPBD edges
        const float physL = totalL * std::max(sp.slack_scale, 0.5f);
        const float cellDx = physL / float(nx - 1u);
        const float cellDy = W / float(ny - 1u);
        const float diagPerp = std::sqrt(cellDx * cellDy);
        std::vector<std::vector<XpbdEdge>> edgesByColor(8);
        auto addXpbd = [&](uint32_t col, uint32_t u, uint32_t v, float lPerp, float shearMult, bool isStruct) {
            if (m.vert_meta[u].pin_flag != 0u && m.vert_meta[v].pin_flag != 0u) return;
            float du = (m.vert_meta[v].u_coord - m.vert_meta[u].u_coord) * physL;
            float dv = (m.vert_meta[v].v_coord - m.vert_meta[u].v_coord) * W;
            float restLen = std::hypot(du, dv);
            float tAvg = std::min(0.5f * (m.vert_meta[u].thickness + m.vert_meta[v].thickness), 0.0008f);
            float cScale = (shearMult / std::max(sp.e_mem_scale, 0.01f)) * restLen / std::max(tAvg * lPerp, 1e-12f);
            XpbdEdge e{u, v, restLen, cScale};
            edgesByColor[col].push_back(e);
            if (isStruct) m.structural_edges.push_back(e);
        };
        for (uint32_t ix = 0; ix + 1 < nx; ++ix) {
            uint32_t col = (ix & 1u);
            for (uint32_t iy = 0; iy < ny; ++iy) {
                float mult = (sp.is_round && iy != ny / 2u) ? 2.5f : 1.0f;
                addXpbd(col, vidOf(ix, iy), vidOf(ix + 1u, iy), cellDy, mult, true);
            }
        }
        for (uint32_t ix = 0; ix < nx; ++ix) {
            for (uint32_t iy = 0; iy + 1 < ny; ++iy) {
                addXpbd(2u + (iy & 1u), vidOf(ix, iy), vidOf(ix, iy + 1u), cellDx, 1.0f, true);
            }
        }
        for (uint32_t ix = 0; ix + 1 < nx; ++ix) {
            uint32_t colA = 4u + (ix & 1u);
            uint32_t colB = 6u + (ix & 1u);
            for (uint32_t iy = 0; iy + 1 < ny; ++iy) {
                float dMult = sp.is_round ? 3.5f : 1.5f;
                addXpbd(colA, vidOf(ix, iy),      vidOf(ix + 1u, iy + 1u), diagPerp, dMult, false);
                addXpbd(colB, vidOf(ix + 1u, iy), vidOf(ix, iy + 1u),      diagPerp, dMult, false);
            }
        }
        const uint32_t edgeColorBase = uint32_t(perCableEdgeOffsets.size());
        for (uint32_t c = 0; c < 8u; ++c) {
            perCableEdgeOffsets.push_back(uint32_t(perCableEdges.size()));
            perCableEdges.insert(perCableEdges.end(), edgesByColor[c].begin(), edgesByColor[c].end());
        }
        perCableEdgeOffsets.push_back(uint32_t(perCableEdges.size()));

        // Greedy hinge coloring
        std::vector<uint32_t> vertMask(nx * ny, 0u);
        std::vector<std::vector<uint32_t>> hingesByColor;
        for (uint32_t hid = hingeOff; hid < hingeEnd; ++hid) {
            const HingeElem &h = m.hinges[hid];
            if (m.vert_meta[h.i0].pin_flag && m.vert_meta[h.i1].pin_flag &&
                m.vert_meta[h.i2].pin_flag && m.vert_meta[h.i3].pin_flag) continue;
            uint32_t l0 = h.i0 - vOff, l1 = h.i1 - vOff, l2 = h.i2 - vOff, l3 = h.i3 - vOff;
            uint32_t used = vertMask[l0] | vertMask[l1] | vertMask[l2] | vertMask[l3];
            uint32_t c = 0u;
            while (c < 31u && ((used >> c) & 1u)) ++c;
            if (c >= hingesByColor.size()) hingesByColor.resize(c + 1u);
            hingesByColor[c].push_back(hid);
            uint32_t bit = 1u << c;
            vertMask[l0] |= bit; vertMask[l1] |= bit; vertMask[l2] |= bit; vertMask[l3] |= bit;
        }
        const uint32_t hingeColorBase = uint32_t(perCableHingeOffsets.size());
        for (uint32_t c = 0; c < uint32_t(hingesByColor.size()); ++c) {
            perCableHingeOffsets.push_back(uint32_t(perCableHingeIds.size()));
            perCableHingeIds.insert(perCableHingeIds.end(), hingesByColor[c].begin(), hingesByColor[c].end());
        }
        perCableHingeOffsets.push_back(uint32_t(perCableHingeIds.size()));

        CableDesc cd{};
        cd.vert_offset = vOff;
        cd.vert_count = nx * ny;
        cd.nx = nx;
        cd.ny = ny;
        cd.tri_offset = triOff;
        cd.tri_count = triCount;
        cd.xpbd_edge_color_base = edgeColorBase;
        cd.hinge_color_base = hingeColorBase;
        cd.num_edge_colors = 8u;
        cd.num_hinge_colors = uint32_t(hingesByColor.size());
        cd.flags = (sp.pin_tail ? CB_CABLE_FLAG_TAIL_PIN : 0u) |
                   (sp.pin_tip  ? CB_CABLE_FLAG_TIP_PIN  : 0u) |
                   (sp.is_round ? CB_CABLE_FLAG_ROUND    : 0u);
        cd.length_m = totalL;
        cd.width_m = sp.is_round ? t_flex : W;
        cd.t_flex = t_flex;
        cd.e_mem_scale = sp.e_mem_scale;
        cd.e_bend_scale = sp.e_bend_scale;
        m.cables.push_back(cd);

        vOff += nx * ny;
    }

    m.num_tris = uint32_t(m.tris.size());
    m.num_hinges = uint32_t(m.hinges.size());

    // Global merged edge & hinge CSR
    uint32_t maxEC = 0u, maxHC = 0u;
    for (const auto &cb : m.cables) {
        maxEC = std::max(maxEC, cb.num_edge_colors);
        maxHC = std::max(maxHC, cb.num_hinge_colors);
    }
    m.global_num_edge_colors = maxEC;
    m.global_num_hinge_colors = maxHC;

    m.global_xpbd_edge_offsets.assign(maxEC + 1u, 0u);
    for (uint32_t c = 0u; c < maxEC; ++c) {
        m.global_xpbd_edge_offsets[c] = uint32_t(m.global_xpbd_edges.size());
        for (const auto &cb : m.cables) {
            if (c >= cb.num_edge_colors) continue;
            uint32_t beg = perCableEdgeOffsets[cb.xpbd_edge_color_base + c];
            uint32_t end = perCableEdgeOffsets[cb.xpbd_edge_color_base + c + 1u];
            m.global_xpbd_edges.insert(m.global_xpbd_edges.end(),
                                       perCableEdges.begin() + beg, perCableEdges.begin() + end);
        }
    }
    m.global_xpbd_edge_offsets[maxEC] = uint32_t(m.global_xpbd_edges.size());
    m.num_xpbd_edges = uint32_t(m.global_xpbd_edges.size());

    m.global_hinge_offsets.assign(maxHC + 1u, 0u);
    for (uint32_t c = 0u; c < maxHC; ++c) {
        m.global_hinge_offsets[c] = uint32_t(m.global_hinge_ids.size());
        for (const auto &cb : m.cables) {
            if (c >= cb.num_hinge_colors) continue;
            uint32_t beg = perCableHingeOffsets[cb.hinge_color_base + c];
            uint32_t end = perCableHingeOffsets[cb.hinge_color_base + c + 1u];
            m.global_hinge_ids.insert(m.global_hinge_ids.end(),
                                      perCableHingeIds.begin() + beg, perCableHingeIds.begin() + end);
        }
    }
    m.global_hinge_offsets[maxHC] = uint32_t(m.global_hinge_ids.size());

    // Multi-scale skip-edge tether hierarchy (fast O(1) wave propagation on 16K/32K cables)
    auto pushTetherColor = [&](auto &&fillFn) {
        m.tether_edge_offsets.push_back(uint32_t(m.tether_edges.size()));
        fillFn();
    };
    const uint32_t stridesX[4] = {64u, 16u, 4u, 2u};
    for (uint32_t stride : stridesX) {
        for (uint32_t parity = 0u; parity < 2u; ++parity) {
            pushTetherColor([&]() {
                for (const auto &cb : m.cables) {
                    if (cb.nx <= stride * 2u || cb.nx <= 160u) continue;
                    const float cellDy = std::max(cb.width_m, 0.0005f) / float(std::max(cb.ny - 1u, 1u));
                    const float tAvg = std::min(cb.t_flex, 0.0008f);
                    for (uint32_t k = parity; k * stride + 1u < cb.nx; k += 2u) {
                        uint32_t ix0 = k * stride;
                        uint32_t ix1 = std::min((k + 1u) * stride, cb.nx - 1u);
                        if (ix1 <= ix0) continue;
                        for (uint32_t iy = 0u; iy < cb.ny; ++iy) {
                            uint32_t u = cb.vert_offset + ix0 * cb.ny + iy;
                            uint32_t v = cb.vert_offset + ix1 * cb.ny + iy;
                            if (m.vert_meta[u].pin_flag != 0u && m.vert_meta[v].pin_flag != 0u) continue;
                            float restLen = (m.vert_meta[v].u_coord - m.vert_meta[u].u_coord) * cb.length_m * 1.005f;
                            float cScale = (1.0f / std::max(cb.e_mem_scale, 0.05f)) * restLen / std::max(tAvg * cellDy * float(stride), 1e-12f);
                            m.tether_edges.push_back({u, v, restLen, -std::max(cScale, 1e-6f)});
                        }
                    }
                }
            });
        }
    }
    const uint32_t stridesY[4] = {16u, 8u, 4u, 2u};
    for (uint32_t stride : stridesY) {
        for (uint32_t parity = 0u; parity < 2u; ++parity) {
            pushTetherColor([&]() {
                for (const auto &cb : m.cables) {
                    if ((cb.flags & CB_CABLE_FLAG_ROUND) != 0u || cb.ny < 17u || cb.ny <= stride) continue;
                    const float cellDx = cb.length_m / float(std::max(cb.nx - 1u, 1u));
                    const float tAvg = std::min(cb.t_flex, 0.0008f);
                    for (uint32_t ix = 0u; ix < cb.nx; ++ix) {
                        for (uint32_t k = parity; k * stride + 1u < cb.ny; k += 2u) {
                            uint32_t iy0 = k * stride;
                            uint32_t iy1 = std::min((k + 1u) * stride, cb.ny - 1u);
                            if (iy1 <= iy0) continue;
                            uint32_t u = cb.vert_offset + ix * cb.ny + iy0;
                            uint32_t v = cb.vert_offset + ix * cb.ny + iy1;
                            if (m.vert_meta[u].pin_flag != 0u && m.vert_meta[v].pin_flag != 0u) continue;
                            float restLen = (m.vert_meta[v].v_coord - m.vert_meta[u].v_coord) * cb.width_m;
                            float cScale = (1.0f / std::max(cb.e_mem_scale, 0.05f)) * restLen / std::max(tAvg * cellDx * float(stride), 1e-12f);
                            m.tether_edges.push_back({u, v, restLen, std::max(cScale, 1e-6f)});
                        }
                    }
                }
            });
        }
    }
    m.tether_edge_offsets.push_back(uint32_t(m.tether_edges.size()));
    m.tether_num_colors = m.tether_edges.empty() ? 0u : uint32_t(m.tether_edge_offsets.size() - 1u);

    return m;
}

// Scenario B: Tight Multi-Cable Ribbon-Twist & Cross-Bundle (4 stiff flat IDC ribbons, 201x21 each = 16,884v / 32,000t)
inline std::vector<CableSpec> makeScenarioBSpecs() {
    std::vector<CableSpec> specs;
    const float L = 0.360f;
    const float halfL = 0.5f * L;
    const float W = 0.036f;
    const float T = 0.0012f;

    auto mkRibbon = [&](simd_float3 p0, simd_float3 p1, simd_float3 wdir) {
        CableSpec sp{};
        sp.nx = 201u;
        sp.ny = 21u;
        sp.width_m = W;
        sp.t_flex = T;
        sp.rho = 1600.0f;
        sp.e_mem_scale = 2.00f;
        sp.e_bend_scale = 0.14f;
        sp.slack_scale = 1.0f;
        sp.is_round = false;
        sp.pin_tail = true;
        sp.pin_tip = true;
        sp.waypoints = {p0, 0.5f * (p0 + p1), p1};
        sp.width_dirs = {wdir, wdir, wdir};
        return sp;
    };

    // Lower pair along X at z = 110 mm (y = -30 mm and +30 mm -> 24 mm lateral gap, suspended cleanly in mid-air!)
    specs.push_back(mkRibbon(simd_make_float3(-halfL, -0.030f, 0.110f),
                             simd_make_float3(+halfL, -0.030f, 0.110f),
                             simd_make_float3(0, 1, 0)));
    specs.push_back(mkRibbon(simd_make_float3(-halfL, +0.030f, 0.110f),
                             simd_make_float3(+halfL, +0.030f, 0.110f),
                             simd_make_float3(0, 1, 0)));

    // Upper pair along Y at z = 116 mm (x = -30 mm and +30 mm -> 4.8 mm vertical surface gap, 0 initial overlap!)
    specs.push_back(mkRibbon(simd_make_float3(-0.030f, -halfL, 0.116f),
                             simd_make_float3(-0.030f, +halfL, 0.116f),
                             simd_make_float3(1, 0, 0)));
    specs.push_back(mkRibbon(simd_make_float3(+0.030f, -halfL, 0.116f),
                             simd_make_float3(+0.030f, +halfL, 0.116f),
                             simd_make_float3(1, 0, 0)));
    return specs;
}

struct FrameMetrics {
    double elastic_energy_j = 0.0;
    double mean_stretch_pct = 0.0;
    double max_stretch_pct  = 0.0;
    bool   has_nan          = false;
};

inline FrameMetrics computeFrameMetrics(
    const MultiCableMesh &m,
    const simd_float4 *pos,
    double e_mem,
    double e_bend,
    double nu
) {
    FrameMetrics out{};
    for (uint32_t v = 0; v < m.num_verts; ++v) {
        if (!std::isfinite(pos[v].x) || !std::isfinite(pos[v].y) || !std::isfinite(pos[v].z)) {
            out.has_nan = true;
            return out;
        }
    }

    double eStretch = 0.0;
    double stretchSum = 0.0;
    double maxStretch = 0.0;
    for (const auto &e : m.structural_edges) {
        double dx = double(pos[e.i1].x) - double(pos[e.i0].x);
        double dy = double(pos[e.i1].y) - double(pos[e.i0].y);
        double dz = double(pos[e.i1].z) - double(pos[e.i0].z);
        double len = std::sqrt(dx * dx + dy * dy + dz * dz);
        double L0 = std::max(double(e.rest_len), 1e-9);
        double dL = len - L0;
        double pct = std::fabs(dL) / L0 * 100.0;
        stretchSum += pct;
        if (pct > maxStretch) maxStretch = pct;
        double k_e = e_mem / std::max(double(std::fabs(e.compliance_scale)), 1e-12);
        eStretch += 0.5 * k_e * dL * dL;
    }
    if (!m.structural_edges.empty()) {
        out.mean_stretch_pct = stretchSum / double(m.structural_edges.size());
    }
    out.max_stretch_pct = maxStretch;

    double eBend = 0.0;
    for (const auto &h : m.hinges) {
        simd_double3 x0 = simd_make_double3(pos[h.i0].x, pos[h.i0].y, pos[h.i0].z);
        simd_double3 x1 = simd_make_double3(pos[h.i1].x, pos[h.i1].y, pos[h.i1].z);
        simd_double3 x2 = simd_make_double3(pos[h.i2].x, pos[h.i2].y, pos[h.i2].z);
        simd_double3 x3 = simd_make_double3(pos[h.i3].x, pos[h.i3].y, pos[h.i3].z);
        simd_double3 e = x1 - x0;
        double elen = simd_length(e);
        if (elen < 1e-12) continue;
        simd_double3 nA = simd_cross(e, x2 - x0);
        simd_double3 nB = simd_cross(-e, x3 - x1);
        double lA = simd_length(nA), lB = simd_length(nB);
        if (lA < 1e-14 || lB < 1e-14) continue;
        simd_double3 n1 = nA / lA, n2 = nB / lB;
        double sinTh = simd_dot(simd_cross(n1, n2), e / elen);
        double cosTh = std::clamp(simd_dot(n1, n2), -1.0, 1.0);
        double theta = std::atan2(sinTh, cosTh);
        double dtheta = theta - double(h.rest_theta);

        uint32_t cid = m.vert_meta[h.i0].cable_id;
        double effEb = e_bend * std::max(double(m.cables[cid].e_bend_scale), 0.05);
        double tBend = (h.thickness <= 0.00035f) ? std::min(double(h.thickness), 0.00020)
                                                 : std::min(double(h.thickness), 0.00180);
        double D = effEb * (tBend * tBend * tBend) / std::max(12.0 * (1.0 - nu * nu), 1e-4);
        double kEff = 0.45 * 3.0 * D * (double(h.edge_len) * double(h.edge_len)) / std::max(double(h.area_sum), 1e-14);
        eBend += 0.5 * kEff * dtheta * dtheta;
    }

    out.elastic_energy_j = eStretch + eBend;
    return out;
}

#endif // FCD_CABLES_MESH_HPP
