#include "cables_types.h"

// ============================================================================
// Standalone Closed-Loop Multi-Cable Metal XPBD Kernels
//
// SCIENTIFIC INTEGRITY GUARANTEE:
//   - Zero fallback self-collision kernels (no self_local_crease_guard, no brute-force strip pass).
//   - 100% of self- and inter-cable contact resolution is driven SOLELY by
//     FastCollision's emitted VT + EE pairs in `self_vt_ee_from_pairs`.
// ============================================================================

constant float CB_SELF_FIXED_POS = 1.0e8f;
constant float CB_SELF_FIXED_W   = 4096.0f;

// ----------------------------------------------------------------------------
// Rigid Obstacle SDF & 2D XY Spatial Grid Helpers
// ----------------------------------------------------------------------------
inline float effective_obs_half_r(float half_r, constant SimParams &params) {
    return half_r + params.obs_skin;
}

inline void box_sdf_plane(float3 p, float3 bmin, float3 bmax, float half_r,
                          float3 inside_bias_normal,
                          thread float3 &out_n, thread float &out_gap) {
    float3 c = 0.5f * (bmin + bmax);
    float3 h = 0.5f * (bmax - bmin);
    float3 q = p - c;
    float3 d = abs(q) - h;
    float max_d = max(d.x, max(d.y, d.z));

    if (max_d > 0.0f) {
        float3 clamped = clamp(p, bmin, bmax);
        float3 diff = p - clamped;
        float dist = length(diff);
        if (dist > 1e-12f) {
            out_n = diff / dist;
            out_gap = dist - half_r;
        } else {
            out_n = inside_bias_normal;
            out_gap = -half_r;
        }
    } else {
        float pen_x_neg = p.x - bmin.x;
        float pen_x_pos = bmax.x - p.x;
        float pen_y_neg = p.y - bmin.y;
        float pen_y_pos = bmax.y - p.y;
        float pen_z_neg = p.z - bmin.z;
        float pen_z_pos = bmax.z - p.z;

        float best = pen_z_pos;
        float3 n = float3(0.0f, 0.0f, 1.0f);
        if (pen_z_neg < best) { best = pen_z_neg; n = float3(0.0f, 0.0f, -1.0f); }
        if (pen_x_neg < best) { best = pen_x_neg; n = float3(-1.0f, 0.0f, 0.0f); }
        if (pen_x_pos < best) { best = pen_x_pos; n = float3(1.0f, 0.0f, 0.0f); }
        if (pen_y_neg < best) { best = pen_y_neg; n = float3(0.0f, -1.0f, 0.0f); }
        if (pen_y_pos < best) { best = pen_y_pos; n = float3(0.0f, 1.0f, 0.0f); }

        out_n = n;
        out_gap = -(best + half_r);
    }
}

inline void cylinder_sdf_plane(float3 p, float cx, float cy, float z0, float z1, float R, float half_r,
                               thread float3 &out_n, thread float &out_gap) {
    float2 dxy = float2(p.x - cx, p.y - cy);
    float r_xy = length(dxy);
    float dr = r_xy - R;
    float zc = 0.5f * (z0 + z1);
    float hz = 0.5f * (z1 - z0);
    float dz = fabs(p.z - zc) - hz;

    if (dr > 0.0f && dz <= 0.0f) {
        float2 nr = (r_xy > 1e-8f) ? (dxy / r_xy) : float2(1.0f, 0.0f);
        out_n = float3(nr.x, nr.y, 0.0f);
        out_gap = dr - half_r;
    } else if (dz > 0.0f && dr <= 0.0f) {
        out_n = float3(0.0f, 0.0f, (p.z >= zc) ? 1.0f : -1.0f);
        out_gap = dz - half_r;
    } else if (dr > 0.0f && dz > 0.0f) {
        float2 nr = (r_xy > 1e-8f) ? (dxy / r_xy) : float2(1.0f, 0.0f);
        float sgn_z = (p.z >= zc) ? 1.0f : -1.0f;
        float dist = sqrt(dr * dr + dz * dz);
        out_n = float3(nr.x * dr, nr.y * dr, sgn_z * dz) / max(dist, 1e-12f);
        out_gap = dist - half_r;
    } else {
        float pen_r = -dr;
        float pen_top = z1 - p.z;
        if (pen_top < pen_r && p.z > zc) {
            out_n = float3(0.0f, 0.0f, 1.0f);
            out_gap = -(pen_top + half_r);
        } else {
            float2 nr = (r_xy > 1e-8f) ? (dxy / r_xy) : float2(1.0f, 0.0f);
            out_n = float3(nr.x, nr.y, 0.0f);
            out_gap = -(pen_r + half_r);
        }
    }
}

inline void obs_grid_cell_range(float2 xy, ObsGridHeader grid,
                                device const uint* grid_offsets,
                                thread uint &beg, thread uint &end) {
    if (grid.grid_res == 0u || grid.num_obs == 0u) {
        beg = 0u; end = 0u; return;
    }
    int res = int(grid.grid_res);
    int gx = clamp(int(floor((xy.x - grid.min_inv.x) * grid.min_inv.z)), 0, res - 1);
    int gy = clamp(int(floor((xy.y - grid.min_inv.y) * grid.min_inv.w)), 0, res - 1);
    uint cell = uint(gy * res + gx);
    beg = grid_offsets[cell];
    end = grid_offsets[cell + 1u];
}

inline float3 project_vertex_obstacles_grid(float3 x_cur, float3 x_cand, float half_r,
                                            bool apply_fric, constant SimParams &params,
                                            device const ObstacleBox* obstacles,
                                            ObsGridHeader grid,
                                            device const uint* grid_offsets,
                                            device const ushort* grid_indices) {
    const float eff_hr = effective_obs_half_r(half_r, params);
    const float mu_base = params.friction_mu;
    float3 x_out = x_cand;
    float3 seg = x_out - x_cur;
    float seg_len2 = dot(seg, seg);
    float3 smin = min(x_cur, x_out) - float3(eff_hr);
    float3 smax = max(x_cur, x_out) + float3(eff_hr);

    float3 fric_n = float3(0.0f);
    float fric_pen = 0.0f;
    float fric_mu = mu_base;

    uint c_beg = 0u, c_end = 0u;
    obs_grid_cell_range(0.5f * (x_cur.xy + x_out.xy), grid, grid_offsets, c_beg, c_end);

    for (uint k = c_beg; k < c_end; ++k) {
        ObstacleBox ob = obstacles[grid_indices[k]];
        if (ob.p0_kind.w >= 0.5f) {
            float cx = ob.p0_kind.x, cy = ob.p0_kind.y, z0 = ob.p0_kind.z;
            float R  = ob.p1_mu.x,   z1 = ob.p1_mu.z;
            float z0_eff = (z0 <= 0.0012f) ? -0.05f : z0;
            if (smax.x < cx - R || smin.x > cx + R ||
                smax.y < cy - R || smin.y > cy + R ||
                smax.z < z0_eff || smin.z > z1) continue;
            float3 nc; float gapc;
            cylinder_sdf_plane(x_out, cx, cy, z0_eff, z1, R, eff_hr, nc, gapc);
            if (gapc < 0.0f) {
                x_out -= gapc * nc;
                if (-gapc > fric_pen) {
                    fric_pen = -gapc; fric_n = nc;
                    fric_mu = (ob.p1_mu.w > 1e-4f) ? ob.p1_mu.w : mu_base;
                }
                seg = x_out - x_cur; seg_len2 = dot(seg, seg);
                smin = min(x_cur, x_out) - float3(eff_hr);
                smax = max(x_cur, x_out) + float3(eff_hr);
            }
        } else {
            float3 bmin = ob.p0_kind.xyz;
            float3 bmax = ob.p1_mu.xyz;
            float3 bmin_eff = float3(bmin.x, bmin.y, (bmin.z <= 0.0012f) ? -0.05f : bmin.z);
            if (smax.x < bmin_eff.x || smin.x > bmax.x ||
                smax.y < bmin_eff.y || smin.y > bmax.y ||
                smax.z < bmin_eff.z || smin.z > bmax.z) continue;

            float3 ex_min = bmin_eff - float3(eff_hr);
            float3 ex_max = bmax + float3(eff_hr);
            if (seg_len2 > 1e-10f) {
                float t0 = 0.0f, t1 = 1.0f;
                bool hit = true;
                for (int ax = 0; ax < 3; ++ax) {
                    float d_ax = seg[ax];
                    if (fabs(d_ax) < 1e-10f) {
                        if (x_cur[ax] < ex_min[ax] || x_cur[ax] > ex_max[ax]) { hit = false; break; }
                    } else {
                        float inv = 1.0f / d_ax;
                        float ta = (ex_min[ax] - x_cur[ax]) * inv;
                        float tb = (ex_max[ax] - x_cur[ax]) * inv;
                        t0 = max(t0, min(ta, tb));
                        t1 = min(t1, max(ta, tb));
                        if (t0 > t1) { hit = false; break; }
                    }
                }
                if (hit && t0 > 0.0f && t0 < 1.0f) {
                    float3 prev_cl = clamp(x_cur, bmin_eff, bmax);
                    float3 prev_diff = x_cur - prev_cl;
                    float pdl = length(prev_diff);
                    if (pdl > 1e-6f) {
                        float3 n_back = prev_diff / pdl;
                        float g_back = dot(x_out - prev_cl, n_back) - eff_hr;
                        if (g_back < 0.0f) {
                            x_out -= g_back * n_back;
                            if (-g_back > fric_pen) {
                                fric_pen = -g_back; fric_n = n_back;
                                fric_mu = (ob.p1_mu.w > 1e-4f) ? ob.p1_mu.w : mu_base;
                            }
                            seg = x_out - x_cur; seg_len2 = dot(seg, seg);
                            smin = min(x_cur, x_out) - float3(eff_hr);
                            smax = max(x_cur, x_out) + float3(eff_hr);
                        }
                    }
                }
            }
            if (x_out.x > ex_min.x && x_out.x < ex_max.x &&
                x_out.y > ex_min.y && x_out.y < ex_max.y &&
                x_out.z > ex_min.z && x_out.z < ex_max.z) {
                float3 nb; float gapb;
                box_sdf_plane(x_out, bmin_eff, bmax, eff_hr, float3(0.0f, 0.0f, 1.0f), nb, gapb);
                if (gapb < 0.0f) {
                    x_out -= gapb * nb;
                    if (-gapb > fric_pen) {
                        fric_pen = -gapb; fric_n = nb;
                        fric_mu = (ob.p1_mu.w > 1e-4f) ? ob.p1_mu.w : mu_base;
                    }
                    seg = x_out - x_cur; seg_len2 = dot(seg, seg);
                    smin = min(x_cur, x_out) - float3(eff_hr);
                    smax = max(x_cur, x_out) + float3(eff_hr);
                }
            }
        }
    }

    // Board floor plane z = 0
    if (x_out.z < eff_hr) {
        float pen_z = (eff_hr - x_out.z) + max(-params.gravity_z, 0.0f) * (params.dt * params.dt);
        x_out.z = eff_hr;
        if (pen_z > fric_pen) { fric_pen = pen_z; fric_n = float3(0.0f, 0.0f, 1.0f); fric_mu = mu_base; }
    }

    if (apply_fric && fric_pen > 1e-10f) {
        float3 dx_step = x_out - x_cur;
        float3 u_t = dx_step - dot(dx_step, fric_n) * fric_n;
        float u_len = length(u_t);
        float max_f = fric_mu * fric_pen;
        if (u_len > 1e-9f && max_f > 0.0f) {
            x_out -= (u_len <= max_f) ? u_t : (u_t * (max_f / u_len));
            if (x_out.z < eff_hr) x_out.z = eff_hr;
        }
    }
    return x_out;
}

inline void resolve_edge_obstacles_grid(thread float3 &p0, thread float3 &p1,
                                        float3 prev_p0, float3 prev_p1,
                                        float w0, float w1, float eff_hr,
                                        device const ObstacleBox* obstacles,
                                        ObsGridHeader grid,
                                        device const uint* grid_offsets,
                                        device const ushort* grid_indices) {
    if (w0 + w1 <= 0.0f) return;
    if (p0.z < eff_hr && w0 > 0.0f) p0.z = eff_hr;
    if (p1.z < eff_hr && w1 > 0.0f) p1.z = eff_hr;

    uint c_beg = 0u, c_end = 0u;
    obs_grid_cell_range(0.5f * (p0.xy + p1.xy), grid, grid_offsets, c_beg, c_end);
    if (c_beg >= c_end) return;

    float3 emin = min(p0, p1) - float3(eff_hr);
    float3 emax = max(p0, p1) + float3(eff_hr);

    for (uint k = c_beg; k < c_end; ++k) {
        ObstacleBox ob = obstacles[grid_indices[k]];
        if (ob.p0_kind.w >= 0.5f) {
            float cx = ob.p0_kind.x, cy = ob.p0_kind.y, z0 = ob.p0_kind.z;
            float R  = ob.p1_mu.x,   z1 = ob.p1_mu.z;
            float z0_eff = (z0 <= 0.0012f) ? -0.05f : z0;
            if (emax.x < cx - R || emin.x > cx + R ||
                emax.y < cy - R || emin.y > cy + R ||
                emax.z < z0_eff || emin.z > z1) continue;

            float2 dxy = p1.xy - p0.xy;
            float d2 = dot(dxy, dxy);
            float t_hit = (d2 > 1e-12f) ? clamp(dot(float2(cx, cy) - p0.xy, dxy) / d2, 0.0f, 1.0f) : 0.5f;
            float3 q = mix(p0, p1, t_hit);
            float3 nc; float gapc;
            cylinder_sdf_plane(q, cx, cy, z0_eff, z1, R, eff_hr, nc, gapc);
            if (gapc < 0.0f) {
                float a0 = 1.0f - t_hit, a1 = t_hit;
                float denom = w0 * a0 * a0 + w1 * a1 * a1;
                if (denom > 1e-12f) {
                    float pen = min(-gapc * 1.05f, 0.005f);
                    float3 push = pen * nc;
                    float s = 1.0f / denom;
                    if (w0 > 0.0f) p0 += (w0 * a0 * s) * push;
                    if (w1 > 0.0f) p1 += (w1 * a1 * s) * push;
                    emin = min(p0, p1) - float3(eff_hr);
                    emax = max(p0, p1) + float3(eff_hr);
                }
            }
        } else {
            float3 bmin = ob.p0_kind.xyz;
            float3 bmax = ob.p1_mu.xyz;
            float3 bmin_eff = float3(bmin.x, bmin.y, (bmin.z <= 0.0012f) ? -0.05f : bmin.z);
            if (emax.x < bmin_eff.x || emin.x > bmax.x ||
                emax.y < bmin_eff.y || emin.y > bmax.y ||
                emax.z < bmin_eff.z || emin.z > bmax.z) continue;

            float3 ex_min = bmin_eff - float3(eff_hr);
            float3 ex_max = bmax + float3(eff_hr);
            float3 seg = p1 - p0;
            float t0 = 0.0f, t1 = 1.0f;
            bool hit = true;
            for (int ax = 0; ax < 3; ++ax) {
                float d_ax = seg[ax];
                if (fabs(d_ax) < 1e-10f) {
                    if (p0[ax] < ex_min[ax] || p0[ax] > ex_max[ax]) { hit = false; break; }
                } else {
                    float inv = 1.0f / d_ax;
                    float ta = (ex_min[ax] - p0[ax]) * inv;
                    float tb = (ex_max[ax] - p0[ax]) * inv;
                    t0 = max(t0, min(ta, tb));
                    t1 = min(t1, max(ta, tb));
                    if (t0 > t1) { hit = false; break; }
                }
            }
            if (!hit) continue;

            float t_hit = 0.5f * (t0 + t1);
            float3 q = mix(p0, p1, t_hit);
            float3 nb; float gapb;
            box_sdf_plane(q, bmin_eff, bmax, eff_hr, float3(0.0f, 0.0f, 1.0f), nb, gapb);

            float3 prev_q = mix(prev_p0, prev_p1, t_hit);
            float3 prev_cl = clamp(prev_q, bmin_eff, bmax);
            float3 prev_diff = prev_q - prev_cl;
            float pdl = length(prev_diff);
            if (pdl > 1e-5f) {
                float3 n_prev = prev_diff / pdl;
                if (dot(n_prev, nb) < -0.25f) {
                    nb = n_prev;
                    gapb = dot(q - prev_cl, nb) - eff_hr;
                }
            }

            if (gapb < 0.0f) {
                float a0 = 1.0f - t_hit, a1 = t_hit;
                float denom = w0 * a0 * a0 + w1 * a1 * a1;
                if (denom > 1e-12f) {
                    float pen = min(-gapb * 1.06f, 0.006f);
                    float3 push = pen * nb;
                    float s = 1.0f / denom;
                    if (w0 > 0.0f) p0 += (w0 * a0 * s) * push;
                    if (w1 > 0.0f) p1 += (w1 * a1 * s) * push;
                    emin = min(p0, p1) - float3(eff_hr);
                    emax = max(p0, p1) + float3(eff_hr);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Dihedral Bending Constraint (Bridson/Grinspun XPBD with Rayleigh damping)
// ----------------------------------------------------------------------------
inline void solve_xpbd_hinge(
    HingeElem h,
    thread float3 &x0, thread float3 &x1, thread float3 &x2, thread float3 &x3,
    float w0, float w1, float w2, float w3,
    float theta_prev,
    thread float &lam,
    float e_bend, float nu, float dt, float gamma
) {
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    float3 e = x1 - x0;
    float e2 = dot(e, e);
    if (e2 < 1e-20f) return;
    float inv_e = rsqrt(e2);
    float elen = e2 * inv_e;
    float3 ehat = e * inv_e;

    float3 nA = cross(e, x2 - x0);
    float3 nB = cross(-e, x3 - x1);
    float nA2 = dot(nA, nA);
    float nB2 = dot(nB, nB);
    if (nA2 < 1e-24f || nB2 < 1e-24f) return;

    float3 n1 = nA * rsqrt(nA2);
    float3 n2 = nB * rsqrt(nB2);

    float sin_th = dot(cross(n1, n2), ehat);
    float cos_th = clamp(dot(n1, n2), -1.0f, 1.0f);
    float theta = atan2(sin_th, cos_th);
    float dtheta_raw = theta - h.rest_theta;

    float dtheta_rate = theta - theta_prev;
    if (dtheta_rate >  3.14159265f) dtheta_rate -= 6.28318531f;
    if (dtheta_rate < -3.14159265f) dtheta_rate += 6.28318531f;
    dtheta_rate = clamp(dtheta_rate, -0.6f, 0.6f);

    float abs_dth = fabs(dtheta_raw);
    float excess = abs_dth - 2.10f;
    float dtheta = (excess > 0.0f)
        ? copysign(2.10f + 0.50f * (excess / (0.50f + excess)), dtheta_raw)
        : dtheta_raw;

    float h_eff = max(h.area_sum / max(h.edge_len, 1e-9f), 1e-6f);
    float t_bend = (h.thickness <= 0.00035f) ? min(h.thickness, 0.00020f) : min(h.thickness, 0.00180f);
    float D = e_bend * (t_bend * t_bend * t_bend) / max(12.0f * (1.0f - nu * nu), 1e-4f);
    float k_eff = 0.45f * 3.0f * D * (h.edge_len * h.edge_len) / max(h.area_sum, 1e-14f);
    float alpha_t = 1.0f / max(k_eff * dt * dt, 1e-18f);

    float min_area2 = max(0.15f * h.area_sum, 1e-10f);
    float ma2_sq = min_area2 * min_area2;
    float inv_h1 = elen * rsqrt(nA2 + ma2_sq);
    float inv_h2 = elen * rsqrt(nB2 + ma2_sq);
    float elen_reg = max(elen, 0.30f * h.edge_len);
    float inv_e2 = 1.0f / (elen_reg * elen_reg);

    float a1 = clamp(dot(x2 - x0, e) * inv_e2, -1.5f, 2.5f);
    float a2 = clamp(dot(x3 - x0, e) * inv_e2, -1.5f, 2.5f);

    float3 g0 = ((1.0f - a1) * inv_h1) * n1 + ((1.0f - a2) * inv_h2) * n2;
    float3 g1 = (a1 * inv_h1) * n1 + (a2 * inv_h2) * n2;
    float3 g2 = -inv_h1 * n1;
    float3 g3 = -inv_h2 * n2;

    float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    if (denom < 1e-12f) return;

    float dlam = (-dtheta - alpha_t * lam - gamma * dtheta_rate) / ((1.0f + gamma) * denom + alpha_t);
    lam += dlam;

    const float max_dx = min(0.00015f, 0.25f * max(min(h.edge_len, h_eff), 1e-4f));
    float3 dx0 = (w0 * dlam) * g0;
    float3 dx1 = (w1 * dlam) * g1;
    float3 dx2 = (w2 * dlam) * g2;
    float3 dx3 = (w3 * dlam) * g3;
    float l0 = length(dx0); if (l0 > max_dx) dx0 *= (max_dx / l0);
    float l1 = length(dx1); if (l1 > max_dx) dx1 *= (max_dx / l1);
    float l2 = length(dx2); if (l2 > max_dx) dx2 *= (max_dx / l2);
    float l3 = length(dx3); if (l3 > max_dx) dx3 *= (max_dx / l3);

    x0 += dx0;
    x1 += dx1;
    x2 += dx2;
    x3 += dx3;
}

// ----------------------------------------------------------------------------
// Self & Inter-Cable Contact Primitives (VT + EE + Swept Crossing Guard)
// ----------------------------------------------------------------------------
inline float self_eff_half_r(float thickness) {
    if (thickness > 0.00035f) return 0.5f * thickness;
    return (thickness > 0.00020f) ? 0.000275f : max(thickness, 0.000125f);
}

inline float self_d_min(float thick_a, float thick_b) {
    return self_eff_half_r(thick_a) + self_eff_half_r(thick_b) + CB_SELF_EXTRA_GAP;
}

inline float eff_self_inv_mass(VertexMeta vm, float3 x, float3 push_dir) {
    if (vm.pin_flag != 0u) return 0.0f;
    if (x.z <= vm.half_r + 0.00003f && push_dir.z < -0.30f) return 0.0f;
    return vm.inv_mass;
}

inline float3 closest_point_on_tri(float3 p, float3 a, float3 b, float3 c, thread float3 &bary) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { bary = float3(1.0f, 0.0f, 0.0f); return a; }

    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { bary = float3(0.0f, 1.0f, 0.0f); return b; }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / max(d1 - d3, 1e-12f);
        bary = float3(1.0f - v, v, 0.0f);
        return a + v * ab;
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { bary = float3(0.0f, 0.0f, 1.0f); return c; }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / max(d2 - d6, 1e-12f);
        bary = float3(1.0f - w, 0.0f, w);
        return a + w * ac;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12f);
        bary = float3(0.0f, 1.0f - w, w);
        return b + w * (c - b);
    }

    float denom = 1.0f / max(va + vb + vc, 1e-12f);
    float v = vb * denom;
    float w = vc * denom;
    bary = float3(1.0f - v - w, v, w);
    return a + ab * v + ac * w;
}

inline void closest_points_segments(
    float3 p1, float3 q1, float3 p2, float3 q2,
    thread float &s, thread float &t, thread float3 &c1, thread float3 &c2
) {
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r  = p1 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    const float EPS = 1e-12f;

    if (a <= EPS && e <= EPS) {
        s = 0.0f; t = 0.0f; c1 = p1; c2 = p2; return;
    }
    if (a <= EPS) {
        s = 0.0f;
        t = clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = dot(d1, r);
        if (e <= EPS) {
            t = 0.0f;
            s = clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > EPS) ? clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

struct VtSelfResult {
    bool   hit;
    float  pen;
    float3 n_push;
    float3 bary;
};

inline VtSelfResult eval_vt_self_contact(
    float3 x, float3 xp,
    float3 ac, float3 bc, float3 cc,
    float3 ap, float3 bp, float3 cp,
    float d_min
) {
    VtSelfResult r{};
    r.hit = false;
    r.pen = 0.0f;

    float3 bary_c;
    float3 c_cur = closest_point_on_tri(x, ac, bc, cc, bary_c);
    float3 rv_cur = x - c_cur;
    float dist_cur = length(rv_cur);
    r.bary = bary_c;

    float3 n_cur_raw = cross(bc - ac, cc - ac);
    float len_nc = length(n_cur_raw);
    if (len_nc < 1e-14f) return r;
    float3 n_cur = n_cur_raw / len_nc;

    float mv = max(length(x - xp), max(length(ac - ap), max(length(bc - bp), length(cc - cp))));
    if (dist_cur >= d_min && dist_cur > 2.0f * mv + 1e-6f) {
        return r;
    }

    float3 n_prev_raw = cross(bp - ap, cp - ap);
    float len_np = length(n_prev_raw);
    if (len_np < 1e-14f) return r;
    float3 n_prev = n_prev_raw / len_np;

    float side = (dot(xp - ap, n_prev) >= 0.0f) ? 1.0f : -1.0f;
    float3 n_orient_prev = side * n_prev;
    float3 n_orient_cur  = side * n_cur;

    float h0 = max(dot(xp - ap, n_orient_prev), 0.0f);
    float h1 = dot(x - ac, n_orient_cur);

    if (h1 <= 0.0f) {
        float t_cross = clamp(h0 / max(h0 - h1, 1e-9f), 0.0f, 1.0f);
        float3 xm = mix(xp, x, t_cross);
        float3 am = mix(ap, ac, t_cross);
        float3 bm = mix(bp, bc, t_cross);
        float3 cm = mix(cp, cc, t_cross);
        float3 bary_m;
        float3 c_m = closest_point_on_tri(xm, am, bm, cm, bary_m);
        if (length(xm - c_m) < d_min * 1.15f) {
            r.n_push = n_orient_cur;
            r.bary = bary_c;
            r.pen = d_min - dot(rv_cur, n_orient_cur);
            r.hit = (r.pen > 0.0f);
            return r;
        }
    }

    if (dist_cur < d_min) {
        float face_align = (dist_cur > 1e-7f) ? dot(rv_cur / dist_cur, n_orient_cur) : 1.0f;
        bool inside_face = (bary_c.x > 1e-4f && bary_c.y > 1e-4f && bary_c.z > 1e-4f);
        if (inside_face || face_align > 0.35f) {
            r.n_push = n_orient_cur;
            r.pen = d_min - dot(rv_cur, n_orient_cur);
        } else {
            r.n_push = (dist_cur > 1e-7f) ? (rv_cur / dist_cur) : n_orient_cur;
            r.pen = d_min - dist_cur;
        }
        r.bary = bary_c;
        r.hit = (r.pen > 0.0f);
    }
    return r;
}

struct EeSelfResult {
    bool   hit;
    float  pen;
    float3 n_push;
    float  s;
    float  t;
};

inline EeSelfResult eval_ee_self_contact(
    float3 p0, float3 p1, float3 q0, float3 q1,
    float3 p0p, float3 p1p, float3 q0p, float3 q1p,
    float d_min
) {
    EeSelfResult r{};
    r.hit = false;
    r.pen = 0.0f;

    float sc, tc;
    float3 c1c, c2c;
    closest_points_segments(p0, p1, q0, q1, sc, tc, c1c, c2c);
    float3 r_cur = c1c - c2c;
    float dist_cur = length(r_cur);

    float mv = max(max(length(p0 - p0p), length(p1 - p1p)),
                   max(length(q0 - q0p), length(q1 - q1p)));
    if (dist_cur >= d_min && dist_cur > 2.0f * mv + 1e-6f) {
        return r;
    }

    float sp, tp;
    float3 c1p, c2p;
    closest_points_segments(p0p, p1p, q0p, q1p, sp, tp, c1p, c2p);
    float3 r_prev = c1p - c2p;
    float dist_prev = length(r_prev);

    float3 n_prev;
    if (dist_prev > 1e-7f) {
        n_prev = r_prev / dist_prev;
    } else {
        float3 cr = cross(p1p - p0p, q1p - q0p);
        float cl = length(cr);
        if (cl < 1e-12f) return r;
        n_prev = cr / cl;
    }

    float h0 = max(dot(r_prev, n_prev), 0.0f);
    float h1 = dot(r_cur, n_prev);

    if (h1 <= 0.0f) {
        float alpha = clamp(h0 / max(h0 - h1, 1e-9f), 0.0f, 1.0f);
        float sm, tm;
        float3 c1m, c2m;
        closest_points_segments(mix(p0p, p0, alpha), mix(p1p, p1, alpha),
                                mix(q0p, q0, alpha), mix(q1p, q1, alpha),
                                sm, tm, c1m, c2m);
        if (length(c1m - c2m) < d_min * 1.15f) {
            r.n_push = n_prev;
            r.pen = d_min - h1;
            r.s = sc;
            r.t = tc;
            r.hit = (r.pen > 0.0f);
            return r;
        }
    }

    if (dist_cur < d_min) {
        float3 n_cur = (dist_cur > 1e-7f) ? (r_cur / dist_cur) : n_prev;
        if (dot(n_cur, n_prev) < -0.15f && dist_prev < 2.5f * d_min) {
            r.n_push = n_prev;
            r.pen = d_min - h1;
        } else {
            r.n_push = n_cur;
            r.pen = d_min - dist_cur;
        }
        r.s = sc;
        r.t = tc;
        r.hit = (r.pen > 0.0f);
    }
    return r;
}

inline void dev_accum_corr(device atomic_int* d_corr, uint vid, float3 dx) {
    float len = length(dx);
    if (len < 1e-9f) return;
    if (len > 0.005f) {
        dx *= (0.005f / len);
        len = 0.005f;
    }
    float w_mag = clamp(len * 1000.0f, 0.01f, 5.0f);
    float3 wdx = dx * w_mag;
    int ix = int(rint(wdx.x * CB_SELF_FIXED_POS));
    int iy = int(rint(wdx.y * CB_SELF_FIXED_POS));
    int iz = int(rint(wdx.z * CB_SELF_FIXED_POS));
    int iw = max(int(rint(w_mag * CB_SELF_FIXED_W)), 1);
    atomic_fetch_add_explicit(&d_corr[4u * vid + 0u], ix, memory_order_relaxed);
    atomic_fetch_add_explicit(&d_corr[4u * vid + 1u], iy, memory_order_relaxed);
    atomic_fetch_add_explicit(&d_corr[4u * vid + 2u], iz, memory_order_relaxed);
    atomic_fetch_add_explicit(&d_corr[4u * vid + 3u], iw, memory_order_relaxed);
}

// ============================================================================
// Compute Kernels
// ============================================================================

kernel void cable_predict_inertia(
    device float4*            pos              [[buffer(0)]],
    device float4*            vel              [[buffer(1)]],
    device float4*            pos_prev         [[buffer(2)]],
    device const VertexMeta*  meta             [[buffer(3)]],
    device const float4*      pin_target       [[buffer(4)]],
    constant SimParams&       params           [[buffer(5)]],
    device const ObstacleBox* obstacles        [[buffer(6)]],
    constant ObsGridHeader&   obs_grid         [[buffer(7)]],
    device const uint*        obs_grid_offsets [[buffer(8)]],
    device const ushort*      obs_grid_indices [[buffer(9)]],
    device float4*            self_delta       [[buffer(10)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= params.num_verts) return;
    VertexMeta vm = meta[vid];
    float3 x = pos[vid].xyz;
    pos_prev[vid] = float4(x, 0.0f);
    self_delta[vid] = float4(0.0f);

    if (vm.pin_flag != 0u) {
        // Hard kinematic boundary pin (supports scripted twist/pull end anchors!)
        float4 pt = pin_target[vid];
        if (pt.w < -0.5f) {
            // pt.w == -1.0 encodes an explicit kinematic target position for pinned anchor verts
            pos[vid] = float4(pt.xyz, 0.0f);
        }
        vel[vid] = float4(0.0f);
        return;
    }

    float3 v = vel[vid].xyz;
    float3 g = float3(0.0f, 0.0f, params.gravity_z);
    float3 dx_pred = params.dt * v + (params.dt * params.dt) * g;
    float plen = length(dx_pred);
    if (plen > 0.0012f) dx_pred *= (0.0012f / plen);
    float3 x_cand = x + dx_pred;
    if (params.enable_obstacles != 0u) {
        x_cand = project_vertex_obstacles_grid(x, x_cand, vm.half_r, false, params, obstacles,
                                               obs_grid, obs_grid_offsets, obs_grid_indices);
    } else {
        float eff_hr = effective_obs_half_r(vm.half_r, params);
        if (x_cand.z < eff_hr) x_cand.z = eff_hr;
    }
    pos[vid] = float4(x_cand, 0.0f);
}

kernel void xpbd_global_init_step(
    device const float4*    pos_prev  [[buffer(0)]],
    device const HingeElem* hinges    [[buffer(1)]],
    device float*           d_elam    [[buffer(2)]],
    device float*           d_hlam    [[buffer(3)]],
    device float*           d_hprev   [[buffer(4)]],
    device float4*          d_pin_lam [[buffer(5)]],
    constant SimParams&     params    [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.num_verts) {
        d_pin_lam[gid] = float4(0.0f);
    }
    if (gid < params.num_xpbd_edges) {
        d_elam[gid] = 0.0f;
    }
    if (gid < params.num_hinges) {
        d_hlam[gid] = 0.0f;
        HingeElem h = hinges[gid];
        float3 xp0 = pos_prev[h.i0].xyz;
        float3 xp1 = pos_prev[h.i1].xyz;
        float3 xp2 = pos_prev[h.i2].xyz;
        float3 xp3 = pos_prev[h.i3].xyz;
        float thp = 0.0f;
        float3 ep = xp1 - xp0;
        float eplen = length(ep);
        if (eplen > 1e-10f) {
            float3 npA = cross(ep, xp2 - xp0);
            float3 npB = cross(-ep, xp3 - xp1);
            float lpA = length(npA), lpB = length(npB);
            if (lpA > 1e-14f && lpB > 1e-14f) {
                float3 np1 = npA / lpA, np2 = npB / lpB;
                thp = atan2(dot(cross(np1, np2), ep / eplen), clamp(dot(np1, np2), -1.0f, 1.0f));
            }
        }
        d_hprev[gid] = thp;
    }
}

kernel void xpbd_edge_color_step(
    device float4*           pos          [[buffer(0)]],
    device const VertexMeta* meta         [[buffer(1)]],
    device const XpbdEdge*   xpbd_edges   [[buffer(2)]],
    device const uint*       edge_offsets [[buffer(3)]],
    device float*            d_elam       [[buffer(4)]],
    device const uint*       overlap_flag [[buffer(5)]],
    constant SimParams&      params       [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((params.xpbd_pad0 & 2u) != 0u && (overlap_flag[0] == 0u || overlap_flag[1] == 0u)) return;
    uint c = params.active_color;
    uint e_beg = edge_offsets[c];
    uint e_end = edge_offsets[c + 1u];
    uint eidx = e_beg + gid;
    if (eidx >= e_end) return;

    XpbdEdge e = xpbd_edges[eidx];
    VertexMeta m0 = meta[e.i0];
    VertexMeta m1 = meta[e.i1];
    float w0 = (m0.pin_flag != 0u) ? 0.0f : m0.inv_mass;
    float w1 = (m1.pin_flag != 0u) ? 0.0f : m1.inv_mass;
    float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    float3 p0 = pos[e.i0].xyz;
    float3 p1 = pos[e.i1].xyz;
    float3 d = p0 - p1;
    float len = length(d);
    if (len < 1e-9f) return;

    float dt = max(params.dt, 1e-6f);
    bool unilateral = (e.compliance_scale < 0.0f);
    float C = len - e.rest_len;
    if (unilateral && C <= 0.0f) return;
    float alpha_t = fabs(e.compliance_scale) / max(params.e_mem * dt * dt, 1e-6f);
    float dlam;
    if (!unilateral && (params.xpbd_pad0 & 1u) == 0u) {
        float lam = d_elam[eidx];
        dlam = (-C - alpha_t * lam) / (w_sum + alpha_t);
        d_elam[eidx] = lam + dlam;
    } else {
        dlam = -C / (w_sum + alpha_t);
    }
    float3 corr = (dlam / len) * d;
    if (w0 > 0.0f) pos[e.i0] = float4(p0 + w0 * corr, 0.0f);
    if (w1 > 0.0f) pos[e.i1] = float4(p1 - w1 * corr, 0.0f);
}

kernel void xpbd_edge_obs_global(
    device float4*            pos              [[buffer(0)]],
    device const float4*      pos_prev         [[buffer(1)]],
    device const VertexMeta*  meta             [[buffer(2)]],
    device const XpbdEdge*    xpbd_edges       [[buffer(3)]],
    device const uint*        edge_offsets     [[buffer(4)]],
    device const ObstacleBox* obstacles        [[buffer(5)]],
    constant ObsGridHeader&   obs_grid         [[buffer(6)]],
    device const uint*        obs_grid_offsets [[buffer(7)]],
    device const ushort*      obs_grid_indices [[buffer(8)]],
    device const CableDesc*   cables           [[buffer(9)]],
    device const uint*        overlap_flag     [[buffer(10)]],
    constant SimParams&       params           [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((params.xpbd_pad0 & 2u) != 0u && (overlap_flag[0] == 0u || overlap_flag[1] == 0u)) return;
    uint c = params.active_color;
    uint e_beg = edge_offsets[c];
    uint e_end = edge_offsets[c + 1u];
    uint eidx = e_beg + gid;
    if (eidx >= e_end) return;

    XpbdEdge e = xpbd_edges[eidx];
    VertexMeta m0 = meta[e.i0];
    VertexMeta m1 = meta[e.i1];
    float w0 = (m0.pin_flag != 0u) ? 0.0f : m0.inv_mass;
    float w1 = (m1.pin_flag != 0u) ? 0.0f : m1.inv_mass;
    float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    float3 p0 = pos[e.i0].xyz;
    float3 p1 = pos[e.i1].xyz;

    if ((params.xpbd_pad0 & 4u) == 0u) {
        float3 d = p0 - p1;
        float len = length(d);
        if (len > 1e-9f) {
            float dt = max(params.dt, 1e-6f);
            float alpha_t = fabs(e.compliance_scale) / max(params.e_mem * dt * dt, 1e-6f);
            float dlam = -(len - e.rest_len) / (w_sum + alpha_t);
            float3 corr = (dlam / len) * d;
            if (w0 > 0.0f) p0 += w0 * corr;
            if (w1 > 0.0f) p1 -= w1 * corr;
        }
    }

    if (params.enable_obstacles != 0u && obs_grid.grid_res > 0u) {
        float t_cb = cables[m0.cable_id].t_flex;
        float cb_eff_hr = effective_obs_half_r(0.5f * t_cb, params);
        resolve_edge_obstacles_grid(p0, p1, pos_prev[e.i0].xyz, pos_prev[e.i1].xyz,
                                    w0, w1, cb_eff_hr, obstacles,
                                    obs_grid, obs_grid_offsets, obs_grid_indices);
    }
    if (w0 > 0.0f) pos[e.i0] = float4(p0, 0.0f);
    if (w1 > 0.0f) pos[e.i1] = float4(p1, 0.0f);
}

kernel void xpbd_hinge_color_step(
    device float4*           pos           [[buffer(0)]],
    device const VertexMeta* meta          [[buffer(1)]],
    device const HingeElem*  hinges        [[buffer(2)]],
    device const uint*       hinge_ids     [[buffer(3)]],
    device const uint*       hinge_offsets [[buffer(4)]],
    device float*            d_hlam        [[buffer(5)]],
    device const float*      d_hprev       [[buffer(6)]],
    device const CableDesc*  cables        [[buffer(7)]],
    constant SimParams&      params        [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = params.active_color;
    uint h_beg = hinge_offsets[c];
    uint h_end = hinge_offsets[c + 1u];
    uint idx = h_beg + gid;
    if (idx >= h_end) return;

    uint hid = hinge_ids[idx];
    HingeElem h = hinges[hid];
    VertexMeta m0 = meta[h.i0], m1 = meta[h.i1], m2 = meta[h.i2], m3 = meta[h.i3];
    float w0 = (m0.pin_flag != 0u) ? 0.0f : m0.inv_mass;
    float w1 = (m1.pin_flag != 0u) ? 0.0f : m1.inv_mass;
    float w2 = (m2.pin_flag != 0u) ? 0.0f : m2.inv_mass;
    float w3 = (m3.pin_flag != 0u) ? 0.0f : m3.inv_mass;
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    float3 x0 = pos[h.i0].xyz, x1 = pos[h.i1].xyz, x2 = pos[h.i2].xyz, x3 = pos[h.i3].xyz;
    float thp = d_hprev[hid];
    float lam = d_hlam[hid];

    float dt = max(params.dt, 1e-6f);
    float eff_e_bend = params.e_bend * max(cables[m0.cable_id].e_bend_scale, 0.05f);
    float gamma_bend = clamp(params.damping * 180.0f, 0.06f, 0.45f);
    solve_xpbd_hinge(h, x0, x1, x2, x3, w0, w1, w2, w3,
                     thp, lam, eff_e_bend, params.nu, dt, gamma_bend);

    d_hlam[hid] = lam;
    if (w0 > 0.0f) pos[h.i0] = float4(x0, 0.0f);
    if (w1 > 0.0f) pos[h.i1] = float4(x1, 0.0f);
    if (w2 > 0.0f) pos[h.i2] = float4(x2, 0.0f);
    if (w3 > 0.0f) pos[h.i3] = float4(x3, 0.0f);
}

kernel void xpbd_contact_pin_step(
    device float4*            pos              [[buffer(0)]],
    device const float4*      pos_prev         [[buffer(1)]],
    device const VertexMeta*  meta             [[buffer(2)]],
    device const float4*      pin_target       [[buffer(3)]],
    constant SimParams&       params           [[buffer(4)]],
    device const ObstacleBox* obstacles        [[buffer(5)]],
    device float4*            d_pin_lam        [[buffer(6)]],
    constant ObsGridHeader&   obs_grid         [[buffer(7)]],
    device const uint*        obs_grid_offsets [[buffer(8)]],
    device const ushort*      obs_grid_indices [[buffer(9)]],
    device const uint*        overlap_flag     [[buffer(10)]],
    uint vid [[thread_position_in_grid]]
) {
    if ((params.xpbd_pad0 & 2u) != 0u && (overlap_flag[0] == 0u || overlap_flag[1] == 0u)) return;
    if (vid >= params.num_verts) return;
    VertexMeta vm = meta[vid];
    if (vm.pin_flag != 0u) return;

    float3 x  = pos[vid].xyz;
    float3 xp = pos_prev[vid].xyz;
    float w_i = vm.inv_mass;
    float dt  = max(params.dt, 1e-6f);

    if ((params.xpbd_pad0 & 1u) == 0u) {
        float4 pt = pin_target[vid];
        if (pt.w > 0.0f) {
            float alpha_p = 1.0f / max(pt.w * dt * dt, 1e-12f);
            float3 lp = d_pin_lam[vid].xyz;
            float3 dlp = (-(x - pt.xyz) - alpha_p * lp) / (w_i + alpha_p);
            d_pin_lam[vid] = float4(lp + dlp, 0.0f);
            x += w_i * dlp;
        }
    }

    bool apply_fric = ((params.xpbd_pad0 & 4u) == 0u) &&
                      (((params.xpbd_pad0 & 1u) != 0u) || (params.iter_idx + 2u >= params.num_iters));
    if (params.enable_obstacles != 0u && obs_grid.grid_res > 0u) {
        x = project_vertex_obstacles_grid(xp, x, vm.half_r, apply_fric, params, obstacles,
                                          obs_grid, obs_grid_offsets, obs_grid_indices);
    } else {
        float eff_hr = effective_obs_half_r(vm.half_r, params);
        if (x.z < eff_hr) {
            float pen_z = (eff_hr - x.z) + max(-params.gravity_z, 0.0f) * (dt * dt);
            x.z = eff_hr;
            if (apply_fric && pen_z > 1e-10f) {
                float2 u_t = x.xy - xp.xy;
                float u_len = length(u_t);
                float max_f = params.friction_mu * pen_z;
                if (u_len > 1e-9f && max_f > 0.0f) {
                    x.xy -= (u_len <= max_f) ? u_t : (u_t * (max_f / u_len));
                }
            }
        }
    }
    pos[vid] = float4(x, 0.0f);
}

// ----------------------------------------------------------------------------
// Self & Inter-Cable Contact Resolution (100% FastCollision Pair-Driven!)
// ----------------------------------------------------------------------------
kernel void self_clear_corr_only(
    device atomic_int*  corr_buf     [[buffer(0)]],
    device uint*        overlap_flag [[buffer(1)]],
    constant SimParams& params       [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        overlap_flag[0] = 1u;
        overlap_flag[1] = 0u;
    }
    if (gid < params.num_verts * 4u) {
        atomic_store_explicit(&corr_buf[gid], 0, memory_order_relaxed);
    }
}

kernel void self_vt_ee_from_pairs(
    device const float4*      pos           [[buffer(0)]],
    device const float4*      pos_prev      [[buffer(1)]],
    device const VertexMeta*  meta          [[buffer(2)]],
    device const TriElem*     tris          [[buffer(3)]],
    device const uint*        fcd_edges     [[buffer(4)]],
    device const uint*        vt_v          [[buffer(5)]],
    device const uint*        vt_f          [[buffer(6)]],
    device const uint*        ee_0          [[buffer(7)]],
    device const uint*        ee_1          [[buffer(8)]],
    device const CableDesc*   cables        [[buffer(9)]],
    device atomic_int*        corr_buf      [[buffer(10)]],
    device atomic_uint*       active_counts [[buffer(11)]],
    constant SimParams&       params        [[buffer(12)]],
    constant FcdPairParams&   pp            [[buffer(13)]],
    uint gid                                [[thread_position_in_grid]]
) {
    if (gid < pp.vt_count) {
        uint vid = vt_v[gid];
        uint tidx = vt_f[gid];
        if (vid >= params.num_verts || tidx >= params.num_tris) return;
        VertexMeta vm = meta[vid];
        TriElem t = tris[tidx];
        if (vid == t.i0 || vid == t.i1 || vid == t.i2) return;

        CableDesc cbv = cables[vm.cable_id];
        bool same_cable = (meta[t.i0].cable_id == vm.cable_id);
        float d_min = self_d_min(vm.thickness, t.thickness);
        if (same_cable) {
            bool is_round = ((cbv.flags & CB_CABLE_FLAG_ROUND) != 0u);
            int dx_c = max(0, max(int(t.cell_ix) - int(vm.ix), int(vm.ix) - int(t.cell_ix) - 1));
            int dy_c = max(0, max(int(t.cell_iy) - int(vm.iy), int(vm.iy) - int(t.cell_iy) - 1));
            if (dx_c <= 1 && dy_c <= 1) return;
            float cell_ds = cbv.length_m / float(max(cbv.nx - 1u, 1u));
            float cell_dy = max(cbv.width_m, 0.0005f) / float(max(cbv.ny - 1u, 1u));
            float rx = float(dx_c) * max(cell_ds, 1e-5f);
            float ry = float(dy_c) * max(cell_dy, 1e-5f);
            float r_rest = sqrt(rx * rx + ry * ry);
            float excl_r = is_round ? max(0.0014f, 2.6f * vm.thickness) : max(0.0011f, 1.35f * vm.thickness);
            if (r_rest < excl_r) return;
            d_min = min(d_min, 0.72f * r_rest);
        }

        float3 x = pos[vid].xyz, xp = pos_prev[vid].xyz;
        float3 ac = pos[t.i0].xyz, bc = pos[t.i1].xyz, cc = pos[t.i2].xyz;
        float3 ap = pos_prev[t.i0].xyz, bp = pos_prev[t.i1].xyz, cp = pos_prev[t.i2].xyz;

        VtSelfResult r = eval_vt_self_contact(x, xp, ac, bc, cc, ap, bp, cp, d_min);
        if (!r.hit) return;

        if (pp.count_active != 0u) {
            atomic_fetch_add_explicit(&active_counts[0], 1u, memory_order_relaxed);
        }

        VertexMeta m0 = meta[t.i0], m1 = meta[t.i1], m2 = meta[t.i2];
        float w_v = eff_self_inv_mass(vm, x,   r.n_push);
        float w_0 = eff_self_inv_mass(m0, ac, -r.n_push);
        float w_1 = eff_self_inv_mass(m1, bc, -r.n_push);
        float w_2 = eff_self_inv_mass(m2, cc, -r.n_push);

        float b0 = r.bary.x, b1 = r.bary.y, b2 = r.bary.z;
        float denom = w_v + w_0 * b0 * b0 + w_1 * b1 * b1 + w_2 * b2 * b2;
        if (denom < 1e-12f) {
            w_v = vm.inv_mass; w_0 = m0.inv_mass; w_1 = m1.inv_mass; w_2 = m2.inv_mass;
            denom = w_v + w_0 * b0 * b0 + w_1 * b1 * b1 + w_2 * b2 * b2;
        }
        if (denom < 1e-12f) return;

        float3 corr_n = (r.pen / denom) * r.n_push;
        float3 v_rel = (x - xp) - (b0 * (ac - ap) + b1 * (bc - bp) + b2 * (cc - cp));
        float3 u_t = v_rel - dot(v_rel, r.n_push) * r.n_push;
        float u_len = length(u_t);
        float3 corr_t = float3(0.0f);
        if (u_len > 1e-7f) {
            float f_mag = min(0.45f * CB_SELF_MU * r.pen, 0.45f * u_len);
            corr_t = -(f_mag / (u_len * denom)) * u_t;
        }
        float3 tot = corr_n + corr_t;
        if (w_v > 0.0f) dev_accum_corr(corr_buf, vid,  w_v * tot);
        if (w_0 > 0.0f && b0 > 1e-4f) dev_accum_corr(corr_buf, t.i0, -(w_0 * b0) * tot);
        if (w_1 > 0.0f && b1 > 1e-4f) dev_accum_corr(corr_buf, t.i1, -(w_1 * b1) * tot);
        if (w_2 > 0.0f && b2 > 1e-4f) dev_accum_corr(corr_buf, t.i2, -(w_2 * b2) * tot);
        return;
    }

    uint ei = gid - pp.vt_count;
    if (ei >= pp.ee_count) return;
    uint eA = ee_0[ei], eB = ee_1[ei];
    uint u1 = fcd_edges[2u * eA], v1 = fcd_edges[2u * eA + 1u];
    uint u2 = fcd_edges[2u * eB], v2 = fcd_edges[2u * eB + 1u];
    if (u1 >= params.num_verts || v1 >= params.num_verts ||
        u2 >= params.num_verts || v2 >= params.num_verts) return;
    if (u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2) return;

    VertexMeta mu1 = meta[u1], mv1 = meta[v1], mu2 = meta[u2], mv2 = meta[v2];
    float t_e1 = 0.5f * (mu1.thickness + mv1.thickness);
    float t_e2 = 0.5f * (mu2.thickness + mv2.thickness);
    float d_min = self_d_min(t_e1, t_e2);
    if (mu1.cable_id == mu2.cable_id) {
        CableDesc cb1 = cables[mu1.cable_id];
        bool is_round1 = ((cb1.flags & CB_CABLE_FLAG_ROUND) != 0u);
        int min_x1 = min(int(mu1.ix), int(mv1.ix)), max_x1 = max(int(mu1.ix), int(mv1.ix));
        int min_y1 = min(int(mu1.iy), int(mv1.iy)), max_y1 = max(int(mu1.iy), int(mv1.iy));
        int min_x2 = min(int(mu2.ix), int(mv2.ix)), max_x2 = max(int(mu2.ix), int(mv2.ix));
        int min_y2 = min(int(mu2.iy), int(mv2.iy)), max_y2 = max(int(mu2.iy), int(mv2.iy));
        int dx_e = max(0, max(min_x2 - max_x1, min_x1 - max_x2));
        int dy_e = max(0, max(min_y2 - max_y1, min_y1 - max_y2));
        if (dx_e <= 1 && dy_e <= 1) return;
        float cell_ds = cb1.length_m / float(max(cb1.nx - 1u, 1u));
        float cell_dy = max(cb1.width_m, 0.0005f) / float(max(cb1.ny - 1u, 1u));
        float rx = float(dx_e) * max(cell_ds, 1e-5f);
        float ry = float(dy_e) * max(cell_dy, 1e-5f);
        float r_rest = sqrt(rx * rx + ry * ry);
        float excl_r = is_round1 ? max(0.0014f, 2.6f * t_e1) : max(0.0011f, 1.35f * t_e1);
        if (r_rest < excl_r) return;
        d_min = min(d_min, 0.72f * r_rest);
    }

    float3 p0 = pos[u1].xyz, p1 = pos[v1].xyz;
    float3 p0p = pos_prev[u1].xyz, p1p = pos_prev[v1].xyz;
    float3 q0 = pos[u2].xyz, q1 = pos[v2].xyz;
    float3 q0p = pos_prev[u2].xyz, q1p = pos_prev[v2].xyz;

    EeSelfResult er = eval_ee_self_contact(p0, p1, q0, q1, p0p, p1p, q0p, q1p, d_min);
    if (!er.hit) return;

    if (pp.count_active != 0u) {
        atomic_fetch_add_explicit(&active_counts[1], 1u, memory_order_relaxed);
    }

    float wu1 = eff_self_inv_mass(mu1, p0,  er.n_push);
    float wv1 = eff_self_inv_mass(mv1, p1,  er.n_push);
    float wu2 = eff_self_inv_mass(mu2, q0, -er.n_push);
    float wv2 = eff_self_inv_mass(mv2, q1, -er.n_push);

    float a0 = 1.0f - er.s, a1 = er.s;
    float b0 = 1.0f - er.t, b1 = er.t;
    float denom = wu1 * a0 * a0 + wv1 * a1 * a1 + wu2 * b0 * b0 + wv2 * b1 * b1;
    if (denom < 1e-12f) {
        wu1 = mu1.inv_mass; wv1 = mv1.inv_mass; wu2 = mu2.inv_mass; wv2 = mv2.inv_mass;
        denom = wu1 * a0 * a0 + wv1 * a1 * a1 + wu2 * b0 * b0 + wv2 * b1 * b1;
    }
    if (denom < 1e-12f) return;

    float3 tot = (er.pen / denom) * er.n_push;
    if (wu1 > 0.0f && a0 > 1e-4f) dev_accum_corr(corr_buf, u1,  (wu1 * a0) * tot);
    if (wv1 > 0.0f && a1 > 1e-4f) dev_accum_corr(corr_buf, v1,  (wv1 * a1) * tot);
    if (wu2 > 0.0f && b0 > 1e-4f) dev_accum_corr(corr_buf, u2, -(wu2 * b0) * tot);
    if (wv2 > 0.0f && b1 > 1e-4f) dev_accum_corr(corr_buf, v2, -(wv2 * b1) * tot);
}

kernel void self_apply_pass(
    device float4*            pos              [[buffer(0)]],
    device const float4*      pos_prev         [[buffer(1)]],
    device const VertexMeta*  meta             [[buffer(2)]],
    device int*               corr_buf         [[buffer(3)]],
    device atomic_uint*       overlap_flag     [[buffer(4)]],
    constant SimParams&       params           [[buffer(5)]],
    device float4*            self_delta       [[buffer(6)]],
    device const ObstacleBox* obstacles        [[buffer(7)]],
    constant ObsGridHeader&   obs_grid         [[buffer(8)]],
    device const uint*        obs_grid_offsets [[buffer(9)]],
    device const ushort*      obs_grid_indices [[buffer(10)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= params.num_verts) return;
    int wi = corr_buf[4u * vid + 3u];
    int ix = corr_buf[4u * vid + 0u];
    int iy = corr_buf[4u * vid + 1u];
    int iz = corr_buf[4u * vid + 2u];
    corr_buf[4u * vid + 0u] = 0;
    corr_buf[4u * vid + 1u] = 0;
    corr_buf[4u * vid + 2u] = 0;
    corr_buf[4u * vid + 3u] = 0;

    VertexMeta vm = meta[vid];
    if (vm.pin_flag != 0u || wi <= 0) return;
    atomic_store_explicit(&overlap_flag[1], 1u, memory_order_relaxed);

    float w_tot = float(wi) * (1.0f / CB_SELF_FIXED_W);
    float inv_w = 1.0f / max(w_tot, 1e-6f);
    float3 dx_s = float3(float(ix), float(iy), float(iz)) * (inv_w / CB_SELF_FIXED_POS);
    float dx_len = length(dx_s);
    const float max_pass_dx = 0.00075f;
    if (dx_len > max_pass_dx) dx_s *= (max_pass_dx / dx_len);

    float3 x_old = pos[vid].xyz;
    float3 x_new = x_old + dx_s;
    float3 xp = pos_prev[vid].xyz;
    if (params.enable_obstacles != 0u && obs_grid.grid_res > 0u) {
        x_new = project_vertex_obstacles_grid(xp, x_new, vm.half_r, false, params, obstacles,
                                              obs_grid, obs_grid_offsets, obs_grid_indices);
    } else {
        float eff_hr = effective_obs_half_r(vm.half_r, params);
        if (x_new.z < eff_hr) x_new.z = eff_hr;
    }
    pos[vid] = float4(x_new, 0.0f);
    float4 prev_sd = self_delta[vid];
    self_delta[vid] = float4(prev_sd.xyz + (x_new - x_old), 1.0f);
}

kernel void cable_finalize_vel(
    device const float4*      pos        [[buffer(0)]],
    device const float4*      pos_prev   [[buffer(1)]],
    device float4*            vel        [[buffer(2)]],
    device const VertexMeta*  meta       [[buffer(3)]],
    device const float4*      self_delta [[buffer(4)]],
    constant SimParams&       params     [[buffer(5)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= params.num_verts) return;
    VertexMeta vm = meta[vid];
    if (vm.pin_flag != 0u) {
        vel[vid] = float4(0.0f);
        return;
    }
    float3 x = pos[vid].xyz;
    float3 xp = pos_prev[vid].xyz;
    float inv_dt = 1.0f / max(params.dt, 1e-6f);
    float3 v = (x - xp) * inv_dt;

    float4 sd = self_delta[vid];
    if (sd.w > 0.5f) {
        float sd_len = length(sd.xyz);
        float3 v_pre = ((x - sd.xyz) - xp) * inv_dt;
        if (sd_len > 1e-9f) {
            float3 n_sep = sd.xyz / sd_len;
            float3 v_t = v - dot(v, n_sep) * n_sep;
            float vn = max(dot(v_pre, n_sep), 0.0f);
            v = v_t * 0.90f + vn * n_sep;
        } else {
            v = v_pre;
        }
    }

    float eff_hr = effective_obs_half_r(vm.half_r, params);
    if (x.z <= eff_hr + 1e-5f && v.z < 0.0f) v.z = 0.0f;
    if (x.z <= eff_hr + 1e-5f && xp.z <= eff_hr + 1e-5f) v.z = 0.0f;

    float drag_rate = clamp(params.damping * 18000.0f, 2.0f, 45.0f);
    v *= exp(-drag_rate * params.dt);

    const float vcap = 0.18f;
    float vlen = length(v);
    if (vlen > vcap) v *= (vcap / vlen);
    vel[vid] = float4(v, 0.0f);
}
