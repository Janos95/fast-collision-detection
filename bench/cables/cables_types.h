#ifndef FCD_CABLES_TYPES_H
#define FCD_CABLES_TYPES_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define CB_FLOAT2 float2
#define CB_FLOAT3 float3
#define CB_FLOAT4 float4
#define CB_UINT   uint
#define CB_INT    int
#else
#include <cstdint>
#include <simd/simd.h>
#define CB_FLOAT2 simd_float2
#define CB_FLOAT3 simd_float3
#define CB_FLOAT4 simd_float4
#define CB_UINT   uint32_t
#define CB_INT    int32_t
#endif

// Physical constants (SI: metres, kg, s, N, rad; right-handed Z-up; board floor z = 0)
#define CB_SELF_MU          0.35f     // Polyimide/PVC sliding friction
#define CB_SELF_EXTRA_GAP   0.00004f  // 40 um clearance margin above solid thickness
#define CB_E_MEM_DEFAULT    6.0e9f    // 6.0 GPa effective membrane modulus
#define CB_E_BEND_DEFAULT   4.0e9f    // 4.0 GPa effective bending modulus
#define CB_NU_DEFAULT       0.34f     // Poisson's ratio

#define CB_CABLE_FLAG_TAIL_PIN 1u
#define CB_CABLE_FLAG_TIP_PIN  2u
#define CB_CABLE_FLAG_ROUND    8u

#define CB_MAX_OBSTACLES    256u
#define CB_OBS_GRID_RES     16u
#define CB_OBS_GRID_CELLS   (CB_OBS_GRID_RES * CB_OBS_GRID_RES)

struct ObsGridHeader {
    CB_FLOAT4 min_inv;    // x = min_x, y = min_y, z = inv_cell_x, w = inv_cell_y
    CB_FLOAT4 max_pad;    // x = max_x, y = max_y, z = pad_xy, w = 0
    CB_UINT   grid_res;   // CB_OBS_GRID_RES (16) when active, 0 if no obstacles
    CB_UINT   num_obs;
    CB_UINT   pad0;
    CB_UINT   pad1;
};

struct ObstacleBox {
    // BOX (p0_kind.w < 0.5):       p0_kind.xyz = bmin, p1_mu.xyz = bmax, p1_mu.w = mu
    // CYLINDER (p0_kind.w >= 0.5): p0_kind.xyz = (cx, cy, z0), p1_mu.xyz = (radius, 0, z1), p1_mu.w = mu
    CB_FLOAT4 p0_kind;
    CB_FLOAT4 p1_mu;
};

struct CableDesc {
    CB_UINT vert_offset;
    CB_UINT vert_count;
    CB_UINT nx;
    CB_UINT ny;

    CB_UINT tri_offset;
    CB_UINT tri_count;
    CB_UINT xpbd_edge_color_base;
    CB_UINT hinge_color_base;

    CB_UINT num_edge_colors;
    CB_UINT num_hinge_colors;
    CB_UINT flags;
    CB_UINT pad0;

    float   length_m;
    float   width_m;
    float   t_flex;
    float   e_mem_scale;

    float   e_bend_scale;
    float   pad1;
    float   pad2;
    float   pad3;
};

struct FcdPairParams {
    CB_UINT vt_count;
    CB_UINT ee_count;
    CB_UINT count_active; // 1 on pass 0 to accumulate active VT/EE contacts, 0 otherwise
    CB_UINT pad0;
};

struct SimParams {
    float   dt;
    float   gravity_z;
    float   damping;       // Rayleigh damping (seconds)
    float   e_mem;

    float   e_bend;
    float   nu;
    float   friction_mu;
    float   obs_skin;      // 0.00058 m for NIST TB3 CAD clearance, 0.0 m for obstacle-free ribbon twist

    CB_UINT num_verts;
    CB_UINT num_tris;
    CB_UINT num_hinges;
    CB_UINT num_xpbd_edges;

    CB_UINT active_color;
    CB_UINT iter_idx;
    CB_UINT num_iters;
    CB_UINT xpbd_pad0;     // bit0=unilateral/no-pins, bit1=overlap-gated, bit2=frictionless/no-edge-eq

    CB_UINT num_obstacles;
    CB_UINT num_cables;
    CB_UINT enable_obstacles;
    CB_UINT pad0;
};

struct VertexMeta {
    float   inv_mass;
    float   mass;
    float   thickness;
    float   half_r;

    CB_UINT pin_flag;
    CB_UINT ix;
    CB_UINT iy;
    CB_UINT cable_id;

    float   u_coord;
    float   v_coord;
    float   pad0;
    float   pad1;
};

struct TriElem {
    CB_UINT i0;
    CB_UINT i1;
    CB_UINT i2;
    CB_UINT cell_ix;

    CB_UINT cell_iy;
    float   area;
    float   thickness;
    CB_UINT pad0;
};

struct HingeElem {
    CB_UINT i0;
    CB_UINT i1;
    CB_UINT i2;
    CB_UINT i3;

    float   rest_theta;
    float   edge_len;
    float   area_sum;
    float   thickness;
};

struct XpbdEdge {
    CB_UINT i0;
    CB_UINT i1;
    float   rest_len;
    float   compliance_scale; // negative = unilateral tension-only tether
};

#endif // FCD_CABLES_TYPES_H
