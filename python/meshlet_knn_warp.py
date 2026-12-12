"""Pure-Warp meshlet-kNN proximity detector (2-level SuperBox/MeshletBox broadphase,
CFL-gated temporal reuse, virtual interior edge samples, and VT-derived EE discovery).

Shares the CollisionMesh interface with fast_collision_warp.py so it runs under
identical CUDA graph capture in bench_warp.py without host readbacks in encode().
"""

import numpy as np
import warp as wp

from warp_collision_base import (
    CollisionMesh,
    CREASE_SQUARED,
    box_distance_squared,
    Ring, Rings, accepts, load_ring, ring_contains,
    ring_type,
    spatial_order,
)
from warp_geometry import (
    edge_distance_squared,
    insert_contact,
    insert_contact8,
    triangle_distance_squared,
    vec8f,
    vec8i,
)

wp.set_module_options({"enable_backward": False, "fast_math": True, "default_grid_stride": False})

MS_CFL_STEP_SQ = wp.constant(0.45 * 0.45)
MS_CFL_CUM_SQ = wp.constant(0.45 * 0.45)


@wp.func
def ms_select4(v: wp.vec4i, idx: int):
    lo = wp.where((idx & 1) == 0, v[0], v[1])
    hi = wp.where((idx & 1) == 0, v[2], v[3])
    return wp.where((idx & 2) == 0, lo, hi)


@wp.func
def ms_select3(v: wp.vec3i, idx: int):
    return wp.where(idx == 0, v[0], wp.where(idx == 1, v[1], v[2]))


@wp.func
def ms_select8(v: ring_type, idx: int):
    lo = ms_select4(wp.vec4i(v[0], v[1], v[2], v[3]), idx)
    hi = ms_select4(wp.vec4i(v[4], v[5], v[6], v[7]), idx)
    return wp.where((idx & 4) == 0, lo, hi)


@wp.func
def ms_eval_tri(
    u0: int,
    u1: int,
    is_virt: bool,
    p: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand_slot: int,
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    use_box: bool,
    ids: wp.vec4i,
    dists: wp.vec4,
):
    if dists[3] <= 0.0 or cand_slot < 0:
        return ids, dists
    if cand_slot == ids[0] or cand_slot == ids[1] or cand_slot == ids[2] or cand_slot == ids[3]:
        return ids, dists
    if use_box:
        if box_distance_squared(tri_lo[cand_slot], tri_hi[cand_slot], p, p) >= dists[3]:
            return ids, dists
    fv = slot_faces[cand_slot]
    a, b, c = fv[0], fv[1], fv[2]
    if not accepts(ring0, a) or u0 == a or u0 == b or u0 == c:
        return ids, dists
    if is_virt and (u1 == a or u1 == b or u1 == c):
        return ids, dists
    pa, pb, pc = positions[a], positions[b], positions[c]
    if not use_box:
        if box_distance_squared(wp.min(pa, wp.min(pb, pc)), wp.max(pa, wp.max(pb, pc)), p, p) >= dists[3]:
            return ids, dists
    d2 = triangle_distance_squared(p, pa, pb, pc)
    if d2 >= dists[3]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if not is_virt:
            if ring_contains(ring0, a) or ring_contains(ring0, b) or ring_contains(ring0, c):
                return ids, dists
        else:
            loc_cnt = (
                int(ring_contains(ring0, a) or ring_contains(ring1, a))
                + int(ring_contains(ring0, b) or ring_contains(ring1, b))
                + int(ring_contains(ring0, c) or ring_contains(ring1, c))
            )
            if loc_cnt >= 2:
                return ids, dists
    return insert_contact(ids, dists, cand_slot, d2)


@wp.func
def ms_eval_edge(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: wp.vec4i,
    dists: wp.vec4,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            wp.atomic_exch(rev, cand, rev_col, edge_id)
        return ids, dists
    if dists[3] <= 0.0 or cand == ids[0] or cand == ids[1] or cand == ids[2] or cand == ids[3]:
        return ids, dists
    other = edges[cand]
    v0, v1 = other[0], other[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if box_distance_squared(wp.min(a, b), wp.max(a, b), e_lo, e_hi) >= dists[3]:
        return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if d2 >= dists[3]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if ring_contains(ring0, v0) or ring_contains(ring0, v1) or ring_contains(ring1, v0) or ring_contains(ring1, v1):
            return ids, dists
    return insert_contact(ids, dists, cand, d2)


@wp.kernel
def ms_warp_begin_step_kernel(counts: wp.array[int], state: wp.array[int], stride: int,
                              radius: float, last_radius: wp.array[float]):
    counts[0] = 0
    counts[1] = 0
    cur_step = state[0] + 1
    state[0] = cur_step
    since_disc = state[1] + 1
    state[1] = since_disc
    if cur_step == 0 or since_disc >= stride or last_radius[0] != radius:
        state[2] = 1
    else:
        state[2] = 0
    last_radius[0] = radius


@wp.kernel
def ms_warp_gather_cfl_kernel(
    positions: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    virt_t: wp.array[float],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    tid = wp.tid()
    if tid >= total_q:
        return
    if tid < v_count:
        p = positions[tid]
        if state[0] > 0:
            dp_step = p - query_pos[tid]
            dp_cum = p - prev_disc_pos[tid]
            if wp.length_sq(dp_step) > radius_sq * MS_CFL_STEP_SQ or wp.length_sq(dp_cum) > radius_sq * MS_CFL_CUM_SQ:
                wp.atomic_max(state, 2, 1)
        query_pos[tid] = p
    else:
        vi = virt_info[tid - v_count]
        t = virt_t[tid - v_count]
        p0 = positions[vi[0]]
        p1 = positions[vi[1]]
        query_pos[tid] = p0 + (p1 - p0) * t


@wp.kernel
def ms_warp_build_tri_meshlet_boxes_kernel(
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    state: wp.array[int],
    face_count: int,
    meshlet_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    m = wp.tid() // 32
    lane = wp.tid() & 31
    if m >= meshlet_count:
        return
    slot = m * 32 + lane
    lo = wp.vec3(1.0e20)
    hi = wp.vec3(-1.0e20)
    if slot < face_count:
        fv = slot_faces[slot]
        a, b, c = positions[fv[0]], positions[fv[1]], positions[fv[2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        tri_lo[slot] = lo
        tri_hi[slot] = hi
    t_lo_x = wp.tile_min(wp.tile(lo[0]))
    t_lo_y = wp.tile_min(wp.tile(lo[1]))
    t_lo_z = wp.tile_min(wp.tile(lo[2]))
    t_hi_x = wp.tile_max(wp.tile(hi[0]))
    t_hi_y = wp.tile_max(wp.tile(hi[1]))
    t_hi_z = wp.tile_max(wp.tile(hi[2]))
    if lane == 0:
        meshlet_lo[m] = wp.vec3(wp.tile_extract(t_lo_x, 0), wp.tile_extract(t_lo_y, 0), wp.tile_extract(t_lo_z, 0))
        meshlet_hi[m] = wp.vec3(wp.tile_extract(t_hi_x, 0), wp.tile_extract(t_hi_y, 0), wp.tile_extract(t_hi_z, 0))


@wp.kernel
def ms_warp_build_super_boxes_kernel(
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    super_lo: wp.array[wp.vec3],
    super_hi: wp.array[wp.vec3],
    state: wp.array[int],
    meshlet_count: int,
    super_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    sb = wp.tid() // 32
    lane = wp.tid() & 31
    if sb >= super_count:
        return
    m = sb * 32 + lane
    lo = wp.vec3(1.0e20)
    hi = wp.vec3(-1.0e20)
    if m < meshlet_count:
        lo = meshlet_lo[m]
        hi = meshlet_hi[m]
    t_lo_x = wp.tile_min(wp.tile(lo[0]))
    t_lo_y = wp.tile_min(wp.tile(lo[1]))
    t_lo_z = wp.tile_min(wp.tile(lo[2]))
    t_hi_x = wp.tile_max(wp.tile(hi[0]))
    t_hi_y = wp.tile_max(wp.tile(hi[1]))
    t_hi_z = wp.tile_max(wp.tile(hi[2]))
    if lane == 0:
        super_lo[sb] = wp.vec3(wp.tile_extract(t_lo_x, 0), wp.tile_extract(t_lo_y, 0), wp.tile_extract(t_lo_z, 0))
        super_hi[sb] = wp.vec3(wp.tile_extract(t_hi_x, 0), wp.tile_extract(t_hi_y, 0), wp.tile_extract(t_hi_z, 0))


@wp.kernel
def ms_warp_query_vt_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    query_order: wp.array[int],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    super_lo: wp.array[wp.vec3],
    super_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[wp.vec4i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
    face_count: int,
    meshlet_count: int,
    super_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    tid = wp.tid()
    if tid == 0 and state[2] != 0:
        state[1] = 0
    lane = tid & 31
    q_idx = wp.min(tid, total_q - 1)
    active = tid < total_q
    rv = query_order[q_idx]
    is_virt = rv >= v_count
    u0 = rv
    u1 = rv
    if is_virt:
        vi = virt_info[rv - v_count]
        u0 = vi[0]
        u1 = vi[1]
    p = query_pos[rv]
    if active and not is_virt and state[2] != 0:
        prev_disc_pos[rv] = p
    ring0 = load_ring(rings, u0)
    ring1 = load_ring(rings, u1)

    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    # Warm-start from previous top-4 + adjacent faces
    if active:
        own = vt_prev[old_phase, rv]
        for k in range(4):
            s = ms_select4(own, k)
            if s >= 0:
                ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
        for k in range(2):
            s = ms_select4(ids, k)
            if s >= 0:
                fa = face_adj4[s]
                for j in range(3):
                    nf = ms_select4(fa, j)
                    if nf >= 0:
                        ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

    # Warp-cooperative cluster AABB via component-wise wp.tile_min / wp.tile_max
    t_px = wp.tile(p[0])
    t_py = wp.tile(p[1])
    t_pz = wp.tile(p[2])
    q_lo = wp.vec3(
        wp.tile_extract(wp.tile_min(t_px), 0),
        wp.tile_extract(wp.tile_min(t_py), 0),
        wp.tile_extract(wp.tile_min(t_pz), 0),
    )
    q_hi = wp.vec3(
        wp.tile_extract(wp.tile_max(t_px), 0),
        wp.tile_extract(wp.tile_max(t_py), 0),
        wp.tile_extract(wp.tile_max(t_pz), 0),
    )
    t_w = wp.tile(wp.where(active, dists[3], 0.0))
    sg_worst = wp.tile_extract(wp.tile_max(t_w), 0)

    for sb in range(super_count):
        if box_distance_squared(super_lo[sb], super_hi[sb], q_lo, q_hi) <= sg_worst:
            m_start = sb * 32
            m_end = wp.min(m_start + 32, meshlet_count)
            for m in range(m_start, m_end):
                if box_distance_squared(meshlet_lo[m], meshlet_hi[m], q_lo, q_hi) <= sg_worst:
                    if active and box_distance_squared(meshlet_lo[m], meshlet_hi[m], p, p) <= dists[3]:
                        f_start = m * 32
                        f_end = wp.min(f_start + 32, face_count)
                        for slot in range(f_start, f_end):
                            ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, slot, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
            t_w = wp.tile(wp.where(active, dists[3], 0.0))
            sg_worst = wp.tile_extract(wp.tile_max(t_w), 0)

    if active:
        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select4(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.kernel
def ms_warp_reuse_vt_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[wp.vec4i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    if state[2] != 0 or state[3] != 0:
        return
    rv = wp.tid()
    lane = rv & 31
    active = rv < total_q
    is_virt = rv >= v_count
    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    if active:
        u0 = rv
        u1 = rv
        if is_virt:
            vi = virt_info[rv - v_count]
            u0 = vi[0]
            u1 = vi[1]
        p = query_pos[rv]
        ring0 = load_ring(rings, u0)
        ring1 = load_ring(rings, u1)

        own = vt_prev[old_phase, rv]
        for k in range(4):
            s = ms_select4(own, k)
            if s >= 0:
                ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        if not is_virt:
            for k in range(6):
                nb = ms_select8(ring0.direct, k)
                if nb < 0:
                    break
                ns = vt_prev[old_phase, nb][0]
                if ns >= 0:
                    ids, dists = ms_eval_tri(u0, u1, False, p, ring0, ring1, ns, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
        else:
            for k in range(2):
                s0 = ms_select4(vt_prev[old_phase, u0], k)
                s1 = ms_select4(vt_prev[old_phase, u1], k)
                if s0 >= 0:
                    ids, dists = ms_eval_tri(u0, u1, True, p, ring0, ring1, s0, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
                if s1 >= 0:
                    ids, dists = ms_eval_tri(u0, u1, True, p, ring0, ring1, s1, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        surv = ids
        for j in range(4):
            s = ms_select4(surv, j)
            if s >= 0:
                fa = face_adj4[s]
                for m in range(4):
                    nf = ms_select4(fa, m)
                    if nf < 0:
                        break
                    ids, dists = ms_eval_tri(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select4(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.struct
class DiscoveryBoxes:
    # Current only during spatial discovery. Never read these on reuse steps.
    tri_lo: wp.array[wp.vec3]
    tri_hi: wp.array[wp.vec3]
    meshlet_lo: wp.array[wp.vec3]
    meshlet_hi: wp.array[wp.vec3]
    super_lo: wp.array[wp.vec3]
    super_hi: wp.array[wp.vec3]


@wp.func
def edge_candidates(boxes: DiscoveryBoxes, slot_edges: wp.array[wp.vec4i], edge_id: int,
                    lo: wp.vec3, hi: wp.vec3, threshold: float, slot: int):
    """Advance to a potentially closer triangle, skipping whole subtrees."""
    while slot < slot_edges.shape[0]:
        if slot % 1024 == 0:
            sb = slot // 1024
            if box_distance_squared(boxes.super_lo[sb], boxes.super_hi[sb], lo, hi) >= threshold:
                slot += 1024
                continue
        if slot % 32 == 0:
            m = slot // 32
            if box_distance_squared(boxes.meshlet_lo[m], boxes.meshlet_hi[m], lo, hi) >= threshold:
                slot += 32
                continue
        if slot_edges[slot][3] > edge_id:
            if box_distance_squared(boxes.tri_lo[slot], boxes.tri_hi[slot], lo, hi) < threshold:
                return slot
        slot += 1
    return -1


@wp.kernel
def ms_warp_ee_kernel(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    edge_virt_span: wp.array[wp.vec2i],
    rings: Rings,
    slot_face_edges: wp.array[wp.vec4i],
    edge_adj4: wp.array[wp.vec4i],
    vt_prev: wp.array2d[wp.vec4i],
    ee_prev: wp.array2d[wp.vec4i],
    ee_rev: wp.array2d[int],
    counts: wp.array[int],
    ee_query: wp.array[int],
    ee_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    edge_count: int,
    high_recall: bool,
    boxes: DiscoveryBoxes,
):
    edge_id = wp.tid()
    lane = edge_id & 31
    active = edge_id < edge_count
    step = state[0]
    is_disc = state[2] != 0
    new_phase = step & 1
    old_phase = 1 - new_phase

    ids = wp.vec4i(-1)
    dists = wp.vec4(radius_sq)

    if active:
        edge = edges[edge_id]
        u0, u1 = edge[0], edge[1]
        p, q = positions[u0], positions[u1]
        e_lo, e_hi = wp.min(p, q), wp.max(p, q)
        ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
        own = ee_prev[old_phase, edge_id]

        # 1) Own previous top-4
        for k in range(4):
            cand = ms_select4(own, k)
            if cand >= 0:
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)

        # 2) Consume reverse hints from old_phase
        for k in range(4):
            h = ee_rev[edge_id, old_phase * 4 + k]
            if h >= 0:
                ee_rev[edge_id, old_phase * 4 + k] = -1
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False)

        # 3) VT-derived faces from endpoints + virtual interior samples
        vt0 = vt_prev[new_phase, u0]
        vt1 = vt_prev[new_phase, u1]
        vspan = edge_virt_span[edge_id]
        v_base = v_count + vspan[0]
        v_cnt = vspan[1]
        f_lim = wp.where(is_disc or high_recall, 4, 2)
        total_q = 2 + v_cnt
        for qi in range(total_q):
            vts = vt0
            if qi == 1:
                vts = vt1
            elif qi >= 2:
                vts = vt_prev[new_phase, v_base + (qi - 2)]
            for fj in range(f_lim):
                f_slot = ms_select4(vts, fj)
                if f_slot < 0:
                    continue
                if qi == 1 and (f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]):
                    continue
                fe = slot_face_edges[f_slot]
                do_scat = (is_disc or high_recall) and fj <= 1
                if fe[3] <= edge_id and not do_scat:
                    continue
                for k in range(3):
                    cand = ms_select4(fe, k)
                    ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, new_phase * 4 + ((edge_id + qi + fj + k + step) & 3), do_scat)

        # 4) Topological neighbor propagation (ST-kNN Graph-JFA rotating top-2)
        adj_e = edge_adj4[edge_id]
        sec_slot = 1 + (step % 3)
        for k in range(4):
            ne = ms_select4(adj_e, k)
            if ne < 0:
                break
            n_own = ee_prev[old_phase, ne]
            if n_own[0] >= 0:
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, n_own[0], positions, edges, ids, dists, ee_rev, 0, False)
                sec = ms_select4(n_own, sec_slot)
                if sec < 0:
                    sec = n_own[1]
                if sec >= 0:
                    ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, sec, positions, edges, ids, dists, ee_rev, 0, False)

        # 5) Split Top-4 wing expansion (PR #63): closest + rotating secondary live entry
        p0 = ids[0]
        p1 = ms_select4(ids, sec_slot)
        if p1 < 0:
            p1 = ids[1]
        if p0 >= 0:
            w0 = edge_adj4[p0]
            for k in range(4):
                cand = ms_select4(w0, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)
        if p1 >= 0 and p1 != p0:
            w1 = edge_adj4[p1]
            for k in range(4):
                cand = ms_select4(w1, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)

        # Spatial edge recovery also covers contacts with no endpoint VT seed.
        if high_recall and is_disc:
            cursor = int(0)
            while cursor < slot_face_edges.shape[0]:
                slot = edge_candidates(boxes, slot_face_edges, edge_id, e_lo, e_hi, dists[3], cursor)
                if slot < 0:
                    break
                fe = slot_face_edges[slot]
                for j in range(3):
                    candidate = ms_select4(fe, j)
                    if candidate > edge_id:
                        ids, dists = ms_eval_edge(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                            candidate, positions, edges, ids, dists, ee_rev, 0, False)
                cursor = slot + 1

        ee_prev[new_phase, edge_id] = ids

    emit_cnt = int(0)
    if active:
        emit_cnt = int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=1)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        ee_query[start + k] = edge_id
        ee_target[start + k] = ms_select4(ids, k)


def _build_meshlet_warp_topology(rest_positions, faces, edges, query_radius):
    """Build spatially ordered 32-face meshlets, virtual edge samples, and wing adjacency."""
    rest = np.asarray(rest_positions, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    f_count = len(f_arr)
    e_count = len(edges)

    face_centroids = rest[f_arr].mean(axis=1)
    face_order = spatial_order(face_centroids)
    orig_to_slot = np.empty(f_count, dtype=np.int32)
    orig_to_slot[face_order] = np.arange(f_count, dtype=np.int32)

    slot_faces = np.empty((f_count, 4), dtype=np.int32)
    slot_faces[:, :3] = f_arr[face_order]
    slot_faces[:, 3] = face_order

    edge_map = {(int(a), int(b)): idx for idx, (a, b) in enumerate(edges)}
    edge_orig_faces = [[] for _ in range(e_count)]
    slot_face_edges = np.full((f_count, 4), -1, dtype=np.int32)
    for slot in range(f_count):
        orig_f = int(face_order[slot])
        fa, fb, fc = int(f_arr[orig_f, 0]), int(f_arr[orig_f, 1]), int(f_arr[orig_f, 2])
        e0 = edge_map[(min(fa, fb), max(fa, fb))]
        e1 = edge_map[(min(fb, fc), max(fb, fc))]
        e2 = edge_map[(min(fc, fa), max(fc, fa))]
        slot_face_edges[slot] = (e0, e1, e2, max(e0, e1, e2))
        edge_orig_faces[e0].append(orig_f)
        edge_orig_faces[e1].append(orig_f)
        edge_orig_faces[e2].append(orig_f)

    face_adj4 = np.full((f_count, 4), -1, dtype=np.int32)
    for slot in range(f_count):
        orig_f = int(face_order[slot])
        nbrs = []
        for k in range(3):
            for nf in edge_orig_faces[int(slot_face_edges[slot, k])]:
                if nf != orig_f:
                    ns = int(orig_to_slot[nf])
                    if ns not in nbrs:
                        nbrs.append(ns)
                        if len(nbrs) == 4:
                            break
            if len(nbrs) == 4:
                break
        if nbrs:
            face_adj4[slot, : len(nbrs)] = nbrs

    # Edge wing adjacency (triangle wings first, padded with vertex-adjacent edges)
    vert_edges = [[] for _ in range(len(rest))]
    for ei, (a, b) in enumerate(edges):
        vert_edges[int(a)].append(ei)
        vert_edges[int(b)].append(ei)
    edge_adj4 = np.full((e_count, 4), -1, dtype=np.int32)
    for ei in range(e_count):
        nbrs = []
        for orig_f in edge_orig_faces[ei]:
            sl = int(orig_to_slot[orig_f])
            for k in range(3):
                fe = int(slot_face_edges[sl, k])
                if fe != ei and fe not in nbrs:
                    nbrs.append(fe)
                    if len(nbrs) == 4:
                        break
            if len(nbrs) == 4:
                break
        if len(nbrs) < 4:
            a, b = int(edges[ei, 0]), int(edges[ei, 1])
            for u in (a, b):
                for ne in vert_edges[u]:
                    if ne != ei and ne not in nbrs:
                        nbrs.append(ne)
                        if len(nbrs) == 4:
                            break
                if len(nbrs) == 4:
                    break
        if nbrs:
            edge_adj4[ei, : len(nbrs)] = nbrs

    # Virtual interior edge samples on long edges (> 2r)
    v_thresh = 2.0 * query_radius
    v_space = 2.0 * query_radius
    edge_virt_span = np.zeros((e_count, 2), dtype=np.int32)
    virt_info_list = []
    virt_t_list = []
    virt_pos_list = []
    edge_lens = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    long_edges = np.flatnonzero(edge_lens > v_thresh)
    for ei in long_edges:
        k = min(16, max(1, int(np.ceil(float(edge_lens[ei]) / v_space)) - 1))
        off = len(virt_info_list)
        edge_virt_span[ei] = (off, k)
        a, b = int(edges[ei, 0]), int(edges[ei, 1])
        pa, pb = rest[a], rest[b]
        for j in range(1, k + 1):
            t = float(j) / float(k + 1)
            virt_info_list.append((a, b, int(ei), -1))
            virt_t_list.append(t)
            virt_pos_list.append(pa + (pb - pa) * t)

    if virt_info_list:
        virt_info = np.asarray(virt_info_list, dtype=np.int32)
        virt_t = np.asarray(virt_t_list, dtype=np.float32)
        all_q_pos = np.vstack((rest, np.asarray(virt_pos_list, dtype=np.float32)))
    else:
        virt_info = np.zeros((1, 4), dtype=np.int32)
        virt_t = np.zeros(1, dtype=np.float32)
        all_q_pos = rest

    query_order = spatial_order(all_q_pos)
    return slot_faces, slot_face_edges, face_adj4, edge_adj4, edge_virt_span, virt_info, virt_t, len(virt_info_list), query_order


@wp.func
def ms_eval_tri8(
    u0: int,
    u1: int,
    is_virt: bool,
    p: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand_slot: int,
    positions: wp.array[wp.vec3],
    slot_faces: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    use_box: bool,
    ids: vec8i,
    dists: vec8f,
):
    if dists[7] <= 0.0 or cand_slot < 0:
        return ids, dists
    if (
        cand_slot == ids[0]
        or cand_slot == ids[1]
        or cand_slot == ids[2]
        or cand_slot == ids[3]
        or cand_slot == ids[4]
        or cand_slot == ids[5]
        or cand_slot == ids[6]
        or cand_slot == ids[7]
    ):
        return ids, dists
    if use_box:
        if box_distance_squared(tri_lo[cand_slot], tri_hi[cand_slot], p, p) >= dists[7]:
            return ids, dists
    fv = slot_faces[cand_slot]
    a, b, c = fv[0], fv[1], fv[2]
    if not accepts(ring0, a) or u0 == a or u0 == b or u0 == c:
        return ids, dists
    if is_virt and (u1 == a or u1 == b or u1 == c):
        return ids, dists
    pa, pb, pc = positions[a], positions[b], positions[c]
    if not use_box:
        if box_distance_squared(wp.min(pa, wp.min(pb, pc)), wp.max(pa, wp.max(pb, pc)), p, p) >= dists[7]:
            return ids, dists
    d2 = triangle_distance_squared(p, pa, pb, pc)
    if d2 >= dists[7]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if not is_virt:
            if ring_contains(ring0, a) or ring_contains(ring0, b) or ring_contains(ring0, c):
                return ids, dists
        else:
            loc_cnt = (
                int(ring_contains(ring0, a) or ring_contains(ring1, a))
                + int(ring_contains(ring0, b) or ring_contains(ring1, b))
                + int(ring_contains(ring0, c) or ring_contains(ring1, c))
            )
            if loc_cnt >= 2:
                return ids, dists
    return insert_contact8(ids, dists, cand_slot, d2)


@wp.func
def ms_eval_edge8(
    edge_id: int,
    u0: int,
    u1: int,
    p: wp.vec3,
    q: wp.vec3,
    e_lo: wp.vec3,
    e_hi: wp.vec3,
    ring0: Ring,
    ring1: Ring,
    cand: int,
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    ids: vec8i,
    dists: vec8f,
    rev: wp.array2d[int],
    rev_col: int,
    scatter: bool,
):
    if cand < 0 or cand == edge_id:
        return ids, dists
    if cand < edge_id:
        if scatter:
            s_oe = edges[cand]
            sv0, sv1 = s_oe[0], s_oe[1]
            if u0 != sv0 and u0 != sv1 and u1 != sv0 and u1 != sv1:
                sa, sb = positions[sv0], positions[sv1]
                if box_distance_squared(e_lo, e_hi, wp.min(sa, sb), wp.max(sa, sb)) < dists[7]:
                    wp.atomic_max(rev, cand, rev_col, edge_id)
        return ids, dists
    if dists[7] <= 0.0:
        return ids, dists
    if (
        cand == ids[0]
        or cand == ids[1]
        or cand == ids[2]
        or cand == ids[3]
        or cand == ids[4]
        or cand == ids[5]
        or cand == ids[6]
        or cand == ids[7]
    ):
        return ids, dists
    oe = edges[cand]
    v0, v1 = oe[0], oe[1]
    if not accepts(ring0, v0) or u0 == v0 or u0 == v1 or u1 == v0 or u1 == v1:
        return ids, dists
    a, b = positions[v0], positions[v1]
    if box_distance_squared(e_lo, e_hi, wp.min(a, b), wp.max(a, b)) >= dists[7]:
        return ids, dists
    d2 = edge_distance_squared(p, q, a, b)
    if d2 >= dists[7]:
        return ids, dists
    if d2 >= CREASE_SQUARED:
        if (
            ring_contains(ring0, v0)
            or ring_contains(ring0, v1)
            or ring_contains(ring1, v0)
            or ring_contains(ring1, v1)
        ):
            return ids, dists
    return insert_contact8(ids, dists, cand, d2)


@wp.kernel
def ms_warp_query_vt_k8_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    prev_disc_pos: wp.array[wp.vec3],
    query_order: wp.array[int],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    meshlet_lo: wp.array[wp.vec3],
    meshlet_hi: wp.array[wp.vec3],
    super_lo: wp.array[wp.vec3],
    super_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[vec8i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
    face_count: int,
    meshlet_count: int,
    super_count: int,
):
    if state[2] == 0 and state[3] == 0:
        return
    tid = wp.tid()
    if tid == 0 and state[2] != 0:
        state[1] = 0
    lane = tid & 31
    q_idx = wp.min(tid, total_q - 1)
    active = tid < total_q
    rv = query_order[q_idx]
    is_virt = rv >= v_count
    u0 = rv
    u1 = rv
    if is_virt:
        vi = virt_info[rv - v_count]
        u0 = vi[0]
        u1 = vi[1]
    p = query_pos[rv]
    if active and not is_virt and state[2] != 0:
        prev_disc_pos[rv] = p
    ring0 = load_ring(rings, u0)
    ring1 = load_ring(rings, u1)

    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = vec8i(-1)
    dists = vec8f(radius_sq)

    if active:
        own = vt_prev[old_phase, rv]
        for k in range(8):
            s = ms_select8(own, k)
            if s < 0:
                break
            ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
        for k in range(2):
            s = ms_select8(ids, k)
            if s >= 0:
                fa = face_adj4[s]
                for j in range(3):
                    nf = ms_select4(fa, j)
                    if nf >= 0:
                        ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)

    t_px = wp.tile(p[0])
    t_py = wp.tile(p[1])
    t_pz = wp.tile(p[2])
    q_lo = wp.vec3(
        wp.tile_extract(wp.tile_min(t_px), 0),
        wp.tile_extract(wp.tile_min(t_py), 0),
        wp.tile_extract(wp.tile_min(t_pz), 0),
    )
    q_hi = wp.vec3(
        wp.tile_extract(wp.tile_max(t_px), 0),
        wp.tile_extract(wp.tile_max(t_py), 0),
        wp.tile_extract(wp.tile_max(t_pz), 0),
    )
    t_w = wp.tile(wp.where(active, dists[7], 0.0))
    sg_worst = wp.tile_extract(wp.tile_max(t_w), 0)

    for sb in range(super_count):
        if box_distance_squared(super_lo[sb], super_hi[sb], q_lo, q_hi) <= sg_worst:
            m_start = sb * 32
            m_end = wp.min(m_start + 32, meshlet_count)
            for m in range(m_start, m_end):
                if box_distance_squared(meshlet_lo[m], meshlet_hi[m], q_lo, q_hi) <= sg_worst:
                    if active and box_distance_squared(meshlet_lo[m], meshlet_hi[m], p, p) <= dists[7]:
                        f_start = m * 32
                        f_end = wp.min(f_start + 32, face_count)
                        for slot in range(f_start, f_end):
                            ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, slot, positions, slot_faces, tri_lo, tri_hi, True, ids, dists)
            t_w = wp.tile(wp.where(active, dists[7], 0.0))
            sg_worst = wp.tile_extract(wp.tile_max(t_w), 0)

    if active:
        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = (
            int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
        )
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select8(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.kernel
def ms_warp_reuse_vt_k8_kernel(
    positions: wp.array[wp.vec3],
    query_pos: wp.array[wp.vec3],
    virt_info: wp.array[wp.vec4i],
    rings: Rings,
    slot_faces: wp.array[wp.vec4i],
    face_adj4: wp.array[wp.vec4i],
    tri_lo: wp.array[wp.vec3],
    tri_hi: wp.array[wp.vec3],
    vt_prev: wp.array2d[vec8i],
    counts: wp.array[int],
    vt_query: wp.array[int],
    vt_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    total_q: int,
):
    if state[2] != 0 or state[3] != 0:
        return
    rv = wp.tid()
    lane = rv & 31
    active = rv < total_q
    is_virt = rv >= v_count
    new_phase = state[0] & 1
    old_phase = 1 - new_phase

    ids = vec8i(-1)
    dists = vec8f(radius_sq)

    if active:
        u0 = rv
        u1 = rv
        if is_virt:
            vi = virt_info[rv - v_count]
            u0 = vi[0]
            u1 = vi[1]
        p = query_pos[rv]
        ring0 = load_ring(rings, u0)
        ring1 = load_ring(rings, u1)

        own = vt_prev[old_phase, rv]
        for k in range(8):
            s = ms_select8(own, k)
            if s < 0:
                break
            ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, s, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        if not is_virt:
            for k in range(6):
                nb = ms_select8(ring0.direct, k)
                if nb < 0:
                    break
                ns = vt_prev[old_phase, nb][0]
                if ns >= 0:
                    ids, dists = ms_eval_tri8(u0, u1, False, p, ring0, ring1, ns, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
        else:
            for k in range(2):
                s0 = ms_select8(vt_prev[old_phase, u0], k)
                s1 = ms_select8(vt_prev[old_phase, u1], k)
                if s0 >= 0:
                    ids, dists = ms_eval_tri8(u0, u1, True, p, ring0, ring1, s0, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)
                if s1 >= 0:
                    ids, dists = ms_eval_tri8(u0, u1, True, p, ring0, ring1, s1, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        surv = wp.vec4i(ids[0], ids[1], ids[2], ids[3])
        for j in range(4):
            s = ms_select4(surv, j)
            if s >= 0:
                fa = face_adj4[s]
                for m in range(4):
                    nf = ms_select4(fa, m)
                    if nf < 0:
                        break
                    ids, dists = ms_eval_tri8(u0, u1, is_virt, p, ring0, ring1, nf, positions, slot_faces, tri_lo, tri_hi, False, ids, dists)

        vt_prev[new_phase, rv] = ids

    emit_cnt = int(0)
    if active and not is_virt:
        emit_cnt = (
            int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
        )
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=0)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        slot = ms_select8(ids, k)
        vt_query[start + k] = rv
        vt_target[start + k] = slot_faces[slot][3]


@wp.kernel
def ms_warp_ee_k8_kernel(
    positions: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    edge_virt_span: wp.array[wp.vec2i],
    rings: Rings,
    slot_face_edges: wp.array[wp.vec4i],
    edge_adj4: wp.array[wp.vec4i],
    vt_prev: wp.array2d[vec8i],
    ee_prev: wp.array2d[vec8i],
    ee_rev: wp.array2d[int],
    counts: wp.array[int],
    ee_query: wp.array[int],
    ee_target: wp.array[int],
    state: wp.array[int],
    radius_sq: float,
    v_count: int,
    edge_count: int,
    high_recall: bool,
    boxes: DiscoveryBoxes,
):
    edge_id = wp.tid()
    lane = edge_id & 31
    active = edge_id < edge_count
    step = state[0]
    is_disc = state[2] != 0
    new_phase = step & 1
    old_phase = 1 - new_phase

    ids = vec8i(-1)
    dists = vec8f(radius_sq)

    if active:
        edge = edges[edge_id]
        u0, u1 = edge[0], edge[1]
        p, q = positions[u0], positions[u1]
        e_lo, e_hi = wp.min(p, q), wp.max(p, q)
        ring0, ring1 = load_ring(rings, u0), load_ring(rings, u1)
        own = ee_prev[old_phase, edge_id]

        for k in range(8):
            cand = ms_select8(own, k)
            if cand < 0:
                break
            ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)

        for k in range(4):
            h = ee_rev[edge_id, old_phase * 4 + k]
            if h >= 0:
                ee_rev[edge_id, old_phase * 4 + k] = -1
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, h, positions, edges, ids, dists, ee_rev, 0, False)

        vt0_all = vt_prev[new_phase, u0]
        vt1_all = vt_prev[new_phase, u1]
        vt0 = wp.vec4i(vt0_all[0], vt0_all[1], vt0_all[2], vt0_all[3])
        vt1 = wp.vec4i(vt1_all[0], vt1_all[1], vt1_all[2], vt1_all[3])
        vspan = edge_virt_span[edge_id]
        v_base = v_count + vspan[0]
        v_cnt = vspan[1]
        f_lim = wp.where(is_disc or high_recall, 4, 2)
        total_q = 2 + v_cnt
        for qi in range(total_q):
            vts = vt0
            if qi == 1:
                vts = vt1
            elif qi >= 2:
                vs = vt_prev[new_phase, v_base + (qi - 2)]
                vts = wp.vec4i(vs[0], vs[1], vs[2], vs[3])
            for fj in range(f_lim):
                f_slot = ms_select4(vts, fj)
                if f_slot < 0:
                    continue
                if qi == 1 and (f_slot == vt0[0] or f_slot == vt0[1] or f_slot == vt0[2] or f_slot == vt0[3]):
                    continue
                fe = slot_face_edges[f_slot]
                do_scat = (is_disc or high_recall) and fj <= 1
                if fe[3] <= edge_id and not do_scat:
                    continue
                for k in range(3):
                    cand = ms_select4(fe, k)
                    ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, new_phase * 4 + ((edge_id + qi + fj + k + step) & 3), do_scat)

        adj_e = edge_adj4[edge_id]
        sec_slot = 1 + (step % 3)
        for k in range(4):
            ne = ms_select4(adj_e, k)
            if ne < 0:
                break
            n_own = ee_prev[old_phase, ne]
            if n_own[0] >= 0:
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, n_own[0], positions, edges, ids, dists, ee_rev, 0, False)
                sec = ms_select8(n_own, sec_slot)
                if sec < 0:
                    sec = n_own[1]
                if sec >= 0:
                    ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, sec, positions, edges, ids, dists, ee_rev, 0, False)

        p0 = ids[0]
        p1 = ms_select8(ids, sec_slot)
        if p1 < 0:
            p1 = ids[1]
        if p0 >= 0:
            w0 = edge_adj4[p0]
            for k in range(4):
                cand = ms_select4(w0, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)
        if p1 >= 0 and p1 != p0:
            w1 = edge_adj4[p1]
            for k in range(4):
                cand = ms_select4(w1, k)
                if cand < 0:
                    break
                ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1, cand, positions, edges, ids, dists, ee_rev, 0, False)

        # Spatial edge recovery also covers contacts with no endpoint VT seed.
        if high_recall and is_disc:
            cursor = int(0)
            while cursor < slot_face_edges.shape[0]:
                slot = edge_candidates(boxes, slot_face_edges, edge_id, e_lo, e_hi, dists[7], cursor)
                if slot < 0:
                    break
                fe = slot_face_edges[slot]
                for j in range(3):
                    candidate = ms_select4(fe, j)
                    if candidate > edge_id:
                        ids, dists = ms_eval_edge8(edge_id, u0, u1, p, q, e_lo, e_hi, ring0, ring1,
                            candidate, positions, edges, ids, dists, ee_rev, 0, False)
                cursor = slot + 1

        ee_prev[new_phase, edge_id] = ids

    emit_cnt = int(0)
    if active:
        emit_cnt = (
            int(ids[0] >= 0) + int(ids[1] >= 0) + int(ids[2] >= 0) + int(ids[3] >= 0)
            + int(ids[4] >= 0) + int(ids[5] >= 0) + int(ids[6] >= 0) + int(ids[7] >= 0)
        )
    sizes = wp.tile(emit_cnt)
    offsets = wp.tile_scan_inclusive(sizes)
    total = wp.tile_sum(sizes)
    base = wp.tile_atomic_add(counts, total, offset=1)
    start = wp.tile_extract(base, 0) + wp.tile_extract(offsets, lane) - emit_cnt
    for k in range(emit_cnt):
        ee_query[start + k] = edge_id
        ee_target[start + k] = ms_select8(ids, k)


class WarpMeshletCollisionDetector(CollisionMesh):
    """Pure-Warp meshlet-kNN proximity detector with 2-level broadphase and CFL reuse."""

    def __init__(self, rest_positions, faces, query_radius=0.0075, device="cuda", top_k=4, stride=6, *, high_recall=False, _shared=None):
        super().__init__(rest_positions, faces, query_radius, device, top_k=top_k, stride=stride, _shared=_shared)
        (
            slot_faces,
            slot_face_edges,
            face_adj4,
            edge_adj4,
            edge_virt_span,
            virt_info,
            virt_t,
            virt_count,
            query_order,
        ) = _build_meshlet_warp_topology(rest_positions, faces, self.edges, self.query_radius)

        self.high_recall = bool(high_recall)
        self.virt_count = virt_count
        self.total_q = self.vertex_count + virt_count
        self.meshlet_count = max(1, (self.face_count + 31) // 32)
        self.super_count = max(1, (self.meshlet_count + 31) // 32)

        self.slot_faces = wp.array(slot_faces, dtype=wp.vec4i, device=self.device)
        self.slot_face_edges = wp.array(slot_face_edges, dtype=wp.vec4i, device=self.device)
        self.face_adj4 = wp.array(face_adj4, dtype=wp.vec4i, device=self.device)
        self.edge_adj4 = wp.array(edge_adj4, dtype=wp.vec4i, device=self.device)
        self.edge_virt_span = wp.array(edge_virt_span, dtype=wp.vec2i, device=self.device)
        self.virt_info = wp.array(virt_info, dtype=wp.vec4i, device=self.device)
        self.virt_t = wp.array(virt_t, dtype=float, device=self.device)
        self.query_order = wp.array(query_order, dtype=int, device=self.device)

        self.query_pos = wp.zeros(self.total_q, dtype=wp.vec3, device=self.device)
        self.prev_disc_pos = wp.zeros(self.vertex_count, dtype=wp.vec3, device=self.device)
        self.tri_lo = wp.empty(self.face_count, dtype=wp.vec3, device=self.device)
        self.tri_hi = wp.empty(self.face_count, dtype=wp.vec3, device=self.device)
        self.meshlet_lo = wp.empty(self.meshlet_count, dtype=wp.vec3, device=self.device)
        self.meshlet_hi = wp.empty(self.meshlet_count, dtype=wp.vec3, device=self.device)
        self.super_lo = wp.empty(self.super_count, dtype=wp.vec3, device=self.device)
        self.super_hi = wp.empty(self.super_count, dtype=wp.vec3, device=self.device)

        self.boxes = DiscoveryBoxes()
        for name in ("tri_lo", "tri_hi", "meshlet_lo", "meshlet_hi", "super_lo", "super_hi"):
            setattr(self.boxes, name, getattr(self, name))
        prev_dtype = vec8i if self.top_k == 8 else wp.vec4i
        self.vt_prev = wp.full((2, self.total_q), -1, dtype=prev_dtype, device=self.device)
        self.ee_prev = wp.full((2, self.edge_count), -1, dtype=prev_dtype, device=self.device)
        self.ee_rev = wp.full((self.edge_count, 8), -1, dtype=int, device=self.device)
        # Step, age of last EE discovery, EE refresh flag, VT-only override.
        # A VT-only refresh must preserve the cumulative EE displacement.
        self._initial_state = np.array([-1, 0, 1, int(self.high_recall)], np.int32)
        self.state = wp.array(self._initial_state, dtype=int, device=self.device)
        self._query_vt_kernel = ms_warp_query_vt_k8_kernel if self.top_k == 8 else ms_warp_query_vt_kernel
        self._reuse_vt_kernel = ms_warp_reuse_vt_k8_kernel if self.top_k == 8 else ms_warp_reuse_vt_kernel
        self._ee_kernel = ms_warp_ee_k8_kernel if self.top_k == 8 else ms_warp_ee_kernel

    def reset(self):
        self.counts.zero_()
        self.vt_prev.fill_(-1)
        self.ee_prev.fill_(-1)
        self.ee_rev.fill_(-1)
        self.state.assign(self._initial_state)

    def encode(self, positions, query_radius=None):
        radius = self._validate_positions(positions, query_radius)
        radius_sq = radius * radius

        wp.launch(
            ms_warp_begin_step_kernel,
            1,
            [self.counts, self.state, self.stride, radius, self.last_radius],
            block_dim=1,
            device=self.device,
        )
        wp.launch(
            ms_warp_gather_cfl_kernel,
            self.total_q,
            [positions, self.virt_info, self.virt_t, self.query_pos, self.prev_disc_pos,
             self.state, radius_sq, self.vertex_count, self.total_q],
            block_dim=128,
            device=self.device,
        )
        wp.launch(
            ms_warp_build_tri_meshlet_boxes_kernel,
            self.meshlet_count * 32,
            [positions, self.slot_faces, self.tri_lo, self.tri_hi, self.meshlet_lo, self.meshlet_hi,
             self.state, self.face_count, self.meshlet_count],
            block_dim=32,
            device=self.device,
        )
        wp.launch(
            ms_warp_build_super_boxes_kernel,
            self.super_count * 32,
            [self.meshlet_lo, self.meshlet_hi, self.super_lo, self.super_hi,
             self.state, self.meshlet_count, self.super_count],
            block_dim=32,
            device=self.device,
        )
        q_threads = ((self.total_q + 31) // 32) * 32
        wp.launch(
            self._query_vt_kernel,
            q_threads,
            [positions, self.query_pos, self.prev_disc_pos, self.query_order, self.virt_info,
             self.rings, self.slot_faces, self.face_adj4, self.tri_lo, self.tri_hi,
             self.meshlet_lo, self.meshlet_hi, self.super_lo, self.super_hi,
             self.vt_prev, self.counts, self.vt_query, self.vt_target, self.state,
             radius_sq, self.vertex_count, self.total_q, self.face_count, self.meshlet_count, self.super_count],
            block_dim=32,
            device=self.device,
        )
        wp.launch(
            self._reuse_vt_kernel,
            q_threads,
            [positions, self.query_pos, self.virt_info, self.rings, self.slot_faces, self.face_adj4,
             self.tri_lo, self.tri_hi, self.vt_prev, self.counts, self.vt_query, self.vt_target,
             self.state, radius_sq, self.vertex_count, self.total_q],
            block_dim=32,
            device=self.device,
        )
        e_threads = ((self.edge_count + 31) // 32) * 32
        wp.launch(
            self._ee_kernel,
            e_threads,
            [positions, self.edge_vertices, self.edge_virt_span, self.rings, self.slot_face_edges,
             self.edge_adj4, self.vt_prev, self.ee_prev, self.ee_rev,
             self.counts, self.ee_query, self.ee_target, self.state,
             radius_sq, self.vertex_count, self.edge_count, self.high_recall, self.boxes],
            block_dim=32,
            device=self.device,
        )
        return self.counts
