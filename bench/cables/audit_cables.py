#!/usr/bin/env python3
"""
Exact Float64 3D Penetration Audit & Closed-Loop Parity Scorer for bench/cables/.

Performs:
  1. Exact float64 3D triangle-triangle intersection audit (self- & cross-cable)
     across all non-adjacent triangle pairs using an exact spatial-hash broadphase
     followed by vectorized float64 Moller-Trumbore edge-vs-triangle piercing tests.
  2. Exact float64 CAD obstacle audit for Scenario A (NIST Task Board #3):
     - Analytical 191 boxes & cylinders from nist_tb3_obstacles.json (+ board z < 0)
     - Optional exact triangle-triangle intersections against CAD OBJ meshes
       (tb3_fixtures.obj + tb3_board.obj) when --cad-dir is provided.
  3. Closed-loop trajectory & energy parity vs reference `bvh8 (exact, s=1)`:
     - Mean & final (f=1000) RMS vertex drift (mm), max vertex drift (mm)
     - Mean relative elastic energy difference (|E - E_ref| / E_ref %).
  4. Optional 3D diagnostic PNG rendering (pure numpy + PIL, zero matplotlib dependency).
"""

import argparse
import csv
import json
import os
import struct
import sys
from pathlib import Path
import numpy as np


def load_topo(path: str):
    with open(path, "rb") as f:
        magic, V, F, nc = struct.unpack("<4I", f.read(16))
        assert magic == 0x43425450, f"Bad topo magic: {hex(magic)}"
        tris = np.fromfile(f, dtype=np.uint32, count=F * 3).reshape(F, 3)
        cid = np.fromfile(f, dtype=np.uint32, count=V)
        ix = np.fromfile(f, dtype=np.uint32, count=V)
        iy = np.fromfile(f, dtype=np.uint32, count=V)
        thick = np.fromfile(f, dtype=np.float32, count=V)
        cables = []
        for _ in range(nc):
            voff, cnx, cny, flags = struct.unpack("<4I", f.read(16))
            length_m, width_m, t_flex = struct.unpack("<3f", f.read(12))
            cables.append({
                "vert_offset": voff, "nx": cnx, "ny": cny, "flags": flags,
                "length_m": length_m, "width_m": width_m, "t_flex": t_flex,
            })
    return {
        "V": V, "F": F, "nc": nc, "tris": tris,
        "cid": cid, "ix": ix, "iy": iy, "thick": thick, "cables": cables,
    }


def load_snaps(path: str):
    with open(path, "rb") as f:
        magic, V, nsnaps, _ = struct.unpack("<4I", f.read(16))
        assert magic == 0x4342534E, f"Bad snaps magic: {hex(magic)}"
        frames = np.fromfile(f, dtype=np.uint32, count=nsnaps)
        pos = np.fromfile(f, dtype=np.float32, count=nsnaps * V * 3).reshape(nsnaps, V, 3)
    return frames, pos


def load_obj_mesh(path: str):
    verts = []
    tris = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _segments_intersect_tris_f64(p0, p1, v0, v1, v2, eps=1e-9):
    """Exact float64 Moller-Trumbore segment [p0, p1] vs triangle (v0, v1, v2) strict interior test."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-18
    inv_a = np.zeros_like(a)
    inv_a[valid] = 1.0 / a[valid]
    s = p0 - v0
    u = inv_a * np.einsum("ij,ij->i", s, h)
    valid &= (u > eps) & (u < 1.0 - eps)
    q = np.cross(s, e1)
    v = inv_a * np.einsum("ij,ij->i", d, q)
    valid &= (v > eps) & (u + v < 1.0 - eps)
    t = inv_a * np.einsum("ij,ij->i", e2, q)
    valid &= (t > eps) & (t < 1.0 - eps)
    return valid


def exact_tri_tri_intersect_pairs_f64(pos_a, tris_a, pos_b, tris_b, pairs_a, pairs_b):
    """Given candidate pair index arrays (pairs_a, pairs_b), return boolean mask of exact float64 tri-tri intersections."""
    if len(pairs_a) == 0:
        return np.zeros(0, dtype=bool)
    A = pos_a[tris_a[pairs_a]]  # (N, 3, 3) float64
    B = pos_b[tris_b[pairs_b]]  # (N, 3, 3) float64

    # Fast exact AABB filter in float64
    a_min = A.min(axis=1)
    a_max = A.max(axis=1)
    b_min = B.min(axis=1)
    b_max = B.max(axis=1)
    ov = np.all((a_max >= b_min - 1e-12) & (b_max >= a_min - 1e-12), axis=1)
    hit = np.zeros(len(pairs_a), dtype=bool)
    idx = np.nonzero(ov)[0]
    if len(idx) == 0:
        return hit

    Aa = A[idx]
    Bb = B[idx]
    sub_hit = np.zeros(len(idx), dtype=bool)
    # Test all 3 edges of A against triangle B, and all 3 edges of B against triangle A
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        rem = ~sub_hit
        if not np.any(rem):
            break
        sub_hit[rem] |= _segments_intersect_tris_f64(
            Aa[rem, e0], Aa[rem, e1], Bb[rem, 0], Bb[rem, 1], Bb[rem, 2]
        )
        rem = ~sub_hit
        if not np.any(rem):
            break
        sub_hit[rem] |= _segments_intersect_tris_f64(
            Bb[rem, e0], Bb[rem, e1], Aa[rem, 0], Aa[rem, 1], Aa[rem, 2]
        )
    hit[idx] = sub_hit
    return hit


def audit_cable_self_and_cross_f64(pos_f32: np.ndarray, topo: dict):
    """Exact float64 self- and cross-cable tri-tri intersection audit (spatial hash broadphase + exact narrowphase)."""
    pos = np.asarray(pos_f32, dtype=np.float64)
    tris = topo["tris"].astype(np.int64)
    cid = topo["cid"]
    ix = topo["ix"]
    iy = topo["iy"]
    F = len(tris)

    tri_v = pos[tris]  # (F, 3, 3)
    t_min = tri_v.min(axis=1)
    t_max = tri_v.max(axis=1)
    tri_cid = cid[tris[:, 0]]
    tri_ix_min = ix[tris].min(axis=1).astype(np.int32)
    tri_ix_max = ix[tris].max(axis=1).astype(np.int32)
    tri_iy_min = iy[tris].min(axis=1).astype(np.int32)
    tri_iy_max = iy[tris].max(axis=1).astype(np.int32)

    # Cell size = max(0.008 m, 2 * median tri extent) for exact zero-miss broadphase
    ext = (t_max - t_min).max(axis=1)
    cell = max(0.008, float(np.percentile(ext, 95)) * 2.5)
    inv_cell = 1.0 / cell

    g0 = np.floor(t_min * inv_cell).astype(np.int32)
    g1 = np.floor(t_max * inv_cell).astype(np.int32)

    # Build exact spatial hash map
    cells = {}
    for fi in range(F):
        x0, y0, z0 = int(g0[fi, 0]), int(g0[fi, 1]), int(g0[fi, 2])
        x1, y1, z1 = int(g1[fi, 0]), int(g1[fi, 1]), int(g1[fi, 2])
        for gz in range(z0, z1 + 1):
            for gy in range(y0, y1 + 1):
                for gx in range(x0, x1 + 1):
                    key = (gx, gy, gz)
                    lst = cells.get(key)
                    if lst is None:
                        cells[key] = [fi]
                    else:
                        lst.append(fi)

    # Gather unique candidate pairs (ta < tb) with overlapping AABBs & non-adjacent topology
    cand_a_list = []
    cand_b_list = []
    seen = set()
    for lst in cells.values():
        n = len(lst)
        if n < 2:
            continue
        arr = np.asarray(lst, dtype=np.int32)
        # Vectorized AABB check within cell when n is moderate
        if n <= 256:
            mn = t_min[arr]
            mx = t_max[arr]
            ov = (
                (mx[:, None, 0] >= mn[None, :, 0] - 1e-12) & (mx[None, :, 0] >= mn[:, None, 0] - 1e-12) &
                (mx[:, None, 1] >= mn[None, :, 1] - 1e-12) & (mx[None, :, 1] >= mn[:, None, 1] - 1e-12) &
                (mx[:, None, 2] >= mn[None, :, 2] - 1e-12) & (mx[None, :, 2] >= mn[:, None, 2] - 1e-12)
            )
            ii, jj = np.nonzero(np.triu(ov, k=1))
            for k in range(len(ii)):
                ta = int(arr[ii[k]])
                tb = int(arr[jj[k]])
                if ta > tb:
                    ta, tb = tb, ta
                pk = (ta << 24) | tb
                if pk in seen:
                    continue
                seen.add(pk)
                if tri_cid[ta] == tri_cid[tb]:
                    # Skip topologically adjacent / 1-ring cells on same cable
                    if (tri_ix_min[tb] <= tri_ix_max[ta] + 1 and tri_ix_min[ta] <= tri_ix_max[tb] + 1 and
                        tri_iy_min[tb] <= tri_iy_max[ta] + 1 and tri_iy_min[ta] <= tri_iy_max[tb] + 1):
                        continue
                cand_a_list.append(ta)
                cand_b_list.append(tb)
        else:
            # Sweep-and-prune along X for dense cells
            order = np.argsort(t_min[arr, 0])
            sarr = arr[order]
            smn = t_min[sarr]
            smx = t_max[sarr]
            for i in range(n):
                ta0 = int(sarr[i])
                mx0 = smx[i, 0] + 1e-12
                for j in range(i + 1, n):
                    if smn[j, 0] > mx0:
                        break
                    if (smx[i, 1] < smn[j, 1] - 1e-12 or smx[j, 1] < smn[i, 1] - 1e-12 or
                        smx[i, 2] < smn[j, 2] - 1e-12 or smx[j, 2] < smn[i, 2] - 1e-12):
                        continue
                    tb0 = int(sarr[j])
                    ta, tb = (ta0, tb0) if ta0 < tb0 else (tb0, ta0)
                    pk = (ta << 24) | tb
                    if pk in seen:
                        continue
                    seen.add(pk)
                    if tri_cid[ta] == tri_cid[tb]:
                        if (tri_ix_min[tb] <= tri_ix_max[ta] + 1 and tri_ix_min[ta] <= tri_ix_max[tb] + 1 and
                            tri_iy_min[tb] <= tri_iy_max[ta] + 1 and tri_iy_min[ta] <= tri_iy_max[tb] + 1):
                            continue
                    cand_a_list.append(ta)
                    cand_b_list.append(tb)

    if not cand_a_list:
        return 0, 0, 0

    pa = np.asarray(cand_a_list, dtype=np.int64)
    pb = np.asarray(cand_b_list, dtype=np.int64)
    hits = exact_tri_tri_intersect_pairs_f64(pos, tris, pos, tris, pa, pb)
    hit_idx = np.nonzero(hits)[0]
    if len(hit_idx) == 0:
        return 0, 0, 0
    same = tri_cid[pa[hit_idx]] == tri_cid[pb[hit_idx]]
    n_self = int(np.sum(same))
    n_cross = int(np.sum(~same))
    return n_self + n_cross, n_self, n_cross


def load_analytical_obstacles(obs_json_path: str):
    with open(obs_json_path, "r") as f:
        d = json.load(f)
    boxes = []
    cyls = []
    for b in d.get("boxes", []) + d.get("obstacles", []):
        if "radius" in b or "r" in b or str(b.get("type", "")).lower().startswith("cyl"):
            cx = float(b.get("cx", b.get("x", 0.0)))
            cy = float(b.get("cy", b.get("y", 0.0)))
            z0 = float(b.get("z0", 0.0))
            z1 = float(b.get("z1", 0.025))
            r = float(b.get("radius", b.get("r", 0.005)))
            cyls.append((cx, cy, z0, z1, r))
        elif "x0" in b and "x1" in b:
            x0, x1 = sorted((float(b["x0"]), float(b["x1"])))
            y0, y1 = sorted((float(b["y0"]), float(b["y1"])))
            z0, z1 = sorted((float(b["z0"]), float(b["z1"])))
            if z1 <= 0.00015:
                continue
            boxes.append((x0, y0, z0, x1, y1, z1))
    for c in d.get("cylinders", []):
        cx = float(c.get("cx", c.get("x", 0.0)))
        cy = float(c.get("cy", c.get("y", 0.0)))
        z0 = float(c.get("z0", 0.0))
        z1 = float(c.get("z1", 0.025))
        r = float(c.get("radius", c.get("r", 0.005)))
        cyls.append((cx, cy, z0, z1, r))
    return boxes, cyls


def audit_analytical_obstacles_f64(pos_f32: np.ndarray, topo: dict, boxes, cyls, tol_m=1e-4):
    """Exact float64 check of cable vertices & triangle centroids against analytical boxes, cylinders & board z<0."""
    pos = np.asarray(pos_f32, dtype=np.float64)
    tris = topo["tris"].astype(np.int64)
    centroids = pos[tris].mean(axis=1)
    pts = np.vstack([pos, centroids])
    # Board z < 0 check (with small numerical tol)
    violations = int(np.sum(pts[:, 2] < -tol_m))
    for (x0, y0, z0, x1, y1, z1) in boxes:
        inside = (
            (pts[:, 0] > x0 + tol_m) & (pts[:, 0] < x1 - tol_m) &
            (pts[:, 1] > y0 + tol_m) & (pts[:, 1] < y1 - tol_m) &
            (pts[:, 2] > z0 + tol_m) & (pts[:, 2] < z1 - tol_m)
        )
        violations += int(np.sum(inside))
    for (cx, cy, z0, z1, r) in cyls:
        if r <= tol_m:
            continue
        r2 = (r - tol_m) ** 2
        inside = (
            (pts[:, 2] > z0 + tol_m) & (pts[:, 2] < z1 - tol_m) &
            (((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) < r2)
        )
        violations += int(np.sum(inside))
    return violations


class CadMeshAuditor:
    """Exact float64 spatial-hash tri-tri auditor against static CAD OBJ meshes (fixtures + board)."""

    def __init__(self, obj_paths, cell=0.012):
        all_v = []
        all_t = []
        v_off = 0
        for p in obj_paths:
            if not os.path.exists(p):
                continue
            v, t = load_obj_mesh(p)
            all_v.append(v)
            all_t.append(t + v_off)
            v_off += len(v)
        self.pos = np.vstack(all_v) if all_v else np.zeros((0, 3), dtype=np.float64)
        self.tris = np.vstack(all_t) if all_t else np.zeros((0, 3), dtype=np.int64)
        self.cell = cell
        self.inv_cell = 1.0 / cell
        self.cells = {}
        if len(self.tris) > 0:
            tv = self.pos[self.tris]
            self.t_min = tv.min(axis=1)
            self.t_max = tv.max(axis=1)
            g0 = np.floor(self.t_min * self.inv_cell).astype(np.int32)
            g1 = np.floor(self.t_max * self.inv_cell).astype(np.int32)
            for fi in range(len(self.tris)):
                for gz in range(int(g0[fi, 2]), int(g1[fi, 2]) + 1):
                    for gy in range(int(g0[fi, 1]), int(g1[fi, 1]) + 1):
                        for gx in range(int(g0[fi, 0]), int(g1[fi, 0]) + 1):
                            key = (gx, gy, gz)
                            lst = self.cells.get(key)
                            if lst is None:
                                self.cells[key] = [fi]
                            else:
                                lst.append(fi)
            for k in list(self.cells.keys()):
                self.cells[k] = np.asarray(self.cells[k], dtype=np.int64)

    def count_intersections(self, cable_pos_f32: np.ndarray, cable_tris: np.ndarray) -> int:
        if len(self.tris) == 0:
            return 0
        cpos = np.asarray(cable_pos_f32, dtype=np.float64)
        ctris = cable_tris.astype(np.int64)
        tv = cpos[ctris]
        c_min = tv.min(axis=1)
        c_max = tv.max(axis=1)
        g0 = np.floor(c_min * self.inv_cell).astype(np.int32)
        g1 = np.floor(c_max * self.inv_cell).astype(np.int32)

        pa_list = []
        pb_list = []
        seen = set()
        for ci in range(len(ctris)):
            mn = c_min[ci]
            mx = c_max[ci]
            for gz in range(int(g0[ci, 2]), int(g1[ci, 2]) + 1):
                for gy in range(int(g0[ci, 1]), int(g1[ci, 1]) + 1):
                    for gx in range(int(g0[ci, 0]), int(g1[ci, 0]) + 1):
                        arr = self.cells.get((gx, gy, gz))
                        if arr is None:
                            continue
                        ov = (
                            (self.t_max[arr, 0] >= mn[0] - 1e-12) & (mx[0] >= self.t_min[arr, 0] - 1e-12) &
                            (self.t_max[arr, 1] >= mn[1] - 1e-12) & (mx[1] >= self.t_min[arr, 1] - 1e-12) &
                            (self.t_max[arr, 2] >= mn[2] - 1e-12) & (mx[2] >= self.t_min[arr, 2] - 1e-12)
                        )
                        hits_arr = arr[ov]
                        for bi in hits_arr:
                            bi_i = int(bi)
                            pk = (ci << 24) | bi_i
                            if pk not in seen:
                                seen.add(pk)
                                pa_list.append(ci)
                                pb_list.append(bi_i)
        if not pa_list:
            return 0
        pa = np.asarray(pa_list, dtype=np.int64)
        pb = np.asarray(pb_list, dtype=np.int64)
        hits = exact_tri_tri_intersect_pairs_f64(cpos, ctris, self.pos, self.tris, pa, pb)
        return int(np.sum(hits))


def render_diagnostic_png(snaps_path: str, topo_path: str, out_png: str):
    """Render a crisp 2x2 3D perspective diagnostic PNG of Scenario B checkpoints using PIL + numpy."""
    from PIL import Image, ImageDraw

    topo = load_topo(topo_path)
    frames, pos = load_snaps(snaps_path)
    cid = topo["cid"]
    tris = topo["tris"]

    # Pick 4 representative snapshots (e.g. f=0, 250/300, 500, 1000)
    if len(frames) >= 11:
        pick = [0, 3, 5, len(frames) - 1]
    elif len(frames) >= 4:
        pick = [0, 1, 2, len(frames) - 1]
    else:
        pick = list(range(len(frames)))

    pw, ph = 640, 480
    img = Image.new("RGB", (pw * 2, ph * 2), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    colors = [
        np.array([37, 99, 235], dtype=np.float64),   # cable 0 lower X: royal blue
        np.array([13, 148, 136], dtype=np.float64),  # cable 1 lower X: teal
        np.array([220, 38, 38], dtype=np.float64),   # cable 2 upper Y: crimson
        np.array([234, 88, 12], dtype=np.float64),   # cable 3 upper Y: orange
    ]

    # Fixed 3/4 isometric-like camera scaled to scene extent
    center_z = float(pos[0, :, 2].mean())
    span = float(max(pos[0, :, 0].max() - pos[0, :, 0].min(), pos[0, :, 1].max() - pos[0, :, 1].min()))
    eye = np.array([span * 0.80, -span * 0.92, center_z + span * 0.58], dtype=np.float64)
    target = np.array([0.0, 0.0, center_z - span * 0.04], dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    light = np.array([0.4, -0.3, 0.86], dtype=np.float64)
    light /= np.linalg.norm(light)

    for idx_panel, si in enumerate(pick[:4]):
        px0 = (idx_panel % 2) * pw
        py0 = (idx_panel // 2) * ph
        fr = int(frames[si])
        p = pos[si].astype(np.float64)
        tot_p, self_p, cross_p = audit_cable_self_and_cross_f64(pos[si], topo)

        # Draw panel frame
        draw.rectangle([px0 + 4, py0 + 4, px0 + pw - 5, py0 + ph - 5], outline=(203, 213, 225), width=2)

        # Subsample quads for fast crisp painter's algorithm rendering
        # Each ribbon is nx x ny; plot every 2nd triangle or full tris sorted by depth
        tv = p[tris]  # (F, 3, 3)
        cent = tv.mean(axis=1)
        rel = cent - eye
        depth = rel @ fwd
        # Project all vertices once
        vrel = p - eye
        vx = vrel @ right
        vy = vrel @ up
        vz = np.maximum(vrel @ fwd, 0.01)
        f_scale = 820.0
        sx = px0 + pw * 0.5 + (vx / vz) * f_scale
        sy = py0 + ph * 0.54 - (vy / vz) * f_scale

        # Face normals for Lambert shading
        nrm = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(nl, 1e-12)
        shade = 0.38 + 0.62 * np.abs(nrm @ light)

        order = np.argsort(-depth)
        tri_cid = cid[tris[:, 0]]
        for ti in order:
            t0, t1, t2 = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
            c = colors[int(tri_cid[ti]) % len(colors)] * shade[ti]
            col = (int(min(255, c[0])), int(min(255, c[1])), int(min(255, c[2])))
            draw.polygon([(sx[t0], sy[t0]), (sx[t1], sy[t1]), (sx[t2], sy[t2])], fill=col)

        title = f"Frame {fr} | tri-tri pen: {tot_p} (self={self_p}, cross={cross_p}) | z=[{p[:,2].min()*1e3:.1f},{p[:,2].max()*1e3:.1f}]mm"
        draw.rectangle([px0 + 8, py0 + 8, px0 + pw - 9, py0 + 32], fill=(15, 23, 42))
        draw.text((px0 + 16, py0 + 14), title, fill=(248, 250, 252))

    img.save(out_png)
    print(f"[audit] Rendered 3D diagnostic PNG -> {out_png}")


def load_trace_energy(trace_csv: str):
    energies = []
    det_ms = []
    frame_ms = []
    emit_vt = []
    emit_ee = []
    act_vt = []
    act_ee = []
    mean_str = []
    max_str = []
    s_vt_struct = 0
    s_vt_total = 0
    s_ee_struct = 0
    s_ee_total = 0
    s_samples = 0
    nans = 0
    with open(trace_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            energies.append(float(row["elastic_energy_j"]))
            det_ms.append(float(row["step_det_ms"]))
            frame_ms.append(float(row["frame_ms"]))
            emit_vt.append(float(row.get("emitted_vt_pairs", 0.0)))
            emit_ee.append(float(row.get("emitted_ee_pairs", 0.0)))
            act_vt.append(float(row["active_vt_contacts"]))
            act_ee.append(float(row["active_ee_contacts"]))
            mean_str.append(float(row["mean_stretch_pct"]))
            max_str.append(float(row["max_stretch_pct"]))
            nans += int(row["has_nan"])
            svt = int(row.get("sampled_vt_total", -1))
            if svt >= 0:
                s_vt_struct += int(row["sampled_vt_struct"])
                s_vt_total += svt
                s_ee_struct += int(row["sampled_ee_struct"])
                s_ee_total += int(row["sampled_ee_total"])
                s_samples += 1
    tot_sampled = s_vt_total + s_ee_total
    struct_pct = (100.0 * (s_vt_struct + s_ee_struct) / tot_sampled) if tot_sampled > 0 else 0.0
    vt_struct_pct = (100.0 * s_vt_struct / s_vt_total) if s_vt_total > 0 else 0.0
    ee_struct_pct = (100.0 * s_ee_struct / s_ee_total) if s_ee_total > 0 else 0.0
    nonstruct_pairs = ((tot_sampled - (s_vt_struct + s_ee_struct)) / s_samples) if s_samples > 0 else 0.0
    return {
        "energy": np.asarray(energies, dtype=np.float64),
        "det_ms": np.asarray(det_ms, dtype=np.float64),
        "frame_ms": np.asarray(frame_ms, dtype=np.float64),
        "emit_vt": np.asarray(emit_vt, dtype=np.float64),
        "emit_ee": np.asarray(emit_ee, dtype=np.float64),
        "act_vt": np.asarray(act_vt, dtype=np.float64),
        "act_ee": np.asarray(act_ee, dtype=np.float64),
        "mean_str": np.asarray(mean_str, dtype=np.float64),
        "max_str": np.asarray(max_str, dtype=np.float64),
        "struct_pct": struct_pct,
        "vt_struct_pct": vt_struct_pct,
        "ee_struct_pct": ee_struct_pct,
        "nonstruct_pairs": nonstruct_pairs,
        "nans": nans,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="/tmp/fcd_cables_traces")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--backends", nargs="+", default=[
        "bvh8_exact", "bvh8_amort", "st_knn_hash", "st_knn_fast",
        "meshlet_high", "meshlet_fast", "grid_hash"
    ])
    ap.add_argument("--obs-json", default="")
    ap.add_argument("--cad-dir", default="")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--plot-png", default="")
    ap.add_argument("--plot-backend", default="bvh8_exact")
    ap.add_argument("--assert-clean", action="store_true",
                    help="Exit non-zero if any audited backend has >0 penetrations or NaNs.")
    args = ap.parse_args()

    topo_path = os.path.join(args.trace_dir, f"{args.scenario}_topo.bin")
    topo = load_topo(topo_path)

    if args.plot_png:
        snaps_path = os.path.join(args.trace_dir, f"{args.scenario}_{args.plot_backend}_snaps.bin")
        render_diagnostic_png(snaps_path, topo_path, args.plot_png)
        if not args.out_csv:
            return

    boxes, cyls = ([], [])
    if args.obs_json and os.path.exists(args.obs_json):
        boxes, cyls = load_analytical_obstacles(args.obs_json)

    cad_auditor = None
    if args.cad_dir:
        obj_paths = [
            os.path.join(args.cad_dir, "tb3_fixtures.obj"),
            os.path.join(args.cad_dir, "tb3_board.obj"),
        ]
        if any(os.path.exists(p) for p in obj_paths):
            cad_auditor = CadMeshAuditor(obj_paths)
            print(f"[audit] Loaded CAD OBJ meshes: {len(cad_auditor.tris)} triangles from {args.cad_dir}", file=sys.stderr)

    # Reference bvh8_exact snapshots & energy
    ref_snaps_path = os.path.join(args.trace_dir, f"{args.scenario}_bvh8_exact_snaps.bin")
    ref_trace_path = os.path.join(args.trace_dir, f"{args.scenario}_bvh8_exact_trace.csv")
    ref_frames, ref_pos = load_snaps(ref_snaps_path)
    ref_tr = load_trace_energy(ref_trace_path)

    labels = {
        "bvh8_exact":   "bvh8 (exact, s=1)",
        "bvh8_amort":   "bvh8 (amort, s=2)",
        "st_knn_hash":  "st-knn (hash, s=2)",
        "st_knn_fast":  "st-knn (fast, s=6)",
        "meshlet_high": "meshlet-knn (s=6, high)",
        "meshlet_fast": "meshlet-knn (s=6)",
        "grid_hash":    "grid-hash (exact)",
    }

    rows = []
    for bid in args.backends:
        spath = os.path.join(args.trace_dir, f"{args.scenario}_{bid}_snaps.bin")
        tpath = os.path.join(args.trace_dir, f"{args.scenario}_{bid}_trace.csv")
        if not os.path.exists(spath) or not os.path.exists(tpath):
            print(f"[audit] Skipping missing backend {bid}", file=sys.stderr)
            continue

        sframes, spos = load_snaps(spath)
        tr = load_trace_energy(tpath)
        assert np.array_equal(sframes, ref_frames), f"Snapshot frames mismatch for {bid}"

        tot_tri_pen = 0
        tot_self_pen = 0
        tot_cross_pen = 0
        max_tri_pen = 0
        tot_obs_pen = 0
        tot_cad_pen = 0

        rms_drifts = []
        max_drift_mm = 0.0
        for si in range(len(sframes)):
            tp, sp, cp = audit_cable_self_and_cross_f64(spos[si], topo)
            tot_tri_pen += tp
            tot_self_pen += sp
            tot_cross_pen += cp
            if tp > max_tri_pen:
                max_tri_pen = tp
            if boxes or cyls:
                tot_obs_pen += audit_analytical_obstacles_f64(spos[si], topo, boxes, cyls)
            if cad_auditor is not None:
                tot_cad_pen += cad_auditor.count_intersections(spos[si], topo["tris"])

            if si > 0:
                diff = spos[si].astype(np.float64) - ref_pos[si].astype(np.float64)
                d_norm = np.linalg.norm(diff, axis=1) * 1000.0
                rms_drifts.append(float(np.sqrt(np.mean(d_norm ** 2))))
                md = float(d_norm.max())
                if md > max_drift_mm:
                    max_drift_mm = md

        mean_rms_mm = float(np.mean(rms_drifts)) if rms_drifts else 0.0
        final_rms_mm = rms_drifts[-1] if rms_drifts else 0.0

        n_e = min(len(tr["energy"]), len(ref_tr["energy"]))
        rel_e = np.abs(tr["energy"][:n_e] - ref_tr["energy"][:n_e]) / np.maximum(np.abs(ref_tr["energy"][:n_e]), 1e-12) * 100.0
        mean_rel_e_pct = float(np.mean(rel_e))

        # Timing averages excluding warmup frames 1..4 if >= 30 frames
        sl = slice(4, None) if len(tr["det_ms"]) >= 30 else slice(None)
        avg_act_vt = float(np.mean(tr["act_vt"][sl]))
        avg_act_ee = float(np.mean(tr["act_ee"][sl]))
        row = {
            "scenario": args.scenario,
            "verts": topo["V"],
            "tris": topo["F"],
            "backend_id": bid,
            "backend_label": labels.get(bid, bid),
            "frames": len(tr["det_ms"]),
            "step_det_ms": float(np.mean(tr["det_ms"][sl])),
            "frame_ms": float(np.mean(tr["frame_ms"][sl])),
            "fps": 1000.0 / float(np.mean(tr["frame_ms"][sl])),
            "avg_emitted_vt": float(np.mean(tr["emit_vt"][sl])),
            "avg_emitted_ee": float(np.mean(tr["emit_ee"][sl])),
            "struct_pct": tr["struct_pct"],
            "vt_struct_pct": tr["vt_struct_pct"],
            "ee_struct_pct": tr["ee_struct_pct"],
            "nonstruct_pairs": tr["nonstruct_pairs"],
            "avg_active_vt": avg_act_vt,
            "avg_active_ee": avg_act_ee,
            "real_contacts": avg_act_vt + avg_act_ee,
            "tri_tri_pen_total": tot_tri_pen,
            "tri_tri_self_total": tot_self_pen,
            "tri_tri_cross_total": tot_cross_pen,
            "tri_tri_pen_max_ckpt": max_tri_pen,
            "obs_json_pen_total": tot_obs_pen,
            "cad_obj_pen_total": tot_cad_pen,
            "mean_rms_drift_mm": mean_rms_mm,
            "final_rms_drift_mm": final_rms_mm,
            "max_drift_mm": max_drift_mm,
            "mean_rel_energy_diff_pct": mean_rel_e_pct,
            "mean_stretch_pct": float(np.mean(tr["mean_str"])),
            "max_stretch_pct": float(np.max(tr["max_str"])),
            "has_nan": int(tr["nans"] > 0),
        }
        rows.append(row)
        print(
            f"AUDIT | {args.scenario:<22} | {row['backend_label']:<24} | "
            f"det={row['step_det_ms']:.4f}ms | fps={row['fps']:5.1f} | "
            f"struct={row['struct_pct']:5.1f}% real={row['real_contacts']:7.1f} "
            f"(VT={avg_act_vt:6.1f} EE={avg_act_ee:6.1f}) | "
            f"tri_pen={tot_tri_pen} (s={tot_self_pen},x={tot_cross_pen}) obs={tot_obs_pen} cad={tot_cad_pen} | "
            f"rms={mean_rms_mm:.4f}/{final_rms_mm:.4f}mm max={max_drift_mm:.3f}mm | "
            f"dE={mean_rel_e_pct:.4f}% | str={row['mean_stretch_pct']:.3f}%/{row['max_stretch_pct']:.2f}%"
        )

    if args.out_csv and rows:
        write_header = not os.path.exists(args.out_csv) or os.path.getsize(args.out_csv) == 0
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)

    if args.assert_clean:
        bad = [
            r for r in rows
            if r["tri_tri_pen_total"] > 0 or r["obs_json_pen_total"] > 0 or r["cad_obj_pen_total"] > 0 or r["has_nan"] > 0
        ]
        if bad:
            for r in bad:
                print(
                    f"FAIL | {r['scenario']} | {r['backend_label']} | "
                    f"tri_pen={r['tri_tri_pen_total']} obs={r['obs_json_pen_total']} "
                    f"cad={r['cad_obj_pen_total']} nan={r['has_nan']}",
                    file=sys.stderr,
                )
            sys.exit(1)


if __name__ == "__main__":
    main()
