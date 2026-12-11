#!/usr/bin/env python3
"""Prepare a scratch FastCollision SwiftPM tree for the STNC-Hash (st-knn) unified ablation
and Metal execution-model / 5-stage GPU counter benchmark (Paper RFC #114 §2).

Applied only to a temporary checkout under $TMPDIR by run_ablation_metal.sh; the repository's
production Sources/ and fcd-bench paths remain completely untouched.
"""

import re
import sys
from pathlib import Path


def replace_exact(src: str, old: str, new: str, label: str = "") -> str:
    cnt = src.count(old)
    assert cnt == 1, f"[{label}] Expected 1 match, found {cnt} for:\n{old[:240]}"
    return src.replace(old, new)


def make_operator_ablation_metal(base_src: str) -> str:
    s = base_src
    header_defs = """#ifndef FCD_ST_TOP_K
#define FCD_ST_TOP_K 4
#endif

// Compile-time operator ablation switches (all default to full production STNC-Hash).
#ifndef FCD_ABL_TEMPORAL
#define FCD_ABL_TEMPORAL 1
#endif
#ifndef FCD_ABL_MEMORYLESS
#define FCD_ABL_MEMORYLESS 0
#endif
#ifndef FCD_ABL_REVERSE
#define FCD_ABL_REVERSE 1
#endif
#ifndef FCD_ABL_GRAPH_JFA
#define FCD_ABL_GRAPH_JFA 1
#endif
#ifndef FCD_ABL_VT_TO_EE
#define FCD_ABL_VT_TO_EE 1
#endif
#ifndef FCD_ABL_VT_EXP
#define FCD_ABL_VT_EXP 4
#endif
#ifndef FCD_ABL_EE_WINGS
#define FCD_ABL_EE_WINGS 3
#endif
#ifndef FCD_ABL_RESERVOIR
#define FCD_ABL_RESERVOIR 1
#endif
#ifndef FCD_ABL_WIDE_FACE
#define FCD_ABL_WIDE_FACE 1
#endif"""
    s = replace_exact(s, "#ifndef FCD_ST_TOP_K\n#define FCD_ST_TOP_K 4\n#endif", header_defs, "header_defs")

    # 1) Reservoir overflow replacement in fileFaceInBucket
    s = replace_exact(
        s,
        "    } else if (!extra) {\n        uint r = fcd_st_reservoir_slot(f, detectCount, slot);",
        "    } else if (FCD_ABL_RESERVOIR != 0 && !extra) {\n        uint r = fcd_st_reservoir_slot(f, detectCount, slot);",
        "reservoir",
    )

    # 2) Surface-column wide-face filing in st_pack_insert_hash
    s = replace_exact(
        s,
        "            if (max(span.x, max(span.y, span.z)) > WIDE_FACE_SPAN) {",
        "            if (FCD_ABL_WIDE_FACE != 0 && max(span.x, max(span.y, span.z)) > WIDE_FACE_SPAN) {",
        "wide_face",
    )

    # 3) st_prop_vt: temporal, reverse, Graph-JFA, VT frontier, reverse scatter
    old_vt_head = """#if FCD_ST_TOP_K == 8
        uint4 own = ((device const uint4*)vtCandIn)[v * 2u];
        uint4 ownHi = ((device const uint4*)vtCandIn)[v * 2u + 1u];
#else
        uint4 own = ((device const uint4*)vtCandIn)[v];
#endif
        uint4 rev = ((device uint4*)vtRevIn)[v];
        bool hasRev = any(rev != uint4(INVALID_ID));
        if (hasRev) {
            ((device uint4*)vtRevIn)[v] = uint4(INVALID_ID);
        }
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv != INVALID_ID && vtCandIn[nv * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }"""
    new_vt_head = """#if FCD_ST_TOP_K == 8
        uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)vtCandIn)[v * 2u] : uint4(INVALID_ID);
        uint4 ownHi = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)vtCandIn)[v * 2u + 1u] : uint4(INVALID_ID);
#else
        uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)vtCandIn)[v] : uint4(INVALID_ID);
#endif
        uint4 rev = ((device uint4*)vtRevIn)[v];
        bool rawHasRev = any(rev != uint4(INVALID_ID));
        if (rawHasRev) {
            ((device uint4*)vtRevIn)[v] = uint4(INVALID_ID);
        }
        bool hasRev = (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) && rawHasRev;
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        if (FCD_ABL_GRAPH_JFA != 0 && FCD_ABL_MEMORYLESS == 0 && !kAlwaysHash && effDoHash == 0u && !hasSeed) {
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv != INVALID_ID && vtCandIn[nv * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }"""
    s = replace_exact(s, old_vt_head, new_vt_head, "vt_head")

    s = replace_exact(
        s,
        "            uint jfaCount = kFastMode ? 4u : 6u;",
        "            uint jfaCount = (FCD_ABL_GRAPH_JFA != 0 && FCD_ABL_MEMORYLESS == 0) ? (kFastMode ? 4u : 6u) : 0u;",
        "vt_jfa",
    )

    s = replace_exact(
        s,
        "            if (kFastMode) expansions = min(expansions, 3u);",
        "            if (kFastMode) expansions = min(expansions, 3u);\n            expansions = min(expansions, uint(FCD_ABL_VT_EXP));",
        "vt_exp",
    )

    s = replace_exact(
        s,
        "                uint2 vf = ((device const uint2*)vertFace2)[v];\n                uint myF0 = vf.x;\n                if (myF0 != INVALID_ID) {",
        "                uint2 vf = ((device const uint2*)vertFace2)[v];\n                uint myF0 = vf.x;\n                if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0 && myF0 != INVALID_ID) {",
        "vt_rev_out",
    )

    # 4) st_prop_ee: temporal, reverse, Graph-JFA, VT-to-EE, EE Wing Frontier (0..4)
    old_ee_head = """#if FCD_ST_TOP_K == 8
            uint4 vt0 = ((device const uint4*)vtCandOut)[u0 * 2u];
            uint4 vt1 = ((device const uint4*)vtCandOut)[u1 * 2u];
            uint4 own = ((device const uint4*)eeCandIn)[e * 2u];
            uint4 ownHi = ((device const uint4*)eeCandIn)[e * 2u + 1u];
#else
            uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
            uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
            uint4 own = ((device const uint4*)eeCandIn)[e];
#endif
            uint4 revE = ((device uint4*)eeRevIn)[e];
            bool hasRevE = any(revE != uint4(INVALID_ID));
            if (hasRevE) {
                ((device uint4*)eeRevIn)[e] = uint4(INVALID_ID);
            }
            bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE;
            if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
                for (uint k = 0u; k < 6u; k++) {"""
    new_ee_head = """#if FCD_ST_TOP_K == 8
            uint4 vt0 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u0 * 2u] : uint4(INVALID_ID);
            uint4 vt1 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u1 * 2u] : uint4(INVALID_ID);
            uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e * 2u] : uint4(INVALID_ID);
            uint4 ownHi = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e * 2u + 1u] : uint4(INVALID_ID);
#else
            uint4 vt0 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u0] : uint4(INVALID_ID);
            uint4 vt1 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u1] : uint4(INVALID_ID);
            uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e] : uint4(INVALID_ID);
#endif
            uint4 revE = ((device uint4*)eeRevIn)[e];
            bool rawHasRevE = any(revE != uint4(INVALID_ID));
            if (rawHasRevE) {
                ((device uint4*)eeRevIn)[e] = uint4(INVALID_ID);
            }
            bool hasRevE = (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) && rawHasRevE;
            bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE;
            if (FCD_ABL_GRAPH_JFA != 0 && FCD_ABL_MEMORYLESS == 0 && !kAlwaysHash && !hasSeed && effDoHash == 0u) {
                for (uint k = 0u; k < 6u; k++) {"""
    s = replace_exact(s, old_ee_head, new_ee_head, "ee_head")

    s = replace_exact(
        s,
        "                if (kFastMode) {\n                    uint r = u.edgeProbePhase % 3u;",
        "                if (FCD_ABL_GRAPH_JFA == 0 || FCD_ABL_MEMORYLESS != 0) {\n                } else if (kFastMode) {\n                    uint r = u.edgeProbePhase % 3u;",
        "ee_jfa",
    )

    # Guard eeRevOut writes in st_prop_ee when FCD_ABL_REVERSE == 0 or FCD_ABL_MEMORYLESS != 0
    s = replace_exact(
        s,
        "                                sentReverse = true;\n                                atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);",
        "                                if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) {\n                                    sentReverse = true;\n                                    atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);\n                                }",
        "ee_rev_vt",
    )
    s = replace_exact(
        s,
        "                                    if (openSlot) {\n                                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e, memory_order_relaxed);\n                                    }",
        "                                    if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0 && openSlot) {\n                                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + k) & 3u)], e, memory_order_relaxed);\n                                    }",
        "ee_rev_hash",
    )

    # EE Wing Frontier 0..4 in st_prop_ee
    old_ee_wing = """                if (kFastMode) {
                    uint seed = fcd_st_fast_wing_seed(own.x, top.id0, top.id1);
                    if (seed != INVALID_ID) {
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = loadAdj8Elem(edgeAdj8, seed, k);
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                } else {
                    uint expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                                    + (top.id2 != INVALID_ID ? 1u : 0u);
                    uint exp0 = INVALID_ID, exp1 = INVALID_ID;
                    for (uint j = 0u; j < expansions; j++) {
                        uint seed = INVALID_ID;
                        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
                        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
                        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
                        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
                        if (seed == INVALID_ID) break;
                        if (j == 0u) exp0 = seed;
                        else if (j == 1u) exp1 = seed;
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = loadAdj8Elem(edgeAdj8, seed, k);
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + k) & 3u)], e, memory_order_relaxed);
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                }"""
    new_ee_wing = """                if (kFastMode) {
                    uint seed = (FCD_ABL_EE_WINGS > 0) ? fcd_st_fast_wing_seed(own.x, top.id0, top.id1) : INVALID_ID;
                    if (seed != INVALID_ID) {
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = loadAdj8Elem(edgeAdj8, seed, k);
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) {
                                    atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                                }
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                } else {
                    uint avail = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                               + (top.id2 != INVALID_ID ? 1u : 0u) + (FCD_ABL_EE_WINGS >= 4 && top.id3 != INVALID_ID ? 1u : 0u);
                    uint expansions = min(avail, uint(FCD_ABL_EE_WINGS));
                    uint exp0 = INVALID_ID, exp1 = INVALID_ID, exp2 = INVALID_ID;
                    for (uint j = 0u; j < expansions; j++) {
                        uint seed = INVALID_ID;
                        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1 && top.id0 != exp2) seed = top.id0;
                        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1 && top.id1 != exp2) seed = top.id1;
                        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1 && top.id2 != exp2) seed = top.id2;
                        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1 && top.id3 != exp2) seed = top.id3;
                        if (seed == INVALID_ID) break;
                        if (j == 0u) exp0 = seed;
                        else if (j == 1u) exp1 = seed;
                        else if (j == 2u) exp2 = seed;
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = loadAdj8Elem(edgeAdj8, seed, k);
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) {
                                    atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + k) & 3u)], e, memory_order_relaxed);
                                }
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                            }
                        }
                    }
                }"""
    s = replace_exact(s, old_ee_wing, new_ee_wing, "ee_wing")

    # 5) st_prop_ee_long: temporal, reverse, Graph-JFA, VT-to-EE, EE Wing Frontier (0..4)
    old_eel_head = """#if FCD_ST_TOP_K == 8
    uint4 vt0 = ((device const uint4*)vtCandOut)[u0 * 2u];
    uint4 vt1 = ((device const uint4*)vtCandOut)[u1 * 2u];
    uint4 own = ((device const uint4*)eeCandIn)[e * 2u];
    uint4 ownHi = ((device const uint4*)eeCandIn)[e * 2u + 1u];
#else
    uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
    uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
    uint4 own = ((device const uint4*)eeCandIn)[e];
#endif

    uint myRev = INVALID_ID;
    if (lane < 4u) {
        myRev = eeRevIn[e * 4u + lane];
        if (myRev != INVALID_ID) {
            eeRevIn[e * 4u + lane] = INVALID_ID;
        }
    }
    bool hasRevE = simd_any(myRev != INVALID_ID);

    bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
    if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {"""
    new_eel_head = """#if FCD_ST_TOP_K == 8
    uint4 vt0 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u0 * 2u] : uint4(INVALID_ID);
    uint4 vt1 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u1 * 2u] : uint4(INVALID_ID);
    uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e * 2u] : uint4(INVALID_ID);
    uint4 ownHi = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e * 2u + 1u] : uint4(INVALID_ID);
#else
    uint4 vt0 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u0] : uint4(INVALID_ID);
    uint4 vt1 = (FCD_ABL_VT_TO_EE != 0) ? ((device const uint4*)vtCandOut)[u1] : uint4(INVALID_ID);
    uint4 own = (FCD_ABL_TEMPORAL != 0 && FCD_ABL_MEMORYLESS == 0) ? ((device const uint4*)eeCandIn)[e] : uint4(INVALID_ID);
#endif

    uint myRev = INVALID_ID;
    if (lane < 4u) {
        myRev = eeRevIn[e * 4u + lane];
        if (myRev != INVALID_ID) {
            eeRevIn[e * 4u + lane] = INVALID_ID;
        }
    }
    if (FCD_ABL_REVERSE == 0 || FCD_ABL_MEMORYLESS != 0) myRev = INVALID_ID;
    bool hasRevE = simd_any(myRev != INVALID_ID);

    bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
    if (FCD_ABL_GRAPH_JFA != 0 && FCD_ABL_MEMORYLESS == 0 && !kAlwaysHash && !hasSeed && effDoHash == 0u) {"""
    s = replace_exact(s, old_eel_head, new_eel_head, "eel_head")

    s = replace_exact(
        s,
        "    uint secondarySlot = 1u + u.edgeProbePhase % 3u;\n    if (lane < 12u) {",
        "    uint secondarySlot = 1u + u.edgeProbePhase % 3u;\n    if (FCD_ABL_GRAPH_JFA != 0 && FCD_ABL_MEMORYLESS == 0 && lane < 12u) {",
        "eel_jfa",
    )

    s = replace_exact(
        s,
        "                    atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + ek) & 3u)], e, memory_order_relaxed);",
        "                    if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + ek) & 3u)], e, memory_order_relaxed);",
        "eel_rev_vt",
    )
    s = replace_exact(
        s,
        "                    if (freshProbe && openSlot) {\n                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + ek) & 3u)], e, memory_order_relaxed);\n                    }",
        "                    if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0 && freshProbe && openSlot) {\n                        atomic_store_explicit(&eeRevOut[fe * 4u + ((eeRevSlot + s + ek) & 3u)], e, memory_order_relaxed);\n                    }",
        "eel_rev_hash",
    )

    old_eel_wing = """    uint expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                    + (top.id2 != INVALID_ID ? 1u : 0u);
    uint exp0 = INVALID_ID, exp1 = INVALID_ID;
    for (uint j = 0u; j < expansions; j++) {
        uint seed = INVALID_ID;
        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
        if (seed == INVALID_ID) break;
        if (j == 0u) exp0 = seed;
        else if (j == 1u) exp1 = seed;
        dirty = false;
        if (lane < 4u) {
            uint ne = loadAdj8Elem(edgeAdj8, seed, lane);
            if (ne != INVALID_ID) {
                uint extNe = kRemap ? edgePerm[ne] : ne;
                if (extNe < extE) {
                    atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + lane) & 3u)], e, memory_order_relaxed);
                } else {
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                }
            }
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }"""
    new_eel_wing = """    uint availL = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                + (top.id2 != INVALID_ID ? 1u : 0u) + (FCD_ABL_EE_WINGS >= 4 && top.id3 != INVALID_ID ? 1u : 0u);
    uint expansions = min(availL, uint(FCD_ABL_EE_WINGS));
    uint exp0 = INVALID_ID, exp1 = INVALID_ID, exp2 = INVALID_ID;
    for (uint j = 0u; j < expansions; j++) {
        uint seed = INVALID_ID;
        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1 && top.id0 != exp2) seed = top.id0;
        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1 && top.id1 != exp2) seed = top.id1;
        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1 && top.id2 != exp2) seed = top.id2;
        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1 && top.id3 != exp2) seed = top.id3;
        if (seed == INVALID_ID) break;
        if (j == 0u) exp0 = seed;
        else if (j == 1u) exp1 = seed;
        else if (j == 2u) exp2 = seed;
        dirty = false;
        if (lane < 4u) {
            uint ne = loadAdj8Elem(edgeAdj8, seed, lane);
            if (ne != INVALID_ID) {
                uint extNe = kRemap ? edgePerm[ne] : ne;
                if (extNe < extE) {
                    if (FCD_ABL_REVERSE != 0 && FCD_ABL_MEMORYLESS == 0) {
                        atomic_store_explicit(&eeRevOut[ne * 4u + ((eeRevSlot + j + lane) & 3u)], e, memory_order_relaxed);
                    }
                } else {
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, top);
                }
            }
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }"""
    s = replace_exact(s, old_eel_wing, new_eel_wing, "eel_wing")
    return s


def make_lazy1ring_metal(base_src: str) -> str:
    """1-thread/query Metal shader with CUDA-style on-demand 1-ring loads (0 live ring registers)."""
    s = base_src
    old_adj = """// 1-ring vertex adjacency decoded once per active query from either Int16 deltas or UInt32 IDs.
struct DirectNeighbors {
    uint4 first;
    uint4 second;
};

inline bool isDirectNeighbor(uint target, thread const DirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

inline uint decodeDelta16(short d, uint base) {
    return (d == -32768) ? INVALID_ID : uint(int(base) + int(d));
}

inline uint4 decodeDelta16x4(short4 d, uint base) {
    return select(uint4(int4(int(base)) + int4(d)), uint4(INVALID_ID), d == short4(-32768));
}

inline DirectNeighbors loadVertAdj8(device const uint* raw, uint baseV) {
    if (kCompactTopo) {
        device const short4* p = (device const short4*)raw;
        return DirectNeighbors{ decodeDelta16x4(p[baseV * 2u], baseV),
                                decodeDelta16x4(p[baseV * 2u + 1u], baseV) };
    }
    return ((device const DirectNeighbors*)raw)[baseV];
}"""
    new_adj = """inline uint decodeDelta16(short d, uint base) {
    return (d == -32768) ? INVALID_ID : uint(int(base) + int(d));
}

inline uint4 decodeDelta16x4(short4 d, uint base) {
    return select(uint4(int4(int(base)) + int4(d)), uint4(INVALID_ID), d == short4(-32768));
}

inline bool hasDirectNeighbor(device const uint* raw, uint baseV, uint target) {
    if (kCompactTopo) {
        int diff = int(target) - int(baseV);
        if (diff < -32767 || diff > 32767) return false;
        short s = short(diff);
        device const short4* p = (device const short4*)raw + baseV * 2u;
        return any(p[0] == s) || any(p[1] == s);
    }
    device const uint4* p = (device const uint4*)raw + baseV * 2u;
    return any(p[0] == target) || any(p[1] == target);
}

inline bool anyDirectNeighbor2(device const uint* raw, uint baseV, uint t0, uint t1) {
    if (kCompactTopo) {
        int d0 = int(t0) - int(baseV), d1 = int(t1) - int(baseV);
        bool ok0 = (d0 >= -32767 && d0 <= 32767), ok1 = (d1 >= -32767 && d1 <= 32767);
        if (!ok0 && !ok1) return false;
        device const short4* p = (device const short4*)raw + baseV * 2u;
        short4 p0 = p[0], p1 = p[1];
        if (ok0 && (any(p0 == short(d0)) || any(p1 == short(d0)))) return true;
        return ok1 && (any(p0 == short(d1)) || any(p1 == short(d1)));
    }
    device const uint4* p = (device const uint4*)raw + baseV * 2u;
    uint4 p0 = p[0], p1 = p[1];
    return any(p0 == t0) || any(p1 == t0) || any(p0 == t1) || any(p1 == t1);
}

inline bool anyDirectNeighbor3(device const uint* raw, uint baseV, uint t0, uint t1, uint t2) {
    if (kCompactTopo) {
        int d0 = int(t0) - int(baseV), d1 = int(t1) - int(baseV), d2 = int(t2) - int(baseV);
        bool ok0 = (d0 >= -32767 && d0 <= 32767), ok1 = (d1 >= -32767 && d1 <= 32767), ok2 = (d2 >= -32767 && d2 <= 32767);
        if (!ok0 && !ok1 && !ok2) return false;
        device const short4* p = (device const short4*)raw + baseV * 2u;
        short4 p0 = p[0], p1 = p[1];
        if (ok0 && (any(p0 == short(d0)) || any(p1 == short(d0)))) return true;
        if (ok1 && (any(p0 == short(d1)) || any(p1 == short(d1)))) return true;
        return ok2 && (any(p0 == short(d2)) || any(p1 == short(d2)));
    }
    device const uint4* p = (device const uint4*)raw + baseV * 2u;
    uint4 p0 = p[0], p1 = p[1];
    return any(p0 == t0) || any(p1 == t0) || any(p0 == t1) || any(p1 == t1) || any(p0 == t2) || any(p1 == t2);
}"""
    s = replace_exact(s, old_adj, new_adj, "lazy_adj")
    s = replace_exact(
        s,
        "    uint v, float3 p, thread const DirectNeighbors& ring, uint f,",
        "    uint v, float3 p, device const uint* vertAdj8Raw, uint f,",
        "lazy_vt_sig",
    )
    s = replace_exact(
        s,
        "        bool isLocal = isDirectNeighbor(la, ring)\n                    || isDirectNeighbor(lb, ring)\n                    || isDirectNeighbor(lc, ring);",
        "        bool isLocal = anyDirectNeighbor3(vertAdj8Raw, v, la, lb, lc);",
        "lazy_vt_body",
    )
    s = replace_exact(s, "            const DirectNeighbors ring = loadVertAdj8(vertAdj8Raw, v);\n", "", "lazy_vt_hoist")
    s, n1 = re.subn(r"evalFaceCand\(v, p, ring,", "evalFaceCand(v, p, vertAdj8Raw,", s)
    assert n1 >= 20
    s = replace_exact(
        s,
        "                            uint oppV = !isDirectNeighbor(fa, ring) ? fa\n                                      : (!isDirectNeighbor(fb, ring) ? fb\n                                      : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));",
        "                            uint oppV = !hasDirectNeighbor(vertAdj8Raw, v, fa) ? fa\n                                      : (!hasDirectNeighbor(vertAdj8Raw, v, fb) ? fb\n                                      : (!hasDirectNeighbor(vertAdj8Raw, v, fc) ? fc : INVALID_ID));",
        "lazy_opp",
    )
    s = replace_exact(
        s,
        "    thread const DirectNeighbors& adjU0,\n    thread const DirectNeighbors& adjU1,",
        "    device const uint* vertAdj8Raw,",
        "lazy_ee_sig",
    )
    s = replace_exact(
        s,
        "        if (dist2 >= LOCAL_CREASE_R2 &&\n            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||\n             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return false;",
        "        if (dist2 >= LOCAL_CREASE_R2 &&\n            (anyDirectNeighbor2(vertAdj8Raw, u0, v0, v1) ||\n             anyDirectNeighbor2(vertAdj8Raw, u1, v0, v1))) return false;",
        "lazy_ee_body",
    )
    s, n2 = re.subn(
        r"\s*const DirectNeighbors adjU0 = loadVertAdj8\(vertAdj8Raw, u0\);\n\s*const DirectNeighbors adjU1 = loadVertAdj8\(vertAdj8Raw, u1\);\n",
        "\n",
        s,
    )
    assert n2 == 3, n2
    s, n3 = re.subn(r"adjU0, adjU1,", "vertAdj8Raw,", s)
    assert n3 >= 20
    return s


def make_vt_quad_metal(base_src: str, hash_layer: bool = False, histogram: bool = False) -> str:
    """4-lane cooperative sub-SIMDgroup VT propagation (K=4) ported onto latest HEAD StKnn.metal."""
    s = base_src
    a = s.index("inline void evalFaceCand(")
    b = s.index("inline bool evalEdgeCand(", a)

    quad_vt = """inline float vtCandidateDistance(
    uint v, float3 p, thread const DirectNeighbors& ring, uint f,
    device const StFaceGeo* faceGeo,
    thread const StVtTop& top, thread bool& isLocal__REACH_SIG__
) {
    float worst = topWorst(top);
    if (worst == 0.0f || f == INVALID_ID || top.contains(f)) return worst;
    const StFaceGeo g = faceGeo[f];
    uint la = as_type<uint>(g.a.w), lb = as_type<uint>(g.b.w), lc = as_type<uint>(g.c.w);
    if (v == la || v == lb || v == lc) return worst;
    float3 triLo = min(g.a.xyz, min(g.b.xyz, g.c.xyz));
    float3 triHi = max(g.a.xyz, max(g.b.xyz, g.c.xyz));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worst) return worst;
__REACH_SET__    float d2 = triangleDistSq(g.a.xyz, g.b.xyz, g.c.xyz, p);
    if (d2 < worst) {
        isLocal = isDirectNeighbor(la, ring) || isDirectNeighbor(lb, ring) || isDirectNeighbor(lc, ring);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return worst;
        return d2;
    }
    return worst;
}

inline bool anyVtLane(bool condition) {
    uint bits = uint(condition);
    bits |= quad_shuffle_xor(bits, 1);
    return (bits | quad_shuffle_xor(bits, 2)) != 0u;
}

inline void evalFaceQuad(
    uint v, float3 p, thread const DirectNeighbors& ring, uint face,
    device const StFaceGeo* faceGeo, thread StVtTop& top__HIST_EVAL_SIG__
) {
    bool candidateIsLocal = false;
__REACH_INIT__    float d2 = vtCandidateDistance(v, p, ring, face, faceGeo, top, candidateIsLocal__REACH_ARG__);
__HIST_BIN__    if (!anyVtLane(d2 < topWorst(top))) return;
    for (ushort slot = 0; slot < 4; ++slot) {
        float distance = quad_shuffle(d2, slot);
        uint id = quad_shuffle(face, slot);
        bool isLocal = quad_shuffle(uint(candidateIsLocal), slot) != 0u;
        if (distance < topWorst(top) && !top.contains(id)) top.insert(id, distance, isLocal);
    }
}
__HASH_LAYER_FN__
// ---------- Kernel 2: 4-Lane Sub-SIMDgroup Cooperative VT Propagation (K=4) ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const StFaceGeo* faceGeo [[buffer(2)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device float4* prevPos4 [[buffer(12)]],
    device uint* doHashFlag [[buffer(13)]],
    device const uint* vertFace2 [[buffer(14)]],
    device uint* vtRevIn [[buffer(15)]],
    device atomic_uint* vtRevOut [[buffer(16)]],
    device const uint* vertAdj8Raw [[buffer(17)]],
    device const uint* vertPerm [[buffer(18), function_constant(kRemap)]],
    device const uint* facePerm [[buffer(19), function_constant(kRemap)]],
__HIST_BUF_ARG__    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint sub = lane & 3u;
    const uint v = group * 32u + (tid >> 2u);
    if (v == 0u && sub == 0u) {
        doHashFlag[4] = doHashFlag[5];
    }

    uint4 emitF = uint4(INVALID_ID);
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
        uint own = vtCandIn[v * 4u + sub];
        uint rev = vtRevIn[v * 4u + sub];
        bool hasRev = anyVtLane(rev != INVALID_ID);
        if (rev != INVALID_ID) vtRevIn[v * 4u + sub] = INVALID_ID;
        bool hasSeed = quad_shuffle(own, 0) != INVALID_ID || hasRev;
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv != INVALID_ID && vtCandIn[nv * 4u] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            vtCandOut[v * 4u + sub] = INVALID_ID;
        } else {
            const DirectNeighbors ring = loadVertAdj8(vertAdj8Raw, v);
            float3 p = readV3(pos, v);
            if (sub == 0u && ((u.doHash & FCD_ST_DO_HASH_MASK) == 2u || (!kAlwaysHash && effDoHash != 0u))) {
                prevPos4[v] = float4(p, 0.0f);
            }
            float trackR2 = u.queryRadius * u.queryRadius;

            StVtTop top;
            top.init(trackR2);

            evalFaceQuad(v, p, ring, own, faceGeo, top__HIST_P0__);
            if (hasRev) evalFaceQuad(v, p, ring, rev, faceGeo, top__HIST_P1__);

            const uint neighbors = kFastMode ? 4u : 6u;
            const bool twoSeeds = !kFastMode && !kAlwaysHash && effDoHash == 0u;
            const uint seedCount = neighbors * (twoSeeds ? 2u : 1u);
            for (uint base = 0u; base < seedCount; base += 4u) {
                uint index = base + sub;
                uint face = INVALID_ID;
                if (index < seedCount) {
                    uint neighbor = loadAdj8Elem(vertGraph8, v, twoSeeds ? index / 2u : index);
                    if (neighbor != INVALID_ID) {
                        uint slot = twoSeeds ? (index & 1u) : 0u;
                        face = vtCandIn[neighbor * 4u + slot];
                    }
                }
                evalFaceQuad(v, p, ring, face, faceGeo, top__HIST_P2__);
            }

            if ((kAlwaysHash || effDoHash != 0u) && topWorst(top) > 0.0f) {
                device const uint* activeHashCount = faceHashCount + doHashFlag[5] * u.hashBuckets;
__HASH_LOOP__            }

            uint expansions = uint(top.id0 != INVALID_ID) + uint(top.id1 != INVALID_ID)
                            + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            if (kFastMode) expansions = min(expansions, 3u);
            uint4 expanded = uint4(INVALID_ID);
            for (uint j = 0u; j < expansions; j++) {
                uint seed = INVALID_ID;
                if (top.id0 != INVALID_ID && !any(expanded == top.id0)) seed = top.id0;
                else if (top.id1 != INVALID_ID && !any(expanded == top.id1)) seed = top.id1;
                else if (top.id2 != INVALID_ID && !any(expanded == top.id2)) seed = top.id2;
                else if (top.id3 != INVALID_ID && !any(expanded == top.id3)) seed = top.id3;
                if (seed == INVALID_ID) break;
                expanded[j] = seed;
                const uint4 adjacent = loadFaceAdj4(faceAdj4, seed);
                evalFaceQuad(v, p, ring, adjacent[sub], faceGeo, top__HIST_P4__);
            }
            top.promoteNonLocal();

            vtCandOut[v * 4u + sub] = uint4(top.id0, top.id1, top.id2, top.id3)[sub];

            if (sub == 0u && top.id0 != INVALID_ID) {
                uint2 vf = ((device const uint2*)vertFace2)[v];
                uint myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    uint myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    uint baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint nlDone = 0u;
                    uint nlSlot = baseSlot;
                    uint corner = (v + u.detectCount) % 3u;
                    uint ids[4] = { top.id0, top.id1, top.id2, top.id3 };
#if FCD_ST_TOP_K == 8
                    bool locs[4] = { (top.locMask & 1u) != 0u, (top.locMask & 2u) != 0u,
                                     (top.locMask & 4u) != 0u, (top.locMask & 8u) != 0u };
#else
                    bool locs[4] = { top.l0, top.l1, top.l2, top.l3 };
#endif
                    for (uint k = 0u; k < 4u; k++) {
                        uint fk = ids[k];
                        if (fk == INVALID_ID) continue;
                        const uint3 fv = uint3(as_type<uint>(faceGeo[fk].a.w), as_type<uint>(faceGeo[fk].b.w), as_type<uint>(faceGeo[fk].c.w));
                        if (!locs[k]) {
                            if (nlDone == 0u) {
                                uint s0 = baseSlot;
                                uint s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                uint s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomic_store_explicit(&vtRevOut[fv.x * 4u + s0], myF0, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.y * 4u + s1], myF1, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.z * 4u + s2], myF0, memory_order_relaxed);
                                nlSlot = s1;
                            } else {
                                uint tv = fv[corner];
                                atomic_store_explicit(&vtRevOut[tv * 4u + nlSlot], (nlDone & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            nlDone++;
                        } else {
                            uint fa = fv.x, fb = fv.y, fc = fv.z;
                            uint oppV = !isDirectNeighbor(fa, ring) ? fa
                                      : (!isDirectNeighbor(fb, ring) ? fb
                                      : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomic_store_explicit(&vtRevOut[oppV * 4u + 3u], ((k + u.detectCount) & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                            }
                        }
                    }
                }
                emitF = uint4(top.id0, top.id1, top.id2, top.id3);
                emitCnt = 1u + uint(top.id1 != INVALID_ID) + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            }
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        uint extV = (maxW > 0u && kRemap) ? vertPerm[v] : v;
        if (maxW > 0u) { vtPairV[dst]      = extV; vtPairF[dst]      = kRemap ? facePerm[emitF.x] : emitF.x; }
        if (maxW > 1u) { vtPairV[dst + 1u] = extV; vtPairF[dst + 1u] = kRemap ? facePerm[emitF.y] : emitF.y; }
        if (maxW > 2u) { vtPairV[dst + 2u] = extV; vtPairF[dst + 2u] = kRemap ? facePerm[emitF.z] : emitF.z; }
        if (maxW > 3u) { vtPairV[dst + 3u] = extV; vtPairF[dst + 3u] = kRemap ? facePerm[emitF.w] : emitF.w; }
    }
}

"""

    if hash_layer:
        hl_fn = """
inline void evalHashLayerQuad(
    uint v, float3 p, thread const DirectNeighbors& ring, uint sub, uint bucket,
    device const uint* counts, device const uint* slots, device const StFaceGeo* faceGeo,
    thread StVtTop& top
) {
    uint count = min(counts[bucket], HASH_SLOTS_VT);
    uint end0 = quad_shuffle(count, 0);
    uint end1 = end0 + quad_shuffle(count, 1);
    uint end2 = end1 + quad_shuffle(count, 2);
    uint total = end2 + quad_shuffle(count, 3);
    if (total == 0u) return;

    uint4 buckets(quad_shuffle(bucket, 0), quad_shuffle(bucket, 1),
                  quad_shuffle(bucket, 2), quad_shuffle(bucket, 3));
    uint first = total * sub / 4u;
    uint limit = total * (sub + 1u) / 4u;
    StVtTop partial;
    partial.init(topWorst(top));
    for (uint i = first; i < limit; ++i) {
        uint cell = uint(i >= end0) + uint(i >= end1) + uint(i >= end2);
        uint4 starts(0u, end0, end1, end2);
        uint face = slots[buckets[cell] * HASH_SLOTS_VT + (i - starts[cell])];
        if (top.contains(face)) continue;
        bool isLocal = false;
        float d2 = vtCandidateDistance(v, p, ring, face, faceGeo, partial, isLocal);
        if (d2 < topWorst(partial)) partial.insert(face, d2, isLocal);
    }

    uint4 ids(partial.id0, partial.id1, partial.id2, partial.id3);
    float4 distances(partial.d0, partial.d1, partial.d2, partial.d3);
#if FCD_ST_TOP_K == 8
    uint localBits = partial.locMask & 0xFu;
#else
    uint localBits = uint(partial.l0) | (uint(partial.l1) << 1u)
                   | (uint(partial.l2) << 2u) | (uint(partial.l3) << 3u);
#endif
    for (ushort source = 0; source < 4; ++source) {
        if (quad_shuffle(partial.d0, source) >= topWorst(top)) continue;
        uint4 faces = quad_shuffle(ids, source);
        float4 ds = quad_shuffle(distances, source);
        uint flags = quad_shuffle(localBits, source);
        for (uint k = 0; k < 4; ++k) {
            if (faces[k] == INVALID_ID || ds[k] >= topWorst(top)) break;
            if (!top.contains(faces[k])) top.insert(faces[k], ds[k], ((flags >> k) & 1u) != 0u);
        }
    }
}
"""
        hash_loop = """                int3 cell = int3(floor(p * u.invHashCell - 0.5f));
                uint firstBucket = hashCell3(cell, u.hashMask)
                                 + (sub & 1u) * 73856093u + (sub >> 1u) * 19349663u;
                for (uint dz = 0u; dz < 2u && topWorst(top) > 0.0f; ++dz) {
                    uint bucket = (firstBucket + dz * 83492791u) & u.hashMask;
                    evalHashLayerQuad(v, p, ring, sub, bucket, activeHashCount, faceHashSlots, faceGeo, top);
                }
"""
    else:
        hl_fn = ""
        hash_loop = """                float invC = u.invHashCell;
                int3 c0 = int3(floor(p * invC - 0.5f));
                uint hx0 = uint(c0.x) * 73856093u;
                uint hy0 = uint(c0.y) * 19349663u;
                uint hz0 = uint(c0.z) * 83492791u;
                for (uint dz = 0u; dz <= 1u; dz++) {
                    uint hz = hz0 + dz * 83492791u;
                    for (uint dy = 0u; dy <= 1u; dy++) {
                        uint hyz = hy0 + dy * 19349663u + hz;
                        for (uint dx = 0u; dx <= 1u; dx++) {
                            if (topWorst(top) == 0.0f) break;
                            uint h = (hx0 + dx * 73856093u + hyz) & u.hashMask;
                            uint cnt = activeHashCount[h];
                            if (cnt == 0u) continue;
                            uint count = min(cnt, HASH_SLOTS_VT);
                            for (uint base = 0u; base < count; base += 4u) {
                                uint slot = base + sub;
                                uint face = slot < count ? faceHashSlots[h * HASH_SLOTS_VT + slot] : INVALID_ID;
                                evalFaceQuad(v, p, ring, face, faceGeo, top__HIST_P3__);
                            }
                        }
                    }
                }
"""

    quad_vt = quad_vt.replace("__HASH_LAYER_FN__", hl_fn).replace("__HASH_LOOP__", hash_loop)
    if histogram:
        quad_vt = (
            quad_vt.replace("__REACH_SIG__", ", thread uint& reached")
            .replace("__REACH_SET__", "    reached = 1u;\n")
            .replace("__HIST_EVAL_SIG__", ", uint sub, device uint* bins")
            .replace("__REACH_INIT__", "    uint reached = 0u;\n")
            .replace("__REACH_ARG__", ", reached")
            .replace(
                "__HIST_BIN__",
                "    uint pairCount = reached + quad_shuffle_xor(reached, 1);\n"
                "    uint activeCount = pairCount + quad_shuffle_xor(pairCount, 2);\n"
                "    if (sub == 0u) bins[activeCount] += 1u;\n",
            )
            .replace("__HIST_BUF_ARG__", "    device uint* histogram [[buffer(20)]],\n")
            .replace("__HIST_P0__", ", sub, histogram + v * 25u + 0u")
            .replace("__HIST_P1__", ", sub, histogram + v * 25u + 5u")
            .replace("__HIST_P2__", ", sub, histogram + v * 25u + 10u")
            .replace("__HIST_P3__", ", sub, histogram + v * 25u + 15u")
            .replace("__HIST_P4__", ", sub, histogram + v * 25u + 20u")
        )
    else:
        for tok in (
            "__REACH_SIG__",
            "__REACH_SET__",
            "__HIST_EVAL_SIG__",
            "__REACH_INIT__",
            "__REACH_ARG__",
            "__HIST_BIN__",
            "__HIST_BUF_ARG__",
            "__HIST_P0__",
            "__HIST_P1__",
            "__HIST_P2__",
            "__HIST_P3__",
            "__HIST_P4__",
        ):
            quad_vt = quad_vt.replace(tok, "")

    return s[:a] + quad_vt + s[b:]


def patch_swift_package(wt: Path) -> None:
    res = wt / "Sources/FastCollision/Resources"
    base_metal = (res / "StKnn.metal").read_text()

    (res / "StKnn.metal").write_text(make_operator_ablation_metal(base_metal))
    (res / "StKnn_quad.metal").write_text(make_vt_quad_metal(base_metal, False, False))
    (res / "StKnn_hash_layer.metal").write_text(make_vt_quad_metal(base_metal, True, False))
    (res / "StKnn_lazy1ring.metal").write_text(make_lazy1ring_metal(base_metal))
    (res / "StKnn_vt_hist.metal").write_text(make_vt_quad_metal(base_metal, False, True))

    # Update Package.swift to copy the extra shader resources and add fcd-ablation executable target
    pkg_path = wt / "Package.swift"
    pkg = pkg_path.read_text()
    pkg = replace_exact(
        pkg,
        '                .copy("Resources/StKnn.metal"),',
        '                .copy("Resources/StKnn.metal"),\n'
        '                .copy("Resources/StKnn_quad.metal"),\n'
        '                .copy("Resources/StKnn_hash_layer.metal"),\n'
        '                .copy("Resources/StKnn_lazy1ring.metal"),\n'
        '                .copy("Resources/StKnn_vt_hist.metal"),',
        "pkg_resources",
    )
    pkg = replace_exact(
        pkg,
        '        .executableTarget(\n            name: "fcd-bench",\n            dependencies: ["FastCollision"]\n        ),',
        '        .executableTarget(\n            name: "fcd-bench",\n            dependencies: ["FastCollision"]\n        ),\n'
        '        .executableTarget(\n            name: "fcd-ablation",\n            dependencies: ["FastCollision"]\n        ),',
        "pkg_target",
    )
    pkg_path.write_text(pkg)

    # Patch CollisionPipelines.swift to support StAblationOptions
    cp_path = wt / "Sources/FastCollision/CollisionPipelines.swift"
    cp = cp_path.read_text()
    ablation_struct = """import Foundation
import Metal

public struct StAblationOptions: Hashable, Sendable {
    public var shaderResource: String = "StKnn"
    public var shaderMacros: [String: Int] = [:]
    public var enableCflGate: Bool = true
    public var enableRemap: Bool = true
    public var enableWideScan: Bool = true
    public var vtQuadDispatch: Bool = false
    public var stageCounters: Bool = false
    public var vtHistogram: Bool = false

    public init(
        shaderResource: String = "StKnn",
        shaderMacros: [String: Int] = [:],
        enableCflGate: Bool = true,
        enableRemap: Bool = true,
        enableWideScan: Bool = true,
        vtQuadDispatch: Bool = false,
        stageCounters: Bool = false,
        vtHistogram: Bool = false
    ) {
        self.shaderResource = shaderResource
        self.shaderMacros = shaderMacros
        self.enableCflGate = enableCflGate
        self.enableRemap = enableRemap
        self.enableWideScan = enableWideScan
        self.vtQuadDispatch = vtQuadDispatch
        self.stageCounters = stageCounters
        self.vtHistogram = vtHistogram
    }

    var cacheTag: String {
        let macroStr = shaderMacros.keys.sorted().map { "\\($0)=\\(shaderMacros[$0]!)" }.joined(separator: ",")
        return "\\(shaderResource)|\\(macroStr)|w=\\(enableWideScan ? 1 : 0)"
    }
}"""
    cp = replace_exact(cp, "import Foundation\nimport Metal", ablation_struct, "cp_struct")
    cp = replace_exact(
        cp,
        "    static func load(device: MTLDevice, topK: Int, stTopK: Int = 4, swept: Bool) throws -> CollisionPipelines {\n"
        '        let key = "\\(ObjectIdentifier(device))-\\(topK)-\\(stTopK)-\\(swept)" as NSString\n'
        "        if let existing = cache.object(forKey: key) { return existing }\n"
        "        // Several detectors can start together before the first compilation finishes.\n"
        "        creationLock.lock()\n"
        "        defer { creationLock.unlock() }\n"
        "        if let existing = cache.object(forKey: key) { return existing }\n"
        "        let result = try CollisionPipelines(device: device, topK: topK, stTopK: stTopK, swept: swept)\n"
        "        cache.setObject(result, forKey: key)\n"
        "        return result\n"
        "    }",
        "    static func load(device: MTLDevice, topK: Int, stTopK: Int = 4, swept: Bool, ablation: StAblationOptions = StAblationOptions()) throws -> CollisionPipelines {\n"
        '        let key = "\\(ObjectIdentifier(device))-\\(topK)-\\(stTopK)-\\(swept)-\\(ablation.cacheTag)" as NSString\n'
        "        if let existing = cache.object(forKey: key) { return existing }\n"
        "        creationLock.lock()\n"
        "        defer { creationLock.unlock() }\n"
        "        if let existing = cache.object(forKey: key) { return existing }\n"
        "        let result = try CollisionPipelines(device: device, topK: topK, stTopK: stTopK, swept: swept, ablation: ablation)\n"
        "        cache.setObject(result, forKey: key)\n"
        "        return result\n"
        "    }",
        "cp_load",
    )
    cp = replace_exact(
        cp,
        "    private init(device: MTLDevice, topK: Int, stTopK: Int, swept: Bool) throws {",
        "    private init(device: MTLDevice, topK: Int, stTopK: Int, swept: Bool, ablation: StAblationOptions) throws {",
        "cp_init",
    )
    cp = replace_exact(
        cp,
        '              let stUrl = Bundle.module.url(forResource: "StKnn", withExtension: "metal"),',
        '              let stUrl = Bundle.module.url(forResource: ablation.shaderResource, withExtension: "metal"),',
        "cp_sturl",
    )
    cp = replace_exact(
        cp,
        "        if stTopK == 8 {\n            stOpts.preprocessorMacros = [\"FCD_ST_TOP_K\": NSNumber(value: 8)]\n        }",
        "        var stMacros: [String: NSObject] = [:]\n"
        "        if stTopK == 8 { stMacros[\"FCD_ST_TOP_K\"] = NSNumber(value: 8) }\n"
        "        for (mk, mv) in ablation.shaderMacros { stMacros[mk] = NSNumber(value: mv) }\n"
        "        if !stMacros.isEmpty { stOpts.preprocessorMacros = stMacros }",
        "cp_macros",
    )
    cp = replace_exact(
        cp,
        '            eePsos.append(try makeStPso("st_prop_ee", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo, wideScan: true))',
        '            eePsos.append(try makeStPso("st_prop_ee", alwaysHash: alwaysHash, remap: remap, compactTopo: compactTopo, wideScan: ablation.enableWideScan))',
        "cp_widescan",
    )
    cp_path.write_text(cp)

    # Patch FastCollisionEngine.swift to accept StAblationOptions + optional 5-stage GPU counter sampling + VT histogram
    fe_path = wt / "Sources/FastCollision/FastCollisionEngine.swift"
    fe = fe_path.read_text()
    fe_props = """public final class FastCollisionEngine {
    public let ablation: StAblationOptions
    public private(set) var stPassTicks = [UInt64](repeating: 0, count: 5)
    private var diagnosticCommand: MTLCommandBuffer?
    private var lastEncoder: MTLComputeCommandEncoder?
    private var lastCflRan: Bool = false
    private lazy var vtHistBuf = Self.makeZeroBuf(device, max(1, mesh.vertexCount) * 25 * 4)
    private lazy var stSamples: MTLCounterSampleBuffer = {
        precondition(device.supportsCounterSampling(.atStageBoundary))
        let d = MTLCounterSampleBufferDescriptor()
        d.counterSet = device.counterSets!.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }!
        d.storageMode = .shared
        d.sampleCount = 10
        return try! device.makeCounterSampleBuffer(descriptor: d)
    }()
    private func beginSampledPass(_ cmd: MTLCommandBuffer, startIdx: Int) -> MTLComputeCommandEncoder {
        let pass = MTLComputePassDescriptor()
        pass.sampleBufferAttachments[0].sampleBuffer = stSamples
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = startIdx
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = startIdx + 1
        return cmd.makeComputeCommandEncoder(descriptor: pass)!
    }
    public func clearVTHistogram() {
        if ablation.vtHistogram { memset(vtHistBuf.contents(), 0, vtHistBuf.length) }
    }
    public func readVTHistogram() -> [UInt64] {
        let p = vtHistBuf.contents().assumingMemoryBound(to: UInt32.self)
        var sums = [UInt64](repeating: 0, count: 25)
        for v in 0..<mesh.vertexCount {
            for i in 0..<25 { sums[i] += UInt64(p[v * 25 + i]) }
        }
        return sums
    }"""
    fe = replace_exact(fe, "public final class FastCollisionEngine {", fe_props, "fe_props")
    fe = replace_exact(
        fe,
        "    public init(device: MTLDevice, queue: MTLCommandQueue? = nil, mesh: CollisionMesh, config: CollisionConfig = CollisionConfig()) throws {",
        "    public init(device: MTLDevice, queue: MTLCommandQueue? = nil, mesh: CollisionMesh, config: CollisionConfig = CollisionConfig(), ablation: StAblationOptions = StAblationOptions()) throws {\n        self.ablation = ablation",
        "fe_init",
    )
    fe = replace_exact(
        fe,
        "        pipelines = try CollisionPipelines.load(device: device, topK: normalizedConfig.resolvedBvhTopK, stTopK: stK, swept: normalizedConfig.bvhStride > 1)",
        "        pipelines = try CollisionPipelines.load(device: device, topK: normalizedConfig.resolvedBvhTopK, stTopK: stK, swept: normalizedConfig.bvhStride > 1, ablation: ablation)",
        "fe_load_pipelines",
    )
    fe = replace_exact(
        fe,
        "        let incoherent = v >= 1024 && !multiScale && avgEdgeSpan > 4.0 * sqrt(Double(v))",
        "        let incoherent = ablation.enableRemap && v >= 1024 && !multiScale && avgEdgeSpan > 4.0 * sqrt(Double(v))",
        "fe_remap",
    )
    fe = replace_exact(
        fe,
        "    public func encodeDetect(\n        encoder enc:",
        "    public func encodeDetect(\n        encoder firstEncoder:",
        "fe_enc_sig",
    )
    fe = replace_exact(
        fe,
        "    ) -> Bool {\n        let v = mesh.vertexCount",
        "    ) -> Bool {\n        var enc = firstEncoder\n        let v = mesh.vertexCount",
        "fe_enc_var",
    )
    fe = replace_exact(
        fe,
        "        let cflRan = !doHashActive && cflCheckInt != 0",
        "        let cflRan = ablation.enableCflGate && !doHashActive && cflCheckInt != 0",
        "fe_cfl_gate",
    )

    # Instrument optional 5-stage counter passes when ablation.stageCounters == true (zero-change single encoder when false!)
    fe = replace_exact(
        fe,
        "        } else if cflRan {\n            enc.setComputePipelineState(cflPso)",
        "        } else if cflRan {\n"
        "            if ablation.stageCounters, let cmd = diagnosticCommand {\n"
        "                enc.endEncoding()\n"
        "                enc = beginSampledPass(cmd, startIdx: 0)\n"
        "                lastEncoder = enc\n"
        "            }\n"
        "            enc.setComputePipelineState(cflPso)",
        "fe_sc_cfl",
    )
    fe = replace_exact(
        fe,
        "            enc.memoryBarrier(scope: .buffers)\n            stHashStateMayBeSet = true",
        "            if !ablation.stageCounters { enc.memoryBarrier(scope: .buffers) }\n            stHashStateMayBeSet = true",
        "fe_sc_cfl_bar",
    )
    fe = replace_exact(
        fe,
        "        enc.setComputePipelineState(gatherRemap ? pipelines.psoStPackInsertRemap : pipelines.psoStPackInsert)",
        "        lastCflRan = cflRan\n"
        "        if ablation.stageCounters, let cmd = diagnosticCommand {\n"
        "            enc.endEncoding()\n"
        "            enc = beginSampledPass(cmd, startIdx: 2)\n"
        "            lastEncoder = enc\n"
        "        }\n"
        "        enc.setComputePipelineState(gatherRemap ? pipelines.psoStPackInsertRemap : pipelines.psoStPackInsert)",
        "fe_sc_pack",
    )
    fe = replace_exact(
        fe,
        "        enc.dispatchThreadgroups(MTLSize(width: max(1, (packThreads + 255) / 256), height: 1, depth: 1),\n                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))\n        enc.memoryBarrier(scope: .buffers)",
        "        enc.dispatchThreadgroups(MTLSize(width: max(1, (packThreads + 255) / 256), height: 1, depth: 1),\n                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))\n"
        "        if !ablation.stageCounters { enc.memoryBarrier(scope: .buffers) }",
        "fe_sc_pack_bar",
    )
    fe = replace_exact(
        fe,
        "        if v > 0 {\n            enc.setComputePipelineState(pipelines.psoStVt(",
        "        if v > 0 {\n"
        "            if ablation.stageCounters, let cmd = diagnosticCommand {\n"
        "                enc.endEncoding()\n"
        "                enc = beginSampledPass(cmd, startIdx: 4)\n"
        "                lastEncoder = enc\n"
        "            }\n"
        "            enc.setComputePipelineState(pipelines.psoStVt(",
        "fe_sc_vt",
    )
    fe = replace_exact(
        fe,
        "            enc.setBuffer(bufStVertAdj8, offset: 0, index: 17)",
        "            enc.setBuffer(bufStVertAdj8, offset: 0, index: 17)\n"
        "            if ablation.vtHistogram { enc.setBuffer(vtHistBuf, offset: 0, index: 20) }",
        "fe_vt_hist_buf",
    )
    fe = replace_exact(
        fe,
        "            enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1),\n                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))\n            enc.memoryBarrier(scope: .buffers)\n        }",
        "            let vtGroups = ablation.vtQuadDispatch ? (v + 31) / 32 : (v + 127) / 128\n"
        "            enc.dispatchThreadgroups(MTLSize(width: vtGroups, height: 1, depth: 1),\n                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))\n"
        "            if !ablation.stageCounters { enc.memoryBarrier(scope: .buffers) }\n        }",
        "fe_vt_groups",
    )
    fe = replace_exact(
        fe,
        "        if e > 0 {\n            enc.setComputePipelineState(pipelines.psoStEeLong(",
        "        if e > 0 {\n"
        "            if ablation.stageCounters, let cmd = diagnosticCommand {\n"
        "                enc.endEncoding()\n"
        "                enc = beginSampledPass(cmd, startIdx: 6)\n"
        "                lastEncoder = enc\n"
        "            }\n"
        "            enc.setComputePipelineState(pipelines.psoStEeLong(",
        "fe_sc_eel",
    )
    fe = replace_exact(
        fe,
        "            enc.dispatchThreadgroups(indirectBuffer: bufStIndirectArgs, indirectBufferOffset: cflSlot * 16,\n                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))\n            enc.memoryBarrier(scope: .buffers)\n\n            enc.setComputePipelineState(pipelines.psoStEe(",
        "            enc.dispatchThreadgroups(indirectBuffer: bufStIndirectArgs, indirectBufferOffset: cflSlot * 16,\n                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))\n"
        "            if ablation.stageCounters, let cmd = diagnosticCommand {\n"
        "                enc.endEncoding()\n"
        "                enc = beginSampledPass(cmd, startIdx: 8)\n"
        "                lastEncoder = enc\n"
        "            } else {\n"
        "                enc.memoryBarrier(scope: .buffers)\n"
        "            }\n\n            enc.setComputePipelineState(pipelines.psoStEe(",
        "fe_sc_ee",
    )
    fe = replace_exact(
        fe,
        "        let cmd = queue.makeCommandBuffer()!",
        "        let cmd = queue.makeCommandBuffer()!\n        diagnosticCommand = cmd",
        "fe_cmd",
    )
    fe = replace_exact(
        fe,
        "        enc.endEncoding()\n\n        // A skipped",
        "        (lastEncoder ?? enc).endEncoding()\n        lastEncoder = nil\n        diagnosticCommand = nil\n\n        // A skipped",
        "fe_end",
    )
    fe = replace_exact(
        fe,
        "            cmd.waitUntilCompleted()",
        "            cmd.waitUntilCompleted()\n"
        "            precondition(cmd.status == .completed, String(describing: cmd.error))\n"
        "            if ablation.stageCounters {\n"
        "                let startSample = lastCflRan ? 0 : 2\n"
        "                if let data = try? stSamples.resolveCounterRange(startSample..<10) {\n"
        "                    let stamps = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }\n"
        "                    stPassTicks[0] = lastCflRan ? (stamps[1] >= stamps[0] && stamps[1] != UInt64.max ? stamps[1] - stamps[0] : 0) : 0\n"
        "                    let off = lastCflRan ? 0 : -2\n"
        "                    for p in 1..<5 {\n"
        "                        let s0 = stamps[2 * p + off], s1 = stamps[2 * p + 1 + off]\n"
        "                        stPassTicks[p] = (s0 > 0 && s1 != UInt64.max && s1 >= s0) ? (s1 - s0) : 0\n"
        "                    }\n"
        "                }\n"
        "            }",
        "fe_resolve",
    )
    fe_path.write_text(fe)


if __name__ == "__main__":
    wt = Path(sys.argv[1]).resolve()
    patch_swift_package(wt)
    print(f"Prepared scratch ablation package at {wt}")
