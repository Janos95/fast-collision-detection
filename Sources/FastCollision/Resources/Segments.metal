#include <metal_stdlib>
using namespace metal;

constant uint SEG_BLOCK = 256u;
constant uint SEG_FANOUT = 4u;
constant uint SEG_MAX_LEVELS = 17u;

struct SegBox {
    float4 lo; // xyz = min, w = 0
    float4 hi; // xyz = max, w = 0
};

struct SegParams {
    uint segmentCount;
    uint numBlocks;
    uint histLen;
    uint histBlocks;
    uint shift;
    uint capacity;
    uint hasLabels;
    uint rootLevel;
    uint levelOffsets[SEG_MAX_LEVELS];
    uint levelSizes[SEG_MAX_LEVELS];
};

inline SegBox boxUnion(SegBox a, SegBox b) {
    return { float4(min(a.lo.xyz, b.lo.xyz), 0.0f), float4(max(a.hi.xyz, b.hi.xyz), 0.0f) };
}

inline bool boxOverlaps(SegBox a, SegBox b) {
    return all(a.lo.xyz <= b.hi.xyz) && all(a.hi.xyz >= b.lo.xyz);
}

inline float3 loadPos(device const float* x, uint i) {
    ulong base = ulong(i) * 3ul;
    return float3(x[base], x[base + 1ul], x[base + 2ul]);
}

// ============================================================================
// 1. Per-segment inflated AABBs + per-TG world-box reduction + counter clear
// ============================================================================
kernel void seg_bounds(
    constant SegParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    device const float* radii [[buffer(3)]],
    device SegBox* treeBoxes [[buffer(4)]],
    device SegBox* blockBoxes [[buffer(5)]],
    device atomic_uint* count32 [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&count32[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&count32[1], 0u, memory_order_relaxed);
    }

    float3 myLo(FLT_MAX), myHi(-FLT_MAX);
    if (gid < u.segmentCount) {
        ulong eBase = ulong(gid) * 2ul;
        float3 a = loadPos(pos, edges[eBase]);
        float3 b = loadPos(pos, edges[eBase + 1ul]);
        float r = radii[gid];
        float3 lo = min(a, b) - float3(r);
        float3 hi = max(a, b) + float3(r);
        // Conservative outward nudge (Metal lacks directed-rounding fsub/fadd).
        lo = fma(-abs(lo), float3(0x1p-22f), lo);
        hi = fma( abs(hi), float3(0x1p-22f), hi);
        treeBoxes[gid] = { float4(lo, 0.0f), float4(hi, 0.0f) };
        myLo = lo;
        myHi = hi;
    }

    float3 sgLo = simd_min(myLo);
    float3 sgHi = simd_max(myHi);
    threadgroup float3 sLo[8], sHi[8];
    if (lane == 0u) {
        sLo[sgId] = sgLo;
        sHi[sgId] = sgHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float3 lo = sLo[0], hi = sHi[0];
        for (uint s = 1u; s < 8u; ++s) {
            lo = min(lo, sLo[s]);
            hi = max(hi, sHi[s]);
        }
        blockBoxes[tgId] = { float4(lo, 0.0f), float4(hi, 0.0f) };
    }
}

kernel void seg_reduce_world(
    constant SegParams& u [[buffer(0)]],
    device const SegBox* blockBoxes [[buffer(1)]],
    device SegBox* worldBox [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float3 myLo(FLT_MAX), myHi(-FLT_MAX);
    for (uint i = lid; i < u.numBlocks; i += SEG_BLOCK) {
        SegBox b = blockBoxes[i];
        myLo = min(myLo, b.lo.xyz);
        myHi = max(myHi, b.hi.xyz);
    }
    float3 sgLo = simd_min(myLo);
    float3 sgHi = simd_max(myHi);
    threadgroup float3 sLo[8], sHi[8];
    if (lane == 0u) {
        sLo[sgId] = sgLo;
        sHi[sgId] = sgHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float3 lo = sLo[0], hi = sHi[0];
        for (uint s = 1u; s < 8u; ++s) {
            lo = min(lo, sLo[s]);
            hi = max(hi, sHi[s]);
        }
        worldBox[0] = { float4(lo, 0.0f), float4(hi, 0.0f) };
    }
}

// ============================================================================
// 2. 30-bit Morton codes
// ============================================================================
inline uint segSpread(float a, float b, float lo, float hi) {
    if (!(hi > lo)) return 0u;
    float mid = 0.5f * (a + b);
    float t = (mid - lo) / (hi - lo);
    uint v = uint(clamp(t * 1024.0f, 0.0f, 1023.0f));
    v = (v | (v << 16u)) & 0x030000ffu;
    v = (v | (v << 8u))  & 0x0300f00fu;
    v = (v | (v << 4u))  & 0x030c30c3u;
    return (v | (v << 2u)) & 0x09249249u;
}

kernel void seg_morton_keys(
    constant SegParams& u [[buffer(0)]],
    device const SegBox* treeBoxes [[buffer(1)]],
    device const SegBox* worldBox [[buffer(2)]],
    device uint* codes [[buffer(3)]],
    device uint* ids [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.segmentCount) return;
    SegBox b = treeBoxes[gid];
    SegBox w = worldBox[0];
    codes[gid] = segSpread(b.lo.x, b.hi.x, w.lo.x, w.hi.x)
               | (segSpread(b.lo.y, b.hi.y, w.lo.y, w.hi.y) << 1u)
               | (segSpread(b.lo.z, b.hi.z, w.lo.z, w.hi.z) << 2u);
    ids[gid] = gid;
}

// ============================================================================
// 3. Stable 4-bit GPU Radix Sort (8 passes = 32 bits, 256 threads/TG)
// ============================================================================
kernel void seg_radix_hist(
    constant SegParams& u [[buffer(0)]],
    device const uint* codes [[buffer(1)]],
    device uint* tgHist [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint localHist[16];
    if (lid < 16u) atomic_store_explicit(&localHist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid < u.segmentCount) {
        uint d = (codes[gid] >> u.shift) & 15u;
        atomic_fetch_add_explicit(&localHist[d], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 16u) {
        tgHist[lid * u.numBlocks + tgId] = atomic_load_explicit(&localHist[lid], memory_order_relaxed);
    }
}

kernel void seg_scan_blocks(
    constant SegParams& u [[buffer(0)]],
    device const uint* inBuf [[buffer(1)]],
    device uint* outBuf [[buffer(2)]],
    device uint* blockSums [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint val = (gid < u.histLen) ? inBuf[gid] : 0u;
    uint sgExcl = simd_prefix_exclusive_sum(val);
    uint sgTot = simd_shuffle(sgExcl + val, 31);
    threadgroup uint sgSums[8];
    if (lane == 0u) sgSums[sgId] = sgTot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgId == 0u) {
        uint s = (lane < 8u) ? sgSums[lane] : 0u;
        uint sExcl = simd_prefix_exclusive_sum(s);
        if (lane < 8u) sgSums[lane] = sExcl;
        if (lane == 7u) blockSums[tgId] = sExcl + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid < u.histLen) {
        outBuf[gid] = sgExcl + sgSums[sgId];
    }
}

kernel void seg_scan_block_sums(
    constant SegParams& u [[buffer(0)]],
    device uint* blockSums [[buffer(1)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint running = 0u;
    for (uint base = 0u; base < u.histBlocks; base += SEG_BLOCK) {
        uint idx = base + lid;
        uint val = (idx < u.histBlocks) ? blockSums[idx] : 0u;
        uint sgExcl = simd_prefix_exclusive_sum(val);
        uint sgTot = simd_shuffle(sgExcl + val, 31);
        threadgroup uint sgSums[8];
        if (lane == 0u) sgSums[sgId] = sgTot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint chunkTot = 0u;
        if (sgId == 0u) {
            uint s = (lane < 8u) ? sgSums[lane] : 0u;
            uint sExcl = simd_prefix_exclusive_sum(s);
            if (lane < 8u) sgSums[lane] = sExcl;
            chunkTot = simd_shuffle(sExcl + s, 7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idx < u.histBlocks) {
            blockSums[idx] = running + sgExcl + sgSums[sgId];
        }
        threadgroup uint sChunk;
        if (lid == 0u) sChunk = chunkTot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running += sChunk;
    }
}

kernel void seg_add_block_sums(
    constant SegParams& u [[buffer(0)]],
    device uint* outBuf [[buffer(1)]],
    device const uint* blockSums [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    if (gid < u.histLen) {
        outBuf[gid] += blockSums[tgId];
    }
}

kernel void seg_radix_scatter(
    constant SegParams& u [[buffer(0)]],
    device const uint* inCodes [[buffer(1)]],
    device const uint* inIds [[buffer(2)]],
    device const uint* tgOffsets [[buffer(3)]],
    device uint* outCodes [[buffer(4)]],
    device uint* outIds [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    bool active = (gid < u.segmentCount);
    uint code = active ? inCodes[gid] : 0u;
    uint id = active ? inIds[gid] : 0u;
    uint myDigit = active ? ((code >> u.shift) & 15u) : 16u;

    threadgroup uint sgDigitCounts[8][16];
    uint laneMaskLt = (1u << lane) - 1u;
    uint mySgRank = 0u;
    for (uint d = 0u; d < 16u; ++d) {
        uint mask = uint(simd_vote::vote_t(simd_ballot(myDigit == d)));
        if (lane == 0u) sgDigitCounts[sgId][d] = popcount(mask);
        if (myDigit == d) mySgRank = popcount(mask & laneMaskLt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 16u) {
        uint sum = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            uint c = sgDigitCounts[s][lid];
            sgDigitCounts[s][lid] = sum;
            sum += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint dst = tgOffsets[myDigit * u.numBlocks + tgId] + sgDigitCounts[sgId][myDigit] + mySgRank;
        outCodes[dst] = code;
        outIds[dst] = id;
    }
}

// ============================================================================
// 4. Bottom-up implicit 4-ary BVH build
// ============================================================================
struct BuildLevelParams {
    uint srcOffset;
    uint srcCount;
    uint dstOffset;
    uint useOrder;
};

kernel void seg_build_level(
    constant BuildLevelParams& bp [[buffer(0)]],
    device SegBox* treeBoxes [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint first = gid * SEG_FANOUT;
    if (first >= bp.srcCount) return;
    uint end = min(bp.srcCount, first + SEG_FANOUT);
    uint idx0 = bp.useOrder ? order[first] : (bp.srcOffset + first);
    SegBox box = treeBoxes[idx0];
    for (uint j = first + 1u; j < end; ++j) {
        uint idx = bp.useOrder ? order[j] : (bp.srcOffset + j);
        box = boxUnion(box, treeBoxes[idx]);
    }
    treeBoxes[bp.dstOffset + gid] = box;
}

// ============================================================================
// 5. Double-float exact division-free narrow phase + stackless 4-ary traversal
// ============================================================================
// Double-float (hi + lo) using hardware FMA gives ~48-bit mantissa accuracy in Metal.
struct df { float hi, lo; };

inline df df_from(float a) { return { a, 0.0f }; }

inline df two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return { s, e };
}

inline df df_add(df a, df b) {
    df s = two_sum(a.hi, b.hi);
    df t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    df v = two_sum(s.hi, s.lo);
    v.lo += t.lo;
    return two_sum(v.hi, v.lo);
}

inline df df_sub(df a, df b) { return df_add(a, { -b.hi, -b.lo }); }

inline df df_mul(df a, df b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p);
    e = fma(a.hi, b.lo, e);
    e = fma(a.lo, b.hi, e);
    return two_sum(p, e);
}

inline bool df_le(df a, df b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo); }
inline bool df_lt(df a, df b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }
inline bool df_gt(df a, df b) { return df_lt(b, a); }
inline bool df_ge(df a, df b) { return df_le(b, a); }

struct df3 { df x, y, z; };

inline df3 df3_sub_f(float3 a, float3 b) {
    return { two_sum(a.x, -b.x), two_sum(a.y, -b.y), two_sum(a.z, -b.z) };
}

inline df3 df3_sub(df3 a, df3 b) {
    return { df_sub(a.x, b.x), df_sub(a.y, b.y), df_sub(a.z, b.z) };
}

inline df df3_dot(df3 a, df3 b) {
    return df_add(df_add(df_mul(a.x, b.x), df_mul(a.y, b.y)), df_mul(a.z, b.z));
}

inline df3 df3_cross(df3 a, df3 b) {
    return {
        df_sub(df_mul(a.y, b.z), df_mul(a.z, b.y)),
        df_sub(df_mul(a.z, b.x), df_mul(a.x, b.z)),
        df_sub(df_mul(a.x, b.y), df_mul(a.y, b.x))
    };
}

inline bool endpointWithin(df3 w, df3 u, df rr) {
    df zero = df_from(0.0f);
    df t = df3_dot(w, u);
    if (df_le(t, zero)) return df_le(df3_dot(w, w), rr);
    df uu = df3_dot(u, u);
    if (df_ge(t, uu)) {
        df3 d = df3_sub(w, u);
        return df_le(df3_dot(d, d), rr);
    }
    df3 area = df3_cross(w, u);
    return df_le(df3_dot(area, area), df_mul(rr, uu));
}

inline bool closeEnough(float3 a, float3 b, float3 c, float3 d, float r1, float r2) {
    df3 u = df3_sub_f(b, a);
    df3 v = df3_sub_f(d, c);
    df3 w = df3_sub_f(c, a);
    df rad = two_sum(r1, r2);
    df rr = df_mul(rad, rad);

    if (endpointWithin(w, u, rr)
        || endpointWithin(df3_sub_f(d, a), u, rr)
        || endpointWithin(df3_sub_f(a, c), v, rr)
        || endpointWithin(df3_sub_f(b, c), v, rr)) {
        return true;
    }

    df3 normal = df3_cross(u, v);
    df den = df3_dot(normal, normal);
    df zero = df_from(0.0f);
    if (den.hi == 0.0f && den.lo == 0.0f) return false;

    df s = df3_dot(df3_cross(w, v), normal);
    df t = df3_dot(df3_cross(w, u), normal);
    if (df_lt(s, zero) || df_gt(s, den) || df_lt(t, zero) || df_gt(t, den)) return false;

    df h = df3_dot(w, normal);
    return df_le(df_mul(h, h), df_mul(rr, den));
}

kernel void seg_traverse(
    constant SegParams& u [[buffer(0)]],
    device const SegBox* treeBoxes [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* edges [[buffer(3)]],
    device const float* radii [[buffer(4)]],
    device const uint* labels [[buffer(5)]],
    device const float* pos [[buffer(6)]],
    device uint* pairs [[buffer(7)]],
    device atomic_uint* count32 [[buffer(8)]],
    uint rank [[thread_position_in_grid]]
) {
    if (rank >= u.segmentCount) return;
    uint i = order[rank];
    ulong ei = ulong(i) * 2ul;
    uint a = edges[ei], b = edges[ei + 1ul];
    SegBox query = treeBoxes[i];
    float3 pa = loadPos(pos, a);
    float3 pb = loadPos(pos, b);
    float ri = radii[i];
    uint li = u.hasLabels ? labels[i] : 0u;

    uint level = u.rootLevel;
    uint node = 0u;
    for (;;) {
        if (level > 0u) {
            uint firstRank = uint(ulong(rank) >> (2u * level));
            if (node >= firstRank && boxOverlaps(query, treeBoxes[u.levelOffsets[level] + node])) {
                node *= SEG_FANOUT;
                --level;
                continue;
            }
        } else if (node > rank) {
            uint j = order[node];
            ulong ej = ulong(j) * 2ul;
            uint c = edges[ej], d = edges[ej + 1ul];
            if (a != c && a != d && b != c && b != d
                && (!u.hasLabels || li != labels[j])
                && boxOverlaps(query, treeBoxes[j])
                && closeEnough(pa, pb, loadPos(pos, c), loadPos(pos, d), ri, radii[j])) {
                uint lo = atomic_fetch_add_explicit(&count32[0], 1u, memory_order_relaxed);
                uint hi = (lo == 0xffffffffu)
                    ? (atomic_fetch_add_explicit(&count32[1], 1u, memory_order_relaxed) + 1u)
                    : atomic_load_explicit(&count32[1], memory_order_relaxed);
                ulong slot = (ulong(hi) << 32ul) | ulong(lo);
                if (slot < ulong(u.capacity)) {
                    pairs[2ul * slot] = min(i, j);
                    pairs[2ul * slot + 1ul] = max(i, j);
                }
            }
        }
        while (level < u.rootLevel && ((node + 1u) % SEG_FANOUT == 0u || node + 1u == u.levelSizes[level])) {
            node /= SEG_FANOUT;
            ++level;
        }
        if (level == u.rootLevel) return;
        ++node;
    }
}
