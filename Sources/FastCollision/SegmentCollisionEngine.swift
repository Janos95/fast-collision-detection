import Foundation
import Metal

/// Result of a synchronous Metal indexed-segment overlap query.
public struct SegmentOverlapResult {
    /// Interleaved unordered segment index pairs `(a < b)` up to `capacity` (`2 * min(capacity, totalCount)` entries).
    public let pairs: [UInt32]
    /// Full count of overlapping pairs, including any overflow beyond `capacity`.
    /// In temporal mode, `UInt64.max` flags meshlet cache overflow (increase `budget` or fall back to stateless).
    public let totalCount: UInt64
    /// True if temporal meshlet neighbor budget overflowed (`totalCount == UInt64.max`).
    public var overflowed: Bool { totalCount == UInt64.max }
    /// GPU execution time in milliseconds.
    public let gpuMs: Double
}

/// Conservative 8×8 segment-meshlet candidate tile (matches CUDA `FcdSegmentTile`).
/// A set bit `(8 * i + j)` in `mask` denotes a candidate between `first + i` and `second + j`.
public struct SegmentTile {
    public var first: UInt32
    public var second: UInt32
    public var mask: UInt64

    public init(first: UInt32 = 0, second: UInt32 = 0, mask: UInt64 = 0) {
        self.first = first
        self.second = second
        self.mask = mask
    }
}

/// Result of a synchronous Metal temporal candidate-tile broad-phase query.
public struct SegmentCandidatesResult {
    /// Nonempty 8×8 candidate tiles up to `capacity`.
    public let tiles: [SegmentTile]
    /// Full tile count, or `UInt32.max` if temporal meshlet neighbor budget overflowed.
    public let totalCount: UInt32
    /// True if temporal meshlet neighbor budget overflowed (`totalCount == UInt32.max`).
    public var overflowed: Bool { totalCount == UInt32.max }
    /// GPU execution time in milliseconds.
    public let gpuMs: Double
}

private final class SegmentPipelines {
    private static let cache = NSCache<NSString, SegmentPipelines>()
    private static let lock = NSLock()

    static func load(device: MTLDevice) throws -> SegmentPipelines {
        let key = "\(ObjectIdentifier(device))" as NSString
        if let existing = cache.object(forKey: key) { return existing }
        lock.lock()
        defer { lock.unlock() }
        if let existing = cache.object(forKey: key) { return existing }
        let created = try SegmentPipelines(device: device)
        cache.setObject(created, forKey: key)
        return created
    }

    let bounds, reduceWorld, mortonKeys: MTLComputePipelineState
    let radixHist, scanBlocks, scanBlockSums, addBlockSums, radixScatter: MTLComputePipelineState
    let buildLevel, traverse: MTLComputePipelineState
    let temporalTickBounds, temporalRefresh, temporalDiscover: MTLComputePipelineState
    let temporalCompact, temporalRecheck, temporalCheckOverflow: MTLComputePipelineState

    private init(device: MTLDevice) throws {
        guard let url = Bundle.module.url(forResource: "Segments", withExtension: "metal") else {
            throw NSError(domain: "FastCollision", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled Segments.metal"])
        }
        let src = try String(contentsOf: url, encoding: .utf8)
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        // Safe IEEE math is required so double-float error-free transformations (two_sum / fma) are preserved.
        if #available(macOS 15.0, *) { opts.mathMode = .safe } else { opts.fastMathEnabled = false }
        let lib = try device.makeLibrary(source: src, options: opts)
        func pso(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        bounds        = try pso("seg_bounds")
        reduceWorld   = try pso("seg_reduce_world")
        mortonKeys    = try pso("seg_morton_keys")
        radixHist     = try pso("seg_radix_hist")
        scanBlocks    = try pso("seg_scan_blocks")
        scanBlockSums = try pso("seg_scan_block_sums")
        addBlockSums  = try pso("seg_add_block_sums")
        radixScatter  = try pso("seg_radix_scatter")
        buildLevel    = try pso("seg_build_level")
        traverse      = try pso("seg_traverse")
        temporalTickBounds    = try pso("seg_temporal_tick_and_bounds")
        temporalRefresh       = try pso("seg_temporal_refresh")
        temporalDiscover      = try pso("seg_temporal_discover")
        temporalCompact       = try pso("seg_temporal_compact")
        temporalRecheck       = try pso("seg_temporal_recheck")
        temporalCheckOverflow = try pso("seg_temporal_check_overflow")
    }
}

private struct SegParamsHost {
    var segmentCount: UInt32 = 0
    var numBlocks: UInt32 = 0
    var histLen: UInt32 = 0
    var histBlocks: UInt32 = 0
    var shift: UInt32 = 0
    var capacity: UInt32 = 0
    var hasLabels: UInt32 = 0
    var rootLevel: UInt32 = 0
    var levelOffsets: (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    var levelSizes: (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
}

private struct BuildLevelParamsHost {
    var srcOffset: UInt32
    var srcCount: UInt32
    var dstOffset: UInt32
    var useOrder: UInt32
}

private struct SegTemporalParamsHost {
    var segmentCount: UInt32
    var groups: UInt32
    var budget: UInt32
    var padding: Float
    var hasLabels: UInt32
    var capacity: UInt32
    var pairsMode: UInt32
    var _pad: UInt32 = 0
}

private struct TemporalState {
    let groups: UInt32
    let budget: UInt32
    let padding: Float
    let bufLoose: MTLBuffer
    let bufGroupBox: MTLBuffer
    let bufStamp: MTLBuffer
    let bufClock: MTLBuffer
    let bufDegree: MTLBuffer
    let bufRows: MTLBuffer
    let bufActive: MTLBuffer
    let bufNumActive: MTLBuffer
}

/// Standalone Metal GPU overlap detector for indexed line segments with per-segment radii.
///
/// Mirrors the CUDA `fcd_cuda_segments_*` API: rebuilds a Morton-ordered 4-ary BVH on the GPU,
/// excludes shared vertex indices, optionally filters to cross-body pairs (`bodyIds[i] != bodyIds[j]`),
/// and runs an exact division-free double-float narrow phase (handling parallel, tangent, and
/// zero-length segments).
public final class SegmentCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let vertexCount: Int
    public let segmentCount: Int

    private let pipelines: SegmentPipelines
    private let bufEdges: MTLBuffer
    private let bufRadii: MTLBuffer
    private let bufLabels: MTLBuffer
    private let bufTreeBoxes: MTLBuffer
    private let bufBlockBoxes: MTLBuffer
    private let bufWorldBox: MTLBuffer
    private let bufCodesA: MTLBuffer
    private let bufCodesB: MTLBuffer
    private let bufIdsA: MTLBuffer
    private let bufIdsB: MTLBuffer
    private let bufHist: MTLBuffer
    private let bufHistOffsets: MTLBuffer
    private let bufHistBlockSums: MTLBuffer
    private let bufDummyPairs: MTLBuffer

    private var baseParams = SegParamsHost()
    private var levelOffsetsArr: [UInt32] = []
    private var levelSizesArr: [UInt32] = []

    // Standalone synchronous buffers
    private var bufStandalonePos: MTLBuffer?
    private var bufStandalonePairs: MTLBuffer?
    private var bufStandaloneTiles: MTLBuffer?
    private let bufStandaloneCount: MTLBuffer
    private let bufStandaloneTileCount: MTLBuffer
    private var temporal: TemporalState?

    /// Whether temporal motion-bounded meshlet caching has been enabled.
    public var isTemporalEnabled: Bool { temporal != nil }

    public init(
        device: MTLDevice,
        queue: MTLCommandQueue? = nil,
        vertexCount: Int,
        endpoints: [UInt32],
        radii: [Float],
        bodyIds: [UInt32]? = nil
    ) throws {
        let segCount = radii.count
        guard vertexCount > 0, segCount > 0, segCount <= (1 << 20),
              endpoints.count == segCount * 2 else {
            throw NSError(domain: "FastCollision", code: 11,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid segment counts or endpoints array length"])
        }
        if let bodyIds, bodyIds.count != segCount {
            throw NSError(domain: "FastCollision", code: 12,
                          userInfo: [NSLocalizedDescriptionKey: "bodyIds must have one entry per segment"])
        }
        for i in 0..<segCount {
            let a = Int(endpoints[i * 2]), b = Int(endpoints[i * 2 + 1])
            let r = radii[i]
            guard a < vertexCount, b < vertexCount, r.isFinite, r >= 0 else {
                throw NSError(domain: "FastCollision", code: 13,
                              userInfo: [NSLocalizedDescriptionKey: "Invalid endpoint index or non-finite/negative radius at segment \(i)"])
            }
        }

        self.device = device
        self.queue = queue ?? device.makeCommandQueue()!
        self.vertexCount = vertexCount
        self.segmentCount = segCount
        self.pipelines = try SegmentPipelines.load(device: device)

        let block = 256
        let numBlocks = max(1, (segCount + block - 1) / block)
        let histLen = 16 * numBlocks
        let histBlocks = max(1, (histLen + block - 1) / block)

        var offsets: [UInt32] = []
        var sizes: [UInt32] = []
        var totalNodes: UInt32 = 0
        var m = UInt32(segCount)
        while true {
            offsets.append(totalNodes)
            sizes.append(m)
            totalNodes += m
            if m == 1 { break }
            m = (m + 3) / 4
        }
        self.levelOffsetsArr = offsets
        self.levelSizesArr = sizes

        baseParams.segmentCount = UInt32(segCount)
        baseParams.numBlocks = UInt32(numBlocks)
        baseParams.histLen = UInt32(histLen)
        baseParams.histBlocks = UInt32(histBlocks)
        baseParams.hasLabels = (bodyIds != nil) ? 1 : 0
        baseParams.rootLevel = UInt32(sizes.count - 1)
        withUnsafeMutablePointer(to: &baseParams.levelOffsets) { ptr in
            ptr.withMemoryRebound(to: UInt32.self, capacity: 17) { p in
                for i in 0..<offsets.count { p[i] = offsets[i] }
            }
        }
        withUnsafeMutablePointer(to: &baseParams.levelSizes) { ptr in
            ptr.withMemoryRebound(to: UInt32.self, capacity: 17) { p in
                for i in 0..<sizes.count { p[i] = sizes[i] }
            }
        }

        func makeBuf<T>(_ arr: [T]) -> MTLBuffer {
            let len = max(16, arr.count * MemoryLayout<T>.stride)
            let b = device.makeBuffer(length: len, options: .storageModeShared)!
            arr.withUnsafeBytes { raw in
                if let src = raw.baseAddress, raw.count > 0 {
                    b.contents().copyMemory(from: src, byteCount: raw.count)
                }
            }
            return b
        }
        func makeZeroBuf(_ bytes: Int, priv: Bool = true) -> MTLBuffer {
            let opts: MTLResourceOptions = priv ? .storageModePrivate : .storageModeShared
            return device.makeBuffer(length: max(16, bytes), options: opts)!
        }

        bufEdges         = makeBuf(endpoints)
        bufRadii         = makeBuf(radii)
        bufLabels        = bodyIds.map { makeBuf($0) } ?? makeZeroBuf(16, priv: false)
        bufTreeBoxes     = makeZeroBuf(Int(totalNodes) * 32)
        bufBlockBoxes    = makeZeroBuf(numBlocks * 32)
        bufWorldBox      = makeZeroBuf(32)
        bufCodesA        = makeZeroBuf(segCount * 4)
        bufCodesB        = makeZeroBuf(segCount * 4)
        bufIdsA          = makeZeroBuf(segCount * 4)
        bufIdsB          = makeZeroBuf(segCount * 4)
        bufHist          = makeZeroBuf(histLen * 4)
        bufHistOffsets   = makeZeroBuf(histLen * 4)
        bufHistBlockSums = makeZeroBuf(histBlocks * 4)
        bufDummyPairs    = makeZeroBuf(16)
        bufStandaloneCount = makeZeroBuf(16, priv: false)
        bufStandaloneTileCount = makeZeroBuf(16, priv: false)
    }

    /// Enable optional motion-bounded 8-segment meshlet caching (mirrors `fcd_cuda_segments_enable_temporal`).
    /// Call once before encoding temporal candidate or overlap queries.
    /// - Parameters:
    ///   - padding: Non-negative world-unit envelope padding to amortize refreshes over small motion.
    ///   - budget: Maximum cached neighboring meshlets per meshlet (clamped to `groups`).
    public func enableTemporal(padding: Float, budget: UInt32) throws {
        guard temporal == nil else {
            throw NSError(domain: "FastCollision", code: 14,
                          userInfo: [NSLocalizedDescriptionKey: "Temporal meshlet caching is already enabled"])
        }
        guard padding.isFinite, padding >= 0, budget > 0 else {
            throw NSError(domain: "FastCollision", code: 15,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid temporal padding or budget"])
        }
        let groups = UInt32((segmentCount + 7) / 8)
        let clampedBudget = min(groups, budget)
        guard UInt64(clampedBudget) < UInt64(UInt32.max) / UInt64(groups) else {
            throw NSError(domain: "FastCollision", code: 16,
                          userInfo: [NSLocalizedDescriptionKey: "Temporal cache size overflow"])
        }
        let totalSlots = Int(groups) * Int(clampedBudget)
        func makeZeroShared(_ bytes: Int) -> MTLBuffer {
            let len = max(16, bytes)
            let b = device.makeBuffer(length: len, options: .storageModeShared)!
            memset(b.contents(), 0, len)
            return b
        }
        func makePriv(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(16, bytes), options: .storageModePrivate)!
        }
        temporal = TemporalState(
            groups: groups,
            budget: clampedBudget,
            padding: padding,
            bufLoose: makePriv(segmentCount * 32),
            bufGroupBox: makePriv(Int(groups) * 32),
            bufStamp: makeZeroShared(Int(groups) * 8),
            bufClock: makeZeroShared(16),
            bufDegree: makePriv(Int(groups) * 4),
            bufRows: makePriv(totalSlots * MemoryLayout<SegmentTile>.stride),
            bufActive: makePriv(totalSlots * MemoryLayout<SegmentTile>.stride),
            bufNumActive: makePriv(16)
        )
    }

    /// Encode segment overlap detection directly into a caller's `MTLComputeCommandEncoder`.
    /// `countBuffer` receives a 64-bit unsigned integer (two consecutive `UInt32` words, little-endian)
    /// holding the full overlap count, including any pairs beyond `capacity`.
    public func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        pairs bufPairs: MTLBuffer?,
        capacity: UInt32,
        countBuffer bufCount: MTLBuffer
    ) {
        let block = 256
        var u = baseParams
        u.capacity = capacity
        let segTgs = Int(u.numBlocks)
        let histTgs = Int(u.histBlocks)

        // 1. Per-segment inflated AABBs + block-level world-box reduction + counter clear
        enc.setComputePipelineState(pipelines.bounds)
        enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
        enc.setBuffer(bufPos, offset: 0, index: 1)
        enc.setBuffer(bufEdges, offset: 0, index: 2)
        enc.setBuffer(bufRadii, offset: 0, index: 3)
        enc.setBuffer(bufTreeBoxes, offset: 0, index: 4)
        enc.setBuffer(bufBlockBoxes, offset: 0, index: 5)
        enc.setBuffer(bufCount, offset: 0, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: segTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 2. Final world-box reduction
        enc.setComputePipelineState(pipelines.reduceWorld)
        enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
        enc.setBuffer(bufBlockBoxes, offset: 0, index: 1)
        enc.setBuffer(bufWorldBox, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 3. 30-bit Morton codes
        enc.setComputePipelineState(pipelines.mortonKeys)
        enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
        enc.setBuffer(bufTreeBoxes, offset: 0, index: 1)
        enc.setBuffer(bufWorldBox, offset: 0, index: 2)
        enc.setBuffer(bufCodesA, offset: 0, index: 3)
        enc.setBuffer(bufIdsA, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: segTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 4. 8-pass 4-bit GPU radix sort (32 bits -> sorted IDs end in bufIdsA after 8 passes)
        var inCodes = bufCodesA, outCodes = bufCodesB
        var inIds = bufIdsA, outIds = bufIdsB
        for pass in 0..<8 {
            u.shift = UInt32(pass * 4)

            enc.setComputePipelineState(pipelines.radixHist)
            enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
            enc.setBuffer(inCodes, offset: 0, index: 1)
            enc.setBuffer(bufHist, offset: 0, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: segTgs, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(pipelines.scanBlocks)
            enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
            enc.setBuffer(bufHist, offset: 0, index: 1)
            enc.setBuffer(bufHistOffsets, offset: 0, index: 2)
            enc.setBuffer(bufHistBlockSums, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: histTgs, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            if histTgs > 1 {
                enc.setComputePipelineState(pipelines.scanBlockSums)
                enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
                enc.setBuffer(bufHistBlockSums, offset: 0, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                enc.setComputePipelineState(pipelines.addBlockSums)
                enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
                enc.setBuffer(bufHistOffsets, offset: 0, index: 1)
                enc.setBuffer(bufHistBlockSums, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: histTgs, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }

            enc.setComputePipelineState(pipelines.radixScatter)
            enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
            enc.setBuffer(inCodes, offset: 0, index: 1)
            enc.setBuffer(inIds, offset: 0, index: 2)
            enc.setBuffer(bufHistOffsets, offset: 0, index: 3)
            enc.setBuffer(outCodes, offset: 0, index: 4)
            enc.setBuffer(outIds, offset: 0, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: segTgs, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            swap(&inCodes, &outCodes)
            swap(&inIds, &outIds)
        }
        let sortedOrder = inIds

        // 5. Bottom-up 4-ary BVH build
        if levelSizesArr.count > 1 {
            for lvl in 1..<levelSizesArr.count {
                var bp = BuildLevelParamsHost(
                    srcOffset: levelOffsetsArr[lvl - 1],
                    srcCount: levelSizesArr[lvl - 1],
                    dstOffset: levelOffsetsArr[lvl],
                    useOrder: lvl == 1 ? 1 : 0
                )
                let dstTgs = max(1, (Int(levelSizesArr[lvl]) + block - 1) / block)
                enc.setComputePipelineState(pipelines.buildLevel)
                enc.setBytes(&bp, length: MemoryLayout<BuildLevelParamsHost>.stride, index: 0)
                enc.setBuffer(bufTreeBoxes, offset: 0, index: 1)
                enc.setBuffer(sortedOrder, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: dstTgs, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }
        }

        // 6. Stackless 4-ary BVH traversal + double-float narrow phase
        let traverseBlock = 128
        let traverseTgs = max(1, (segmentCount + traverseBlock - 1) / traverseBlock)
        enc.setComputePipelineState(pipelines.traverse)
        enc.setBytes(&u, length: MemoryLayout<SegParamsHost>.stride, index: 0)
        enc.setBuffer(bufTreeBoxes, offset: 0, index: 1)
        enc.setBuffer(sortedOrder, offset: 0, index: 2)
        enc.setBuffer(bufEdges, offset: 0, index: 3)
        enc.setBuffer(bufRadii, offset: 0, index: 4)
        enc.setBuffer(bufLabels, offset: 0, index: 5)
        enc.setBuffer(bufPos, offset: 0, index: 6)
        enc.setBuffer(bufPairs ?? bufDummyPairs, offset: 0, index: 7)
        enc.setBuffer(bufCount, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: traverseTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: traverseBlock, height: 1, depth: 1))
    }

    /// Synchronous convenience path for host positions (`[vertexCount * 3]`).
    /// Pass `capacity == 0` for count-only queries.
    public func detect(positions: [Float], capacity: UInt32) -> SegmentOverlapResult {
        precondition(positions.count == vertexCount * 3, "positions must have 3 * vertexCount floats")
        let posBytes = max(16, positions.count * 4)
        if bufStandalonePos == nil || bufStandalonePos!.length < posBytes {
            bufStandalonePos = device.makeBuffer(length: posBytes, options: .storageModeShared)!
        }
        positions.withUnsafeBytes { raw in
            bufStandalonePos!.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        let pairBytes = max(16, Int(capacity) * 2 * 4)
        if capacity > 0 && (bufStandalonePairs == nil || bufStandalonePairs!.length < pairBytes) {
            bufStandalonePairs = device.makeBuffer(length: pairBytes, options: .storageModeShared)!
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        encodeDetect(
            encoder: enc,
            positions: bufStandalonePos!,
            pairs: capacity > 0 ? bufStandalonePairs : nil,
            capacity: capacity,
            countBuffer: bufStandaloneCount
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let total = bufStandaloneCount.contents().assumingMemoryBound(to: UInt64.self).pointee
        let written = Int(min(UInt64(capacity), total))
        var outPairs = [UInt32](repeating: 0, count: written * 2)
        if written > 0, let pBuf = bufStandalonePairs {
            outPairs.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: pBuf.contents(), count: written * 2 * 4))
            }
        }
        return SegmentOverlapResult(pairs: outPairs, totalCount: total, gpuMs: gpuMs)
    }

    private func encodeTemporalInternal(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        tiles bufTiles: MTLBuffer?,
        pairs bufPairs: MTLBuffer?,
        capacity: UInt32,
        tileCountBuffer bufTileCount: MTLBuffer,
        pairCountBuffer bufPairCount: MTLBuffer?,
        pairsMode: Bool
    ) throws {
        guard let t = temporal else {
            throw NSError(domain: "FastCollision", code: 17,
                          userInfo: [NSLocalizedDescriptionKey: "Call enableTemporal(padding:budget:) before temporal queries"])
        }
        let compactCap: UInt32 = pairsMode ? (t.groups * t.budget) : capacity
        let outTilesBuf: MTLBuffer = pairsMode ? t.bufActive : (bufTiles ?? bufDummyPairs)
        let outTileCountBuf: MTLBuffer = pairsMode ? t.bufNumActive : bufTileCount
        let outPairCountBuf: MTLBuffer = bufPairCount ?? bufDummyPairs

        var tp = SegTemporalParamsHost(
            segmentCount: UInt32(segmentCount),
            groups: t.groups,
            budget: t.budget,
            padding: t.padding,
            hasLabels: baseParams.hasLabels,
            capacity: compactCap,
            pairsMode: pairsMode ? 1 : 0
        )

        let block = 128
        let segTgs = max(1, (segmentCount + block - 1) / block)
        let refreshTgs = max(1, (Int(t.groups) * 8 + block - 1) / block)
        let compactTgs = max(1, (Int(t.groups) + (block / 32) - 1) / (block / 32))
        let overflowTgs = max(1, (Int(t.groups) + block - 1) / block)

        // 1. Increment device clock, reset counters, and compute tight segment AABBs
        enc.setComputePipelineState(pipelines.temporalTickBounds)
        enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        enc.setBuffer(bufPos, offset: 0, index: 1)
        enc.setBuffer(bufEdges, offset: 0, index: 2)
        enc.setBuffer(bufRadii, offset: 0, index: 3)
        enc.setBuffer(bufTreeBoxes, offset: 0, index: 4)
        enc.setBuffer(t.bufClock, offset: 0, index: 5)
        enc.setBuffer(outTileCountBuf, offset: 0, index: 6)
        enc.setBuffer(outPairCountBuf, offset: 0, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: segTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 2. Refresh escaped meshlet envelopes (8-lane sub-group per meshlet)
        enc.setComputePipelineState(pipelines.temporalRefresh)
        enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        enc.setBuffer(bufTreeBoxes, offset: 0, index: 1)
        enc.setBuffer(t.bufLoose, offset: 0, index: 2)
        enc.setBuffer(t.bufGroupBox, offset: 0, index: 3)
        enc.setBuffer(t.bufStamp, offset: 0, index: 4)
        enc.setBuffer(t.bufClock, offset: 0, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: refreshTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 3. Discover neighbors and 64-bit conservative pair masks for refreshed meshlets
        enc.setComputePipelineState(pipelines.temporalDiscover)
        enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        enc.setBuffer(t.bufLoose, offset: 0, index: 1)
        enc.setBuffer(t.bufGroupBox, offset: 0, index: 2)
        enc.setBuffer(t.bufStamp, offset: 0, index: 3)
        enc.setBuffer(t.bufClock, offset: 0, index: 4)
        enc.setBuffer(t.bufDegree, offset: 0, index: 5)
        enc.setBuffer(t.bufRows, offset: 0, index: 6)
        enc.setBuffer(bufEdges, offset: 0, index: 7)
        enc.setBuffer(bufLabels, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: Int(t.groups), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 4. Compact live owned candidate tiles
        enc.setComputePipelineState(pipelines.temporalCompact)
        enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        enc.setBuffer(t.bufStamp, offset: 0, index: 1)
        enc.setBuffer(t.bufDegree, offset: 0, index: 2)
        enc.setBuffer(t.bufRows, offset: 0, index: 3)
        enc.setBuffer(outTilesBuf, offset: 0, index: 4)
        enc.setBuffer(outTileCountBuf, offset: 0, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: compactTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        // 5. Exact narrow-phase recheck of populated tile bits (pairs mode only)
        if pairsMode {
            tp.capacity = capacity
            let recheckTgs = max(1, min(256, Int(t.groups)))
            enc.setComputePipelineState(pipelines.temporalRecheck)
            enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
            enc.setBuffer(outTilesBuf, offset: 0, index: 1)
            enc.setBuffer(outTileCountBuf, offset: 0, index: 2)
            enc.setBuffer(bufPos, offset: 0, index: 3)
            enc.setBuffer(bufEdges, offset: 0, index: 4)
            enc.setBuffer(bufRadii, offset: 0, index: 5)
            enc.setBuffer(bufTreeBoxes, offset: 0, index: 6)
            enc.setBuffer(bufPairs ?? bufDummyPairs, offset: 0, index: 7)
            enc.setBuffer(outPairCountBuf, offset: 0, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: recheckTgs, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        // 6. Flag cache overflow (UINT32_MAX for candidates, UINT64_MAX for pairs)
        enc.setComputePipelineState(pipelines.temporalCheckOverflow)
        enc.setBytes(&tp, length: MemoryLayout<SegTemporalParamsHost>.stride, index: 0)
        enc.setBuffer(t.bufDegree, offset: 0, index: 1)
        enc.setBuffer(outTileCountBuf, offset: 0, index: 2)
        enc.setBuffer(outPairCountBuf, offset: 0, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: overflowTgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: block, height: 1, depth: 1))
    }

    /// Encode conservative temporal candidate-tile broad phase (mirrors `fcd_cuda_segments_candidates`).
    /// `countBuffer` receives a `UInt32` tile count, or `UInt32.max` on cache overflow.
    public func encodeCandidates(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        tiles bufTiles: MTLBuffer?,
        capacity: UInt32,
        countBuffer bufCount: MTLBuffer
    ) throws {
        guard capacity == 0 || bufTiles != nil else {
            throw NSError(domain: "FastCollision", code: 18,
                          userInfo: [NSLocalizedDescriptionKey: "tiles buffer must be non-nil when capacity > 0"])
        }
        try encodeTemporalInternal(
            encoder: enc,
            positions: bufPos,
            tiles: bufTiles,
            pairs: nil,
            capacity: capacity,
            tileCountBuffer: bufCount,
            pairCountBuffer: nil,
            pairsMode: false
        )
    }

    /// Encode temporal exact overlap query (mirrors `fcd_cuda_segments_encode_temporal`).
    /// `countBuffer` receives a 64-bit unsigned integer pair count, or `UInt64.max` on cache overflow.
    public func encodeTemporalDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        pairs bufPairs: MTLBuffer?,
        capacity: UInt32,
        countBuffer bufCount: MTLBuffer
    ) throws {
        guard capacity == 0 || bufPairs != nil else {
            throw NSError(domain: "FastCollision", code: 19,
                          userInfo: [NSLocalizedDescriptionKey: "pairs buffer must be non-nil when capacity > 0"])
        }
        try encodeTemporalInternal(
            encoder: enc,
            positions: bufPos,
            tiles: nil,
            pairs: bufPairs,
            capacity: capacity,
            tileCountBuffer: bufDummyPairs,
            pairCountBuffer: bufCount,
            pairsMode: true
        )
    }

    /// Synchronous convenience path for temporal candidate tiles (`[vertexCount * 3]` host positions).
    public func detectCandidates(positions: [Float], capacity: UInt32) throws -> SegmentCandidatesResult {
        precondition(positions.count == vertexCount * 3, "positions must have 3 * vertexCount floats")
        guard isTemporalEnabled else {
            throw NSError(domain: "FastCollision", code: 17,
                          userInfo: [NSLocalizedDescriptionKey: "Call enableTemporal(padding:budget:) before temporal queries"])
        }
        let posBytes = max(16, positions.count * 4)
        if bufStandalonePos == nil || bufStandalonePos!.length < posBytes {
            bufStandalonePos = device.makeBuffer(length: posBytes, options: .storageModeShared)!
        }
        positions.withUnsafeBytes { raw in
            bufStandalonePos!.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        let tileStride = MemoryLayout<SegmentTile>.stride
        let tileBytes = max(16, Int(capacity) * tileStride)
        if capacity > 0 && (bufStandaloneTiles == nil || bufStandaloneTiles!.length < tileBytes) {
            bufStandaloneTiles = device.makeBuffer(length: tileBytes, options: .storageModeShared)!
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        try encodeCandidates(
            encoder: enc,
            positions: bufStandalonePos!,
            tiles: capacity > 0 ? bufStandaloneTiles : nil,
            capacity: capacity,
            countBuffer: bufStandaloneTileCount
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let total = bufStandaloneTileCount.contents().assumingMemoryBound(to: UInt32.self).pointee
        if total == UInt32.max {
            return SegmentCandidatesResult(tiles: [], totalCount: total, gpuMs: gpuMs)
        }
        let written = Int(min(capacity, total))
        var outTiles = [SegmentTile](repeating: SegmentTile(), count: written)
        if written > 0, let tBuf = bufStandaloneTiles {
            outTiles.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: tBuf.contents(), count: written * tileStride))
            }
        }
        return SegmentCandidatesResult(tiles: outTiles, totalCount: total, gpuMs: gpuMs)
    }

    /// Synchronous convenience path for temporal exact overlap pairs (`[vertexCount * 3]` host positions).
    public func detectTemporal(positions: [Float], capacity: UInt32) throws -> SegmentOverlapResult {
        precondition(positions.count == vertexCount * 3, "positions must have 3 * vertexCount floats")
        guard isTemporalEnabled else {
            throw NSError(domain: "FastCollision", code: 17,
                          userInfo: [NSLocalizedDescriptionKey: "Call enableTemporal(padding:budget:) before temporal queries"])
        }
        let posBytes = max(16, positions.count * 4)
        if bufStandalonePos == nil || bufStandalonePos!.length < posBytes {
            bufStandalonePos = device.makeBuffer(length: posBytes, options: .storageModeShared)!
        }
        positions.withUnsafeBytes { raw in
            bufStandalonePos!.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        let pairBytes = max(16, Int(capacity) * 2 * 4)
        if capacity > 0 && (bufStandalonePairs == nil || bufStandalonePairs!.length < pairBytes) {
            bufStandalonePairs = device.makeBuffer(length: pairBytes, options: .storageModeShared)!
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        try encodeTemporalDetect(
            encoder: enc,
            positions: bufStandalonePos!,
            pairs: capacity > 0 ? bufStandalonePairs : nil,
            capacity: capacity,
            countBuffer: bufStandaloneCount
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        let total = bufStandaloneCount.contents().assumingMemoryBound(to: UInt64.self).pointee
        if total == UInt64.max {
            return SegmentOverlapResult(pairs: [], totalCount: total, gpuMs: gpuMs)
        }
        let written = Int(min(UInt64(capacity), total))
        var outPairs = [UInt32](repeating: 0, count: written * 2)
        if written > 0, let pBuf = bufStandalonePairs {
            outPairs.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: pBuf.contents(), count: written * 2 * 4))
            }
        }
        return SegmentOverlapResult(pairs: outPairs, totalCount: total, gpuMs: gpuMs)
    }
}
