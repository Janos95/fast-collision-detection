@testable import FastCollision
import Metal
import XCTest

final class SegmentCollisionTests: XCTestCase {
    private struct D3 {
        var x, y, z: Double
        static func - (a: D3, b: D3) -> D3 { D3(x: a.x - b.x, y: a.y - b.y, z: a.z - b.z) }
        func dot(_ b: D3) -> Double { x * b.x + y * b.y + z * b.z }
        func cross(_ b: D3) -> D3 {
            D3(x: y * b.z - z * b.y, y: z * b.x - x * b.z, z: x * b.y - y * b.x)
        }
    }

    private func endpointWithin(_ w: D3, _ u: D3, _ rr: Double) -> Bool {
        let t = w.dot(u)
        if t <= 0 { return w.dot(w) <= rr }
        let uu = u.dot(u)
        if t >= uu {
            let d = w - u
            return d.dot(d) <= rr
        }
        let area = w.cross(u)
        return area.dot(area) <= rr * uu
    }

    private func closeEnoughCPU(_ a: D3, _ b: D3, _ c: D3, _ d: D3, _ rad: Double) -> Bool {
        let u = b - a, v = d - c, w = c - a
        let rr = rad * rad
        if endpointWithin(w, u, rr) || endpointWithin(d - a, u, rr) ||
           endpointWithin(a - c, v, rr) || endpointWithin(b - c, v, rr) {
            return true
        }
        let n = u.cross(v)
        let den = n.dot(n)
        if den == 0 { return false }
        let s = w.cross(v).dot(n)
        let t = w.cross(u).dot(n)
        if s < 0 || s > den || t < 0 || t > den { return false }
        let h = w.dot(n)
        return h * h <= rr * den
    }

    private func cpuOracle(xyz: [Float], edges: [UInt32], radii: [Float], labels: [UInt32]?) -> Set<UInt64> {
        let n = radii.count
        func pt(_ i: UInt32) -> D3 {
            let k = Int(i) * 3
            return D3(x: Double(xyz[k]), y: Double(xyz[k + 1]), z: Double(xyz[k + 2]))
        }
        var out = Set<UInt64>()
        for i in 0..<n {
            let a = edges[2 * i], b = edges[2 * i + 1]
            let pa = pt(a), pb = pt(b)
            for j in (i + 1)..<n {
                let c = edges[2 * j], d = edges[2 * j + 1]
                if a == c || a == d || b == c || b == d { continue }
                if let labels, labels[i] == labels[j] { continue }
                if closeEnoughCPU(pa, pb, pt(c), pt(d), Double(radii[i]) + Double(radii[j])) {
                    out.insert((UInt64(i) << 32) | UInt64(j))
                }
            }
        }
        return out
    }

    private func verifyCase(
        device: MTLDevice,
        xyz initXyz: [Float],
        edges: [UInt32],
        radii: [Float],
        labels: [UInt32]?
    ) throws {
        var xyz = initXyz
        let vCount = xyz.count / 3
        let n = radii.count
        let engine = try SegmentCollisionEngine(
            device: device,
            vertexCount: vCount,
            endpoints: edges,
            radii: radii,
            bodyIds: labels
        )
        let fullCap = UInt32(min(n * n, 1_000_000))
        for frame in 0..<3 {
            if frame > 0 {
                for k in stride(from: 0, to: xyz.count, by: 3) {
                    xyz[k] += Float((k % 7) - 3) * 0.125
                }
            }
            let expected = cpuOracle(xyz: xyz, edges: edges, radii: radii, labels: labels)
            for cap in [fullCap, 1, 0] {
                let res = engine.detect(positions: xyz, capacity: cap)
                XCTAssertEqual(res.totalCount, UInt64(expected.count), "Mismatch for n=\(n) frame=\(frame) cap=\(cap)")
                let written = Int(min(UInt64(cap), res.totalCount))
                XCTAssertEqual(res.pairs.count, written * 2)
                var seen = Set<UInt64>()
                for k in 0..<written {
                    let a = res.pairs[2 * k], b = res.pairs[2 * k + 1]
                    XCTAssertLessThan(a, b)
                    let key = (UInt64(a) << 32) | UInt64(b)
                    XCTAssertTrue(expected.contains(key), "Unexpected pair (\(a), \(b))")
                    XCTAssertTrue(seen.insert(key).inserted, "Duplicate pair (\(a), \(b))")
                }
            }
        }
    }

    func testSegmentOverlapMatchesCpuOracle() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        // Validation guards
        XCTAssertThrowsError(try SegmentCollisionEngine(device: device, vertexCount: 1, endpoints: [0, 1], radii: [0]))
        for bad: Float in [-1, .nan, .infinity] {
            XCTAssertThrowsError(try SegmentCollisionEngine(device: device, vertexCount: 2, endpoints: [0, 1], radii: [bad]))
        }

        // Single segment
        try verifyCase(device: device, xyz: [0, 0, 0, 1, 0, 0], edges: [0, 1], radii: [0], labels: nil)

        // Midpoint crossing, shared endpoint, parallel tangency, collapsed edge
        let edgeCasesXyz: [Float] = [
            -1, 0, 0,  1, 0, 0,
             0, -1, 0, 0, 1, 0,
            -1, 0.25, 0, 1, 0.25, 0,
             0, 0, 0
        ]
        let edgeCasesEdges: [UInt32] = [0, 1, 2, 3, 1, 3, 4, 5, 6, 6]
        let edgeCasesRadii: [Float] = [0, 0, 0, 0.25, 0]
        let allExpected = cpuOracle(xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: nil)
        XCTAssertTrue(allExpected.contains((0 << 32) | 1))
        XCTAssertTrue(allExpected.contains((0 << 32) | 3))
        XCTAssertTrue(allExpected.contains((0 << 32) | 4))
        XCTAssertFalse(allExpected.contains((0 << 32) | 2))
        try verifyCase(device: device, xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: nil)
        try verifyCase(device: device, xyz: edgeCasesXyz, edges: edgeCasesEdges, radii: edgeCasesRadii, labels: [0, 0, 1, 1, 2])

        // Deterministic PRNG random scenes + repeated Morton keys (all-zero collapse)
        var state: UInt64 = 1729
        func nextFloat() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((state >> 11) & ((1 << 53) - 1)) / Double(1 << 53)
            return Float(u * 2.0 - 1.0)
        }
        for n in [3, 4, 5, 16, 17, 65, 257, 513] {
            var xyz: [Float] = []
            var edges: [UInt32] = []
            var radii: [Float] = []
            var labels: [UInt32] = []
            xyz.reserveCapacity(n * 6)
            edges.reserveCapacity(n * 2)
            for i in 0..<n {
                for _ in 0..<6 { xyz.append(nextFloat()) }
                edges.append(UInt32(2 * i))
                edges.append(UInt32(2 * i + 1))
                radii.append(0.05 * (1.0 + nextFloat()))
                labels.append(UInt32(i % 5))
            }
            try verifyCase(device: device, xyz: xyz, edges: edges, radii: radii, labels: labels)
            // Repeated Morton keys (all coordinates identical)
            let zeros = [Float](repeating: 0, count: xyz.count)
            try verifyCase(device: device, xyz: zeros, edges: edges, radii: radii, labels: nil)
        }
    }

    func testSegment16KBundlePerformance() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        // 64 parallel cables x 256 segments = 16,384 segments (representative multi-cable bundle)
        let cables = 64, segsPerCable = 256
        let vCount = cables * (segsPerCable + 1)
        var xyz = [Float](repeating: 0, count: vCount * 3)
        var edges: [UInt32] = []
        var radii: [Float] = []
        var labels: [UInt32] = []
        edges.reserveCapacity(cables * segsPerCable * 2)
        for c in 0..<cables {
            let row = c / 8, col = c % 8
            let x0 = Float(col) * 0.008
            let y0 = Float(row) * 0.008
            for s in 0...segsPerCable {
                let vid = c * (segsPerCable + 1) + s
                xyz[vid * 3 + 0] = x0 + 0.0015 * sin(Float(s) * 0.1 + Float(c))
                xyz[vid * 3 + 1] = y0 + 0.0015 * cos(Float(s) * 0.1 + Float(c))
                xyz[vid * 3 + 2] = Float(s) * 0.005
                if s < segsPerCable {
                    edges.append(UInt32(vid))
                    edges.append(UInt32(vid + 1))
                    radii.append(0.0042)
                    labels.append(UInt32(c))
                }
            }
        }
        let engine = try SegmentCollisionEngine(
            device: device,
            vertexCount: vCount,
            endpoints: edges,
            radii: radii,
            bodyIds: labels
        )
        // Warmup + 5 timed runs
        _ = engine.detect(positions: xyz, capacity: 200_000)
        var bestMs = Double.greatestFiniteMagnitude
        var count: UInt64 = 0
        for _ in 0..<5 {
            let r = engine.detect(positions: xyz, capacity: 200_000)
            bestMs = min(bestMs, r.gpuMs)
            count = r.totalCount
        }
        print(String(format: "[SegmentCollisionTests] 16,384 segments (64 cables): %.3f ms GPU, %llu cross-cable pairs", bestMs, count))
        XCTAssertGreaterThan(count, 0)
    }
}
