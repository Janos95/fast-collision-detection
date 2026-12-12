import XCTest
import Metal
import FastCollision
@testable import fcd_bench

/// meshlet-knn far from the origin (#79). Its FP16 boxes used to sit in world space, where the FP16 spacing
/// outgrows the query radius (62.5 mm at 64 m) and overflows past 65,504 m: discovery slowed down more
/// than 10x with the same VT pairs. scripts/test_meshlet_far_origin.cpp runs the issue's 180x180 case
/// in both modes on Metal and CUDA.
final class MeshletFarFromOriginTests: XCTestCase {
    func testFoldedClothMatchesOracleAndKeepsDiscoveryCostFarFromOrigin() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires a Metal device") }
        // A 96x96 cloth folded back onto itself 3 mm apart, translated along x, y and z.
        let n = 96, size: Float = 0.6, bend: Float = 0.0015, radius: Float = 0.0075
        var rest = [Float](), folded = [Float](), faces = [UInt32]()
        for j in 0..<n {
            for i in 0..<n {
                let x = (Float(i) / Float(n - 1) - 0.5) * size, z = (Float(j) / Float(n - 1) - 0.5) * size
                rest += [x, 0, z]
                if x < -bend {
                    folded += [-x - bend, 0, z]
                } else if x <= bend {
                    let ang = (x + bend) / (2 * bend) * Float.pi
                    folded += [-sin(ang) * bend, (1 - cos(ang)) * bend, z]
                } else {
                    folded += [x - bend, 2 * bend, z]
                }
            }
        }
        for j in 0..<(n - 1) {
            for i in 0..<(n - 1) {
                let a = UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                faces += [a, c, b, b, c, d]
            }
        }

        struct Case {
            let offset: Float
            let mesh: CollisionMesh
            let frame: [Float]
            let engine: FastCollisionEngine
            var times = [Double]()
        }
        var cases = try [Float(0), 64, 512, 16_384, 70_000].map { offset -> Case in
            let mesh = CollisionMesh(restPositions: rest.map { $0 + offset }, faces: faces)
            let engine = try FastCollisionEngine(device: device, mesh: mesh,
                                                 config: CollisionConfig(backend: .meshletKnn, queryRadius: radius))
            return Case(offset: offset, mesh: mesh, frame: folded.map { $0 + offset }, engine: engine)
        }

        // Grade a 3-step window against the oracle on the same translated input: far out, FP32 positions
        // themselves snap to a coarse grid, so the origin run is not the reference there.
        var recalls = [(vtTop4: Double, vtCrit: Double, eeCrit: Double)]()
        for c in cases {
            let oracle = ExactCpuOracle.evaluate(mesh: c.mesh, pos: c.frame, queryRadius: radius)
            var vt = Set<UInt64>(), ee = Set<UInt64>()
            c.engine.reset()
            for _ in 0..<3 {
                let r = c.engine.detect(positions: c.frame)
                for (v, f) in zip(r.vtV, r.vtF) {
                    let fi = Int(f)
                    XCTAssertTrue(fi < c.mesh.faceCount && !c.mesh.faces[fi * 3..<fi * 3 + 3].contains(v),
                                  "+\(c.offset) m: invalid VT pair (\(v), \(f))")
                    vt.insert(ExactCpuOracle.packKey(v, f))
                }
                for (a, b) in zip(r.ee0, r.ee1) { ee.insert(ExactCpuOracle.packKey(min(a, b), max(a, b))) }
            }
            func recall(_ groups: [TieGroup], _ found: Set<UInt64>) -> Double {
                var slots = 0, hit = 0
                for g in groups {
                    slots += g.slots
                    hit += min(g.slots, g.members.filter { found.contains($0) }.count)
                }
                return slots == 0 ? 100 : 100 * Double(hit) / Double(slots)
            }
            recalls.append((recall(oracle.vtTopKGroups, vt), recall(oracle.vtCritGroups, vt), recall(oracle.eeCritGroups, ee)))
        }

        // Time the discovery step (the first after a reset). Offsets interleave so background GPU load hits
        // them alike; the first rounds warm the GPU clocks up and the fastest later round counts.
        for round in 0..<8 {
            for k in cases.indices {
                cases[k].engine.reset()
                let ms = cases[k].engine.detect(positions: cases[k].frame).gpuMs
                if round >= 3 { cases[k].times.append(ms) }
            }
        }
        let base = try XCTUnwrap(cases[0].times.min())
        for (k, c) in cases.enumerated() {
            let ms = try XCTUnwrap(c.times.min())
            let label = String(format: "+%.0f m: %.3f ms (%.2fx), VT Top-4 %.2f%%, VT crit %.2f%%, EE crit %.2f%%",
                               c.offset, ms, ms / base, recalls[k].vtTop4, recalls[k].vtCrit, recalls[k].eeCrit)
            print(label)
            // Loose enough for CI's virtualised GPUs; without the fix it is 14x or more past +64 m.
            // scripts/test_meshlet_far_origin.cpp holds 1.5x on the full-size case.
            XCTAssertLessThanOrEqual(ms, 4 * base, label)
            XCTAssertGreaterThanOrEqual(recalls[k].vtTop4, recalls[0].vtTop4 - 0.01, label)
            XCTAssertGreaterThanOrEqual(recalls[k].vtCrit, recalls[0].vtCrit - 0.01, label)
            // EE is held with a margin only while FP32 still separates the layers (at 70 km its 7.8 mm grid
            // merges them): FP32 rounding reorders many exact ties far out.
            if c.offset.ulp < 2 * bend {
                XCTAssertGreaterThanOrEqual(recalls[k].eeCrit, recalls[0].eeCrit - 5, label)
            }
        }
    }
}
