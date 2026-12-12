@testable import FastCollision
import Metal
import XCTest

final class SplitCollisionTests: XCTestCase {
    private func makeInterleavedFixture() -> (positions: [Float], faces: [UInt32], bodyIds: [UInt32], mesh: CollisionMesh) {
        var pos: [Float] = []
        var faces: [UInt32] = []
        var bodyIds: [UInt32] = []
        for i in 0..<24 {
            let z = Float(i) * 0.0002
            pos.append(contentsOf: [0, 0, z, 0.003, 0, z, 0, 0.003, z])
            let base = UInt32(3 * i)
            faces.append(contentsOf: [base, base + 1, base + 2])
            let body = UInt32(i % 2)
            bodyIds.append(contentsOf: [body, body, body])
        }
        let mesh = CollisionMesh(restPositions: pos, faces: faces)
        return (pos, faces, bodyIds, mesh)
    }

    func testSplitClassesAndCombinedCapacity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }
        let (pos, faces, bodyIds, mesh) = makeInterleavedFixture()
        let edgeBodies = (0..<mesh.edgeCount).map { bodyIds[Int(mesh.edges[$0 * 2])] }
        let faceBodies = (0..<mesh.faceCount).map { bodyIds[Int(faces[$0 * 3])] }

        let configs: [(CollisionBackend, Int, CollisionBackend, Int)] = [
            (.stKnn, 4, .stKnn, 4),
            (.stKnn, 4, .stKnn, 8),
            (.stKnn, 8, .stKnn, 8),
            (.meshletKnn, 4, .meshletKnn, 4),
            (.meshletKnn, 4, .meshletKnn, 8),
            (.meshletKnn, 8, .meshletKnn, 8),
            (.meshletKnn, 4, .stKnn, 8),
        ]

        for (sb, sk, eb, ek) in configs {
            let engine = try SplitCollisionEngine(
                device: device,
                mesh: mesh,
                bodyIds: bodyIds,
                selfSearch: SplitSearchConfig(backend: sb, topK: sk, queryRadius: 0.0075, hashStride: 1),
                externalSearch: SplitSearchConfig(backend: eb, topK: ek, queryRadius: 0.0075, hashStride: 1)
            )
            var peakVt = 0
            var peakEe = 0
            for _ in 0..<8 {
                let (selfRes, extRes) = engine.detect(positions: pos)
                guard let sr = selfRes, let er = extRes else {
                    XCTFail("Expected both self and external results")
                    return
                }
                var vtOwnerCount = [Int](repeating: 0, count: mesh.vertexCount)
                var vtSeen = Set<UInt64>()
                for (isExt, res, k) in [(false, sr, sk), (true, er, ek)] {
                    var clsCount = [Int](repeating: 0, count: mesh.vertexCount)
                    for i in 0..<res.vtV.count {
                        let v = Int(res.vtV[i]), f = Int(res.vtF[i])
                        XCTAssertEqual(bodyIds[v] != faceBodies[f], isExt, "Wrong VT class for \(sb)/\(sk)+\(eb)/\(ek)")
                        let key = (UInt64(v) << 32) | UInt64(f)
                        XCTAssertTrue(vtSeen.insert(key).inserted, "Duplicate VT pair for \(sb)/\(sk)+\(eb)/\(ek)")
                        clsCount[v] += 1
                        vtOwnerCount[v] += 1
                    }
                    XCTAssertLessThanOrEqual(clsCount.max() ?? 0, k)
                }
                peakVt = max(peakVt, vtOwnerCount.max() ?? 0)

                var eeOwnerCount = [Int](repeating: 0, count: mesh.edgeCount)
                var eeSeen = Set<UInt64>()
                for (isExt, res, k) in [(false, sr, sk), (true, er, ek)] {
                    var clsCount = [Int](repeating: 0, count: mesh.edgeCount)
                    for i in 0..<res.ee0.count {
                        let a = Int(res.ee0[i]), b = Int(res.ee1[i])
                        XCTAssertEqual(edgeBodies[a] != edgeBodies[b], isExt, "Wrong EE class for \(sb)/\(sk)+\(eb)/\(ek)")
                        let key = (UInt64(a) << 32) | UInt64(b)
                        XCTAssertTrue(eeSeen.insert(key).inserted, "Duplicate EE pair for \(sb)/\(sk)+\(eb)/\(ek)")
                        clsCount[a] += 1
                        eeOwnerCount[a] += 1
                    }
                    XCTAssertLessThanOrEqual(clsCount.max() ?? 0, k)
                }
                peakEe = max(peakEe, eeOwnerCount.max() ?? 0)
            }
            XCTAssertEqual(peakVt, sk + ek, "Expected combined VT peak \(sk + ek) for \(sb)/\(sk)+\(eb)/\(ek)")
            XCTAssertEqual(peakEe, sk + ek, "Expected combined EE peak \(sk + ek) for \(sb)/\(sk)+\(eb)/\(ek)")
        }
    }

    func testEncodeCombinedDetectZeroCopy() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("No Metal device available")
        }
        let (pos, _, bodyIds, mesh) = makeInterleavedFixture()
        let maxVt = mesh.vertexCount * 16
        let maxEe = mesh.edgeCount * 16
        let engine = try SplitCollisionEngine(
            device: device,
            queue: queue,
            mesh: mesh,
            bodyIds: bodyIds,
            selfSearch: SplitSearchConfig(backend: .meshletKnn, topK: 4, queryRadius: 0.0075, hashStride: 1),
            externalSearch: SplitSearchConfig(backend: .meshletKnn, topK: 8, queryRadius: 0.0075, hashStride: 1),
            maxVtPairs: maxVt,
            maxEePairs: maxEe
        )
        let bufPos = device.makeBuffer(bytes: pos, length: pos.count * 4, options: .storageModeShared)!
        let bufVtV = device.makeBuffer(length: maxVt * 4, options: .storageModeShared)!
        let bufVtF = device.makeBuffer(length: maxVt * 4, options: .storageModeShared)!
        let bufEe0 = device.makeBuffer(length: maxEe * 4, options: .storageModeShared)!
        let bufEe1 = device.makeBuffer(length: maxEe * 4, options: .storageModeShared)!
        let bufCnt = device.makeBuffer(length: 64, options: .storageModeShared)!

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        engine.encodeCombinedDetect(
            encoder: enc,
            positions: bufPos,
            vtPairV: bufVtV,
            vtPairF: bufVtF,
            eePair0: bufEe0,
            eePair1: bufEe1,
            counters: bufCnt,
            maxVtPairs: maxVt,
            maxEePairs: maxEe
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let counts = bufCnt.contents().assumingMemoryBound(to: UInt32.self)
        let vtN = Int(counts[0]), eeN = Int(counts[1])
        XCTAssertGreaterThan(vtN, mesh.vertexCount * 4)
        XCTAssertGreaterThan(eeN, mesh.edgeCount * 4)
        let vtV = bufVtV.contents().assumingMemoryBound(to: UInt32.self)
        let vtF = bufVtF.contents().assumingMemoryBound(to: UInt32.self)
        var seen = Set<UInt64>()
        for i in 0..<vtN {
            let key = (UInt64(vtV[i]) << 32) | UInt64(vtF[i])
            XCTAssertTrue(seen.insert(key).inserted, "Duplicate VT pair in combined output")
        }
    }
}
