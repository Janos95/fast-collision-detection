import Foundation
import Metal
import FastCollision

struct VariantSpec {
    let id: String
    let label: String
    let hashStride: Int
    let fastBudget: Bool
    let options: StAblationOptions
}

struct SceneEvalCache {
    let scenario: Scenario
    let mesh: CollisionMesh
    let frames: [[Float]]
    let oracles: [Int: ExactOracleResult]
}

struct SceneQuality {
    let vtCrit: Double
    let eeCrit: Double
    let vtTop4: Double
    let eeTop4: Double
    let bloat: Double
    let invalid: Int
}

func median(_ values: [Double]) -> Double {
    precondition(!values.isEmpty)
    let s = values.sorted()
    let m = s.count / 2
    return (s.count % 2 == 1) ? s[m] : 0.5 * (s[m - 1] + s[m])
}

func bestHalfMean(_ values: [Double]) -> Double {
    precondition(!values.isEmpty)
    let s = values.sorted()
    let k = max(1, (s.count + 1) / 2)
    return s.prefix(k).reduce(0.0, +) / Double(k)
}

func evaluateRecallAndTiming(
    device: MTLDevice,
    cache: SceneEvalCache,
    spec: VariantSpec,
    gradeQuality: Bool
) -> (avgGpuMs: Double, passAvgMs: [Double], quality: SceneQuality?) {
    let sc = cache.scenario
    let mesh = cache.mesh
    let cfg = CollisionConfig(
        backend: .stKnn,
        queryRadius: sc.queryRadius,
        hashStride: spec.hashStride,
        bvhStride: 1,
        meshletHighRecall: false,
        fastBudget: spec.fastBudget,
        stTopK: 4
    )
    let eng = try! FastCollisionEngine(device: device, mesh: mesh, config: cfg, ablation: spec.options)
    eng.reset()

    var msSum = 0.0
    var msCount = 0
    var passTicksSum = [UInt64](repeating: 0, count: 5)

    var vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0
    var evalN = 0
    var invalidCnt = 0
    var recentVt = [Set<UInt64>]()
    var recentEe = [Set<UInt64>]()

    let startNs = DispatchTime.now().uptimeNanoseconds
    let startGPU = spec.options.stageCounters ? device.sampleTimestamps().gpu : 0

    for s in 0..<sc.steps {
        let d = eng.detect(positions: cache.frames[s], queryRadius: sc.queryRadius)
        if s >= 5 {
            msSum += d.gpuMs
            msCount += 1
            if spec.options.stageCounters {
                for p in 0..<5 { passTicksSum[p] += eng.stPassTicks[p] }
            }
        }
        if !gradeQuality { continue }

        var vtSet = Set<UInt64>()
        vtSet.reserveCapacity(d.vtV.count)
        for k in 0..<d.vtV.count {
            let v = d.vtV[k], f = d.vtF[k]
            if Int(v) >= mesh.vertexCount || Int(f) >= mesh.faceCount {
                invalidCnt += 1; continue
            }
            let f0 = mesh.faces[Int(f) * 3], f1 = mesh.faces[Int(f) * 3 + 1], f2 = mesh.faces[Int(f) * 3 + 2]
            if v == f0 || v == f1 || v == f2 { invalidCnt += 1; continue }
            vtSet.insert(ExactCpuOracle.packKey(v, f))
        }

        var eeSet = Set<UInt64>()
        eeSet.reserveCapacity(d.ee0.count)
        for k in 0..<d.ee0.count {
            let a = d.ee0[k], b = d.ee1[k]
            if Int(a) >= mesh.edgeCount || Int(b) >= mesh.edgeCount || a == b {
                invalidCnt += 1; continue
            }
            let lo = min(a, b), hi = max(a, b)
            let u0 = mesh.edges[Int(lo) * 2], u1 = mesh.edges[Int(lo) * 2 + 1]
            let v0 = mesh.edges[Int(hi) * 2], v1 = mesh.edges[Int(hi) * 2 + 1]
            if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { invalidCnt += 1; continue }
            eeSet.insert(ExactCpuOracle.packKey(lo, hi))
        }

        recentVt.append(vtSet)
        if recentVt.count > 3 { recentVt.removeFirst() }
        recentEe.append(eeSet)
        if recentEe.count > 3 { recentEe.removeFirst() }

        if let orc = cache.oracles[s] {
            func recall(_ groups: [TieGroup], _ window: [Set<UInt64>]) -> Double {
                var slots = 0, hit = 0
                for g in groups {
                    slots += g.slots
                    var found = 0
                    for key in g.members where found < g.slots {
                        if window.contains(where: { $0.contains(key) }) { found += 1 }
                    }
                    hit += found
                }
                return slots == 0 ? 1.0 : Double(hit) / Double(slots)
            }
            vtCritSum += recall(orc.vtCritGroups, recentVt)
            eeCritSum += recall(orc.eeCritGroups, recentEe)
            vtRecSum  += recall(orc.vtTopKGroups, recentVt)
            eeRecSum  += recall(orc.eeTopKGroups, recentEe)
            let denom = max(1, orc.vtAllCount + orc.eeAllCount)
            bloatSum += Double(d.vtV.count + d.ee0.count) / Double(denom)
            evalN += 1
        }
    }

    var passAvg = [Double](repeating: 0.0, count: 5)
    if spec.options.stageCounters {
        let endGPU = device.sampleTimestamps().gpu
        let endNs = DispatchTime.now().uptimeNanoseconds
        let nsPerTick = (endGPU > startGPU && endNs > startNs)
            ? Double(endNs - startNs) / Double(endGPU - startGPU)
            : 1.0
        let denom = Double(max(1, msCount)) * 1.0e6
        for p in 0..<5 {
            passAvg[p] = Double(passTicksSum[p]) * nsPerTick / denom
        }
    }

    let avgMs = msSum / Double(max(1, msCount))
    if !gradeQuality {
        return (avgMs, passAvg, nil)
    }
    let q = SceneQuality(
        vtCrit: 100.0 * vtCritSum / Double(max(1, evalN)),
        eeCrit: 100.0 * eeCritSum / Double(max(1, evalN)),
        vtTop4: 100.0 * vtRecSum  / Double(max(1, evalN)),
        eeTop4: 100.0 * eeRecSum  / Double(max(1, evalN)),
        bloat:  bloatSum / Double(max(1, evalN)),
        invalid: invalidCnt
    )
    return (avgMs, passAvg, q)
}

// Parse CLI options: --out <dir> --repeats <N> --exec-rounds <M>
var outDir = "bench/ablation/results/m3"
var repeats = 3
var execRounds = 4
let args = CommandLine.arguments
var argIdx = 1
while argIdx < args.count {
    switch args[argIdx] {
    case "--out":
        if argIdx + 1 < args.count { outDir = args[argIdx + 1]; argIdx += 1 }
    case "--repeats":
        if argIdx + 1 < args.count, let v = Int(args[argIdx + 1]) { repeats = max(1, v); argIdx += 1 }
    case "--exec-rounds":
        if argIdx + 1 < args.count, let v = Int(args[argIdx + 1]) { execRounds = max(2, v); argIdx += 1 }
    default:
        break
    }
    argIdx += 1
}

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("ERROR: No Metal device available.\n", stderr)
    exit(2)
}

try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

let scenarios = makeScenarios()
print("Device: \(device.name) | Suite v3: \(scenarios.count) scenes | repeats=\(repeats), execRounds=\(execRounds)")
print("Evaluating frozen CPU spatial-hash oracle once across all \(scenarios.count) scenes...")

var caches = [SceneEvalCache]()
caches.reserveCapacity(scenarios.count)
for sc in scenarios {
    let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
    let frames = (0..<sc.steps).map { sc.makeFrame($0) }
    var oracles = [Int: ExactOracleResult]()
    for es in sc.evalSteps {
        oracles[es] = ExactCpuOracle.evaluate(mesh: mesh, pos: frames[es], queryRadius: sc.queryRadius, topK: 4)
    }
    caches.append(SceneEvalCache(scenario: sc, mesh: mesh, frames: frames, oracles: oracles))
}

let operatorSpecs: [VariantSpec] = [
    VariantSpec(id: "full_s2",            label: "Full STNC-Hash (hash s=2)",              hashStride: 2, fastBudget: false, options: StAblationOptions()),
    VariantSpec(id: "no_self_temporal",   label: "w/o Self-temporal reuse (T_{t-1})",      hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_TEMPORAL": 0])),
    VariantSpec(id: "memoryless_s2",      label: "w/o All temporal state (memoryless s=2)",hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_MEMORYLESS": 1])),
    VariantSpec(id: "no_graph_jfa",       label: "w/o Graph-JFA (N_Q)",                    hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_GRAPH_JFA": 0])),
    VariantSpec(id: "no_reverse",         label: "w/o Reverse hints (R_{t-1})",            hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_REVERSE": 0])),
    VariantSpec(id: "no_vt_to_ee",        label: "w/o VT-derived EE seeding",              hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_VT_TO_EE": 0])),
    VariantSpec(id: "no_target_frontier", label: "w/o Target frontier (VT=0, EE=0)",       hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_VT_EXP": 0, "FCD_ABL_EE_WINGS": 0])),
    VariantSpec(id: "ee_wings_0",         label: "EE Wing Frontier: 0 expansions",         hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_EE_WINGS": 0])),
    VariantSpec(id: "ee_wings_1",         label: "EE Wing Frontier: 1 expansion",          hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_EE_WINGS": 1])),
    VariantSpec(id: "ee_wings_2",         label: "EE Wing Frontier: 2 expansions",         hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_EE_WINGS": 2])),
    VariantSpec(id: "ee_wings_4",         label: "EE Wing Frontier: 4 expansions (K)",     hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_EE_WINGS": 4])),
    VariantSpec(id: "no_cfl_gate",        label: "w/o CFL motion gate",                    hashStride: 2, fastBudget: false, options: StAblationOptions(enableCflGate: false)),
    VariantSpec(id: "no_reservoir",       label: "w/o Reservoir overflow",                 hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_RESERVOIR": 0])),
    VariantSpec(id: "no_wide_face",       label: "w/o Surface-column wide-face filing",    hashStride: 2, fastBudget: false, options: StAblationOptions(shaderMacros: ["FCD_ABL_WIDE_FACE": 0])),
    VariantSpec(id: "no_wide_scan",       label: "w/o Crowded-bucket wide scan",           hashStride: 2, fastBudget: false, options: StAblationOptions(enableWideScan: false)),
    VariantSpec(id: "no_remap",           label: "w/o Morton mesh remap",                  hashStride: 2, fastBudget: false, options: StAblationOptions(enableRemap: false)),
    VariantSpec(id: "full_fast_s6",       label: "Tier-3 fast budget (fast, s=6)",         hashStride: 6, fastBudget: true,  options: StAblationOptions()),
]

// Pre-warm all shader pipelines and wake GPU clock out of idle P-state before timed rounds
print("Pre-compiling \(operatorSpecs.count) operator-ablation shader pipelines and warming GPU...")
for spec in operatorSpecs {
    _ = evaluateRecallAndTiming(device: device, cache: caches[0], spec: spec, gradeQuality: false)
}
_ = evaluateRecallAndTiming(device: device, cache: caches[4], spec: operatorSpecs[0], gradeQuality: false)

// Experiment 1: Interleaved operator ablations (uninstrumented single-encoder GPU timing)
let numOp = operatorSpecs.count
let numSc = caches.count
var opTimes = Array(repeating: Array(repeating: [Double](), count: numSc), count: numOp)
var opQuals = Array(repeating: [SceneQuality?](repeating: nil, count: numSc), count: numOp)

print("Running Experiment 1: Unified Operator Ablations (\(repeats) interleaved rounds x \(numOp) configs)...")
for r in 0..<repeats {
    for step in 0..<numOp {
        let vi = (r % 2 == 0) ? ((step + r) % numOp) : ((numOp - 1 - step + r) % numOp)
        let spec = operatorSpecs[vi]
        for si in 0..<numSc {
            let needQuality = (opQuals[vi][si] == nil)
            let res = evaluateRecallAndTiming(device: device, cache: caches[si], spec: spec, gradeQuality: needQuality)
            opTimes[vi][si].append(res.avgGpuMs)
            if let q = res.quality {
                precondition(q.invalid == 0, "Invalid pair emitted by \(spec.id) on \(caches[si].scenario.name)")
                opQuals[vi][si] = q
            }
        }
    }
    print("  completed operator round \(r + 1)/\(repeats)")
}

// Experiment 2: 5-Stage GPU Timestamp Breakdown & Metal Execution-Model Comparison
let execSpecs: [VariantSpec] = [
    VariantSpec(id: "metal_1t_hoisted", label: "1-thread/query + hoisted 1-ring (Metal default)", hashStride: 2, fastBudget: false,
                options: StAblationOptions(shaderResource: "StKnn", stageCounters: true)),
    VariantSpec(id: "metal_4l_quad",    label: "4-lane cooperative VT (per-cell quad)",           hashStride: 2, fastBudget: false,
                options: StAblationOptions(shaderResource: "StKnn_quad", vtQuadDispatch: true, stageCounters: true)),
    VariantSpec(id: "metal_4l_layer",   label: "4-lane cooperative VT (2x2 flattened hash-layer)",hashStride: 2, fastBudget: false,
                options: StAblationOptions(shaderResource: "StKnn_hash_layer", vtQuadDispatch: true, stageCounters: true)),
    VariantSpec(id: "metal_1t_lazy1r",  label: "1-thread/query + on-demand 1-ring (0 live regs)", hashStride: 2, fastBudget: false,
                options: StAblationOptions(shaderResource: "StKnn_lazy1ring", stageCounters: true)),
]

print("Pre-compiling \(execSpecs.count) execution-model pipelines...")
for spec in execSpecs {
    _ = evaluateRecallAndTiming(device: device, cache: caches[0], spec: spec, gradeQuality: false)
}
_ = evaluateRecallAndTiming(device: device, cache: caches[4], spec: execSpecs[0], gradeQuality: false)

let numEx = execSpecs.count
var exCmdTimes = Array(repeating: Array(repeating: [Double](), count: numSc), count: numEx)
var exStageTimes = Array(repeating: Array(repeating: Array(repeating: [Double](), count: 5), count: numSc), count: numEx)
var exQuals = Array(repeating: [SceneQuality?](repeating: nil, count: numSc), count: numEx)

// Balanced cyclic Latin-square schedule across execRounds
print("Running Experiment 2: 5-Stage GPU Counter Breakdown & Execution Models (\(execRounds) rounds)...")
for r in 0..<execRounds {
    for step in 0..<numEx {
        let ei = (r % 2 == 0) ? ((step + r) % numEx) : ((numEx - 1 - step + r) % numEx)
        let spec = execSpecs[ei]
        for si in 0..<numSc {
            let needQuality = (exQuals[ei][si] == nil)
            let res = evaluateRecallAndTiming(device: device, cache: caches[si], spec: spec, gradeQuality: needQuality)
            exCmdTimes[ei][si].append(res.avgGpuMs)
            for p in 0..<5 { exStageTimes[ei][si][p].append(res.passAvgMs[p]) }
            if let q = res.quality {
                precondition(q.invalid == 0, "Invalid pair emitted by \(spec.id) on \(caches[si].scenario.name)")
                exQuals[ei][si] = q
            }
        }
    }
    print("  completed execution-model round \(r + 1)/\(execRounds)")
}

// Experiment 3: 4-Lane VT Candidate Density Histogram (5 phases x 0..4 active triangleDistSq lanes)
print("Running Experiment 3: 4-Lane VT Active-Lane Histogram...")
let histOpts = StAblationOptions(shaderResource: "StKnn_vt_hist", vtQuadDispatch: true, vtHistogram: true)
var sceneHist = [[UInt64]]()
var totalHist = [UInt64](repeating: 0, count: 25)
for si in 0..<numSc {
    let sc = caches[si].scenario
    let cfg = CollisionConfig(backend: .stKnn, queryRadius: sc.queryRadius, hashStride: 2)
    let eng = try! FastCollisionEngine(device: device, mesh: caches[si].mesh, config: cfg, ablation: histOpts)
    eng.reset()
    for s in 0..<sc.steps {
        if s == 5 { eng.clearVTHistogram() }
        _ = eng.detect(positions: caches[si].frames[s], queryRadius: sc.queryRadius)
    }
    let bins = eng.readVTHistogram()
    sceneHist.append(bins)
    for b in 0..<25 { totalHist[b] += bins[b] }
}

// Write CSVs, JSON, and Markdown report
var opCsv = "id,label,sum_gpu_ms_median,sum_gpu_ms_best_half,avg_vt_crit,avg_ee_crit,avg_vt_top4,avg_ee_top4,avg_bloat,invalid,worst_scene,worst_ee_crit,worst_vt_crit\n"
var opJsonRows = [[String: Any]]()

struct OpSummary {
    let spec: VariantSpec
    let sumMedMs: Double
    let sumBestMs: Double
    let vtCrit: Double
    let eeCrit: Double
    let vtTop4: Double
    let eeTop4: Double
    let bloat: Double
    let invalid: Int
    let worstScene: String
    let worstCrit: Double
    let sceneMedMs: [Double]
    let sceneQuals: [SceneQuality]
}
var opSummaries = [OpSummary]()

for vi in 0..<numOp {
    let spec = operatorSpecs[vi]
    var sumMed = 0.0, sumBest = 0.0
    var vtC = 0.0, eeC = 0.0, vt4 = 0.0, ee4 = 0.0, bl = 0.0
    var inv = 0
    var worstSc = ""
    var worstVal = 101.0
    var worstEe = 101.0, worstVt = 101.0
    var scMeds = [Double]()
    var scQs = [SceneQuality]()
    for si in 0..<numSc {
        let med = median(opTimes[vi][si])
        let bst = bestHalfMean(opTimes[vi][si])
        let q = opQuals[vi][si]!
        scMeds.append(med)
        scQs.append(q)
        sumMed += med
        sumBest += bst
        vtC += q.vtCrit; eeC += q.eeCrit; vt4 += q.vtTop4; ee4 += q.eeTop4; bl += q.bloat
        inv += q.invalid
        let minCrit = min(q.vtCrit, q.eeCrit)
        if minCrit < worstVal {
            worstVal = minCrit
            worstSc = caches[si].scenario.name
            worstEe = q.eeCrit
            worstVt = q.vtCrit
        }
    }
    let n = Double(numSc)
    let summary = OpSummary(
        spec: spec, sumMedMs: sumMed, sumBestMs: sumBest,
        vtCrit: vtC / n, eeCrit: eeC / n, vtTop4: vt4 / n, eeTop4: ee4 / n, bloat: bl / n,
        invalid: inv, worstScene: worstSc, worstCrit: worstVal,
        sceneMedMs: scMeds, sceneQuals: scQs
    )
    opSummaries.append(summary)
    opCsv += String(format: "%@,\"%@\",%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,\"%@\",%.4f,%.4f\n",
                    spec.id, spec.label, sumMed, sumBest, summary.vtCrit, summary.eeCrit, summary.vtTop4, summary.eeTop4,
                    summary.bloat, inv, worstSc, worstEe, worstVt)
    var perSceneJson = [[String: Any]]()
    for si in 0..<numSc {
        let q = scQs[si]
        perSceneJson.append([
            "scene": caches[si].scenario.name,
            "gpu_ms_runs": opTimes[vi][si],
            "gpu_ms_median": scMeds[si],
            "vt_crit": q.vtCrit, "ee_crit": q.eeCrit,
            "vt_top4": q.vtTop4, "ee_top4": q.eeTop4,
            "bloat": q.bloat, "invalid": q.invalid
        ])
    }
    opJsonRows.append([
        "id": spec.id, "label": spec.label,
        "sum_gpu_ms_median": sumMed, "sum_gpu_ms_best_half": sumBest,
        "avg_vt_crit": summary.vtCrit, "avg_ee_crit": summary.eeCrit,
        "avg_vt_top4": summary.vtTop4, "avg_ee_top4": summary.eeTop4,
        "avg_bloat": summary.bloat, "invalid": inv,
        "worst_scene": worstSc, "worst_crit": worstVal,
        "scenes": perSceneJson
    ])
}
try opCsv.write(toFile: "\(outDir)/operator_ablation.csv", atomically: true, encoding: .utf8)

// Stage breakdown CSV (from metal_1t_hoisted, index 0 of execSpecs)
var stageCsv = "scene,vertices,faces,edges,cfl_us,pack_insert_us,vt_us,ee_long_us,ee_us,total_5pass_us,vt_share_pct,ee_share_pct\n"
var stageTotalsBest = [Double](repeating: 0.0, count: 5)
var stageTotalsMed  = [Double](repeating: 0.0, count: 5)
for si in 0..<numSc {
    let m = caches[si].mesh
    var us = [Double](repeating: 0.0, count: 5)
    for p in 0..<5 {
        let medMs = median(exStageTimes[0][si][p])
        let bstMs = bestHalfMean(exStageTimes[0][si][p])
        stageTotalsMed[p] += medMs
        stageTotalsBest[p] += bstMs
        us[p] = bstMs * 1000.0
    }
    let tot = us.reduce(0.0, +)
    stageCsv += String(format: "\"%@\",%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                       caches[si].scenario.name, m.vertexCount, m.faceCount, m.edgeCount,
                       us[0], us[1], us[2], us[3], us[4], tot,
                       100.0 * us[2] / max(1e-6, tot), 100.0 * (us[3] + us[4]) / max(1e-6, tot))
}
try stageCsv.write(toFile: "\(outDir)/stage_breakdown.csv", atomically: true, encoding: .utf8)

// Execution models CSV
var execCsv = "id,label,cfl_ms,pack_insert_ms,vt_ms,ee_long_ms,ee_ms,sum_5pass_best_half_ms,sum_5pass_median_ms,avg_vt_crit,avg_ee_crit,avg_vt_top4,avg_ee_top4,invalid\n"
struct ExecSummary {
    let spec: VariantSpec
    let stageBestMs: [Double]
    let stageMedMs: [Double]
    let sumBestMs: Double
    let sumMedMs: Double
    let vtCrit: Double
    let eeCrit: Double
    let vtTop4: Double
    let eeTop4: Double
    let invalid: Int
}
var execSummaries = [ExecSummary]()
var execJsonRows = [[String: Any]]()

for ei in 0..<numEx {
    let spec = execSpecs[ei]
    var sb = [Double](repeating: 0.0, count: 5)
    var sm = [Double](repeating: 0.0, count: 5)
    var vtC = 0.0, eeC = 0.0, vt4 = 0.0, ee4 = 0.0
    var inv = 0
    for si in 0..<numSc {
        for p in 0..<5 {
            sb[p] += bestHalfMean(exStageTimes[ei][si][p])
            sm[p] += median(exStageTimes[ei][si][p])
        }
        let q = exQuals[ei][si]!
        vtC += q.vtCrit; eeC += q.eeCrit; vt4 += q.vtTop4; ee4 += q.eeTop4
        inv += q.invalid
    }
    let n = Double(numSc)
    let sumB = sb.reduce(0.0, +)
    let sumM = sm.reduce(0.0, +)
    let es = ExecSummary(
        spec: spec, stageBestMs: sb, stageMedMs: sm, sumBestMs: sumB, sumMedMs: sumM,
        vtCrit: vtC / n, eeCrit: eeC / n, vtTop4: vt4 / n, eeTop4: ee4 / n, invalid: inv
    )
    execSummaries.append(es)
    execCsv += String(format: "%@,\"%@\",%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                      spec.id, spec.label, sb[0], sb[1], sb[2], sb[3], sb[4], sumB, sumM,
                      es.vtCrit, es.eeCrit, es.vtTop4, es.eeTop4, inv)
    execJsonRows.append([
        "id": spec.id, "label": spec.label,
        "stage_best_half_ms": sb, "stage_median_ms": sm,
        "sum_5pass_best_half_ms": sumB, "sum_5pass_median_ms": sumM,
        "avg_vt_crit": es.vtCrit, "avg_ee_crit": es.eeCrit,
        "avg_vt_top4": es.vtTop4, "avg_ee_top4": es.eeTop4,
        "invalid": inv
    ])
}
try execCsv.write(toFile: "\(outDir)/execution_models.csv", atomically: true, encoding: .utf8)

// Histogram CSV
let phaseNames = ["temporal", "reverse", "graph", "hash", "expansion"]
var histCsv = "phase,calls,lanes_0,lanes_1,lanes_2,lanes_3,lanes_4,pct_0,pct_1,pct_2,pct_3,pct_4,mean_active_lanes\n"
var allBins = [UInt64](repeating: 0, count: 5)
for pi in 0..<5 {
    let slice = Array(totalHist[(pi * 5)..<(pi * 5 + 5)])
    for b in 0..<5 { allBins[b] += slice[b] }
    let calls = max(UInt64(1), slice.reduce(0, +))
    let evals = (0..<5).reduce(UInt64(0)) { $0 + UInt64($1) * slice[$1] }
    let meanLanes = Double(evals) / Double(calls)
    histCsv += String(format: "%@,%llu,%llu,%llu,%llu,%llu,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f\n",
                      phaseNames[pi], calls, slice[0], slice[1], slice[2], slice[3], slice[4],
                      100.0 * Double(slice[0]) / Double(calls),
                      100.0 * Double(slice[1]) / Double(calls),
                      100.0 * Double(slice[2]) / Double(calls),
                      100.0 * Double(slice[3]) / Double(calls),
                      100.0 * Double(slice[4]) / Double(calls),
                      meanLanes)
}
let allCalls = max(UInt64(1), allBins.reduce(0, +))
let allEvals = (0..<5).reduce(UInt64(0)) { $0 + UInt64($1) * allBins[$1] }
let overallMeanLanes = Double(allEvals) / Double(allCalls)
histCsv += String(format: "all,%llu,%llu,%llu,%llu,%llu,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f\n",
                  allCalls, allBins[0], allBins[1], allBins[2], allBins[3], allBins[4],
                  100.0 * Double(allBins[0]) / Double(allCalls),
                  100.0 * Double(allBins[1]) / Double(allCalls),
                  100.0 * Double(allBins[2]) / Double(allCalls),
                  100.0 * Double(allBins[3]) / Double(allCalls),
                  100.0 * Double(allBins[4]) / Double(allCalls),
                  overallMeanLanes)
try histCsv.write(toFile: "\(outDir)/vt_lane_histogram.csv", atomically: true, encoding: .utf8)

// Generate Markdown summary tables.md
let baseOp = opSummaries[0]
var md = "# STNC-Hash (`st-knn`) Unified Operator & Execution-Model Ablation (`\(device.name)`)\n\n"
md += "- **Device**: `\(device.name)`\n"
md += "- **Suite**: Suite v3 (`\(numSc)` dynamic trajectories, frozen CPU spatial-hash oracle, 3-substep temporal window, `K = 4`)\n"
md += "- **Protocol**: `\(repeats)` interleaved single-encoder rounds for operator ablations (per-scene median GPU ms summed across 13 scenes); `\(execRounds)` interleaved `MTLCounterSampleBuffer` stage-timestamp rounds for per-kernel & execution-model breakdown.\n\n"

md += "## 1. Unified Operator Ablation (`st-knn`, `hash s=2`)\n\n"
md += "| Variant | Sum GPU ms | Δ Time | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Worst Scene (min Crit) | Invalid |\n"
md += "|---|---:|---:|---:|---:|---:|---:|---|---:|\n"
for s in opSummaries {
    let dt = 100.0 * (s.sumMedMs / baseOp.sumMedMs - 1.0)
    let dtStr = (s.spec.id == "full_s2") ? "baseline" : String(format: "%+.1f%%", dt)
    md += String(format: "| %@ | **%.3f ms** | %@ | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %@ (%.1f%%) | %d |\n",
                 s.spec.label, s.sumMedMs, dtStr, s.vtCrit, s.eeCrit, s.vtTop4, s.eeTop4,
                 s.worstScene, s.worstCrit, s.invalid)
}

md += "\n## 2. Per-Kernel GPU Stage Breakdown (`st-knn`, `hash s=2`)\n\n"
let baseEx = execSummaries[0]
md += "| Stage Kernel | 13-Scene Sum (best-half ms) | 13-Scene Sum (median ms) | Share |\n"
md += "|---|---:|---:|---:|\n"
let stageLabels = ["`st_cfl_check`", "`st_pack_insert_hash`", "`st_prop_vt`", "`st_prop_ee_long`", "`st_prop_ee`"]
for p in 0..<5 {
    md += String(format: "| %@ | %.3f ms | %.3f ms | %.1f%% |\n",
                 stageLabels[p], baseEx.stageBestMs[p], baseEx.stageMedMs[p],
                 100.0 * baseEx.stageBestMs[p] / max(1e-6, baseEx.sumBestMs))
}
md += String(format: "| **Total (5 sampled passes)** | **%.3f ms** | **%.3f ms** | **100.0%%** |\n",
             baseEx.sumBestMs, baseEx.sumMedMs)

md += "\n## 3. Metal Execution-Model & Register-Layout Comparison (`hash s=2`)\n\n"
md += "| Execution / Memory Variant | `st_prop_vt` (ms) | Δ VT | `st_prop_ee` (ms) | Δ EE | 5-Pass Total (ms) | Δ Total | VT / EE Crit | Invalid |\n"
md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
for es in execSummaries {
    let dVt  = 100.0 * (es.stageBestMs[2] / baseEx.stageBestMs[2] - 1.0)
    let dEe  = 100.0 * (es.stageBestMs[4] / baseEx.stageBestMs[4] - 1.0)
    let dTot = 100.0 * (es.sumBestMs / baseEx.sumBestMs - 1.0)
    let baseTag = (es.spec.id == "metal_1t_hoisted")
    md += String(format: "| %@ | %.3f | %@ | %.3f | %@ | **%.3f** | %@ | %.2f%% / %.2f%% | %d |\n",
                 es.spec.label,
                 es.stageBestMs[2], baseTag ? "—" : String(format: "%+.1f%%", dVt),
                 es.stageBestMs[4], baseTag ? "—" : String(format: "%+.1f%%", dEe),
                 es.sumBestMs,      baseTag ? "baseline" : String(format: "%+.1f%%", dTot),
                 es.vtCrit, es.eeCrit, es.invalid)
}

md += "\n## 4. 4-Lane VT Candidate Distance Active-Lane Distribution\n\n"
md += "| Candidate Source | Quad Calls | 0 Lanes | 1 Lane | 2 Lanes | 3 Lanes | 4 Lanes | Mean Active Lanes |\n"
md += "|---|---:|---:|---:|---:|---:|---:|---:|\n"
let phaseLabels = ["Temporal (`own`)", "Reverse hints (`rev`)", "Graph-JFA (`vertGraph8`)", "Spatial hash (`2x2x2`)", "Face frontier (`faceAdj4`)"]
for pi in 0..<5 {
    let sl = Array(totalHist[(pi * 5)..<(pi * 5 + 5)])
    let c = max(UInt64(1), sl.reduce(0, +))
    let ev = (0..<5).reduce(UInt64(0)) { $0 + UInt64($1) * sl[$1] }
    md += String(format: "| %@ | %llu | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | **%.3f** |\n",
                 phaseLabels[pi], c,
                 100.0 * Double(sl[0]) / Double(c), 100.0 * Double(sl[1]) / Double(c),
                 100.0 * Double(sl[2]) / Double(c), 100.0 * Double(sl[3]) / Double(c),
                 100.0 * Double(sl[4]) / Double(c), Double(ev) / Double(c))
}
md += String(format: "| **All phases** | **%llu** | **%.2f%%** | **%.2f%%** | **%.2f%%** | **%.2f%%** | **%.2f%%** | **%.3f** |\n",
             allCalls,
             100.0 * Double(allBins[0]) / Double(allCalls), 100.0 * Double(allBins[1]) / Double(allCalls),
             100.0 * Double(allBins[2]) / Double(allCalls), 100.0 * Double(allBins[3]) / Double(allCalls),
             100.0 * Double(allBins[4]) / Double(allCalls), overallMeanLanes)

try md.write(toFile: "\(outDir)/tables.md", atomically: true, encoding: .utf8)

let fullJson: [String: Any] = [
    "device": device.name,
    "repeats": repeats,
    "exec_rounds": execRounds,
    "operator_ablation": opJsonRows,
    "execution_models": execJsonRows,
    "vt_histogram_25": totalHist,
    "vt_histogram_by_scene": zip(caches.map { $0.scenario.name }, sceneHist).map { ["scene": $0.0, "bins": $0.1] }
]
let jsonData = try JSONSerialization.data(withJSONObject: fullJson, options: [.prettyPrinted, .sortedKeys])
try jsonData.write(to: URL(fileURLWithPath: "\(outDir)/ablation_full.json"), options: .atomic)

print("\n" + md)
print("Saved all outputs to \(outDir)/")
