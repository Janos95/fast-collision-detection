# Contributing & Crowdsourced Co-Authorship

We are crowdsourcing a paper & open benchmark on **GPU Self-Collision Detection for Deformable Meshes (`st-knn` vs. `bvh8`)**.

If you ship a PR that **measurably improves speed or quality of either method**, **adds a strong new baseline**, or **fixes a real bug**, you become a **co-author** on the paper. No need to DM — just open a PR with your score!

## 1-Command Scoreboard (Suite v3 — 13 Scenarios)

```bash
# Apple Silicon (Metal)
bash scripts/score.sh

# NVIDIA GPU (CUDA)
bash scripts/score_cuda.sh --device-only

# NVIDIA GPU (Pure Warp)
bash scripts/score_warp.sh
```

The Metal and CUDA harnesses grade the detectors against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift` or `cuda/bench/oracle.hpp`). Suite v3 has **13 trajectories**. Ten use regular grids, including `8K Approaching Impact`. The three irregular scenes are `10K Unstructured Fold`, `12K Irregular Sleeve` and `Coarse-on-Fine Contact`.

Add `--json run1.json` to either native command to preserve scene-level results. For repeated runs on the same device, see the [replication protocol and validator](bench/replication/). Compare like timing modes and use the JSON values when checking a small recall change.

## 3 Recall-Target Tiers (Pareto Frontier)

Tiers are defined by **recall target, not by algorithm name** — any method (`st-knn`, `bvh8`, `meshlet-knn`, `warp`, etc.) with tunable speed/recall configs can compete across all 3 tiers:

- **Tier 1 — Exact (`100.0%` VT & EE crit):** target zero critical misses and zero invalid pairs. A printed `100.0%` can hide rounding. `Invalid` counts malformed emitted pairs, independently of recall.
- **Tier 2 — High-Recall (`≥ 99.5%` VT & EE crit):** near-exact temporal detection (`Invalid == 0`).
- **Tier 3 — Fast (`≥ 95.0%` VT & EE crit):** maximum speed where ~1–5% lower recall is tolerable (`Invalid == 0`).

## What Makes a Winning PR

Paste the Markdown output of `bash scripts/score.sh` (before & after on your machine) in your PR description. Valid wins include:

- **Faster at equal or better quality:** Lower `Sum GPU ms` without regressing `Avg VT Crit` / `Avg EE Crit` or bloating emitted pairs.
- **Higher quality at equal or better speed:** Higher `VT Crit` / `EE Crit` / `Top-4` recall (especially on **Folding Impact** cold-start, **12K Irregular Sleeve**, or **32K**!) while keeping runtime cost within `≤ 1–5%` (larger speed sacrifices for marginal recall must preserve the fast default or be gated behind an explicit budget/quality flag).
- **Bug fix or cleaner algorithm:** Fixing edge-case missed contacts, false positives, numerical issues, or adding a clean new GPU backend / CUDA / WebGPU port.

## Rules of the Road
- **Focus PRs on the active hillclimb targets (`st-knn`, `bvh8`, and `meshlet-knn`):** Reference baselines (`grid-hash`, `Newton/Warp`, and external academic runners in `baselines/` / `python/bench_*`) are kept as close to upstream "as-is" as possible for fair paper comparisons — please do not submit micro-optimization PRs for reference baselines.
- **Do not edit `Sources/fcd-bench/Oracle.swift` or `cuda/bench/oracle.hpp`** unless fixing a documented oracle bug (in a separate bugfix PR).
- **Benchmark scenes have exactly two homes:** `bench/scenes.hpp` (C++: CUDA harness, GIPC baseline, and — through `cuda/bench/warp_oracle.cpp` — `python/bench_warp.py`) and its Metal mirror `Sources/fcd-bench/SuiteScenes.swift` (fcd-bench plus the Metal reference baselines). Never paste scene generators into a harness or a baseline; include/compile the shared source instead, and keep the two mirrors 1:1 when a scene changes.
- **Keep Metal and CUDA in parity:** Algorithmic changes to `st-knn` or `bvh8` should update both backends (`Sources/FastCollision/Resources/*.metal` and `cuda/src/*.cu`) in the same PR so the two backends stay 1:1.
- **Keep algorithms general:** No scene-specific heuristics or hardcoded mesh dimensions.
- **Zero illegal pairs:** `Invalid` must be `0` on every scenario, and `Bloat` must stay bounded (`<= 2.5x`).
- **Status definitions:**
  - The harness grades average bloat across scenes. The contribution check above also applies the 2.5× bound to each scene.
  - `PASS`: `Invalid == 0`, `Bloat <= 2.5x`, `Avg VT Crit >= 90%`, `Avg EE Crit >= 80%`.
  - `WARN`: Valid output (`Invalid == 0`, `Bloat <= 2.5x`), but below the `90% / 80%` recall target (open hillclimb target!).
  - `FAIL`: Illegal pairs (`Invalid > 0`), excessive bloat (`> 2.5x`), or collapsed recall (`VT Crit < 50%` or `EE Crit < 20%`).
- **Core files to hack on:**
  - `core/` — shared C++17 mesh topology, BVH8 ordering/layout, config & per-step scheduling (used by both Metal via SwiftPM and CUDA via CMake/`build_cuda.*`)
  - `Sources/FastCollision/Resources/fcd_gpu_common.h` — shared GPU constants, uniform structs, and distance/hash/top-K math (included by both Metal `.metal` and CUDA `.cu`)
  - `Sources/FastCollision/Resources/StKnn.metal` & `cuda/src/st_knn.cu` — Spatio-Temporal k-NN kernels
  - `Sources/FastCollision/Resources/Bvh8.metal` & `cuda/src/bvh8.cu` — 8-wide FP16 GPU BVH8 kernels
  - `Sources/FastCollision/Resources/MeshletKnn.metal`, `Sources/FastCollision/MeshletKnn.swift` & `cuda/src/meshlet_knn.cu` — 2-level FP16 Meshlet-kNN backend
  - `python/fast_collision_warp.py` — Pure stock NVIDIA Warp ST-kNN backend
  - `Sources/FastCollision/FastCollisionEngine.swift` & `cuda/src/fast_collision_engine.cu` — dispatch & scheduling
  - `Sources/FastCollision/CollisionMesh.swift` & `core/src/collision_mesh.cpp` — topology tables & tree ordering
  - `bench/scenes.hpp` & `Sources/fcd-bench/SuiteScenes.swift` — canonical Suite v3 benchmark scenes shared by every harness and baseline
