# Closed-Loop Multi-Cable Validation Benchmark (`bench/cables/`)

Standalone, zero-external-dependency Metal XPBD closed-loop multi-cable validation suite for `FastCollision` (Paper RFC #114 §1 & #115).

## Scientific Integrity Protocol

- **100% `FastCollision`-driven contact resolution:** Every self- and inter-cable contact is resolved **solely** from the VT and EE candidate pairs emitted by `FastCollision`'s C99 ABI (`fcd_detect_sized` → `self_vt_ee_from_pairs`). There is **no** `self_local_crease_guard`, **no** brute-force strip fallback, and **no** heuristic safety net, so any recall gap manifests honestly as penetrations or trajectory drift.
- **Bit-for-bit identical initial state & scripted boundary motion:** All 7 official backends start from the exact same initial vertex coordinates (`vel = 0`) and receive identical deterministic scripted boundary actuation on every substep.
- **Independent `float64` audit (`audit_cables.py`):** Exact double-precision 3D Möller-Trumbore triangle-triangle intersection checks (self- and cross-cable) plus exact analytical obstacle (`nist_tb3_obstacles.json`) and optional CAD `.obj` mesh (`tb3_fixtures.obj` + `tb3_board.obj`, 61,558 triangles) checks across all checkpoint frames (`f = 0, 100, ..., 1000`).
- **Structural vs. real-contact share (`struct_pct` / `real_contacts`):** Matching `bench/contact_audit` (PR #162 / Issue #61), off-timer pair classification measures the exact fraction of emitted Top-4 VT+EE pairs that are structural (within 4 mesh hops and rest separation `< query_r`) versus active non-local physical contacts (`Active VT + Active EE` within `d_min`).
- **Closed-loop parity:** Vertex RMS drift (`mm`), peak vertex drift (`mm`), and mean relative Kirchhoff-Love elastic energy error (`|E - E_ref| / E_ref %`) measured directly against Tier-1 exact ground truth `bvh8 (exact, s=1)`.

## Official 7-Backend Matrix (C99 ABI `include/fast_collision.h`)

| Backend ID | Paper Label | `FcdBackend` | `hash_stride` | `bvh_stride` | `meshlet_high_recall` | `fcd_set_fast_budget` |
|---|---|---|---:|---:|---:|---:|
| `bvh8_exact` | `bvh8 (exact, s=1)` | `FCD_BACKEND_BVH8` | 2 | 1 | 0 | — |
| `bvh8_amort` | `bvh8 (amort, s=2)` | `FCD_BACKEND_BVH8` | 2 | 2 | 0 | — |
| `st_knn_hash` | `st-knn (hash, s=2)` | `FCD_BACKEND_ST_KNN` | 2 | 1 | 0 | 0 |
| `st_knn_fast` | `st-knn (fast, s=6)` | `FCD_BACKEND_ST_KNN` | 6 | 1 | 0 | 1 |
| `meshlet_high` | `meshlet-knn (s=6, high)` | `FCD_BACKEND_MESHLET_KNN` | 1 | 1 | 1 | — |
| `meshlet_fast` | `meshlet-knn (s=6)` | `FCD_BACKEND_MESHLET_KNN` | 1 | 1 | 0 | — |
| `grid_hash` | `grid-hash (exact)` | `FCD_BACKEND_GRID_HASH` | 1 | 1 | 0 | — |

## Scenarios

1. **Scenario A — Official NIST Task Board #3 (`nist_tb3_16k`):** `16,221v` / `26,392t` (26-pin `33 × 1.0 mm` gray flat IDC ribbon `401×21`, `Ø6.0 mm` red Cat 6 `1,300×3`, `Ø3.5 mm` black audio `1,300×3`) routed through 191 exact CAD obstacles (`data/nist_tb3_obstacles.json`), driven through a continuous multi-harmonic weave/pull over `1,000` frames @ 60 Hz (`8,000` substeps, `qR = 7.5 mm`).
2. **Scenario B — Tight Multi-Cable Ribbon-Twist & Cross-Bundle (`cable_twist_bundle_16k`):** `16,884v` / `32,000t` (4 flat `360 × 36 × 1.2 mm` IDC ribbons, `201×21` each, 2 lower along X + 2 orthogonal upper along Y cleanly separated by `4.8 mm` at `t = 0` with `0` initial overlap). Over `1,000` frames @ 60 Hz (`6,000` substeps, `qR = 5.5 mm`), all 4 ribbons actively counter-twist `±270°`, press across all 4 crossing zones, and slide laterally — sustaining **`~4,508` active VT + `~8,309` active EE contacts on every substep**.
3. **NIST TB3 Mesh-Scale Sweep (`4K` → `16K` → `32K`):** `nist_tb3_4k` (`4,051v` / `6,232t`), `nist_tb3_16k` (`16,221v` / `26,392t`), and `nist_tb3_32k` (`32,225v` / `52,312t`), `120` frames (`960` substeps) each across all 7 backends.

## Reproduction

`run_cables_metal.sh` auto-detects full Xcode vs macOS Command Line Tools (applying the `-vfsoverlay` workaround only on CLT), compiles `libFastCollision.dylib` + `libFastCollisionC.dylib` into `/tmp/fcd_cables_build/`, compiles `cables_bench.mm`, and runs the requested scenario.

```bash
# Fast ~15-second 30-frame smoke check (bvh8 vs st-knn vs meshlet-knn, asserts 0 penetrations & 0 NaNs)
bash bench/cables/run_cables_metal.sh --quick

# Full 1,000-frame benchmark (all 7 backends x 2 scenarios) + 4K/16K/32K scaling sweep + float64 audit
bash bench/cables/run_cables_metal.sh

# Or run a single custom scenario/backend directly
bash bench/cables/run_cables_metal.sh --scenario nist_tb3_16k --backend st_knn_fast --frames 1000
```

## Reference Results

- Hardware: **Apple M4 Pro** (macOS arm64, Metal GPU), built cleanly from `origin/main` (`66606d6`).
- Results live in [`results/m4_pro/tables.md`](results/m4_pro/tables.md), [`results/m4_pro/closed_loop.csv`](results/m4_pro/closed_loop.csv), and [`results/m4_pro/scaling.csv`](results/m4_pro/scaling.csv).
