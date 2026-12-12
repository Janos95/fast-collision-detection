# STNC-Hash (`st-knn`) Unified Operator & Execution-Model Ablation (`Apple M3`)

- **Device**: `Apple M3`
- **Suite**: Suite v3 (`13` dynamic trajectories, frozen CPU spatial-hash oracle, 3-substep temporal window, `K = 4`)
- **Protocol**: `5` interleaved single-encoder rounds for operator ablations (per-scene median GPU ms summed across 13 scenes); `6` interleaved `MTLCounterSampleBuffer` stage-timestamp rounds for per-kernel & execution-model breakdown.

## 1. Unified Operator Ablation (`st-knn`, `hash s=2`)

| Variant | Sum GPU ms | Δ Time | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Worst Scene (min Crit) | Invalid |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Full STNC-Hash (hash s=2) | **5.397 ms** | baseline | 99.93% | 99.89% | 99.75% | 99.56% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Self-temporal reuse (T_{t-1}) | **5.498 ms** | +1.9% | 97.98% | 99.50% | 98.15% | 99.07% | 32K Single-Layer Fold (84.4%) | 0 |
| w/o All temporal state (memoryless s=2) | **3.386 ms** | -37.3% | 89.26% | 86.25% | 86.11% | 83.11% | 8K Two-Layer Shear (63.1%) | 0 |
| w/o Graph-JFA (N_Q) | **4.685 ms** | -13.2% | 99.88% | 99.73% | 99.58% | 98.88% | 8K Tight Twist (98.8%) | 0 |
| w/o Reverse hints (R_{t-1}) | **4.515 ms** | -16.3% | 99.84% | 98.79% | 99.50% | 98.64% | 10K Unstructured Fold (94.0%) | 0 |
| w/o VT-derived EE seeding | **4.182 ms** | -22.5% | 99.93% | 97.22% | 99.75% | 96.39% | 8K Fast Flick (85.9%) | 0 |
| w/o Target frontier (VT=0, EE=0) | **4.563 ms** | -15.4% | 96.76% | 99.35% | 96.08% | 98.37% | 32K Two-Layer Shear (83.6%) | 0 |
| EE Wing Frontier: 0 expansions | **4.926 ms** | -8.7% | 99.92% | 99.54% | 99.74% | 98.65% | Coarse-on-Fine Contact (97.8%) | 0 |
| EE Wing Frontier: 1 expansion | **5.094 ms** | -5.6% | 99.92% | 99.64% | 99.75% | 98.92% | Coarse-on-Fine Contact (98.3%) | 0 |
| EE Wing Frontier: 2 expansions | **5.258 ms** | -2.6% | 99.93% | 99.77% | 99.75% | 99.21% | Coarse-on-Fine Contact (99.0%) | 0 |
| EE Wing Frontier: 4 expansions (K) | **5.535 ms** | +2.6% | 99.93% | 99.90% | 99.75% | 99.58% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o CFL motion gate | **5.251 ms** | -2.7% | 98.01% | 97.94% | 97.84% | 97.62% | 8K Fast Flick (75.0%) | 0 |
| w/o Reservoir overflow | **5.418 ms** | +0.4% | 99.70% | 99.88% | 99.60% | 99.54% | 32K Single-Layer Fold (96.9%) | 0 |
| w/o Surface-column wide-face filing | **5.383 ms** | -0.3% | 99.92% | 99.89% | 99.75% | 99.56% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Crowded-bucket wide scan | **5.360 ms** | -0.7% | 99.93% | 99.89% | 99.75% | 99.53% | 12K Irregular Sleeve (99.4%) | 0 |
| w/o Morton mesh remap | **5.446 ms** | +0.9% | 99.92% | 99.89% | 99.75% | 99.55% | 12K Irregular Sleeve (99.4%) | 0 |
| Tier-3 fast budget (fast, s=6) | **4.371 ms** | -19.0% | 99.89% | 99.75% | 99.57% | 98.95% | 12K Irregular Sleeve (98.9%) | 0 |

## 2. Per-Kernel GPU Stage Breakdown (`st-knn`, `hash s=2`)

| Stage Kernel | 13-Scene Sum (best-half ms) | 13-Scene Sum (median ms) | Share |
|---|---:|---:|---:|
| `st_cfl_check` | 0.046 ms | 0.051 ms | 0.8% |
| `st_pack_insert_hash` | 0.421 ms | 0.444 ms | 7.7% |
| `st_prop_vt` | 1.764 ms | 1.895 ms | 32.1% |
| `st_prop_ee_long` | 0.285 ms | 0.291 ms | 5.2% |
| `st_prop_ee` | 2.974 ms | 3.185 ms | 54.2% |
| **Total (5 sampled passes)** | **5.489 ms** | **5.868 ms** | **100.0%** |

## 3. Metal Execution-Model & Register-Layout Comparison (`hash s=2`)

| Execution / Memory Variant | `st_prop_vt` (ms) | Δ VT | `st_prop_ee` (ms) | Δ EE | 5-Pass Total (ms) | Δ Total | VT / EE Crit | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-thread/query + hoisted 1-ring (Metal default) | 1.764 | — | 2.974 | — | **5.489** | baseline | 99.93% / 99.89% | 0 |
| 4-lane cooperative VT (per-cell quad) | 1.626 | -7.8% | 2.931 | -1.4% | **5.314** | -3.2% | 99.92% / 99.89% | 0 |
| 4-lane cooperative VT (2x2 flattened hash-layer) | 1.715 | -2.8% | 2.954 | -0.7% | **5.431** | -1.1% | 99.92% / 99.89% | 0 |
| 1-thread/query + on-demand 1-ring (0 live regs) | 1.951 | +10.6% | 3.615 | +21.6% | **6.341** | +15.5% | 99.93% / 99.89% | 0 |

## 4. 4-Lane VT Candidate Distance Active-Lane Distribution

| Candidate Source | Quad Calls | 0 Lanes | 1 Lane | 2 Lanes | 3 Lanes | 4 Lanes | Mean Active Lanes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal (`own`) | 3425371 | 12.50% | 0.55% | 2.34% | 4.62% | 79.99% | **3.391** |
| Reverse hints (`rev`) | 2979352 | 52.62% | 34.92% | 10.54% | 1.81% | 0.10% | **0.618** |
| Graph-JFA (`vertGraph8`) | 8447585 | 47.01% | 28.12% | 17.10% | 6.58% | 1.18% | **0.868** |
| Spatial hash (`2x2x2`) | 16455479 | 55.88% | 28.19% | 11.33% | 3.76% | 0.83% | **0.655** |
| Face frontier (`faceAdj4`) | 11854452 | 33.52% | 36.88% | 21.90% | 7.57% | 0.13% | **1.039** |
| **All phases** | **43162239** | **44.34%** | **28.83%** | **14.60%** | **5.29%** | **6.94%** | **1.017** |
