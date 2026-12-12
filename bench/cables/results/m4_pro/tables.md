# Closed-Loop Multi-Cable Validation Benchmark (`Apple M4 Pro`, `66606d6`)

All runs execute a standalone Metal XPBD multi-cable solver where **100% of self- and inter-cable contact resolution is driven solely by `FastCollision`'s emitted VT + EE pairs** (zero fallback / zero local crease guard). Penetrations are independently audited in `float64` across 11 checkpoints (`f = 0, 100, ..., 1000`), and trajectory/energy drift is measured against `bvh8 (exact, s=1)`. `Struct %` reports the share of emitted Top-4 VT+EE pairs that are structural (within 4 mesh hops and rest separation `< query_r`, matching `bench/contact_audit` PR #162 / Issue #61), while `Real Contacts` reports active non-local physical contacts (`Active VT + Active EE` within `d_min`).

## Scenario A — Official NIST Task Board #3 (`nist_tb3_16k`: `16,221v` / `26,392t`, 3 cables + 191 CAD obstacles, `1,000` frames = `8,000` substeps)

| Backend | Det (ms/step) | vs Grid | vs BVH8 | Frame (ms) | FPS | Struct % | Real Contacts (VT / EE) | Tri-Tri Pen (11 ckpts) | Obs / CAD OBJ Pen | Mean / Final RMS Drift (mm) | Max Drift (mm) | Mean \|ΔE\|/E (%) | NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0.2658 | 3.66× | 1.00× | 18.775 | 53.3 | 99.2% | 927 (274 / 653) | 0 | 0 / 0 | 0.0000 / 0.0000 | 0.000 | 0.0000% | 0 |
| `bvh8 (amort, s=2)` | 0.1823 | 5.34× | 1.46× | 18.201 | 54.9 | 99.1% | 1293 (329 / 964) | 3 | 0 / 0 | 0.1320 / 0.0056 | 3.177 | 0.0848% | 0 |
| `st-knn (hash, s=2)` | 0.2258 | 4.31× | 1.18× | 18.163 | 55.1 | 99.2% | 926 (274 / 653) | 0 | 0 / 0 | 0.0020 / 0.0009 | 0.270 | 0.0107% | 0 |
| `st-knn (fast, s=6)` | 0.1701 | 5.72× | 1.56× | 17.831 | 56.1 | 99.2% | 926 (274 / 653) | 0 | 0 / 0 | 0.0019 / 0.0008 | 0.270 | 0.0056% | 0 |
| `meshlet-knn (s=6, high)` | 0.1706 | 5.70× | 1.56× | 17.840 | 56.1 | 99.2% | 926 (274 / 652) | 0 | 0 / 0 | 0.0015 / 0.0001 | 0.269 | 0.0109% | 0 |
| `meshlet-knn (s=6)` | 0.1587 | 6.13× | 1.68× | 17.795 | 56.2 | 99.2% | 926 (274 / 652) | 0 | 0 / 0 | 0.0013 / 0.0002 | 0.269 | 0.0087% | 0 |
| `grid-hash (exact)` | 0.9727 | 1.00× | 0.27× | 24.913 | 40.1 | 99.2% | 926 (274 / 653) | 0 | 0 / 0 | 0.0017 / 0.0028 | 0.198 | 0.0077% | 0 |

## Scenario B — Tight Multi-Cable Ribbon-Twist & Cross-Bundle (`cable_twist_bundle_16k`: `16,884v` / `32,000t`, 4 crossing IDC ribbons ±270° twist, `1,000` frames = `6,000` substeps)

| Backend | Det (ms/step) | vs Grid | vs BVH8 | Frame (ms) | FPS | Struct % | Real Contacts (VT / EE) | Tri-Tri Pen (11 ckpts) | Mean / Final RMS Drift (mm) | Max Drift (mm) | Mean \|ΔE\|/E (%) | NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0.3710 | 2.27× | 1.00× | 12.994 | 77.0 | 93.6% | 12817 (4508 / 8309) | 0 | 0.0000 / 0.0000 | 0.000 | 0.0000% | 0 |
| `bvh8 (amort, s=2)` | 0.2131 | 3.95× | 1.74× | 12.592 | 79.4 | 93.7% | 18853 (5518 / 13336) | 0 | 0.0492 / 0.0204 | 0.796 | 0.2565% | 0 |
| `st-knn (hash, s=2)` | 0.2700 | 3.12× | 1.37× | 12.358 | 80.9 | 93.6% | 12815 (4507 / 8308) | 0 | 0.0021 / 0.0002 | 0.837 | 0.0053% | 0 |
| `st-knn (fast, s=6)` | 0.2310 | 3.65× | 1.61× | 12.831 | 77.9 | 93.6% | 12826 (4512 / 8314) | 0 | 0.0022 / 0.0002 | 0.816 | 0.0120% | 0 |
| `meshlet-knn (s=6, high)` | 0.2579 | 3.27× | 1.44× | 13.258 | 75.4 | 93.6% | 12804 (4502 / 8302) | 0 | 0.0023 / 0.0002 | 0.919 | 0.0231% | 0 |
| `meshlet-knn (s=6)` | 0.2271 | 3.71× | 1.63× | 12.626 | 79.2 | 93.6% | 12803 (4502 / 8301) | 0 | 0.0025 / 0.0002 | 0.918 | 0.0244% | 0 |
| `grid-hash (exact)` | 0.8426 | 1.00× | 0.44× | 15.302 | 65.4 | 93.6% | 12821 (4510 / 8312) | 0 | 0.0021 / 0.0002 | 0.913 | 0.0066% | 0 |

## NIST Task Board #3 Mesh-Scale Sweep (`4K` → `16K` → `32K`, `120` frames = `960` substeps each)

### 4K Tier (`4,051v` / `6,232t`, 191 CAD obstacles)

| Backend | Det GPU (ms/step) | Coll Total (ms/f) | Solver (ms/f) | Frame (ms) | FPS | vs Grid | vs BVH8 Det | Obs / CAD Pen | Tri-Tri Pen* | RMS Drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0.1389 | 2.696 | 8.152 | 14.417 | 69.4 | 3.93× | 1.00× | 0 / 0 | 40 | 0.0000 |
| `bvh8 (amort, s=2)` | 0.0707 | 2.018 | 7.008 | 12.237 | 81.7 | 7.72× | 1.96× | 0 / 0 | 40 | 0.0119 |
| `st-knn (hash, s=2)` | 0.1570 | 2.959 | 8.781 | 15.399 | 64.9 | 3.48× | 0.88× | 0 / 0 | 40 | 0.0003 |
| `st-knn (fast, s=6)` | 0.1014 | 2.409 | 8.266 | 14.374 | 69.6 | 5.39× | 1.37× | 0 / 0 | 40 | 0.0005 |
| `meshlet-knn (s=6, high)` | 0.1086 | 2.586 | 8.941 | 15.208 | 65.8 | 5.03× | 1.28× | 0 / 0 | 40 | 0.0003 |
| `meshlet-knn (s=6)` | 0.1095 | 2.654 | 9.154 | 15.509 | 64.5 | 4.99× | 1.27× | 0 / 0 | 40 | 0.0003 |
| `grid-hash (exact)` | 0.5460 | 5.653 | 6.654 | 16.049 | 62.3 | 1.00× | 0.25× | 0 / 0 | 40 | 0.0004 |

### 16K Tier (`16,221v` / `26,392t`, 191 CAD obstacles)

| Backend | Det GPU (ms/step) | Coll Total (ms/f) | Solver (ms/f) | Frame (ms) | FPS | vs Grid | vs BVH8 Det | Obs / CAD Pen | Tri-Tri Pen* | RMS Drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0.2746 | 4.220 | 9.975 | 18.363 | 54.5 | 3.46× | 1.00× | 0 / 0 | 3 | 0.0000 |
| `bvh8 (amort, s=2)` | 0.1837 | 4.032 | 9.905 | 17.781 | 56.2 | 5.18× | 1.49× | 0 / 0 | 3 | 0.1844 |
| `st-knn (hash, s=2)` | 0.2338 | 3.863 | 9.949 | 17.866 | 56.0 | 4.07× | 1.17× | 0 / 0 | 3 | 0.0007 |
| `st-knn (fast, s=6)` | 0.1882 | 3.618 | 10.633 | 18.590 | 53.8 | 5.06× | 1.46× | 0 / 0 | 3 | 0.0013 |
| `meshlet-knn (s=6, high)` | 0.1799 | 3.632 | 10.664 | 18.996 | 52.6 | 5.29× | 1.53× | 0 / 0 | 3 | 0.0007 |
| `meshlet-knn (s=6)` | 0.1609 | 3.307 | 10.166 | 17.827 | 56.1 | 5.91× | 1.71× | 0 / 0 | 3 | 0.0008 |
| `grid-hash (exact)` | 0.9512 | 9.615 | 9.947 | 24.428 | 40.9 | 1.00× | 0.29× | 0 / 0 | 3 | 0.0006 |

### 32K Tier (`32,225v` / `52,312t`, 191 CAD obstacles)

| Backend | Det GPU (ms/step) | Coll Total (ms/f) | Solver (ms/f) | Frame (ms) | FPS | vs Grid | vs BVH8 Det | Obs / CAD Pen | Tri-Tri Pen* | RMS Drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bvh8 (exact, s=1)` | 0.5828 | 7.673 | 13.163 | 26.166 | 38.2 | 3.90× | 1.00× | 0 / 0 | 0 | 0.0000 |
| `bvh8 (amort, s=2)` | 0.3273 | 6.785 | 13.229 | 25.393 | 39.4 | 6.95× | 1.78× | 0 / 0 | 0 | 0.0948 |
| `st-knn (hash, s=2)` | 0.4032 | 6.264 | 12.998 | 24.593 | 40.7 | 5.64× | 1.45× | 0 / 0 | 0 | 0.0056 |
| `st-knn (fast, s=6)` | 0.2972 | 5.419 | 13.100 | 23.737 | 42.1 | 7.65× | 1.96× | 0 / 0 | 0 | 0.0144 |
| `meshlet-knn (s=6, high)` | 0.3308 | 5.807 | 13.523 | 24.662 | 40.5 | 6.87× | 1.76× | 0 / 0 | 0 | 0.0069 |
| `meshlet-knn (s=6)` | 0.2925 | 5.379 | 13.411 | 23.894 | 41.9 | 7.77× | 1.99× | 0 / 0 | 0 | 0.0073 |
| `grid-hash (exact)` | 2.2735 | 21.241 | 13.284 | 39.951 | 25.0 | 1.00× | 0.26× | 0 / 0 | 0 | 0.0059 |

*Note on scaling-sweep Tri-Tri Pen:* At `32K`, all 7 backends achieve `0` tri-tri, `0` analytical obstacle, and `0` CAD `.obj` intersections. At coarse `4K` (`4.7 mm` longitudinal cell length wrapping a `R = 3.2 mm` pulley post) and transient `16K` frame 120, the reported self-crease count (`40` at `4K`, `3` at `16K`) is identical across exact `bvh8 (exact, s=1)`, exact `grid-hash (exact)`, and all 4 STNC backends (`<= 0.0014 mm` RMS drift), confirming zero collision-detector recall discrepancy.
