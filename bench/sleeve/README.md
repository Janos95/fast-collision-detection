# Pulling a sleeve over a rigid shoulder

An independent closed-loop case for [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114#issuecomment-7634708401). Which contacts does a sleeve actually need to slide over a wider part of a rigid form? The experiment uses a small position-based dynamics (PBD) solver written for this test. It has its own untruncated search and takes either detector's contact list through the same response code. It uses no Newton scenes or third-party assets.

## What happened

**Both K=4 detectors kept the sleeve clear in all five trials.** The same held for K=8 and the untruncated CPU search. With contact response disabled the first crossing was at frame 63, with 82 affected frames and a peak of 240 incidences. The sleeve was actually pulled over the shoulder in every trial. Its trailing edge moved from −140 mm to about −5.30 mm on average along the axis.

| Search | Runs with crossings | Frames with crossings | Peak | First frame | ms/frame, median [range] | Peak device MiB |
|---|---:|---:|---:|---:|---:|---:|
| Native CPU, untruncated | 0/5 | 0/720 | 0 | — | 69.47 [67.87–71.21] | 0 |
| BVH8 exact, K=4 | 0/5 | 0/720 | 0 | — | 9.32 [8.91–9.61] | 0.824 |
| STNC-Hash, K=4 | 0/5 | 0/720 | 0 | — | 8.76 [8.43–9.27] | 1.902 |
| BVH8 exact, K=8 | 0/5 | 0/720 | 0 | — | 16.83 [16.50–18.34] | 1.101 |
| STNC-Hash, K=8 | 0/5 | 0/720 | 0 | — | 16.85 [16.40–17.28] | 2.456 |

K=8 supplied many more of the nearby pairs on the same inputs. That extra coverage had no observable effect on the crossing count in this slow, frictionless pull. Maximum vertex motion was 0.601 mm per substep, about 8% of the query radius. The frame test cannot establish continuous separation or generalize to a faster pull, a folded sleeve or cloth self-contact.

| Reference replay | Critical VT pairs recovered, out of 886,394 | Critical EE pairs recovered, out of 2,551,358 |
|---|---:|---:|
| BVH8 exact, K=4 | 566,231 (63.88%) | 978,369 (38.35%) |
| STNC-Hash, K=4 | 566,231 (63.88%) | 978,369 (38.35%) |
| BVH8 exact, K=8 | 870,881 (98.25%) | 1,861,492 (72.96%) |
| STNC-Hash, K=8 | 870,593 (98.22%) | 1,861,000 (72.94%) |

[Per-run outcomes](results/runs.csv) · [Raw frames and telemetry](results/sleeve-3080ti.zip). Windows, RTX 3080 Ti Laptop GPU, CUDA 12.4, driver 610.60, sm_86, detector revision `66606d6`. All 225 samples across the accepted timing trials passed the monitor checks. Peak sampled temperature was 58 °C. Ten attempts saw another compute process and were excluded before looking at outcomes. There were no output truncations. Both K=4 detectors peaked at 3,152/6,104 VT and 4,816/18,064 EE outputs per search. For K=8 the counts were 6,186/12,208 and 9,632/36,128. The per-query K limits were reached even with this headroom.

The manifest hashes the original Windows build inputs byte for byte. Those six text files had LF line endings except for a final CRLF. To match a source digest, normalize the checkout to LF and replace only the last LF with CRLF before hashing. The numeric results reproduce from the archive independently of checkout line endings.

Check the archive with Python alone from the repository root.

```sh
python -m zipfile -e bench/sleeve/results/sleeve-3080ti.zip .build/sleeve-recorded
python bench/sleeve/verify.py .build/sleeve-recorded
```

## Reproduce

From the repository root with Python 3.10+, CUDA and a C++17 host compiler on PATH. Use an x64 VS developer shell on Windows.

```sh
python bench/sleeve/build.py
python bench/sleeve/run.py .build/sleeve-runs
python bench/sleeve/verify.py .build/sleeve-runs --csv .build/sleeve-summary.csv
```

Use a fresh output directory. For a quick geometry check after building, run `.build/sleeve/sleeve4 test`. For a single trial, run `.build/sleeve/sleeve4 hash` or `.build/sleeve/sleeve8 bvh`. The two binaries use `FCD_BVH_TOP_K` and `FCD_ST_KNN_SLOTS` at the same width. No production sources or Suite v3 inputs change.

On a dedicated single NVIDIA GPU, add `--monitor` to the collection command to check for contention. On Windows, `--graphics` followed by the process IDs of verified desktop graphics applications allows those G or C+G contexts only. Collection starts at no more than 8% GPU use and 70 °C, samples the process list and thermal throttling flags while the host process runs, and checks AC power on Windows. Contaminated trials are retained under `rejected-*` and excluded. CPU load and clock frequencies are uncontrolled.

## Case and controls

- [Generator](geometry.hpp), version 1. A 28 by 15 open tube of radius 23 mm initially surrounds the narrow end of a stationary closed form. The form has 23 vertices around each of 48 rings and a rounded asymmetric bulge with a maximum radius of 27.5 mm. The combined mesh has 1,526 vertices, 2,992 faces and 4,516 edges. The sleeve owns edge IDs 0–1,203 and the form owns 1,204–4,515. The two meshes have disjoint topology.
- [Motion](solver.hpp). The leading ring opens to 31 mm, turns 0.37 radians and moves 132 mm along the axis. The rest of the sleeve is free to stretch, slip or intersect the form. Gravity points against the pull. All arms start at rest, run 144 frames at 120 Hz and search once before each of four substeps per frame. Positions change after every search. There are five projection passes per substep with equal dynamic masses, damping, hoop and axial links, shear diagonals and weaker second-neighbour links. The drive, constraints, contact gap (1.5 mm), query radius (7.5 mm) and time step are fixed.
- Contact response. At each substep the solver forms a separating plane from the closest points of each cross-body vertex–triangle (VT) and edge–edge (EE) pair, at the pre-prediction positions. It projects unilateral normal constraints in sorted key order. VT runs in both directions. EE appears once with the lower edge ID first. Rigid vertices and the driven ring have zero inverse mass. There is no friction, cloth self-collision, ground plane, radial clamp or analytic projection back onto the form.
- Native CPU search uses the fixed body's z-sorted bounds followed by the repository's distance routines. It searches cross-body pairs directly without a K limit. BVH8 refits and searches every substep. STNC-Hash uses its standard propagation budget and hash stride two. Both CUDA detectors run on the combined mesh, including their existing adjacency/crease filters. Cross-body primitives share no neighbours. Same-body candidates can consume CUDA slots before the solver removes them. Native therefore differs in scope as well as budget. Full solver timings cannot isolate search speed.
- Each CUDA search requires the found counts to equal the written counts, bounded by the queried capacities of K times the vertex and edge counts. The harness verifies edge ordering, indices, per-owner counts, and uniqueness of the cross-body list. The native list grows dynamically. Any failed check aborts the run.

## Measurements

A crossing is a sleeve edge piercing a rigid triangle or a rigid edge piercing a sleeve triangle on the **solved state** at the end of a frame. Count edge–triangle incidences, including triangle boundaries, with the two edge endpoints strictly on opposite sides of the plane. Tangencies, coplanar pairs, self-crossings and transients between frames are outside this measure. The check uses double precision, both directions, and no detector outputs. Frame numbers start at 1 after a checked, crossing-free initial state. A blank first failure means no sampled frame failed.

The disabled-response control uses the same motion and material. The self-test compares the accelerated contact and crossing queries with brute force on the initial and an intentionally intersecting pose. It also checks closest-point distances, signs and grazing cases.

Each of five rounds rotates the launch order, putting every arm in each ordinal position once. One fresh process per trial. Time the whole substep loop with a steady host clock, including packing, CPU or CUDA search, upload/readback where applicable, capacity checks, filtering, sorting, plane construction, projection and velocity update. Exclude setup, crossing analysis and CSV output. Report the median of the five trial means over frames 13–144. Count crossings over all 144 frames.

[Device memory](engine.cu) is the peak sum of live bytes requested from `cudaMalloc` in the detector engine, including inputs and outputs. The benchmark observes the host allocation calls and checks that all tracked buffers are released. No meshlet backend is created. This omits CUDA context, code, driver rounding, internal runtime allocations and host memory. Native uses no device buffers.

[Replay](main.cpp) is a separate untimed pass. Feed each detector the positions generated by the untruncated solver, always advancing physics with the native list. Count exact pair identities at the same substep over **all** cross-body pairs closer than 3.75 mm. This denominator can exceed K. It gives no tie or temporal credit and differs from Suite v3 Top-4 recall. The checker compares reference counts, tail positions, maximum motion and crossing traces across the replays.
