# A returning contact gets full three-step credit after a missed search

Two disjoint triangles move apart and approach again. At the first search after they return, STNC-Hash reports no pairs. The three-step Top-4 score is still 100% because the same pair IDs were present two searches earlier. By the time Hash recovers them, two edges have crossed the opposing triangles.

This case for [#160](https://github.com/LuckyIYI/fast-collision-detection/issues/160) prescribes three searches, then releases the patches for one Newton VBD substep. It tests whether a score can hide a current miss. It cannot tell us how often the event occurs in a full cloth simulation.

## Reproduce

From the repository root in an x64 VS 2022 developer PowerShell with nvcc and Python on PATH, run the following command. The recorded runs used [66606d6](https://github.com/LuckyIYI/fast-collision-detection/commit/66606d6aa5db72197553117da9075a5a67dd7c30), an RTX 3080 Ti Laptop GPU, CUDA 12.4, Python 3.11.14, NumPy 2.4.6, Newton 1.8.0 and Warp 1.20.0.

```powershell
4,8 | ForEach-Object { .\bench\failure_modes\returning_fold\run_case.ps1 -Arch sm_86 -K $_ -Repeat 5 }
```

Adjust `-Arch` for the GPU. Each width has its own `.build/returning-fold-<K>` directory. The launcher builds the production detector and unchanged [CPU scoring bridge](../../../cuda/bench/warp_oracle.cpp), then appends to `trials.jsonl` and `boundary.jsonl`. Pass `-Built` to reuse that width's binaries. A separate stack calibration verifies that each backend can fill K slots. The scorer always ranks four.

To check the [recorded traces](traces.zip) without a GPU, run `python bench/failure_modes/returning_fold/verify.py`. It checks the common input positions, scores, capacities and controls, then recomputes intersections from the stored coordinates with an independent segment–plane test.

## First divergence

The input positions are identical through search 3. Nominal gap is the separation of the reference planes before the fixed tilt. VT denotes vertex–triangle and EE denotes edge–edge. The table holds at both K values.

| Search | Gap (mm) | Exact BVH8 VT / EE | Hash stride 2 VT / EE | Hash single-step Top-4 VT / EE | Hash three-step Top-4 VT / EE |
|---|---:|---:|---:|---:|---:|
| 0 | 3.000 | 6 / 9 | 6 / 9 | 100% / 100% | 100% / 100% |
| 1 | 5.775 | 6 / 9 | 6 / 9 | 100% / 100% | 100% / 100% |
| 2 | 7.650 | 0 / 0 | 0 / 0 | 100% / 100% | 100% / 100% |
| 3 | 1.800 | 6 / 9 | 0 / 0 | 0% / 0% | 100% / 100% |

Search 2 has no target slots and the scorer returns 1. At search 3, six VT and eight EE pairs are critical (closer than 3.75 mm). Current critical recall is zero for both types while the three-step critical score remains perfect. For instance, edges 1 and 3 are within the 2 mm contact margin, and their ID from search 1 still earns credit.

The first two strict intersections appear in the predicted positions at search 4, the second query of the released substep. Edge 1 crosses face 1 and edge 3 crosses face 0. Both persist at the end of the substep even though stride-two Hash now returns all 15 pairs. Positions have diverged by this point, so we stop comparing recall.

| Detector | Pairs at search 3 | K=4 trials with crossings | K=8 trials with crossings |
|---|---:|---:|---:|
| Exact BVH8, stride 1 | 15 | 0/5 | 0/5 |
| STNC-Hash, stride 2 | 0 | 5/5 | 5/5 |
| STNC-Hash, stride 1 | 15 | 0/5 | 0/5 |
| STNC-Meshlet, default | 0 | 5/5 | 5/5 |

## Why changing K does not help here

Each vertex has one possible opposing face and each edge has at most three possible opposing edges. The two pieces share no vertices or one-ring neighbours. Neither the local crease filter nor K=4 rules out these pairs. Lower edge ID owns the pair and the [Newton adapter](../../closed_loop/closed_loop.py) populates both solver rows. Both output buffers held 64 pairs, and there were no truncations or solver-row drops. Host replay and solver input agreed pair for pair through search 3.

The evidence points to refresh timing for Hash. Search 2 refreshes outside the radius, leaving no candidates. Each piece then moves only 0.390 radii, but the gap closes by 0.780 radii. With stride two, neither disconnected patch supplies a new seed in time. Three changes independently restore all 15 pairs at the return.

- Lower the peak gap from 1.02 to 1.00 radii, leaving a candidate.
- Raise it to 1.26 radii, making the final displacement 0.51 radii per vertex and triggering a refresh.
- Skip sample 0 to shift the refresh phase.

These are detector-only controls. They do not establish the cause of the Meshlet miss.

## Motion and solver

The search radius is 7.5 mm and the mean rest edge length is 4.767 mm. A fixed tilt avoids coplanar contact. Nominal sample spacing is 1/600 s. Maximum vertex displacements are 0.185, 0.125 and 0.390 radii for the three intervals. A cubic Hermite interpolation of the gap can use slopes 0.37, 0.25, 0 and −0.24 radii per interval. The detector sees only the samples. Each patch approaches at 0.54 m/s on release.

Newton runs four iterations with two queries and zero gravity. The live intersection check solves a float64 linear system and requires an interior hit on both the segment and the triangle. No changes to the frozen scenes, scoring code or detector kernels are needed.
