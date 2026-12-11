# Which contacts belong in four slots?

A follow-up to [#144](https://github.com/LuckyIYI/fast-collision-detection/pull/144) for [#115](https://github.com/LuckyIYI/fast-collision-detection/issues/115) and [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114).

**In a two-sided guided pinch at 16 subdivisions, global K=4 dropped the block. Global K=8 held it with 1.515 mm peak slip. Prioritizing critical cross-body pairs within K=4 held it with 0.542 mm peak slip.** The analytic reference reached 0.532 mm. Global K=4 held at the other four resolutions. This experiment trades global recall and time for cross-body coverage. It leaves the production backends and frozen scorer unchanged.

![Two-sided grasp coverage and peak slip](results/budget-3080ti.png)

The left panel scores the same reference inputs. The right panel shows closed-loop slip on a log scale. Markers at each resolution are offset horizontally for readability. Run `python bench/rigid_deformable/plot_budget.py` with Matplotlib to regenerate the figure.

## Rolling sphere

We used the existing oracle on all 48 frames at 12 and 24 subdivisions per body face, in both insertion orders. Each policy sees the same complete in-radius candidate list. Critical means distance below half the 7.5 mm query radius. The target is the tie-aware, independently ranked cross-body Top-4 from the original benchmark. The separate all-critical count includes every eligible critical cross-body pair. Empty frames contribute zero slots.

The CPU sweep reserves one through four slots per query for cross-body candidates, then fills the remaining slots from global distance order. A second sweep limits reservations to critical candidates. A full critical reservation is equivalent to sorting by critical cross-body status first and squared distance second. All four-slot policies emit the same number of pairs for a given ownership. A slot is never left empty solely because no cross-body partner qualifies.

### Dense sphere VT, either body order

| Selection | Critical cross-body Top-4 | All critical cross-body | Global critical Top-4 |
|---|---:|---:|---:|
| Global 4 | 1,429 / 2,135 (66.93%) | 45.76% | 100.00% |
| Global 8 | 2,086 / 2,135 (97.70%) | 89.50% | 100.00% |
| Reserve 1 critical | 1,480 / 2,135 (69.32%) | 47.39% | 99.99% |
| Reserve 2 critical | 1,523 / 2,135 (71.33%) | 48.77% | 99.98% |
| Reserve 3 critical | 1,912 / 2,135 (89.56%) | 61.22% | 99.92% |
| Critical-first 4 | 2,135 / 2,135 (100%) | 68.36% | 99.88% |

Critical-first recovered 706 additional targeted contacts, displacing 706 same-body critical contacts. Reserving all four slots for any cross-body contact gave the same critical coverage but displaced 10,031 same-body critical contacts. For global 8, the denominator stays at four to compare a common target. It covers 2,795 of 3,123 total critical cross-body contacts. Critical-first covers 2,135. Full recall of the Top-4 target follows from the priority rule given exhaustive discovery. Whether the extra contacts matter requires a separate physical test.

### Dense sphere EE, fixed physical denominator

For a cross-body edge pair, assign the budget to exactly one endpoint. Keep same-body pairs with the original lower edge ID. Preserve the original distance calculation and canonical output key. In this mesh the default lower-ID owner is the deformable edge in normal order and the rigid edge in reverse order. Forcing the owner verifies the effect independently of reindexing.

| Owner | Global 4 | Global 8 | Critical-first 4 |
|---|---:|---:|---:|
| Deformable | 1,728 / 8,550 | 3,324 / 8,550 | 1,728 / 8,550 |
| Rigid | 3,331 / 8,550 | 7,446 / 8,550 | 5,899 / 8,550 |

With rigid ownership, changing the ranking recovers 2,568 pairs at K=4. With deformable ownership the four-slot ceiling already binds. The independently ranked EE target itself contains 1,728 slots in one order and 5,899 in the other. Its 100% versus 56.47% global-4 scores alone obscure this difference. The two effects interact and should not be added.

### CUDA check

This prototype uses exact BVH8 at stride one. Only the benchmark copy of the traversal changes. A four-bit mask marks priority entries, warm starts recompute those bits, and the traversal retains a search radius of at least the critical distance while any ordinary slot remains. Once all four slots hold priority contacts it may shrink to the worst retained distance. Global 8 uses the existing compile-time width with no skipped steps. GPU EE ownership stays canonical. Alternative ownership was tested in the CPU sweep only.

On the RTX 3080 Ti Laptop GPU, all 1,152 per-frame metric rows matched CPU predictions for global 4, global 8 and critical-first 4. This covers 2 resolutions × 2 orders × 48 frames × 3 policies × VT/EE. No output was truncated, duplicated, out of budget, or excluded by the oracle. Matching counts allow different IDs across distance ties.

## Closed-loop guided pinch

Two 32 mm square compliant skins grip a 20 mm rigid cube of mass 80 g on a frictionless vertical guide. Prescribed jaw motion closes the nominal gap from 5 to 2.85 mm over 120 ms. The block is supported during closure and released under gravity for 480 ms. Each trajectory integrates 1,200 steps at 0.5 ms. Each pad is a Winkler foundation with independent viscoelastic columns. Normal contact stiffness is 40 MN/m³. The pad has normal stiffness 5 MN/m³, damping 60 kN·s/m³ and tangential stiffness 3 MN/m³. The friction coefficient is 0.5. The contact layer is 3.75 mm. All settings, body order, initial state and update cadence remain fixed across policies.

### Two-sided force integration

Each contact surface samples the other along the guide's transverse axis. Pad vertices query block triangles. Block vertices on either contact face query pad triangles. Each pass gets half the projected area. A sample counts once, even on triangle boundaries. Integrating pressure on both sides at full weight would double the load.

For each vertex, the solver tests the returned triangles for coverage of its normal projection. The lowest covering face ID resolves ties. On the block side, barycentric weights interpolate the gap and distribute the normal reaction to the same pad columns. The solver sums both passes before applying the shear spring and Coulomb limit once per column. An unreported contact supplies no force. EE pairs and same-body pairs remain in the detector workload and scoring but supply no forces in this model.

The reference uses the square footprint and direct grid interpolation independent of the returned faces. The detector and reference use the same mechanics. Uniform pressure at aligned and offset poses must give 28.8 N total across both pads for each choice of quadrature. The harness checks this, discrete free fall with no contacts, force balance, the friction bound and agreement between interpolated gap and grid geometry. The two one-sided controls allocate full area to their active direction.

### Peak downward slip in mm

| Pad subdivisions | Reference | Global 4 | Global 8 | Critical-first 4 |
|---|---:|---:|---:|---:|
| 10 | 0.488 | 0.500 | 0.499 | 0.488 |
| 12 | 0.469 | 0.510 | 0.468 | 0.472 |
| 14 | 0.474 | 2.315 | 5.843 | 0.474 |
| 16 | 0.532 | 123.938 (drop) | 1.515 | 0.542 |
| 18 | 0.511 | 1.949 | 0.801 | 0.542 |

The contact area vanishes after 26 mm of slip. The global four-slot drop is specific to one resolution here. The outcome is sensitive to the pad grid. At 16 subdivisions both global budgets drop the block when restricted to either direction alone. Combining the directions changes the K=8 outcome.

| At 16 subdivisions | Reference | Global 4 | Global 8 | Critical-first 4 |
|---|---:|---:|---:|---:|
| Pad-only peak slip (mm) | 0.595 | 1,131.289 | 1,131.289 | 0.599 |
| Block-only peak slip (mm) | 0.520 | 809.637 | 728.094 | 0.551 |
| Two-sided normal load at release (N) | 3.794 | 3.199 | 3.668 | 3.794 |
| Two-sided final slip (mm) | 0.231 | 123.938 | 1.509 | 0.307 |
| Two-sided peak contact-layer overlap (mm) | 0.395 | 0.893 | 0.511 | 0.871 |

Critical-first reduces slip but allows more peak layer overlap than global 8. The solid gap stays positive by construction. Geometric penetration is zero in every run. The guide constrains lateral motion and rotation, and the model omits inter-column elasticity. These data cannot establish penetration prevention, free-body grasp stability or general superiority of one contact policy. Where same-body contacts are irrelevant, filtering them out entirely would be another useful control.

### Identical inputs at 16 subdivisions

Closed-loop motions diverge after a missed contact. In replay, each step starts with the analytic trajectory's pad and block state. Each detector still drives a full physics update. The next step restores the next reference state. Counts below use 13 oracle checkpoints and every step for the load-bearing samples.

| Policy | Pad samples supplied | Block samples supplied | Critical cross-body VT Top-4 | Critical cross-body EE Top-4 | Global critical VT Top-4 |
|---|---:|---:|---:|---:|---:|
| Global 4 | 0 / 236,874 | 41,879 / 172,692 | 7.48% | 27.88% | 100% |
| Global 8 | 0 / 236,874 | 63,174 / 172,692 | 14.15% | 54.57% | 100% |
| Critical-first 4 | 236,872 / 236,874 | 168,842 / 172,692 | 100% | 99.87% | 60.91% |

The cross-body VT target includes 21,174 critical slots. Across all 33,960 critical cross-body VT pairs, critical-first covers 62.35%. It misses 33 of 26,112 target EE slots. Even complete VT Top-4 recall leaves some loaded projections uncovered. This is a benchmark-only option for studying the effect of contact selection.

### End-to-end cost

Each sample averages 1,200 complete steps on an RTX 3080 Ti Laptop GPU (Windows, CUDA 12.4, driver 610.60, sm_86). Construction, reference-state restoration and CPU oracle scoring are outside the timer. The timer includes position updates, upload, detection, readback, both projection passes and integration. Each block warms up all three detectors and runs the six possible orders once. Three blocks per mode give 18 measurements per detector. The blocks alternate in the order closed, replay, replay, closed, closed, replay.

The GPU had to start on AC power at or below 70 °C and 8% utilization. During collection any additional compute context, loss of AC or thermal slowdown invalidates the block. Only four verified desktop graphics processes were allowed. The first set passed all 185 telemetry checks and reached 69 °C. One pair of blocks ran faster across all policies, so the table also reports the median percentage difference within each paired trial. This is a deterministic fixture. Timing repeats measure noise on this hardware.

| ms per step, median | Global 4 | Global 8 | Critical-first 4 | Paired vs global 4 | Paired vs global 8 |
|---|---:|---:|---:|---:|---:|
| Closed loop | 0.321 | 0.400 | 0.413 | +24.2% | +1.8% |
| Identical inputs | 0.333 | 0.375 | 0.411 | +24.3% | +9.4% |

The global four-slot closed loop has less work after the block falls. Use replay to compare time on equal inputs. All 18 replay trials cost more with critical-first than either global budget.

The supplemental host-monitored run used the same binaries and required at most 20% CPU load to start and at most 25% median CPU load during collection. One additional balanced closed-loop block passed. Medians were 0.248, 0.297 and 0.306 ms for global 4, global 8 and critical-first 4. Paired differences were +23.2% and +3.4%. Other jobs and variable host load limited the supplemental test to that block. The supplemental measurements are separate from the table.

## Reproduction

[Recorded CSVs and telemetry](results/budget-3080ti.zip) include the CPU policy sweep, per-frame CUDA scores, both solver directions, the resolution sweep and timing blocks. The last column containing unguarded elapsed time from the physics runs is omitted from archived summaries. Only the timing blocks measure performance. The sphere and the standalone detector libraries use source fb09a8e. The solver was developed on 85b612a, which only changes the author list.

Run these commands from the repository root to verify the recorded data without a GPU.

~~~sh
python -m zipfile -e bench/rigid_deformable/results/budget-3080ti.zip .build/budget-recorded
python bench/rigid_deformable/run_budget.py .build/budget-recorded verify
~~~

To rebuild, use Python 3.10+, CUDA on PATH and an x64 Visual Studio developer shell. The builder checks both source hashes, applies the benchmark patch to a private copy and leaves the default library untouched. The private body-boundary setter is scoped to one loaded CUDA module, with up to three contiguous vertex ranges. Use a fresh output directory, one scene per module, and a single GPU.

~~~powershell
python bench/rigid_deformable/build_budget.py --arch sm_86
python bench/rigid_deformable/run_budget.py .build/budget-repro cpu
python bench/rigid_deformable/run_budget.py .build/budget-repro sphere
python bench/rigid_deformable/run_budget.py .build/budget-repro pinch
python bench/rigid_deformable/time_grasp.py .build/budget-repro
python bench/rigid_deformable/run_budget.py .build/budget-repro verify
~~~

The timing collector also checks host load. On a display GPU use `--graphics` followed by the PIDs of verified idle desktop applications if those contexts appear in `nvidia-smi -q`. Compute-only contexts always disqualify a block. To run just the CPU sweep, build `budget.cpp` with `core/src/collision_mesh.cpp` and the C++17 include paths from the main benchmark.

Each pinch summary records policy, repeat, steps, final and peak slip in mm, peak layer overlap in mm, peak solid overlap in mm, peak pad compression in mm, normal force at release in N and hit/eligible counts for pad and block samples. Score rows give step, policy, contact type, emitted count, oracle exclusions, then hit/slot counts for global critical, cross-body critical and all critical cross-body pairs. Timing rows give policy, repeat (−1 denotes warmup), ms per step, final slip and peak slip in mm. Replay resets the state each step, so use the closed-loop rows for trajectory outcomes.
