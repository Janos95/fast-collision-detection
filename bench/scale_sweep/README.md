# Mesh-scale sweep (RFC #114 §2)

What happens to each backend as the mesh grows from 4K to 512K vertices? That is the question this
harness answers.

The Suite's 32K scenes are made by refining a 0.6 m sheet, so the edges get shorter as the vertex
count goes up. Doing the same thing up to 512K would leave edges of about 1.2 mm (r/h ≈ 6). At that
point most Top-4 lists would fill up with the query's own surface (#61), and we would be measuring
that instead of scale. So here the sheet gets bigger instead. The edge length h and the query
radius r stay fixed, every primitive sees about the same number of neighbours, and only the element
count changes.

The harness drives every backend through the public C API and scores it the same way
`fcd-bench-cuda` does, against the frozen CPU oracle in `cuda/bench/oracle.hpp` with the 3-substep
window recall. Meshes and trajectories come from `bench/scenes.hpp`. The `32K Two-Layer Shear` and
`32K Single-Layer Fold` trajectories now live there as `twoLayerShearFrame` and
`singleLayerFoldFrame`, and the Suite and this harness both call them. No kernel, Suite frame or
oracle changes.

## Running it

```bash
bash scripts/build_cuda.sh          # builds .build/cuda/libFastCollisionCUDA.so
bash scripts/run_scale_sweep.sh     # everything: 3 families, 4K to 512K, 8 configurations
bash scripts/run_scale_sweep.sh --only shear --backends st-knn,meshlet-knn --max-verts 140000 --json sweep.json
```

`--backends` keeps the configurations whose label starts with one of the given names. Results go to
stdout as Markdown, and progress goes to stderr.

A full run takes about 50 minutes on an RTX 3090 or a V100. Most of that is the 512K scenes: the CPU
oracle needs 25–60 s for each one, and each configuration another 75–110 s for its quality pass,
warm-up and timing.

The numbers in the paper come from [`results/rtx3090.md`](results/rtx3090.md) and
[`results/v100.md`](results/v100.md).

## What it measures

| Family | Mesh | Trajectory | h | r/h | Grid sizes |
|---|---|---|---:|---:|---|
| `shear` | two sheets 4.5 mm apart (`makeTwoLayerCloth`) | `32K Two-Layer Shear` | 4.72 mm | 1.59 | 45, 64, 128, 256, 512 per side (4K to 512K vertices) |
| `fold` | one sheet folded over a 2.2 mm crease (`makeSingleLayerCloth`) | `32K Single-Layer Fold` | 3.35 mm | 2.24 | 64, 90, 180, 362, 724 per side (4K to 512K vertices) |
| `shuffled` | `shear` with its vertex and face IDs shuffled | same | 4.72 mm | 1.59 | same as `shear` |

For each scene and each of the eight `fcd-bench-cuda` configurations, it reports:

- GPU ms per step, timed like `fcd-bench-cuda --device-only` (6 warm-up trajectories, then the median
  of 3 runs, each averaging 5 repetitions of steps 5–24), and the same number per vertex.
- VT/EE critical and Top-4 recall and invalid pairs, computed as the scoreboard does.
- Dropped pairs: the most pairs a single step found beyond the default capacity
  (`fcd_get_found_counts`).
- Setup time, the wall time of `fcd_create`. A throwaway detector is created first, so no row pays
  for context or module loading.
- The device memory a detector holds after its quality pass (`cudaMemGetInfo`).
- Oracle in-radius pairs per vertex, to check that the density really stays the same across scales.

The summary tables at the end list GPU ms/step for each scale and the log-log slope from 4K to 512K
(1.0 means time grows linearly with the element count).

## Built-in checks

- At gridN 128 (`shear`) and 180 (`fold`), the sheet is exactly the Suite mesh. Before running, the
  harness checks that the mesh and all 25 frames match `makeScenarios()` bit for bit, so those rows
  reproduce the scoreboard.
- Moving the two trajectories into shared functions didn't change any Suite frame.
  `fcd-bench-cuda --export-frames` writes a byte-identical file before and after
  (sha256 `e11a7530…80bb6`, all 13 scenes).

## Findings

Measured on an RTX 3090 and a V100. Neither is a reference GPU. The full tables are in `results/`.

**Everything runs to 512K.** There are no invalid or dropped pairs on any of the 15 meshes, on
either GPU, in any configuration. At 512K the detectors use 624–728 MiB of device memory for `bvh8`
and `st-knn`, 936–992 MiB for `meshlet-knn` and 1.4 GiB for `grid-hash`.

**The three main backends scale linearly once the GPU is full.** Going from 128K to 512K (four times
the elements), `bvh8`, `st-knn` and `meshlet-knn` take 3.7–4.3× longer, on both families and both
GPUs. Below 32K the GPU isn't full yet, so time grows more slowly than the mesh. From 32K up,
`meshlet-knn` is the fastest configuration.

**`grid-hash` doesn't.** It takes 5.6–8.5× longer from 128K to 512K. Its bucket count is fixed at
65,536 (`fast_collision_engine.cu`, `FastCollisionEngine.swift`), and its block-sum scan runs in a
single block, which assumes at most 256 blocks of 256 buckets. Raising the limit takes more than
changing a constant, and since `grid-hash` is a reference baseline, this harness only reports it.

**`st-knn` hits the same 65,536-bucket limit** (`fcd_core_choose_hash_buckets`). At 512K the shear's
face centroids land in 109K different hash cells (at step 24). With the cap, 56% of the faces
overflow their bucket's 8 slots and go to reservoir sampling; without it, 22% do. That is why the
fast budget's EE Top-4 drops from 98.6% at 128K to 96.8% at 512K. The 512K fold covers only half the
area once it is folded (47K cells), overflows 64% either way, and keeps its recall. On the RTX 3090,
raising the cap to 2^22 brings the shear back to 98.5% and runs up to 2% faster, and the 32K Suite
scene doesn't change.

**Otherwise, recall doesn't depend on scale.** On the shear, where the partner density stays at
74–86 in-radius pairs per vertex, every other recall number moves by at most 1 point between 4K and
512K. The fold is less tidy. Its density rises from 176 to 241 pairs per vertex as the sheet grows,
most likely because the 6 cm slide matters less on a bigger sheet, so more of the two halves
overlap. Its recall shifts between 8K and 32K, then stays within 0.25 points up to 512K.

**CUDA `st-knn` cared about vertex order.** In the tables above, with shuffled IDs it is 1.1–1.7×
slower up to 32K, 2.5–4.0× slower at 128K and 4.0–7.0× slower at 512K. From 128K on, it is slower
than exact `bvh8` on the same shuffled mesh. `bvh8` and `meshlet-knn` build their own spatial order
at setup and stay within 1.9× and 1.4×. Since then CUDA `st-knn` re-indexes meshes like this into
Morton order at setup, as Metal does (`CollisionMesh::buildStRemap`, `stRemap` in
`FastCollisionEngine.swift`). Re-run with it (end of each results file), the shuffled mesh is at
most 1.3× slower up to 32K, 1.2–1.4× slower at 128K and 1.2–1.9× slower at 512K. What's left isn't
the layout: forcing the re-index on the row-major shear changes its time by -12% to +6%. It comes
from the EE side test, which still compares the caller's IDs (#69).

**Shuffled IDs also cost some EE recall**, by about the same amount at every size. This is the
ID-order dependence from #69. EE critical recall drops from 100% to 99.4–99.7% for `st-knn` at
stride 1 and 2, and to 98.2–99.0% for the fast budget and `meshlet-knn`. Exact `bvh8` isn't affected.

**Setup time grows linearly.** At 512K, `fcd_create` takes 1.8–2.2 s for `bvh8` and `st-knn` and
4.6–5.6 s for `meshlet-knn`, and 2.4–2.8× that with shuffled IDs.
