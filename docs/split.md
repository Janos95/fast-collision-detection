# Split contact searches on CUDA

Use separate searches when a crowded self-contact region can consume the
slots needed for another body. A query with K=8 in each search can keep up
to eight self and eight external candidates. Spare slots stay in their own
list. All other bodies compete for the same external slots. The searches
remain approximate and may miss contacts.

## Build

Run `bash scripts/build_cuda_split.sh --test` from the repository root on
Linux with nvcc, a C++17 compiler, Python and NumPy. Omit `--test` for the
library alone. Set `FCD_CUDA_ARCH` to override the native architecture and
`JOBS` to control concurrent compiler processes (default 2).
The build produces `.build/cuda-split/libFastCollisionSplitCUDA.so`.
Existing single-search clients keep their usual build and ABI.

## NumPy

With `PYTHONPATH=python`, combine all bodies into one indexed triangle mesh.
Pass a uint32-compatible label for every vertex. Labels can be sparse.
Disconnected pieces can have the same label. A triangle spanning multiple
labels is invalid. Recreate the detector after changing topology or labels.

```python
from fast_collision import SearchConfig, SplitCollisionDetector

det = SplitCollisionDetector(
    rest_positions, faces, body_ids,
    self_contact=SearchConfig("meshlet", k=8, stride=6, query_radius=0.005,
                              meshlet_high_recall=True),
    external_contact=SearchConfig("hash", k=8, stride=1, query_radius=0.01),
)
try:
    for positions in frames:
        self_pairs, external_pairs = det.detect(positions)
        vt, ee = external_pairs
        # vt indexes vertices and faces. Both ee columns index det.edges.
finally:
    det.close()
```

Each enabled result is a pair of independent uint32 arrays shaped (N, 2).
Omit one search or pass `None` to receive `None` in that position. Keep
at least one enabled. Call `det.reset()` to clear both histories after
a discontinuity. The NumPy path runs the searches serially and copies
results back to the host.

Both backends filter before inserting candidates, including on reuse.
Same-body candidates retain each backend's usual incident and local crease
rules. Different labels guarantee distinct vertices and disjoint topology,
so external candidates skip local exclusions. Both searches can use
graph neighbors to find candidates. Meshlet gathers labels in its internal
vertex order. Outputs use the original mesh indexing.

Stride controls periodic hash rebuilds or full meshlet discovery. Motion
can trigger earlier refreshes. Every call still checks contacts for both
enabled searches. A stride of one requests discovery every frame.

## Solver integration

Include [fast_collision_split.h](../cuda/include/fast_collision_split.h)
and link with `-lFastCollisionSplitCUDA`. See the [stream test](../cuda/tests/split_streams.cu)
for a complete example. The following assumes two enabled searches.

```cpp
FcdContactSearch self{FCD_BACKEND_MESHLET_KNN, 4, 2, 0.005f, 0};
FcdContactSearch external{FCD_BACKEND_ST_KNN, 8, 1, 0.01f, 0};
auto *det = fcd_cuda_split_create(rest, nv, faces, nf, ids, &self, &external);
if (!det) return -1;
auto ne = fcd_cuda_split_edges(det, nullptr);
// Allocate outputs once using nv, ne and the corresponding k.
// Each host descriptor points at five independent CUDA buffers.
FcdContactPairs a{selfV, selfF, selfE0, selfE1, selfCounts};
FcdContactPairs b{extV, extF, extE0, extE1, extCounts};
int rc = fcd_cuda_split_encode(det, positionsDevice, &a, &b, solverStream, otherStream);
```

Allocate each VT column for K × nv and each EE column for K × ne uint32
entries. Each count buffer holds two uint32 values in VT, EE order.
Pass null for both the config and output of a disabled search.
The detector shares the immutable host mesh and reads one device position
buffer. Each search has its own device topology, staging buffers and history.
The [benchmark measurements](../bench/body_caches/README.md) use specialized
builds with fixed labels. Measure memory and time on your own workload.

A successful encode returns zero. Make the positions ready on the solver
stream. When both searches are enabled the second stream waits for the
input, then the solver stream waits for its results. A solver queued there
can consume both outputs without a host wait. Pass the same stream twice
for serial execution. Keep buffers alive until completion and use one
ordered submission sequence per handle on the creating device.
On error, drain both streams and reset before reusing the handle. Finish
outstanding work before reset, host detection or `fcd_cuda_split_destroy`.
