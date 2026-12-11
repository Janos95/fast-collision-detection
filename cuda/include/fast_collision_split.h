#pragma once
#include "fast_collision_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdSplitDetector FcdSplitDetector;
typedef struct FcdContactSearch {
    FcdBackend backend; // ST_KNN or MESHLET_KNN
    uint32_t k;         // 4 or 8
    uint32_t stride;    // positive hash rebuild or meshlet discovery interval
    float query_radius;
    uint32_t meshlet_high_recall; // 1 selects high recall with MESHLET_KNN
} FcdContactSearch;

// Host descriptor. Supply disjoint arrays of k*vertex_count entries for each
// VT column, k*edge_count for each EE column, and two counters (VT, EE).
typedef struct FcdContactPairs {
    uint32_t *vt_v, *vt_f, *ee_0, *ee_1, *counts;
} FcdContactPairs;

// Copies host inputs. One label per vertex, constant across each triangle.
// NULL disables a search. Enable at least one. Returns NULL on failure.
FcdSplitDetector *fcd_cuda_split_create(const float *rest, uint32_t vertex_count, const uint32_t *faces,
                                        uint32_t face_count, const uint32_t *body_ids,
                                        const FcdContactSearch *self, const FcdContactSearch *external);
// Returns edge count. If non-NULL, edges receives 2*edge_count host indices.
uint32_t fcd_cuda_split_edges(const FcdSplitDetector *det, uint32_t *edges);

// Use one host thread and the creating device per handle. Pass NULL outputs
// for disabled searches. Operations below return 0 on success, -1 on error.
// Synchronous convenience path. All arrays are host arrays.
int fcd_cuda_split_detect(FcdSplitDetector *det, const float *positions, FcdContactPairs *self,
                          FcdContactPairs *external);
// Asynchronous. Positions and descriptor contents are device pointers.
// Input must be ready on primary. Both results are ordered on primary.
// Pass the same stream twice to serialize. Reuse primary across frames or
// order submissions explicitly. On error drain both streams before reset.
int fcd_cuda_split_encode(FcdSplitDetector *det, const float *positions, FcdContactPairs *self,
                          FcdContactPairs *external, cudaStream_t primary, cudaStream_t other);
// Finish outstanding GPU work before host detection, reset or destruction.
int fcd_cuda_split_reset(FcdSplitDetector *det);
void fcd_cuda_split_destroy(FcdSplitDetector *det);

#ifdef __cplusplus
}
#endif
