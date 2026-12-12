#ifndef FAST_COLLISION_SEGMENTS_H
#define FAST_COLLISION_SEGMENTS_H

#include <cuda_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdSegments FcdSegments;

// Copies host arrays: endpoints[2*segment_count], radii[segment_count] and
// optional body_ids[segment_count]. With labels, only different bodies
// interact. Shared vertex indices are always excluded. Returns NULL on error.
FcdSegments *fcd_cuda_segments_create(uint32_t vertex_count, uint32_t segment_count,
                                      const uint32_t *endpoints, const float *radii,
                                      const uint32_t *body_ids);

// All arrays below reside on the device. positions is packed float xyz.
// Writes unique unordered segment pairs (a < b) to pairs[2*capacity].
// *count is reset and receives the FULL count, including overflow. Pair
// order and the subset retained on overflow are unspecified. Pass NULL
// pairs with zero capacity for counting only. Zero on successful enqueue,
// -1 on invalid arguments or CUDA error. Work is asynchronous on stream.
int fcd_cuda_segments_encode(FcdSegments *det, const float *positions, uint32_t *pairs, uint32_t capacity,
                             uint64_t *count, cudaStream_t stream);

// Optional temporal search. Enable once, outside capture, before encoding.
// Consecutive groups of eight segments form meshlets. The per-meshlet
// budget limits cached neighboring meshlets, not individual contacts.
// A positive padding in world units amortizes refreshes over small motion.
// Returns zero on success. Additional storage is O(segment_count * budget).
int fcd_cuda_segments_enable_temporal(FcdSegments *det, float padding, uint32_t budget);

// A set bit (8*i+j) denotes a candidate between segments first+i and
// second+j. Bases are multiples of eight. Either order is possible.
typedef struct FcdSegmentTile {
    uint32_t first, second;
    uint64_t mask;
} FcdSegmentTile;

// Conservative broad phase for callers doing their own narrow phase.
// Writes up to capacity nonempty tiles. count is a device uint32_t, reset
// every call. UINT32_MAX flags cache overflow: discard the output and
// increase the budget or call the original stateless encoder. Otherwise
// count is the full tile count. All output buffers are device pointers.
int fcd_cuda_segments_candidates(FcdSegments *det, const float *positions, FcdSegmentTile *tiles,
                                 uint32_t capacity, uint32_t *count, cudaStream_t stream);

// Recheck cached candidates with the same distance predicate and pair
// layout as fcd_cuda_segments_encode. UINT64_MAX flags cache overflow.
int fcd_cuda_segments_encode_temporal(FcdSegments *det, const float *positions, uint32_t *pairs,
                                      uint32_t capacity, uint64_t *count, cudaStream_t stream);

// Drain outstanding work (including captured graphs) on the creating
// device before destruction. A handle may not be used concurrently.
void fcd_cuda_segments_destroy(FcdSegments *det);

#ifdef __cplusplus
}
#endif
#endif
