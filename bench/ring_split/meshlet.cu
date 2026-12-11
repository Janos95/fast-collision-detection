#include "redirect.cuh"
#include "../../cuda/src/meshlet_knn.cu"

cudaError_t set_meshlet_lookup(Lookup table) { return cudaMemcpyToSymbol(neighborhood, &table, sizeof(table)); }
