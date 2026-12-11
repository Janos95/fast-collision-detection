#include "redirect.cuh"
#include "../../cuda/src/st_knn.cu"

cudaError_t set_hash_lookup(Lookup table) { return cudaMemcpyToSymbol(neighborhood, &table, sizeof(table)); }
