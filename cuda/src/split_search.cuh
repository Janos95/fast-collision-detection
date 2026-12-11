#pragma once
#include "collision_mesh.hpp"
#include "fast_collision_split.h"
#include <memory>

struct SplitSearch {
    virtual ~SplitSearch() = default;
    virtual bool reset() = 0;
    virtual bool detect(const float *, FcdContactPairs &) = 0;
    virtual bool encode(const float *, FcdContactPairs &, cudaStream_t) = 0;
};

using SearchFactory = std::unique_ptr<SplitSearch>(const fcd::CollisionMesh &, const std::vector<uint32_t> &,
                                                   bool, const FcdConfig &);
SearchFactory makeSearch4, makeSearch8;
