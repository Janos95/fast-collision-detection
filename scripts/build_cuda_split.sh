#!/usr/bin/env bash
# Optional Linux CUDA library. Both cache widths live in one shared object.
set -euo pipefail
cd "$(dirname "$0")/.."
out=.build/cuda-split
mkdir -p "$out"
flags=(-std=c++17 -O3 --use_fast_math -arch="${FCD_CUDA_ARCH:-native}" --cudart shared
       -Xcompiler -fPIC,-fvisibility=hidden -Iinclude -Icuda/include -Icore/include -Icore/src
       -ISources/FastCollision/Resources -Icuda/src)
objects=()
pids=()
join_jobs() {
    local status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    pids=()
    return "$status"
}
for unit in st_knn meshlet_knn bvh8 grid_hash fast_collision_engine; do
    for k in 4 8; do
        obj="$out/${unit}$k.o"
        objects+=("$obj")
        nvcc "${flags[@]}" -DFCD_SPLIT -DFCD_ST_KNN_SLOTS="$k" --pre-include split_width.cuh \
            -c "cuda/src/$unit.cu" -o "$obj" &
        pids+=("$!")
        if (( ${#pids[@]} >= ${JOBS:-2} )); then join_jobs; fi
    done
done
join_jobs
nvcc "${flags[@]}" -shared core/src/{collision_mesh,fcd_core,meshlet_build}.cpp \
    cuda/src/split.cu "${objects[@]}" -o "$out/libFastCollisionSplitCUDA.so"
if [[ ${1:-} == --test ]]; then
    nvcc "${flags[@]}" cuda/tests/split_streams.cu -L"$out" -lFastCollisionSplitCUDA \
        -Xlinker -rpath -Xlinker '$ORIGIN' -o "$out/split_streams"
    "$out/split_streams"
    python3 python/test_split.py
fi
