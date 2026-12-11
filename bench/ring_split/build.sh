#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
k=${1:-4}
[[ $k = 4 || $k = 8 ]] || exit 2
dir=.build/ring-split/$k
mkdir -p "$dir"
flags=(-std=c++17 -O3 --use_fast_math -arch="${FCD_CUDA_ARCH:-native}" --cudart shared -DFCD_ST_KNN_SLOTS="$k"
       -Xcompiler -fPIC -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src)
src=bench/ring_split
for file in "$src"/{hash,meshlet,local}.cu core/src/{collision_mesh,fcd_core,meshlet_build}.cpp \
            cuda/src/{bvh8,grid_hash,fast_collision_engine,st_knn,meshlet_knn}.cu; do
    obj="$dir/$(basename "$file").o"
    nvcc "${flags[@]}" -c "$file" -o "$obj"
done
common=("$dir"/{collision_mesh.cpp,fcd_core.cpp,meshlet_build.cpp,bvh8.cu,grid_hash.cu,fast_collision_engine.cu}.o)
nvcc "${flags[@]}" -shared "${common[@]}" "$dir"/{hash,meshlet,local}.cu.o -o "$dir/split.so"
nvcc "${flags[@]}" -shared "${common[@]}" "$dir"/{st_knn,meshlet_knn}.cu.o -o "$dir/stock.so"
