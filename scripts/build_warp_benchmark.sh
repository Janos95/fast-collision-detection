#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

out=${FCD_WARP_BUILD:-.build/cuda}
# Only the benchmark uses this bridge. The Warp detector has no C++ dependency.
if [ ! -f "$out/libFastCollisionCUDA.so" ]; then
    echo 'Build the reference CUDA backend with scripts/build_cuda.sh first.' >&2
    exit 1
fi
cuda_root="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
"${CXX:-c++}" -O3 -std=c++17 -fPIC -shared \
    cuda/bench/warp_oracle.cpp core/src/collision_mesh.cpp \
    -I"${cuda_root}/include" -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources \
    -L"$out" -lFastCollisionCUDA -L"${cuda_root}/lib64" -lcudart \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"${cuda_root}/lib64" \
    -o "$out/libWarpOracle.so"
