#!/usr/bin/env bash
# Optional standalone Linux CUDA target for indexed segments.
set -euo pipefail
cd "$(dirname "$0")/.."
out=.build/cuda-segments
mkdir -p "$out"
flags=(-std=c++17 -O3 -arch="${FCD_CUDA_ARCH:-native}" --cudart shared -Icuda/include)
nvcc "${flags[@]}" -Xcompiler -fPIC,-fvisibility=hidden -shared cuda/src/segments.cu \
    -o "$out/libFastCollisionSegmentsCUDA.so"
if [[ ${1:-} == --test ]]; then
    nvcc "${flags[@]}" cuda/tests/segments.cu -L"$out" -lFastCollisionSegmentsCUDA \
        -Xlinker -rpath -Xlinker '$ORIGIN' -o "$out/segments"
    "$out/segments"
fi
if [[ ${1:-} == --bench || ${1:-} == --test ]]; then
    nvcc "${flags[@]}" cuda/tests/segments_timing.cu -L"$out" -lFastCollisionSegmentsCUDA \
        -Xlinker -rpath -Xlinker '$ORIGIN' -o "$out/segments_timing"
    "$out/segments_timing"
fi
