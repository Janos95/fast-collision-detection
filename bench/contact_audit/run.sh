#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/contact-audit
mkdir -p "$out"
common=(-std=c++17 -O3 -Iinclude -Icore/include -Icore/src)
host=("${CXX:-c++}" "${common[@]}" -ffp-contract=off -Wall -Wextra bench/contact_audit/main.cpp core/src/collision_mesh.cpp)
case "${1:-}" in
    test)
        "${CXX:-c++}" "${common[@]}" -ffp-contract=off -Wall -Wextra -Werror bench/contact_audit/test.cpp \
            core/src/collision_mesh.cpp -o "$out/test"
        ;;
    capacity)
        "${CXX:-c++}" "${common[@]}" -ffp-contract=off -Wall -Wextra bench/contact_audit/capacity.cpp \
            core/src/collision_mesh.cpp -o "$out/capacity"
        ;;
    metal)
        swift build -c release >&2
        "${host[@]}" -L.build/release -lFastCollisionC -Wl,-rpath,"$PWD/.build/release" -o "$out/metal"
        # SwiftPM looks for the shader resource bundle beside the executable.
        cp -R .build/release/FastCollision_FastCollision.bundle "$out/"
        ;;
    cuda)
        bash scripts/build_cuda.sh >&2
        "${host[@]}" -L.build/cuda -lFastCollisionCUDA -Wl,-rpath,"$PWD/.build/cuda" -o "$out/cuda"
        ;;
    trace)
        # Keep the observer separate from every timed build.
        nvcc "${common[@]}" --use_fast_math -arch="${FCD_CUDA_ARCH:-native}" --cudart shared \
            -Icuda/include -Icuda/src -ISources/FastCollision/Resources -shared -Xcompiler -fPIC \
            core/src/{collision_mesh,fcd_core,meshlet_build}.cpp bench/contact_audit/trace.cu \
            cuda/src/{bvh8,grid_hash,meshlet_knn,fast_collision_engine}.cu -o "$out/libTrace.so"
        "${host[@]}" -DFCD_TRACE -L"$out" -lTrace -Wl,-rpath,"$PWD/$out" -o "$out/trace"
        ;;
    *) echo "Usage: bash bench/contact_audit/run.sh {metal|cuda|trace|capacity|test} [exact scene name]" >&2; exit 2 ;;
esac
exec "$out/$1" "${@:2}"
