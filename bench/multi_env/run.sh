#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/cuda
if [[ ! -f "$out/libFastCollisionCUDA.so" ]]; then
    bash scripts/build_cuda.sh >&2
fi
nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets -Xcompiler -ffp-contract=off,-Wall,-Wextra \
    -Iinclude -Icuda/include bench/multi_env/bench.cpp -L"$out" \
    -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA -o "$out/fcd-multi-env"

echo 'mode,vertices,worlds,streams,min_ms,batch_ms,max_ms,ms_per_world,world_steps_per_s,created_mib,peak_sampled_mib,mib_per_world,mean_vt,mean_ee'
if (( $# )); then
    exec "$out/fcd-multi-env" "$@"
fi
for n in 32 64; do
    for worlds in 1 4 16 64 256; do
        for mode in hash fast meshlet bvh amort grid; do
            "$out/fcd-multi-env" "$mode" "$n" "$worlds" 1
            if (( worlds > 1 )); then
                "$out/fcd-multi-env" "$mode" "$n" "$worlds" "$((worlds < 8 ? worlds : 8))"
            fi
        done
    done
done
