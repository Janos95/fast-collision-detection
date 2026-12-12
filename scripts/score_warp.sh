#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

k=4
args=("$@")
for i in "${!args[@]}"; do
    case "${args[i]}" in
        --top-k) k=${args[i+1]:-} ;;
        --top-k=*) k=${args[i]#*=} ;;
    esac
done
case "$k" in
    4) out=.build/cuda ;;
    8) out=.build/cuda-k8 ;;
    *) echo 'Expected --top-k 4 or 8' >&2; exit 2 ;;
esac
export FCD_WARP_BUILD="$out"
if [[ ! -f $out/libFastCollisionCUDA.so ]]; then
    FCD_CUDA_NEDO=0 FCD_ST_KNN_SLOTS="$k" bash scripts/build_cuda.sh
fi
bash scripts/build_warp_benchmark.sh
uv sync --locked
uv run --no-sync python python/bench_warp.py "$@"
