#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
k=${1:-4}
[[ $k = 4 || $k = 8 ]] || exit 2
dir=.build/ring-split/$k
for build in stock split; do
    flags=()
    if [[ $build == split ]]; then flags=(-DSPLIT_REPLAY); fi
    nvcc -std=c++17 -O3 -arch="${FCD_CUDA_ARCH:-native}" --cudart shared -Xcompiler -ffp-contract=off \
        -Iinclude -Icore/include -Icore/src -Icuda/include -DFCD_ST_KNN_SLOTS="$k" "${flags[@]}" \
        bench/ring_split/replay.cpp core/src/collision_mesh.cpp "$dir/$build.so" \
        -o "$dir/replay-$build"
    "$dir/replay-$build" > "$dir/$build.csv"
done
cat "$dir/stock.csv" > "$dir/replay.csv"
tail -n +2 "$dir/split.csv" >> "$dir/replay.csv"
