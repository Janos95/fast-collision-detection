#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/ring-split
mkdir -p "$out"
flags=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Iinclude -Icore/include -Icore/src)
for task in test capacity meshlet_mask; do
    "${CXX:-c++}" "${flags[@]}" bench/ring_split/"$task.cpp" \
        core/src/{collision_mesh,fcd_core,meshlet_build}.cpp -o "$out/$task"
    if [[ $task = test ]]; then
        "$out/$task"
    else
        "$out/$task" > "$out/$task.csv"
    fi
done
