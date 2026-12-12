#!/usr/bin/env bash
# Unified STNC-Hash (st-knn) operator ablation, 5-stage GPU timestamp breakdown, and Metal
# execution-model / register-layout benchmark across all 13 Suite v3 trajectories (Paper RFC #114 §2).
#
# Standalone scratch build: modifies no tracked kernel, public header, or fcd-bench binary.
# Reuses Sources/fcd-bench/SuiteScenes.swift and Sources/fcd-bench/Oracle.swift directly.
#
#   bash bench/ablation/run_ablation_metal.sh [--out bench/ablation/results/m3] [--repeats 3] [--exec-rounds 4]
#   bash bench/ablation/run_ablation_metal.sh --build-only /tmp/fcd_ablation_build
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

BUILD_ONLY=0
WT=""
if [ "${1:-}" = "--build-only" ]; then
    BUILD_ONLY=1
    WT="$2"
    shift 2
    rm -rf "$WT"
    mkdir -p "$WT"
else
    WT="$(mktemp -d "${TMPDIR:-/tmp}/fcd_ablation.XXXXXX")"
    trap 'rm -rf "$WT"' EXIT
fi

cp "$ROOT/Package.swift" "$WT/Package.swift"
cp -R "$ROOT/include" "$WT/include"
cp -R "$ROOT/core" "$WT/core"
cp -R "$ROOT/Sources" "$WT/Sources"
cp -R "$ROOT/Tests" "$WT/Tests"

python3 "$HERE/prepare_metal_ablation.py" "$WT"

mkdir -p "$WT/Sources/fcd-ablation"
cp "$HERE/AblationDriver.swift" "$WT/Sources/fcd-ablation/main.swift"
ln -s ../fcd-bench/SuiteScenes.swift "$WT/Sources/fcd-ablation/SuiteScenes.swift"
ln -s ../fcd-bench/Oracle.swift "$WT/Sources/fcd-ablation/Oracle.swift"

echo "Building release fcd-ablation in scratch package..."
CLANG_MODULE_CACHE_PATH="${TMPDIR:-/tmp}/fcd_abl_clang_mc" \
SWIFTPM_MODULECACHE_OVERRIDE="${TMPDIR:-/tmp}/fcd_abl_swiftpm_mc" \
swift build --disable-sandbox -c release --package-path "$WT" --product fcd-ablation \
    -Xswiftc -module-cache-path -Xswiftc "${TMPDIR:-/tmp}/fcd_abl_swift_mc" \
    -Xcc "-fmodules-cache-path=${TMPDIR:-/tmp}/fcd_abl_clang_mc"

if [ "$BUILD_ONLY" -eq 1 ]; then
    echo "Built binary at $WT/.build/release/fcd-ablation"
    exit 0
fi

cd "$ROOT"
"$WT/.build/release/fcd-ablation" "$@"
