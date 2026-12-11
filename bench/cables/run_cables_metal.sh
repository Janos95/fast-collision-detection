#!/usr/bin/env bash
# Standalone Closed-Loop Multi-Cable Metal XPBD Benchmark (Paper RFC #114 §1 & #115).
# Auto-detects Xcode vs macOS CLT (-vfsoverlay workaround), builds libFastCollision.dylib +
# libFastCollisionC.dylib from this repo's exact source, builds cables_bench, and runs it.
#
# Usage:
#   bash bench/cables/run_cables_metal.sh --quick    # ~15s 30-frame smoke check (bvh8, st-knn, meshlet-knn)
#   bash bench/cables/run_cables_metal.sh            # Full 1,000-frame suite + 4K/16K/32K scaling sweep + audit
#   bash bench/cables/run_cables_metal.sh --scenario nist_tb3_16k --backend st_knn_fast --frames 1000
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
CABLES_DIR="$ROOT_DIR/bench/cables"
BUILD_DIR="${FCD_CABLES_BUILD_DIR:-/tmp/fcd_cables_build}"
mkdir -p "$BUILD_DIR/core_mod" "$BUILD_DIR/FastCollision_FastCollision.bundle" "$BUILD_DIR/ModuleCache"

GIT_REV="$(git -C "$ROOT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CACHED_REV="$(cat "$BUILD_DIR/.git_rev" 2>/dev/null || true)"

# 1. Build libFastCollision.dylib + libFastCollisionC.dylib if missing, stale, or commit changed
NEED_FCD_BUILD=0
if [[ ! -f "$BUILD_DIR/libFastCollisionC.dylib" ]] || [[ ! -f "$BUILD_DIR/libFastCollision.dylib" ]] || [[ "$GIT_REV" != "$CACHED_REV" ]]; then
    NEED_FCD_BUILD=1
else
    for f in "$ROOT_DIR"/Sources/FastCollision/*.swift "$ROOT_DIR"/Sources/FastCollisionC/*.swift \
             "$ROOT_DIR"/Sources/FastCollision/Resources/* "$ROOT_DIR"/core/src/* "$ROOT_DIR"/core/include/*; do
        if [[ "$f" -nt "$BUILD_DIR/libFastCollisionC.dylib" ]]; then
            NEED_FCD_BUILD=1
            break
        fi
    done
fi

if [[ "$NEED_FCD_BUILD" -eq 1 ]]; then
    echo "[cables] Building libFastCollision.dylib + libFastCollisionC.dylib ($GIT_REV) into $BUILD_DIR ..." >&2
    cp -f "$ROOT_DIR"/Sources/FastCollision/Resources/* "$BUILD_DIR/FastCollision_FastCollision.bundle/"

    cat > "$BUILD_DIR/core_mod/module.modulemap" <<EOF
module FastCollisionCore {
    umbrella "$ROOT_DIR/core/include"
    export *
}
EOF

    cat > "$BUILD_DIR/bundle_accessor.swift" <<EOF
import Foundation
private class FcdBundleFinder {}
extension Foundation.Bundle {
    static let module: Bundle = {
        let bundleName = "FastCollision_FastCollision.bundle"
        let candidates: [URL?] = [
            Bundle.main.resourceURL?.appendingPathComponent(bundleName),
            Bundle(for: FcdBundleFinder.self).bundleURL.deletingLastPathComponent().appendingPathComponent(bundleName),
            Bundle(for: FcdBundleFinder.self).resourceURL?.appendingPathComponent(bundleName),
            URL(fileURLWithPath: "$BUILD_DIR").appendingPathComponent(bundleName),
        ]
        for cand in candidates {
            if let url = cand, let b = Bundle(url: url) { return b }
        }
        return Bundle(path: "$BUILD_DIR/FastCollision_FastCollision.bundle")!
    }()
}
EOF

    VFS_FLAGS=()
    DEV_DIR="$(xcode-select -p 2>/dev/null || true)"
    if [[ "$DEV_DIR" == "/Library/Developer/CommandLineTools"* ]] && [[ -f "$DEV_DIR/usr/include/swift/bridging.modulemap" ]]; then
        echo "// masked duplicate SwiftBridging" > "$BUILD_DIR/empty.modulemap"
        cat > "$BUILD_DIR/vfs.yaml" <<EOF
version: 0
case-sensitive: false
roots:
  - name: "$DEV_DIR/usr/include/swift"
    type: directory
    contents:
      - name: "bridging.modulemap"
        type: file
        external-contents: "$BUILD_DIR/empty.modulemap"
EOF
        VFS_FLAGS=(-vfsoverlay "$BUILD_DIR/vfs.yaml")
    fi

    CORE_OBJS=()
    for src in "$ROOT_DIR"/core/src/*.cpp; do
        obj="$BUILD_DIR/$(basename "$src").o"
        clang++ -std=c++17 -O3 -fPIC -I"$ROOT_DIR/core/include" -I"$ROOT_DIR/core/src" \
            -c "$src" -o "$obj"
        CORE_OBJS+=("$obj")
    done

    swiftc -O -swift-version 5 -parse-as-library -emit-library -emit-module \
        -module-cache-path "$BUILD_DIR/ModuleCache" \
        -module-name FastCollision \
        -emit-module-path "$BUILD_DIR/FastCollision.swiftmodule" \
        -I "$BUILD_DIR/core_mod" -I "$ROOT_DIR/core/include" \
        "${VFS_FLAGS[@]}" \
        "$ROOT_DIR"/Sources/FastCollision/*.swift \
        "$BUILD_DIR/bundle_accessor.swift" \
        "${CORE_OBJS[@]}" \
        -lc++ -framework Metal -framework Foundation \
        -Xlinker -install_name -Xlinker "@rpath/libFastCollision.dylib" \
        -o "$BUILD_DIR/libFastCollision.dylib"

    swiftc -O -swift-version 5 -parse-as-library -emit-library \
        -module-cache-path "$BUILD_DIR/ModuleCache" \
        -module-name FastCollisionC \
        -I "$BUILD_DIR" -L "$BUILD_DIR" -lFastCollision \
        "${VFS_FLAGS[@]}" \
        "$ROOT_DIR"/Sources/FastCollisionC/*.swift \
        -framework Metal -framework Foundation \
        -Xlinker -install_name -Xlinker "@rpath/libFastCollisionC.dylib" \
        -Xlinker -rpath -Xlinker "@loader_path" \
        -o "$BUILD_DIR/libFastCollisionC.dylib"

    echo "$GIT_REV" > "$BUILD_DIR/.git_rev"
fi

# 2. Build standalone Metal XPBD cable benchmark binary
BIN="$BUILD_DIR/cables_bench"
NEED_BIN=0
if [[ ! -f "$BIN" ]] || [[ "$NEED_FCD_BUILD" -eq 1 ]]; then
    NEED_BIN=1
else
    for f in "$CABLES_DIR/cables_bench.mm" "$CABLES_DIR/cables_mesh.hpp" "$CABLES_DIR/cables_types.h" "$ROOT_DIR/include/fast_collision.h"; do
        if [[ "$f" -nt "$BIN" ]]; then
            NEED_BIN=1
            break
        fi
    done
fi

if [[ "$NEED_BIN" -eq 1 ]]; then
    echo "[cables] Compiling $BIN ..." >&2
    clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
        -I"$CABLES_DIR" -I"$ROOT_DIR/include" \
        "$CABLES_DIR/cables_bench.mm" \
        -L"$BUILD_DIR" -lFastCollisionC -Wl,-rpath,"$BUILD_DIR" \
        -framework Foundation -framework Metal \
        -o "$BIN"
fi

# Auto-select Python with numpy (respects FCD_PYTHON, active venv, or repo-adjacent .venv)
PYTHON="${FCD_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    for cand in python3 "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/../../.venv/bin/python"; do
        if [[ -n "$cand" ]] && [[ -x "$(command -v "$cand" 2>/dev/null || echo "$cand")" ]]; then
            if "$cand" -c "import numpy" >/dev/null 2>&1; then
                PYTHON="$cand"
                break
            fi
        fi
    done
    PYTHON="${PYTHON:-python3}"
fi

# 3. Mode dispatch: --quick smoke check, default full benchmark suite, or custom passthrough
if [[ "${1:-}" == "--quick" ]]; then
    SMOKE_DIR="/tmp/fcd_cables_quick"
    rm -rf "$SMOKE_DIR" && mkdir -p "$SMOKE_DIR"
    BACKENDS="bvh8_exact,st_knn_hash,meshlet_fast"
    echo "[cables] Running --quick 30-frame smoke check ($BACKENDS) ..." >&2
    "$BIN" --kernels "$CABLES_DIR/cables_kernels.metal" --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
        --scenario nist_tb3_16k --backend "$BACKENDS" --frames 30 --snap-every 30 \
        --trace-dir "$SMOKE_DIR" --summary "$SMOKE_DIR/quick_raw.csv"
    "$BIN" --kernels "$CABLES_DIR/cables_kernels.metal" --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
        --scenario cable_twist_bundle_16k --backend "$BACKENDS" --frames 30 --snap-every 30 \
        --trace-dir "$SMOKE_DIR" --summary "$SMOKE_DIR/quick_raw.csv"

    "$PYTHON" "$CABLES_DIR/audit_cables.py" --trace-dir "$SMOKE_DIR" \
        --scenario nist_tb3_16k --backends bvh8_exact st_knn_hash meshlet_fast \
        --obs-json "$CABLES_DIR/data/nist_tb3_obstacles.json" --assert-clean
    "$PYTHON" "$CABLES_DIR/audit_cables.py" --trace-dir "$SMOKE_DIR" \
        --scenario cable_twist_bundle_16k --backends bvh8_exact st_knn_hash meshlet_fast \
        --assert-clean
    echo "[cables] --quick smoke check PASSED (0 penetrations, 0 NaNs)." >&2
    exit 0
fi

if [[ "$#" -eq 0 ]] || [[ "${1:-}" == "--full" ]]; then
    TRACE_DIR="${FCD_CABLES_TRACE_DIR:-/tmp/fcd_cables_traces}"
    OUT_DIR="${FCD_CABLES_OUT_DIR:-$CABLES_DIR/results/m4_pro}"
    HW_NAME="${FCD_CABLES_HARDWARE:-$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')}"
    BASE_SHA="$(git -C "$ROOT_DIR" merge-base HEAD origin/main 2>/dev/null || true)"
    BASE_REV="$(git -C "$ROOT_DIR" rev-parse --short "${BASE_SHA:-HEAD}" 2>/dev/null || echo "$GIT_REV")"
    COMMIT_TAG="${FCD_CABLES_COMMIT:-$BASE_REV}"
    rm -rf "$TRACE_DIR" && mkdir -p "$TRACE_DIR/scaling"

    echo "[cables] Running full 1,000-frame suite + 4K/16K/32K scaling sweep ($COMMIT_TAG) ..." >&2
    "$BIN" --kernels "$CABLES_DIR/cables_kernels.metal" --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
        --scenario nist_tb3_16k --backend all --frames 1000 --snap-every 100 \
        --trace-dir "$TRACE_DIR" --summary "$TRACE_DIR/closed_loop_raw.csv"
    "$BIN" --kernels "$CABLES_DIR/cables_kernels.metal" --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
        --scenario cable_twist_bundle_16k --backend all --frames 1000 --snap-every 100 \
        --trace-dir "$TRACE_DIR" --summary "$TRACE_DIR/closed_loop_raw.csv"

    for sc in nist_tb3_4k nist_tb3_16k nist_tb3_32k; do
        "$BIN" --kernels "$CABLES_DIR/cables_kernels.metal" --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
            --scenario "$sc" --backend all --frames 120 --snap-every 60 --skip-energy \
            --trace-dir "$TRACE_DIR/scaling" --summary "$TRACE_DIR/scaling/scaling_raw.csv"
    done

    CAD_ARGS=()
    if [[ -n "${FCD_CABLES_CAD_DIR:-}" ]] && [[ -d "${FCD_CABLES_CAD_DIR}" ]]; then
        CAD_ARGS=(--cad-dir "$FCD_CABLES_CAD_DIR")
    fi

    "$PYTHON" "$CABLES_DIR/audit_cables.py" --trace-dir "$TRACE_DIR" \
        --scenario nist_tb3_16k --obs-json "$CABLES_DIR/data/nist_tb3_obstacles.json" \
        ${CAD_ARGS[@]+"${CAD_ARGS[@]}"} --out-csv "$TRACE_DIR/audit_a.csv"
    "$PYTHON" "$CABLES_DIR/audit_cables.py" --trace-dir "$TRACE_DIR" \
        --scenario cable_twist_bundle_16k --out-csv "$TRACE_DIR/audit_b.csv"
    for sc in nist_tb3_4k nist_tb3_16k nist_tb3_32k; do
        "$PYTHON" "$CABLES_DIR/audit_cables.py" --trace-dir "$TRACE_DIR/scaling" \
            --scenario "$sc" --obs-json "$CABLES_DIR/data/nist_tb3_obstacles.json" \
            ${CAD_ARGS[@]+"${CAD_ARGS[@]}"} --out-csv "$TRACE_DIR/scaling/audit_scaling.csv"
    done

    "$PYTHON" "$CABLES_DIR/format_results.py" \
        --closed-raw "$TRACE_DIR/closed_loop_raw.csv" \
        --audit-a "$TRACE_DIR/audit_a.csv" \
        --audit-b "$TRACE_DIR/audit_b.csv" \
        --scaling-raw "$TRACE_DIR/scaling/scaling_raw.csv" \
        --audit-scaling "$TRACE_DIR/scaling/audit_scaling.csv" \
        --out-dir "$OUT_DIR" --hardware "$HW_NAME" --commit "$COMMIT_TAG"
    exit 0
fi

exec "$BIN" \
    --kernels "$CABLES_DIR/cables_kernels.metal" \
    --obstacles "$CABLES_DIR/data/nist_tb3_obstacles.json" \
    "$@"
