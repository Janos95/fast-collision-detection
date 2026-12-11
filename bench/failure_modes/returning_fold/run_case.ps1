param(
    [ValidateSet(4,8)][int]$K = 4,
    [string]$Arch = "sm_86",
    [ValidateRange(1,1000)][int]$Repeat = 5,
    [switch]$Built
)
# From a VS 2022 x64 developer PowerShell with nvcc and Python on PATH.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "../../..")).Path
$build = Join-Path $root ".build/returning-fold-$K"
New-Item -ItemType Directory -Force -Path $build | Out-Null
$detector = Join-Path $build "FastCollisionCUDA.dll"
$bridge = Join-Path $build "WarpOracle.dll"
$includes = @("include", "cuda/include", "core/include", "core/src",
              "Sources/FastCollision/Resources", "cuda/src")
$inputs = @("core/src/collision_mesh.cpp", "core/src/fcd_core.cpp", "core/src/meshlet_build.cpp",
            "cuda/src/st_knn.cu", "cuda/src/bvh8.cu", "cuda/src/grid_hash.cu",
            "cuda/src/meshlet_knn.cu", "cuda/src/fast_collision_engine.cu")
$inc = $includes | ForEach-Object { "-I$root/$_" }
$src = $inputs | ForEach-Object { Join-Path $root $_ }
Push-Location -LiteralPath $build
try {
    if (-not $Built) {
        & nvcc -std=c++17 -O3 --use_fast_math "-arch=$Arch" --cudart shared -allow-unsupported-compiler `
            -Xcompiler "/O2 /MD /EHsc" -Xlinker "/DEF:$root/cuda/src/fast_collision_cuda.def" `
            "-DFCD_ST_KNN_SLOTS=$K" "-DFCD_BVH_TOP_K=$K" @inc -shared @src -o $detector
        if ($LASTEXITCODE -ne 0) { throw "Detector build failed." }
        & cl.exe /nologo /std:c++17 /EHsc /O2 /MD /LD "/I$env:CUDA_PATH\include" @inc `
            "$root/cuda/bench/warp_oracle.cpp" "$root/core/src/collision_mesh.cpp" `
            FastCollisionCUDA.lib "$env:CUDA_PATH\lib\x64\cudart.lib" /link /OUT:WarpOracle.dll `
            /EXPORT:fcd_check_create /EXPORT:fcd_check_destroy /EXPORT:fcd_check_topology `
            /EXPORT:fcd_check_edge_count /EXPORT:fcd_check_evaluate /EXPORT:fcd_check_score
        if ($LASTEXITCODE -ne 0) { throw "Oracle build failed." }
    }
    $out = Join-Path $build "trials.jsonl"
    & python -B "$PSScriptRoot/returning_fold.py" --repo $root --library $detector --oracle $bridge `
        --k $K --tag "control$K" --out $out --repeat $Repeat --vbd
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed." }
    & python -B "$PSScriptRoot/boundary.py" $root $detector "boundary.jsonl" "control$K" $K
    if ($LASTEXITCODE -ne 0) { throw "Boundary checks failed." }
} finally {
    Pop-Location
}
