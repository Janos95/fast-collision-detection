# STNC-Hash (`st-knn`) Unified Operator & Execution-Model Ablation (Paper RFC #114 §2)

This standalone harness measures three things across all 13 dynamic trajectories of Suite v3 against the frozen CPU spatial-hash oracle (`Sources/fcd-bench/Oracle.swift`, 3-substep temporal window, `K = 4`):

1. **Unified operator ablation (`st-knn`, `hash s=2`)** — toggles one STNC-Hash operator off at a time (plus an EE Wing Frontier sweep over `0..4` expansions and the Tier-3 `fast, s=6` preset) using single-encoder GPU timing identical to `fcd-bench`.
2. **5-kernel GPU stage breakdown** — records hardware stage-boundary timestamps (`MTLCounterSampleBuffer`) for `st_cfl_check`, `st_pack_insert_hash`, `st_prop_vt`, `st_prop_ee_long`, and `st_prop_ee`.
3. **Metal execution-model & register-layout comparison** — compares `1-thread/query + entry-hoisted 1-ring` (Metal default) against `4-lane cooperative VT` (per-cell quad and `2x2` flattened hash-layer) and `0-register on-demand 1-ring` loads, paired with a 25-bin (5 candidate phases × `0..4` active `triangleDistSq` lanes) VT candidate density histogram.

Like `bench/topk/capture`, the runner copies `Sources/`, `core/`, `include/`, `Tests/`, and `Package.swift` into a temporary scratch package under `$TMPDIR`, injects compile-time ablation macros via `prepare_metal_ablation.py`, symlinks `Sources/fcd-bench/SuiteScenes.swift` and `Sources/fcd-bench/Oracle.swift` directly, and deletes the scratch tree on exit. No tracked kernel, public header, or `fcd-bench` binary is modified.

## Run it

```bash
bash bench/ablation/run_ablation_metal.sh --out bench/ablation/results/m3 --repeats 5 --exec-rounds 6
```

- `--repeats N` (default `3`): interleaved single-encoder rounds over all 17 operator configurations (alternating forward/reverse cyclic order per round).
- `--exec-rounds M` (default `4`): interleaved stage-counter rounds over the 4 Metal execution/register variants.

Committed Apple M3 outputs (`tables.md`, `operator_ablation.csv`, `stage_breakdown.csv`, `execution_models.csv`, `vt_lane_histogram.csv`, and `ablation_full.json`) live in [`results/m3/`](results/m3/).

## Key findings (`Apple M3`, Suite v3 — 13 scenes)

- **Zero illegal pairs everywhere**: `Invalid == 0` across all 17 operator configurations and all 4 execution-model variants on all 13 scenes.
- **Self-temporal reuse ($T_{t-1}$) improves speed as well as recall**: disabling self-temporal warm-start slows total GPU time by **+1.9%** (`5.397 -> 5.498 ms`) while dropping `32K Single-Layer Fold` VT critical recall by **-15.2 pp** (`99.7% -> 84.4%`), because early temporal hits tighten `top.d3` before Graph-JFA and spatial-hash candidates run their AABB checks. Stripping all temporal state (`memoryless s=2`) drops mean critical recall to `89.26% / 86.25%` (`63.1%` worst scene).
- **VT-derived EE seeding and reverse hints carry Tier-2 EE recall**: removing zero-edge-hash endpoint VT-to-EE derivation drops EE critical recall from `99.89%` to `97.22%` (`85.9%` worst scene). Removing bidirectional reverse hints ($R_{t-1}$, `-16.3%` GPU time) drops EE critical recall to `98.79%` (below the `99.5%` Tier-2 threshold; `94.0%` on `10K Unstructured Fold`).
- **Wing Frontier saturates at $K - 1 = 3$**: sweeping EE wing expansions `0 -> 1 -> 2 -> 3 -> 4` across all 13 scenes monotonically lifts EE critical / Top-4 recall (`99.54/98.65% -> 99.64/98.92% -> 99.77/99.21% -> 99.89/99.56%`) and saturates at `3` (`4` expansions cost `+2.6%` time for `+0.01 pp` critical and `+0.02 pp` Top-4 gain). Disabling both VT and EE target frontiers drops VT critical recall to `96.76%` (`83.6%` on `32K Two-Layer Shear`).
- **Tail-regime guards**: disabling the fused CFL motion gate drops `8K Fast Flick` to `75.0%` (`-2.7%` time); disabling reservoir overflow drops `32K Single-Layer Fold` VT critical recall by `-2.76 pp` (`96.9%`, isolating single-cell `>8`-face overflow even under the $2^{22}$-bucket table); disabling crowded-bucket wide scan costs `-0.31 pp` EE Top-4 on `12K Irregular Sleeve`; disabling Morton mesh remapping makes shuffled `12K Irregular Sleeve` **12.0% slower** (`552.8 -> 619.0 µs`) at identical recall.
- **Why 4-lane cooperative VT is CUDA-only and Metal hoists 1-ring registers**:
  - Short-edge `st_prop_ee` ($E \approx 3V$) dominates runtime at **54.2%** (`2.974 ms`), `st_prop_vt` takes **32.1%** (`1.764 ms`), `st_pack_insert_hash` **7.7%** (`0.421 ms`), `st_prop_ee_long` **5.2%** (`0.285 ms`), and `st_cfl_check` **0.8%** (`0.046 ms`).
  - Across `43.2M` 4-lane VT calls, AABB culling leaves a mean of **1.017 of 4 lanes** reaching `triangleDistSq` (`73.17%` run 0–1 active lanes; 4-lane saturation occurs mainly on temporal self-seeds, `7.9%` of calls). Because Apple M3 cores are already occupancy- and bandwidth-saturated from `8K` vertices up, 4-lane VT trims only `-7.8%` VT (`-3.2%` total) across Suite v3, and shrinks to `-2.8%` VT (`-1.1%` total) when flattening `2x2` hash layers due to VGPR pressure and uncoalesced 4-bucket gathers.
  - Replacing Metal's entry-hoisted `DirectNeighbors` registers with CUDA-style `0`-register on-demand 1-ring loads slows Metal by **+15.5%** (`+10.6%` VT, `+21.6%` EE): when $r > h$ on cloth meshes, non-colliding primitives repeatedly encounter 5–15 local neighbors in $[2.4\,\text{mm}, r)$ that hit the crease guard without shrinking `worst`, turning one coalesced load at kernel entry into repeated divergent reloads.
