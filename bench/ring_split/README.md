# Which neighbors should use the EE cache?

This is an experimental ablation for [#61](https://github.com/LuckyIYI/fast-collision-detection/issues/61)
and [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114).
The standard libraries, ABI and frozen score are unchanged. The separate build
tests Hash (stride 2), Meshlet and Meshlet high recall at K=4 and K=8.

[All results](summary.md) · [Figure](../../paper/figures/ring_split.png) · [Raw observations](results)

## Decisions

- **Keep the current default.** In the 32,400-vertex Newton fine crumple, standard
  Hash K=8 had crossings in 1/5 trials at 22.5 ms/frame. The full two-ring split
  at K=4 had crossings in 2/5 at 40.4 ms/frame. With K=4 both Meshlet variants
  still showed crossings in all five full-split trials. In ten fresh K=8 trials
  per setting, both standard and one-ring split Hash had crossings in 1/10.
  High-recall Meshlet went from 10/10 to 6/10 with the full split, at 23.2
  versus 44.5 ms/frame in the separate timing sweep. These are small samples.
- **Separate ranking from discovery.** On the sleeve, a two-ring split makes
  room for distant pairs. An exact K=4 cache restricted to those
  targets can retain 358,699, up from 17,434 in the standard ranking. The actual
  four-slot split recovers 94.0% of the distant target for Hash, 42.4% for
  Meshlet and 72.3% for Meshlet high recall. Spare slots help only if the search
  also proposes the right targets.
- **Keep masks at primitive granularity.** At two hops, skipping an entire
  meshlet touched by the local patch would block 121,857/137,987 distant VT
  Top-4 slots on the sleeve. That result is a CPU counterfactual on the actual
  partition. The experimental detector leaves VT traversal unchanged.

## Policies

Distance in hops is the minimum graph distance between endpoints. Shared
vertices are always excluded. The lower-ID edge owns the pair. The GPU lookup
uses original edge IDs, including after Meshlet reordering. The direct pass
emits every qualifying pair independently of K.

| Policy | Main EE list | Extra local tests |
|---|---|---|
| `stock` | Standard ranking with the 2.4 mm one-hop crease exception | None |
| `split1` | More than one hop | One hop below 2.4 mm |
| `guard2` | Exclude up to two hops unless below 2.4 mm | None |
| `split2` | More than two hops | One hop below 2.4 mm, two hops below the search radius |
| `tight2` | Same ranking as `split2` | Both rings below 2.4 mm |

All outputs are subject to the search radius (7.5 mm in the GPU comparisons).
The two tighter policies intentionally remove eligible second-ring pairs.
For example, on the sleeve at K=4, the tight split keeps Hash's distant
recall at 94.0% but cuts original Top-4 recall from 99.8% to 60.7%.

### Measurement details

1. [Capacity](results/capacity.csv) uses the uncapped CPU oracle on 49 evaluation
   steps across 13 scenes. `eligible1` is the subset within one hop remaining
   after the existing crease rule. `eligible2` includes both rings.
   `beyond2` counts distant slots in the main list. `nonstructural` instead uses
   the four-hop plus rest-distance proxy from [the contact audit](../contact_audit).
   Capacity uses squared distance then ID for ties. `tight2` shares the
   `split2` ranking and needs no separate capacity row.
2. [Meshlet mask](results/meshlet_mask.csv) marks every face with at least one
   vertex within the specified number of hops of the query, including incident
   faces. It ranks remaining in-range faces, then tests how many of those
   slots become unreachable if any marked face vetoes its entire meshlet.
   Tied alternatives receive credit. Both Meshlet presets produce the same
   partition. A face being reachable says nothing about actual traversal.
3. [CUDA K=4](results/replay4.csv) and [K=8](results/replay8.csv) score
   **current-step** outputs on the two uniform folds and the irregular sleeve.
   For each owner we score both the original eligible Top-4 and the nearest
   four eligible targets beyond two hops, using the frozen tie tolerance and
   capping credit by group size. We pool slots across evaluation steps.
   The distant target includes pairs that never entered the original Top-4.
   It differs from the three-step score on a subset of the original list in
   [#162](https://github.com/LuckyIYI/fast-collision-detection/pull/162).
   Local coverage counts all eligible pairs within two hops. The runner
   rejects duplicate, incident, reversed and invalid edge pairs. The checker
   verifies full local coverage for each split at its stated cutoff.
4. Timings use GPU events on resident inputs, omitting the first five steps.
   We discard one rollout and report min/median/max of five rollout means.
   A scene's times repeat on its evaluation rows. VT, EE and any local pass
   are timed together. Setup, transfers and the separate scoring rollout
   are excluded. Use within-device comparisons. No statistical significance
   is inferred from close timings.
5. [Newton](results/newton.jsonl) uses the existing [fine crumple](../closed_loop)
   on a 180 × 180, 0.6 m sheet. We count independent edge–triangle intersections
   over 60 frames in five trials. Three separate timing trials start at frame
   100 and use the existing three-frame CUDA graph protocol. Timed trajectories
   can diverge from the shorter scoring trials. The 128 vertex / 256 edge
   contact rows are independent of detector K. Excess row counts sample only
   the last detection of each scored frame. The timing includes building solver
   rows and solving the resulting contacts. Changing K also changes VT capacity.

6. [Follow-up](results/followup.jsonl) repeats two K=8 comparisons selected
   after the first sweep. We ran ten additional trials for each baseline
   and variant on the same 60-frame crumple. The results are reported
   separately from the original five trials. We chose the one-ring Hash
   split for its lower frame cost and the full high-recall Meshlet split
   for the reduction in observed failures.

### Limits of this prototype

- One active detector, GPU and fixed topology per process at a time. The
  benchmark publishes the lookup in device constant memory between runs.
  Never use these libraries concurrently for different topologies.
- The lookup covers every graph neighbor. Each static pair needs 12 bytes for
  the owner, target and direct flag plus 8 bytes for worst-case split output.
  Additional storage includes endpoints, row offsets and host setup tables.
  On the sleeve, 1,508,848 two-hop pairs cost about 29 MiB for these five
  arrays alone. Cost grows with valence. The local kernel uses one thread per
  static pair, box rejection, exact primitive distances and an atomic append.
  Newton's row builder also launches over the enlarged maximum output.
- Only EE cache insertion is changed. Meshlet can still derive EE proposals
  from cached VT faces and use reverse hints, crease proposals or propagation.
  Local pairs can participate in discovery before being redirected. This
  experiment does not attribute every remaining miss to a particular source.
- Trajectories and GPU summation order can vary across trials. An edge
  beyond two hops need not represent a force-bearing contact. The results
  make no claim about continuous collision detection or other hardware.

## Reproduce

Run from the repository root. To validate the committed logs, Python 3.9+
with the standard library is sufficient. Plotting also needs NumPy and Matplotlib.

```sh
python3 bench/ring_split/summarize.py
python3 bench/ring_split/test_summary.py
python3 paper/figures/src/plot_ring_split.py
```

Measurements use base revision `66606d6` plus this experiment, Apple M5 for
the CPU tables, RTX PRO 6000 Blackwell Server Edition, CUDA 12.8.93, driver
580.159.04, Python 3.11.18, Newton 1.8.0, Warp 1.20.0 and NumPy 2.4.6.
Use a C++17 compiler and Linux CUDA for the GPU steps. The following writes
to a fresh output directory. The solver appends a JSON line per trial.
The tight split was measured in a follow-up process on the same GPU model.

```sh
set -e
src=bench/ring_split
out=.build/ring-split
bash "$src/reference.sh"
# Set up a dedicated Python environment with the versions above.
logs=$(mktemp -d)
cp "$out"/{capacity,meshlet_mask}.csv "$logs/"
for k in 4 8; do
    bash "$src/build.sh" "$k"
    bash "$src/replay.sh" "$k"
    cp "$out/$k/replay.csv" "$logs/replay$k.csv"
    for mode in split2 stock split1 guard2 tight2; do
        python "$src/newton_sweep.py" "$k" "$mode" "$logs/newton.jsonl" --runs 5
    done
    for mode in stock split1 guard2 split2 tight2; do
        python "$src/newton_sweep.py" "$k" "$mode" "$logs/newton.jsonl" --timing
    done
done
for mode in stock split1; do
    python "$src/newton_sweep.py" 8 "$mode" "$logs/followup.jsonl" --runs 10 --arms st-knn
done
for mode in stock split2; do
    python "$src/newton_sweep.py" 8 "$mode" "$logs/followup.jsonl" --runs 10 --arms meshlet-high
done
python "$src/summarize.py" "$logs"
```
