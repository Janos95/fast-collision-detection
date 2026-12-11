# Which contacts qualify, and which ones reach the evaluator?

This diagnostic follows [#61](https://github.com/LuckyIYI/fast-collision-detection/issues/61).
It partitions the **existing** Suite v3 tie groups. A second, CPU-only calculation
measures what a different ranking could expose. Neither changes the official scores.
The trace only observes candidate IDs and must be kept out of timing comparisons.

## Reproduce

Run at the repository root. The CPU targets need C++17. Metal needs SwiftPM and
an Apple GPU. CUDA and trace use one NVIDIA GPU and the CUDA toolkit on Linux.
Run each GPU command in its own process. The CUDA command rebuilds the standard
library, whereas trace links a separate four-slot library under `.build/contact-audit`.

```sh
mkdir -p .build/audit-results
bash bench/contact_audit/run.sh test
bash bench/contact_audit/run.sh capacity > .build/audit-results/capacity.csv
bash bench/contact_audit/run.sh metal > .build/audit-results/metal.csv
bash bench/contact_audit/run.sh cuda > .build/audit-results/cuda.csv
bash bench/contact_audit/run.sh trace > .build/audit-results/trace.csv
# Collect the four CSVs together before validating. No arguments selects the committed data.
python3 bench/contact_audit/summarize.py .build/audit-results
python3 paper/figures/src/plot_contact_audit.py
```

Append an exact scene name such as `'12K Irregular Sleeve'` to a GPU command for
a partial run. The validator checks full runs only. The figure reads the committed
CUDA CSV. Use Matplotlib and NumPy as for the other plots in `paper/figures/src`.

## Reading the counts

The driver uses `bench/scenes.hpp`, the public synchronous C API, and
`cuda/bench/oracle.hpp` on **both** platforms. It checks edge IDs and fails on
truncation. Metal here therefore uses the C++ scene and reference path. The
official Metal harness uses the Swift mirror. Each trajectory starts with an
empty cache. The modes are BVH8 exact, STNC-Hash stride two, fast stride six
and default STNC-Meshlet. All use four slots.

- A pair is structural if at least one pair of constituent vertices lies within
  four graph hops **and** primitive separation at rest is below the query
  radius. All members of a group must agree, otherwise its slots are mixed.
  Nonstructural is a geometric proxy. No force or solver outcome is inferred.
- Each mode reports VT and canonical EE Top-4 and critical counts. `current`
  counts hits at t. `window` counts distinct matches over t−2 through t.
  `additional_next` counts extra slots in the same reference groups filled by
  adding t+1, blank when unavailable. The target may already have moved out
  of range by then. This measures later emission, not the time to a collision.
- For traced STNC-Hash EE groups, `offered` counts distinct targets reaching
  `evalEdgeCand` at t **before** rejection or insertion. Each of these counts
  is capped at the group's number of slots. The driver checks that every
  emitted reference member was observed. Subtracting offered from slots
  measures missing proposals. Offered minus current counts residual losses
  after proposal, including pruning and numerical comparisons. The trace
  cannot tell which earlier stage could have supplied an absent proposal.
- The report pools **slots** across evaluation steps. The official suite
  averages step recall, then scene recall. The two averages may differ.

### Capacity and filtering

For each canonical owner let n be its number of eligible nonstructural EE
partners. The uncapped frozen oracle supplies these counts. The `over_four`
column sums max(n−4, 0). Ranking only those partners would retain min(n, 4)
per owner. Comparing that budget to the ordinary exact list measures competition
from structural partners. In a mixed group with s slots, a structural members
and b nonstructural members, the nonstructural share ranges from max(0, s−a)
to min(s, b). This gives the reported interval rather than an arbitrary tie break.

Separately, `local_exclusions` enumerates nonstructural in-range pairs sharing
no vertex that fail the one-ring test (distance at least 2.4 mm). These are
outside the eligible set. Counts are pair-step observations and can include
many redundant pairs. They do not measure missing physical constraints.

## Recorded observations

The four CSVs use detector revision `85b612a`. Metal and CPU capacity ran
on Apple M5. CUDA ran on RTX PRO 6000 Blackwell Server Edition, CUDA 12.8.93,
driver 580.159.04. Each file is a single rollout per scene and mode. Atomics
can change candidate order, and instrumentation can change scheduling.

On the sleeve, 564 nonstructural EE pairs fail the local rule. Of 3,170,088
eligible observations, 2,709,198 exceed four per owner even without structural
neighbors. Competition removes a further 435,951–435,967. Exact ranking
therefore includes 24,923–24,939 nonstructural slots, of which 24,905 are in
unmixed groups. For these groups the stride-two hash finds 19,338 slots over
the normal CUDA window and 19,380 on Metal.

In a separate CUDA trace, 19,380 of 24,905 reach the evaluator and all
19,380 are emitted at t. The normal window covers 19,384. Of 4,185 window
misses with a subsequent frame, 584 gain credit on adding that frame.
The last evaluation has no follow-up. Use within-run differences for
attribution. The uninstrumented and traced runs need not match exactly.
