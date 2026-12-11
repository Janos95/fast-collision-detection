# Paper Draft — ACM SIGGRAPH / TOG (`acmart`, `acmtog`)

**Title:** *Spatio-Temporal Neighbor Caching for Dynamic Proximity Queries*

This directory contains the collaborative LaTeX manuscript in official ACM SIGGRAPH / TOG (`acmtog`) format. Contributors can edit individual sections under `sections/`, add citations to `references.bib`, or drop figures into `figures/` via normal pull requests.

## Building Locally

**Recommended (zero TeX Live install, auto-downloads `acmart`):**
```bash
brew install tectonic   # macOS (or cargo install tectonic / conda)
cd paper && make
```

**With TeX Live (`latexmk`):**
```bash
cd paper && latexmk -pdf main.tex
```

Every PR touching `paper/` also automatically compiles `main.pdf` in GitHub Actions (`.github/workflows/paper.yml`) and uploads it as a downloadable artifact.

## Structure
- `main.tex` — ACM `acmtog` preamble, title, teaser figure, section includes
- `references.bib` — BibTeX bibliography (see [#96](https://github.com/LuckyIYI/fast-collision-detection/issues/96))
- `sections/00_abstract.tex` through `sections/07_limitations_conclusion.tex` — modular paper sections
- `figures/` — vector figures, previews and generation scripts

## Checking results and rebuilding figures

Start at the repository root. The table checks and benchmark summaries use
only Python 3.9+ and the standard library. Use a clean checkout for the
plotting steps, which overwrite tracked figure files.

```sh
python3 paper/check_tables.py
python3 bench/contact_audit/summarize.py
python3 bench/multi_env/summarize.py bench/multi_env/results.csv
# With Matplotlib and NumPy installed
for name in pipeline wings pareto contact_audit kscaling vbd multi_env; do
    python3 "paper/figures/src/plot_${name}.py" || exit 1
done
python3 paper/figures/plot_rigid_deformable.py
make -C paper
```

| Result | What can be checked offline |
|---|---|
| Method and Wing Lemma | The pipeline is a schematic. The wing generator checks distances and adjacency on its example. |
| Suite v3 frontier | The plot reads six historical M5/T4 rows from the manuscript. Ranges use their midpoints. Regenerating this plot checks the transcription into the plot only. [#164](https://github.com/LuckyIYI/fast-collision-detection/pull/164) provides separate repeated runs on a common revision. |
| Sleeve | [Contact audit](../bench/contact_audit) checks the partition, slot counts, window and traced proposals. The plot uses the uninstrumented CUDA CSV. |
| Cache size | The plot aggregates two [replay passes](../bench/topk/results) per device. It measures list maintenance in isolation. |
| Newton VBD | The frame-time plot checks the closed-loop table. The table checker reads [shape runs and the sliver capacity sweep](../bench/closed_loop/results) separately. |
| Mesh scale | The checker compares shear times with the [RTX 3090 and V100 summaries](../bench/scale_sweep/results) and checks the scaling and shuffle ratios allowing for rounding in both inputs. |
| Multiple worlds | The [sweep](../bench/multi_env) measures concurrent detector submissions. It excludes uploads, readback and solver work. |

The original hardware runs, external baselines and ablations have different
provenance. The checks above cover the specified data and plots. They do
not independently reproduce every historical measurement.

## Wing Lemma figure

From the repository root, run `python3 paper/figures/src/plot_wings.py` with
Matplotlib and NumPy. Add `--png preview.png` for a raster preview. The script
checks which four strip edges meet the distance threshold and verifies their
wing links before writing the vector PDF.

## Rigid-deformable recall figure

`figures/rigid_deformable_recall.pdf` is a vector plot of the global and independently
ranked cross-body critical Top-4 targets from `bench/rigid_deformable/results`.
It uses the recorded BVH8 K=4 sphere case at n=24, including both body orders and
frame zero. It is not a new kernel timing result or a closed-loop simulation.

From the repository root, with Python and Matplotlib (validated with 3.11.2):

```sh
python paper/figures/plot_rigid_deformable.py
```

The generator checks the selected 288 observations for completeness, recomputes
every plotted numerator and denominator from the compressed raw CSV, and compares
them with the published summary. It also checks that exhaustive cross-body contact
counts are unchanged by body reversal. Outputs are the vector PDF, a PNG preview,
and a JSON audit with source hashes and the exact counts. Rebuild the paper after
regeneration; changing the data does not automatically update the prose.

## Coordination Issues
- **RFC 1 (Closed-Loop Sims, Ablations & Baselines):** [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114)
- **RFC 2 (Non-Cloth Generalization & Limitations):** [#115](https://github.com/LuckyIYI/fast-collision-detection/issues/115)
- **RFC 3 (Venue, Authorship Metadata & Section Owners):** [#116](https://github.com/LuckyIYI/fast-collision-detection/issues/116)
