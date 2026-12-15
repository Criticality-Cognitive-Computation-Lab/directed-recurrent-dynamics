# Reviewer extension pipelines

These additive pipelines do not change manuscript defaults or reuse the original
`results/` directory. Generated values are intentionally absent from this code
archive; analyses stop or report missing inputs rather than inventing results.

## Server GPU convention

As in the existing `simulation/runs/*.sh` scripts, supply physical GPU IDs
through `CUDA_VISIBLE_DEVICES` and the manager's `--gpu-ids`. Each simulation
subprocess receives one ID through its own `CUDA_VISIBLE_DEVICES`; the partial-cue
collector defaults to three concurrent replay jobs per GPU.

From the repository root, inspect every command without starting a simulation:

```bash
CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7 python analysis/extensions/orchestrate_experiments.py speed --results-root /path/to/results/reviewer_speed
CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7 python analysis/extensions/orchestrate_experiments.py order_shuffle --results-root /path/to/results/reviewer_order_shuffle
```

Add `--run` to launch later. Use `--prefixes 1,2,3,4` for the secondary analysis;
prefix 2 is the primary default. Jobs are resumable because completed summaries
and spike files are skipped. The manifest records paths, factors, exposure, and
the Git revision. Shuffled training stores the one seed-specific permutation in
each `summary.pt` and repeats it for all 150 traversals.

The speed design fixes 150 traversals, so cumulative stimulus duration differs
by training speed. Plasticity-only runs use the corresponding input cycle. This
is exposure-matched within each speed, not across training speeds.

## Analyses

After simulation, run:

```bash
python analysis/extensions/analyze_trajectory_accuracy.py --manifest /path/to/results/reviewer_speed/experiment_manifest.json --output-dir /path/to/results/reviewer_speed/trajectory_accuracy
python analysis/extensions/training_rates.py --manifest /path/to/results/reviewer_speed/experiment_manifest.json --output /path/to/results/reviewer_speed/training_rates.csv
python analysis/dynamics/04_sequence_event_analysis.py --results-root /path/to/results --output-dir /path/to/results/sequence_events
python analysis/dynamics/05_stats_sequence_events.py --output-dir /path/to/results/sequence_events --all-metrics
```

For ordered-versus-shuffled weight structure, first run the unchanged existing
structure pipeline on `train-ordered` and `train-shuffled`, then compare them:

```bash
python analysis/connectivity_structure/01_compute_structure.py --results-root /path/to/results/reviewer_order_shuffle/train-ordered --output-dir /path/to/results/reviewer_order_shuffle/structure_ordered
python analysis/connectivity_structure/01_compute_structure.py --results-root /path/to/results/reviewer_order_shuffle/train-shuffled --output-dir /path/to/results/reviewer_order_shuffle/structure_shuffled
python analysis/extensions/compare_order_structure.py --ordered /path/to/results/reviewer_order_shuffle/structure_ordered/structure_metrics.csv --shuffled /path/to/results/reviewer_order_shuffle/structure_shuffled/structure_metrics.csv --output-dir /path/to/results/reviewer_order_shuffle/structure_comparison
```

Accuracy validity is fixed before condition comparisons: a bin is valid when its
maximum path-minus-off-path evidence is finite and positive. The decoder is the
positive-evidence weighted mean of fixed path-position templates. Positive signed
bias means decoded position is ahead of expected position. Position errors are in
trajectory-index units and multiplied by 3 for lattice units. Slopes are decoded
trajectory positions per simulation step; positive is the trained forward
direction. Endpoint error is only emitted when the analyzed horizon reaches the
expected final path position. Invalid bins remain in the denominator.

Full-input (`tracks`) replay can be used as a reference only when compatible
tagged replay files exist; the analysis reports absent inputs in `missing_inputs.csv`.

## Optional exploration and deferred work

`fv_cross_projection.py` computes the exploratory 3 x 3 spontaneous-source by
evoked-basis matrix from complete existing replay pairs. `unsuccessful_seed_correlates.py`
merges explicitly supplied per-seed CSV files and runs only prespecified Spearman
correlations, reporting missingness. See `TWO_TRAJECTORY_DEFERRED.md` for the
unimplemented future experiment. No multi-trajectory result is claimed.
