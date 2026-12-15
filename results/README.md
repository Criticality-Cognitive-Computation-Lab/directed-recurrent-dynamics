# Derived results included with the code supplement

This directory contains lightweight, anonymized outputs used to compute the
statistics and figures reported in the manuscript. Directory numbers match the
analysis workflows under `analysis/`.

The supplement intentionally does not include raw spike trains, simulator
checkpoints, or learned weight matrices. A full run produces terabytes of such
intermediate data. Those files can be regenerated with the scripts under
`codes/01_simulation/`; the derived per-seed tables retained here are sufficient
to inspect the reported sample sizes, paired comparisons, effect sizes, and
multiple-comparison corrections.

The final manuscript figures are not duplicated here. They are included in the
paper submission and can be regenerated from the supplied outputs.

## Contents

- `02_partial_cue_completion`: per-seed/prefix completion metrics and compact
  peak-order map arrays.
- `03_biological_alignment`: biological and SNN summaries, decoding outputs,
  representative-order arrays, and exported manuscript values.
- `04_dynamics`: final fractional-variance and sequence-event tables.
- `05_connectivity_structure`: compact metrics, plotting arrays, statistical
  tests, run metadata, and exported manuscript values.
- `06_weight_shuffle`: per-seed completion/spontaneous metrics, tests, and the
  intervention manifest.
- `07_symmetrized_control`: per-seed completion metrics and paired tests.
- `08_recurrent_silencing`: calibration/QC summaries, included and excluded
  seeds, per-seed completion metrics, and paired tests.

Absolute compute-server paths in retained manifests have been replaced by the
literal placeholder `${RESULTS_ROOT}`. This changes no numerical result.
