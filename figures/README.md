# Figure generation

The [figure manifest](FIGURE_MANIFEST.tsv) links each manuscript figure to its
generator. Plotting scripts stay in the corresponding `analysis/` workflow so
they can reuse the analysis utilities and output conventions. Run these scripts
after producing the required simulation or analysis outputs.

This directory contains separate scripts for the graphical summary and
camera-ready formatting. The latter requires the archive of original figures
from the manuscript workspace. It does not regenerate the experimental data.
