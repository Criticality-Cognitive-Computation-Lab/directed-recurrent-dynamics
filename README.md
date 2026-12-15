# Experience Writes Directed Recurrent Dynamics for Predictive Sequence Completion

Reproduction code and technical supplementary material for the AAAI-27 paper by
Qianhua Zhu and Guozhang Chen.

[Read the supplementary material (PDF)](supplementary/technical_supplement.pdf).
The accompanying LaTeX source is in [supplementary/](supplementary/). This repository
uses the existing MIT license for the software.

## What is included

All simulation, analysis, statistics, and figure-generation source code is
included. Compact derived results used by the paper are included in `results/`, including per-seed tables, summary statistics, and plotting arrays. Large generated simulation artifacts (spike trains, checkpoints, and weight dumps) are not included because a full run produces terabytes of output; the source code and documented commands can regenerate them.

The MentalPong recordings are third-party data and are not redistributed here.
The original authors provide the data and their analysis code at:

- Zenodo data archive (approximately 6.1 GB):
  https://doi.org/10.5281/zenodo.13952210
- Original MentalPong repository:
  https://github.com/jazlab/MentalPong
- Dataset paper:
  https://doi.org/10.1038/s41467-024-54688-y

Download and extract the Zenodo archive outside this repository, then set
`MENTALPONG_ROOT` to the extracted MentalPong directory.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`simulation/`](simulation/) | Python simulator, CUDA/C++ extension, and experiment launchers in `runs/`. |
| [`analysis/`](analysis/) | Data preparation and analysis workflows grouped by experiment. Each workflow keeps its associated plotting scripts next to the code that generates their inputs. |
| [`figures/`](figures/) | Manuscript figure index and scripts for graphical-summary and page-ready figure formatting. |
| [`supplementary/`](supplementary/) | Technical supplementary PDF, LaTeX source, and figure assets. |
| [`results/`](results/) | Compact derived outputs used to report the paper results and regenerate analyses/plots. |

## Installation

The full simulator requires Linux, an NVIDIA CUDA toolchain, and a CUDA-capable
PyTorch installation. The recommended reproducible installation is:

```bash
conda env create -f environment.yml
conda activate directed-recurrent-dynamics
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
(cd simulation && python setup.py build_ext --inplace)
```

`environment.yml` pins the extra Python dependencies. The second install step
selects the [PyTorch 2.7.1 CUDA 11.8 wheel](https://pytorch.org/get-started/previous-versions/).
Use a system CUDA 11.8 toolkit with `nvcc` available when building the extension.
`requirements.txt` is an alternative for an existing Python environment.

## Computing infrastructure

The reported simulations and analyses were run on:

- Ubuntu 22.04.3 LTS (x86-64);
- 2 AMD EPYC 7702 processors (128 physical cores, 256 hardware threads);
- 251 GiB system memory;
- 6 NVIDIA GeForce RTX 3090 GPUs with 24 GiB memory per GPU;
- NVIDIA driver 560.28.03;
- PyTorch 2.7.1+cu118 with CUDA 11.8 and cuDNN 9.1.0;
- Python 3.10;
- NumPy 2.2.6, SciPy 1.15.2, pandas 2.3.3, Matplotlib 3.10.8,
  scikit-learn 1.7.2, seaborn 0.13.2, and statsmodels 0.14.6.

Independent seeds were distributed across all six GPUs. Each simulation process
used one GPU. The CUDA 12.6 value displayed by `nvidia-smi` is the maximum CUDA
version supported by the installed driver; the PyTorch build and experiment
runtime used CUDA 11.8.

## Data and output locations

Shell pipelines resolve the repository root automatically. By default, newly generated artifacts are written below `results/`. Compact derived results already used in the paper are versioned there; large raw outputs are ignored by Git.

Override locations without editing source code:

```bash
export RESULTS_ROOT=/path/to/large/output/storage
export ROOT="$RESULTS_ROOT"  # Older launch scripts read ROOT.
export MENTALPONG_ROOT=/path/to/MentalPong
```

The canonical biological input expected by `analysis/biological_alignment` is:

```text
$MENTALPONG_ROOT/prep/mental_pong_canonical_all_hand_occ_reliable.npz
```

To generate it from the downloaded archive:

```bash
python analysis/data_preparation/01_prepare_canonical_data.py \
  --dataset "$MENTALPONG_ROOT/data/all_hand_dmfc_dataset_50ms.pkl" \
  --out_dir "$MENTALPONG_ROOT/prep"
```

If the archive was unpacked differently, use the actual location of
`all_hand_dmfc_dataset_50ms.pkl` for `--dataset`.

## Reproduction order

1. Download MentalPong only if reproducing the biological analyses.
2. Build the simulator and run the three scripts in `simulation/runs/`.
3. Run the analysis shell entry points for the relevant experiments. For the
   main dynamics figure, use `analysis/dynamics/main_figure/run_all.sh`. For
   biological alignment, use `analysis/biological_alignment/run_pipeline.sh` after
   preparing the canonical input. You can reuse existing replay and biological
   outputs with `SKIP_COLLECTION=1 SKIP_BIOLOGY=1`.
4. Copy the resulting PDFs listed in `figures/FIGURE_MANIFEST.tsv` to the manuscript's
   `figures/` directory. The manifest distinguishes generated figures from the
   two static schematics supplied with the manuscript.

Full-scale runs use 50 matched network seeds and produce very large outputs.
The reported SNN computation cannot be validated by reducing the network size:
doing so changes the modeled system rather than providing a faithful small-scale
reproduction. Reproducing the reported SNN results therefore requires the full
network configuration and substantial GPU time and storage. Dense spike,
checkpoint, and weight outputs are generated by the included code but are not
distributed with this repository because their total size is on the order of
terabytes.

## Reproducibility notes

- Conditions are paired by seed.
- Analysis seeds and bootstrap/permutation counts are explicit CLI arguments.
- Final model parameters are listed in the paper supplement and simulator
  defaults.
- The supplementary PDF contains the reported parameter values and additional analyses.
- Compact paper-derived outputs are included under `results/`; large raw outputs are produced
  by the included simulator and are not distributed.
- No private filesystem paths are required or embedded in the source tree.

## Supplement and camera-ready figure formatting

The supplementary document uses the standard LaTeX article class and the
`plainnat` bibliography style, both available in standard TeX distributions.
To rebuild its PDF:

```bash
cd supplementary
latexmk -pdf technical_supplement.tex
```

The optional `figures/render_camera_ready_figures.py` formats the
main-paper figures from archived vector layers. It requires `pymupdf`,
`pypdf`, and `reportlab`, plus Arial on Windows or Liberation Sans on Linux.
Pass `--camera-ready /path/to/camera-ready` for a manuscript workspace with
its four original main-figure PDFs under `figure_reference/`. The scientific
plot scripts in `figures/FIGURE_MANIFEST.tsv` generate their plots from simulation
outputs independently of this formatting step.
