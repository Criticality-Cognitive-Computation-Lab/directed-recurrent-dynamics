# Experience Writes Directed Recurrent Dynamics for Predictive Sequence Completion

Reproduction code and technical supplementary material for the AAAI-27 paper by
Qianhua Zhu and Guozhang Chen.

[Read the supplementary material (PDF)](supplement/technical_supplement.pdf).
The accompanying LaTeX source is in [supplement/](supplement/). This repository
uses the existing MIT license for the software.

## What is included

All simulation, analysis, statistics, and figure-generation source code is
included. Large generated simulation artifacts (spike trains, checkpoints, and
weight dumps) are intentionally not versioned because a full run produces
terabytes of output. They are reproducible from the source code and documented
commands below.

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

| Directory | Purpose |
|---|---|
| `00_data_preparation` | Validate and preprocess MentalPong data |
| `01_simulation` | Generate Raw, Plasticity-only, and Trajectory-trained SNN runs |
| `02_partial_cue_completion` | Partial-cue sequence-completion analysis |
| `03_biological_alignment` | MentalPong/SNN peak-order comparison |
| `04_dynamics` | Spontaneous/evoked geometry and sequence-event analyses |
| `05_connectivity_structure` | Directed-connectivity analysis |
| `06_weight_shuffle` | Distance-matched weight-shuffle control |
| `07_symmetrized_control` | Reciprocal-weight symmetrization and reversal controls |
| `08_recurrent_silencing` | Post-offset E–E silencing control |
| `00_graphic_summary` | Graphical-summary and camera-ready figure formatting |
| `reviewer_extensions` | Additional speed, stimulus-order, and decoding analyses |
| `supplement` | Technical supplementary PDF, LaTeX, and figure assets |

The simulator core is in `main.py`, `model.py`, `input_gen.py`, and the CUDA/C++
extension sources at the repository root.

## Installation

The full simulator requires Linux, an NVIDIA CUDA toolchain, and a CUDA-capable
PyTorch installation. The recommended reproducible installation is:

```bash
conda env create -f environment.yml
conda activate directed-recurrent-dynamics
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python setup.py build_ext --inplace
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

Shell pipelines resolve the repository root automatically. By default, generated
artifacts are written below `results/`, which is ignored by Git.

Override locations without editing source code:

```bash
export RESULTS_ROOT=/path/to/large/output/storage
export ROOT="$RESULTS_ROOT"  # Older launch scripts read ROOT.
export MENTALPONG_ROOT=/path/to/MentalPong
```

The canonical biological input expected by `03_biological_alignment` is:

```text
$MENTALPONG_ROOT/prep/mental_pong_canonical_all_hand_occ_reliable.npz
```

To generate it from the downloaded archive:

```bash
python 00_data_preparation/01_prepare_canonical_data.py \
  --dataset "$MENTALPONG_ROOT/data/all_hand_dmfc_dataset_50ms.pkl" \
  --out_dir "$MENTALPONG_ROOT/prep"
```

If the archive was unpacked differently, use the actual location of
`all_hand_dmfc_dataset_50ms.pkl` for `--dataset`.

## Reproduction order

1. Download MentalPong only if reproducing the biological analyses.
2. Build the simulator and run the three scripts in `01_simulation/`.
3. Run the analysis shell entry points for the relevant experiments. For the
   main dynamics figure, use `04_dynamics/main_figure/run_all.sh`. For
   biological alignment, use `03_biological_alignment/run_pipeline.sh` after
   preparing the canonical input. You can reuse existing replay and biological
   outputs with `SKIP_COLLECTION=1 SKIP_BIOLOGY=1`.
4. Copy the resulting PDFs listed in `FIGURE_MANIFEST.tsv` to the manuscript's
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
- Large generated outputs are not required as source inputs: they are produced
  by the included simulator.
- No private filesystem paths are required or embedded in the source tree.

## Supplement and camera-ready figure formatting

Build the supplementary PDF from its source with:

```bash
cd supplement
latexmk -pdf technical_supplement.tex
```

The optional `00_graphic_summary/render_camera_ready_figures.py` formats the
main-paper figures from archived vector layers. It requires `pymupdf`,
`pypdf`, and `reportlab`, plus Arial on Windows or Liberation Sans on Linux.
Pass `--camera-ready /path/to/camera-ready` for a manuscript workspace with
its four original main-figure PDFs under `figure_reference/`. The scientific
plot scripts in `FIGURE_MANIFEST.tsv` generate their plots from simulation
outputs independently of this formatting step.
