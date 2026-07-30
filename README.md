# Fourier Neural Operator Surrogates for Hysteretic Multiphase Flow in Heterogeneous Geological CO2 Storage Reservoirs

## co2-hysteresis-neural-operator

## Overview

This repository contains the code used to generate synthetic heterogeneous reservoir cases, convert CMG-GEM simulation outputs into machine-learning datasets, train Fourier Neural Operator (FNO) surrogate models, and evaluate their performance for CO2–brine flow with hysteresis.

The workflow supports three geological cases used in the manuscript:

- **Case F**: fine-scale 2D homogeneous model.
- **Case D**: heterogeneous porosity–permeability model with a single trapping law.
- **Case M**: multi-lithofacies model with five rock types and lithofacies-dependent trapping laws.

The surrogate models jointly predict:

- gas saturation,
- water saturation,
- five-class hysteresis state.

## Repository structure

```text
hysteresis_fno/
  __init__.py
  config.py            # case definitions, timesteps, rock-type bounds, geometry
  generate_decks.py    # writes CMG-GEM input decks from templates
  sr3_reader.py        # reads CMG SR3 outputs
  build_dataset.py     # converts SR3 / NPY outputs into 2D slice datasets
  dataset.py           # PyTorch dataset utilities
  models.py            # FNO, AFNO, and U-FNO implementations
  losses.py            # training losses
  physics.py           # physics-aware helpers
  train.py             # model training entry point
  evaluate.py          # evaluation and metrics

base_3d.dat            # CMG template for 3D cases
base_fine.dat          # CMG template for fine-scale case
README.md
LICENSE
```

## Requirements

Recommended: Python 3.10 or newer.

Install dependencies with:

```bash
pip install -r requirements.txt
```

If a pinned environment file is not yet provided, install at least the core scientific stack required by the repository, such as:

```bash
pip install numpy scipy pandas matplotlib torch
```

## External dependency

Full end-to-end reproduction requires **CMG-GEM**, which is proprietary commercial software. This repository includes the Python utilities for preparing simulation decks and post-processing simulator outputs, but CMG-GEM itself must be installed separately.

## End-to-end workflow

### 1. Generate CMG-GEM decks

Use the deck-generation utilities to create simulator input files for the target case and physics setting.

Example:

```bash
python -m hysteresis_fno.generate_decks --case D --physics RP --out decks/D_RP
python -m hysteresis_fno.generate_decks --case M --physics RPC --out decks/M_RPC
```

### 2. Run CMG-GEM externally

Run the generated `.dat` decks in CMG-GEM to produce `.sr3` output files.

### 3. Extract simulator outputs to NumPy arrays

`build_dataset.py` provides an SR3 extraction helper:

```python
from hysteresis_fno.build_dataset import extract_from_sr3

extract_from_sr3(
    "path/to/run.sr3",
    "CMG_OUTPUTS/D_RP_NPY",
    tag="realization_001"
)
```

This writes arrays such as:

- `SG_<tag>.npy`
- `SW_<tag>.npy`
- `POROS_<tag>.npy`
- `PERMI_<tag>.npy`
- `PERMK_<tag>.npy` (optional fallback)

## 4. Build 2D slice datasets

Create train/test arrays from the extracted simulator outputs:

```bash
python -m hysteresis_fno.build_dataset \
  --npy CMG_OUTPUTS/D_RP_NPY \
  --out datasets/D_RP_vertical \
  --case D \
  --physics RP \
  --orientation vertical \
  --scenario both \
  --test-frac 0.2
```

Outputs:

- `X_train.npy`, `Y_train.npy`
- `X_test.npy`, `Y_test.npy`

### Input channels

Channels are stacked in fixed order:

1. porosity,
2. log-permeability,
3. injector indicator,
4. vertical anisotropy ratio,
5. layer index (Cases D and M only),
6. normalized timestep,
7. rock type (Case M only).

### Targets

Targets are stacked as:

1. gas saturation,
2. water saturation,
3. hysteresis class.

## 5. Train a model

Example:

```bash
python -m hysteresis_fno.train \
  --data datasets/D_RP_vertical \
  --model fno \
  --epochs 100 \
  --batch-size 16 \
  --seed 0 \
  --out runs/D_RP_vertical_fno
```

Supported architectures:

- `fno`
- `afno`
- `ufno`

## 6. Evaluate a trained model

Example:

```bash
python -m hysteresis_fno.evaluate \
  --data datasets/D_RP_vertical \
  --checkpoint runs/D_RP_vertical_fno/best.pt \
  --out eval/D_RP_vertical_fno
```

## Hysteresis labeling

The five-class hysteresis state is derived from water-saturation history using the threshold-based logic implemented in `identify_patterns` in `build_dataset.py`.

Classes:

- 0: brine,
- 1: primary drainage,
- 2: first imbibition,
- 3: second drainage,
- 4: second imbibition.

The default hysteresis threshold is `1e-4`.

## Reproducibility notes

- Train/test splits are generated at the realization level.
- The default dataset split uses a seeded NumPy random generator with `seed=0`.
- Rock type is assigned deterministically from porosity and permeability through `config.ROCK_TYPE_BOUNDS`.
- The `--physics` argument should match the directory contents and simulator outputs used to build the dataset.
- If RP and RPC datasets are stored separately, keep them in distinct input directories and use consistent naming.

## Data and outputs

This repository provides code for:

- synthetic deck generation,
- SR3 extraction,
- dataset creation,
- model training,
- evaluation.

Depending on repository size and licensing constraints, users may need separate access to:

- CMG-GEM software,
- raw `.sr3` outputs,
- large derived `.npy` datasets,
- trained checkpoints used in the manuscript.

## Reproducibility statement

This repository accompanies the manuscript and is intended to support reproducibility of the surrogate-modeling workflow. The code includes the main preprocessing, dataset-building, training, and evaluation scripts used in the study.

## Citation

If this repository is used, please cite the associated manuscript on hysteresis-aware Fourier Neural Operator surrogates for geological CO2 storage.
