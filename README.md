# Fourier Neural Operator Surrogates for Hysteretic Multiphase Flow in Heterogeneous Geological CO2 Storage Reservoirs

Simulation decks and code of the manuscript under review at the International Journal of Greenhouse
Gas Control.

The surrogates predict three fields from two-dimensional slices of CMG-GEM simulations: gas
saturation, trapped-gas saturation and a five-class hysteresis state. Three neural operators
(FNO, U-FNO, AFNO) are compared with a convolutional U-Net.

> This version replaces the code of the first submission (July and August 2026). The simulations
> were corrected and run again, and all models were trained again. Please do not use the earlier
> version; it remains only in the commit history.

## Contents

```text
decks/                 640 CMG-GEM input decks (.dat)
  CASE_F/  F_RP  F_RPC     50 decks each
  CASE_D/  D_RP  D_RPC     90 decks each
  CASE_M/  M_RP  M_RPC     90 decks each
  CASE_T/  T_RP  T_RPC     90 decks each
hysteresis_fno/
  config.py            cases, grids, input channels, report steps, training settings
  property_fields.py   porosity, permeability and rock type from their random seeds
  extract.py           CMG-GEM output (.sr3) to arrays
  build_dataset.py     arrays to training, validation and test slices
  models.py            FNO, U-FNO, AFNO and U-Net
  train.py             training
  evaluate.py          scores by period, and grid transfer
  sr3_reader.py        general reader for .sr3 files, by N. Andrianov (see License)
requirements.txt
LICENSE
```

## Cases

| case | grid | rock types | trapping laws | realizations |
|---|---|---:|---:|---:|
| F, fine vertical section | 50 x 1 x 200 | 1 | 1 | 50 |
| D, field scale | 25 x 25 x 5 | 1 | 1 | 90 |
| M, field scale, geology of Case D | 25 x 25 x 5 | 5 | 5 | 90 |
| T, Case M on a finer lateral grid | 44 x 44 x 5 | 5 | 5 | 90 |

Each case is run under two physics settings. `RP` has relative permeability hysteresis and no
capillary pressure. `RPC` adds capillary pressure with separate drainage and imbibition branches.
CO2 is injected for 25 years, followed by 125 years without injection. The results are written at
161 report steps.

A deck name such as `M_RPC_R012_P10.dat` gives the case, the physics setting, the realization and
the porosity scenario (P10, P50 or P90).

**Deck comments.** The first six comment lines describe the deck. In Cases D, M and T, the comment
block below them (mean porosity, grain size, seed, rock-type counts) was copied from realization
000 and does not describe the deck. The simulator ignores it. The property arrays in the deck are
the ones that were simulated, and `property_fields.py` draws them again.

## Installation

Python 3.10 or newer:

```bash
git clone https://github.com/VenkateshwaranB/CO2-hysteresis-neural-operator.git
cd CO2-hysteresis-neural-operator
pip install -r requirements.txt
```

The simulations need CMG-GEM, which is commercial software. Run all commands below from the
repository folder.

## Workflow

**1. Property fields (optional).** Compare the decks with fields drawn from the random seeds:

```bash
python -m hysteresis_fno.property_fields --check decks/CASE_M/M_RP
```

**2. Simulation.** Run the decks with CMG-GEM and keep each `.sr3` file beside its deck.

**3. Extraction.**

```bash
python -m hysteresis_fno.extract --root decks/CASE_M --out cubes
```

Steps 2 and 3 can be skipped with the extracted arrays of the data deposit (see Data). In step 4,
`--root` is then `02_cubes/FIELD_D_M_T` for Cases D, M and T and `02_cubes/CASE_F` for Case F.

**4. Training slices.** Horizontal slices for the field cases and vertical slices for Case F:

```bash
python -m hysteresis_fno.build_dataset --families M_RP --channels 6 7 --root cubes --out tensors
python -m hysteresis_fno.build_dataset --families F_RP --channels 5 --orientation vertical --root cubes --out tensors
```

The split is by realization: 66 for training, 12 for validation and 12 for testing in the field
cases. Case F has 36, 7 and 7 under `RP`. Under `RPC` two of its 50 runs did not converge and are
left out. A training set takes about 1 to 4 GB.

| channels | input |
|---:|---|
| 5 | porosity, log permeability, injector, kv/kh, time step (Case F) |
| 6 | the same with the layer index (Cases D, M and T) |
| 7 | the same with the rock type (Cases M and T) |

**5. Training.** The defaults are the settings of Table 3:

```bash
python -m hysteresis_fno.train --tag M_RP_7ch_hor --arch ufno --seeds 0 1 2 3 4 --root tensors --out runs
python -m hysteresis_fno.train --tag M_RP_7ch_hor --arch unet --seeds 0 1 2 --root tensors --out runs
```

`--arch` is `fno`, `ufno`, `afno` or `unet`. `fnoloc` is the FNO with 3 x 3 residual convolutions of
Table S10e.

**6. Evaluation.** Scores of the test set during injection, after shut-in and over both periods:

```bash
python -m hysteresis_fno.evaluate --checkpoint runs/M_RP_7ch_hor_ufno_b12_r2_norm1_s0.pth --root tensors
```

The R2 values are computed inside the plume, where the simulated gas saturation exceeds 0.001. The
accuracy of the hysteresis class is printed beside the accuracy of always predicting the most common
class.

**Grid transfer (Table 4).** The models use vertical slices, class weights and 25 epochs, with 12 or 8
Fourier modes (`--modes 8`). A model of Case M is then applied to the grid of Case T, on the training
geology that both cases share:

```bash
python -m hysteresis_fno.build_dataset --families M_RP T_RP --channels 6 7 --orientation vertical --root cubes --out tensors
python -m hysteresis_fno.train --tag M_RP_6ch_ver --arch ufno --seeds 0 1 2 --epochs 25 --class-weight --root tensors --out runs
python -m hysteresis_fno.evaluate --checkpoint runs/M_RP_6ch_ver_ufno_b12_r2_norm1_s0_cw.pth --root tensors --tag T_RP_6ch_ver --partition train
```

## Hysteresis classes

`identify_patterns` in `build_dataset.py` derives the class of each cell from its water-saturation
history. A change of more than 0.0001 counts as a reversal.

| 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| brine | primary drainage | first imbibition | second drainage | second imbibition |

## Data

The extracted arrays of all realizations at the 161 report steps, the trained models and their run
records will be deposited with Zenodo on acceptance of the manuscript. The DOI will be added here.

The arrays of the deposit also hold a field named `hys`, written with a threshold of 0.001. It is not the
class used in the paper, and this code does not read it.

## Citation

Venkateshwaran, B., Haque, A.E., Siddiqui, N.A., Ramachandran, H., Ramkumar, M., Olutoki, J.O.,
Yogi, I.B.S., Adeniyi, B. Fourier Neural Operator Surrogates for Hysteretic Multiphase Flow in
Heterogeneous Geological CO2 Storage Reservoirs. International Journal of Greenhouse Gas Control,
under review.

## License

MIT, see `LICENSE`. The file `sr3_reader.py` is based on
[sr3_reader](https://github.com/nikolai-andrianov/sr3_reader), Copyright (c) 2023 Nikolai Andrianov,
MIT License.
