"""Neural operator surrogates of hysteretic CO2-brine flow.

property_fields.py  porosity, permeability and rock type from the random seeds
extract.py          CMG-GEM output to arrays
build_dataset.py    arrays to training slices
models.py           FNO, U-FNO, AFNO and the U-Net control
train.py            training
evaluate.py         scores by period, and grid transfer
"""
