"""Hysteresis-aware Fourier neural operator surrogate for CO2 storage.

Predicts gas saturation, water saturation, and a 5-class hysteresis state on
2-D slices, across three cases (F/D/M) and three temporal scenarios.
"""
from . import config, dataset, losses, models

# build_dataset and sr3_reader are data-prep tools, imported on demand
# (run via `python -m hysteresis_fno.build_dataset`).
__all__ = ["config", "dataset", "losses", "models"]
__version__ = "1.0.0"
