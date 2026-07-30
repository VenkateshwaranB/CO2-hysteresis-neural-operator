"""Build the training arrays from the CMG-GEM output.

The chain is: SR3 -> per-realization property arrays -> 2-D-slice datasets.

  extract_from_sr3   uses the adopted SR3 reader (`sr3_reader.py`) to pull SG,
                     SW, porosity and permeability out of one .sr3 file and
                     write them as .npy (the same arrays the study already ships
                     under CMG_OUTPUTS/<case>_NPY/).
  build_case         reads those per-realization arrays, extracts the 2-D slices,
                     stacks the input channels and the targets, derives the
                     5-class hysteresis state, splits realizations into train and
                     test, and writes X_/Y_{train,test}.npy for one
                     (case, physics, orientation, scenario).

Input channels (fixed order): porosity, log-permeability, injector, kv/kh,
[layer], timestep, [rock type]. Targets: SG, SW, hysteresis class.
"""
import argparse
import glob
import os
import re

import numpy as np

from . import config

HYS_THRESHOLD = 1e-4


# --------------------------------------------------------------------------- #
# hysteresis state machine
# --------------------------------------------------------------------------- #
def identify_patterns(water_history, threshold=HYS_THRESHOLD):
    """5-class hysteresis label per cell and step (Doughty 2007).

    ``water_history`` is (T, n_cells). Vectorised across cells: 0 brine,
    1 primary drainage, 2 first imbibition, 3 second drainage, 4 second
    imbibition, from the sign of the water-saturation increment.
    """
    T, N = water_history.shape
    patt = np.zeros((T, N), np.int8)
    cur = np.zeros(N, np.int8)
    prev = water_history[0].copy()
    for t in range(T):
        wn = water_history[t]
        dw = wn - prev
        brine = wn > (1.0 - threshold)
        drain = (~brine) & (dw < -threshold)
        imb = (~brine) & (dw > threshold)
        cur = np.where(brine, 0, cur)
        cur = np.where(drain & (cur == 0), 1, cur)                 # brine -> PD
        cur = np.where(drain & ((cur == 2) | (cur == 4)), 3, cur)  # imb -> 2nd drain
        cur = np.where(imb & (cur == 1), 2, cur)                   # PD -> 1st imb
        cur = np.where(imb & (cur == 3), 4, cur)                   # 2nd drain -> 2nd imb
        patt[t] = cur
        prev = wn
    return patt


def classify_rock_types(phi, k):
    """Deterministic (phi, k) -> RT1..RT5, matching the deck generator."""
    rt = np.full(phi.shape, 5, np.int32)             # default RT5 shale
    for label, phi_min, k_min in reversed(config.ROCK_TYPE_BOUNDS):
        rt[(phi >= phi_min) & (k >= k_min)] = label
    return rt


# --------------------------------------------------------------------------- #
# SR3 -> per-realization property arrays
# --------------------------------------------------------------------------- #
def extract_from_sr3(sr3_path, out_dir, tag, props=("SG", "SW", "POROS", "PERMI", "PERMK")):
    """Read one SR3 and write each property as ``<PROP>_<tag>.npy`` (T, n_cells)."""
    from .sr3_reader import read_SR3, get_spatial_properties
    os.makedirs(out_dir, exist_ok=True)
    sr3 = read_SR3(sr3_path)
    _, sp = get_spatial_properties(sr3, list(props))
    written = {}
    for name in props:
        if name in sp:
            path = os.path.join(out_dir, f"{name}_{tag}.npy")
            np.save(path, np.asarray(sp[name], np.float32))
            written[name] = path
    return written


# --------------------------------------------------------------------------- #
# per-realization arrays -> 2-D-slice datasets
# --------------------------------------------------------------------------- #
def find_realizations(npy_dir):
    """Group property .npy files by realization key (recursively).

    The permeability channel prefers the horizontal PERMI; it falls back to
    PERMK for datasets that only ship the vertical field.
    """
    runs = {}
    for sg in glob.glob(os.path.join(npy_dir, "**", "SG_*.npy"), recursive=True):
        key = re.sub(r".*/SG_", "", sg)[:-4]
        d = os.path.dirname(sg)
        paths = {p: os.path.join(d, f"{p}_{key}.npy") for p in ("SG", "SW", "POROS")}
        permi, permk = os.path.join(d, f"PERMI_{key}.npy"), os.path.join(d, f"PERMK_{key}.npy")
        paths["PERM"] = permi if os.path.exists(permi) else permk
        if all(os.path.exists(v) for v in paths.values()):
            runs[key] = paths
    return dict(sorted(runs.items()))


def _static(arr):
    a = np.load(arr)
    return a[0] if a.ndim == 2 else a


def _slice_stack(case, orientation, sg, sw, phi, perm, hys, rt, inj, tnorm):
    """Return X (n_slices, C, H, W), Y (n_slices, 3, H, W) for one report step."""
    n_ch = config.CASES[case]["in_channels"]
    ii, jj = config.INJECTOR[case][orientation]
    Xs, Ys = [], []

    def one(shape, p, k, i_field, g, w, h, r):
        X = np.zeros((n_ch, *shape), np.float32)
        X[0] = p
        X[1] = np.log10(k + 1e-6)
        X[2] = i_field
        X[3] = config.KVKH_VALUE                       # kv/kh
        if n_ch == 5:
            X[4] = tnorm
        else:
            X[4] = 0.0                                  # layer index (set below)
            X[5] = tnorm
            if n_ch == 7:
                X[6] = r
        Y = np.stack([g, w, h.astype(np.float32)])
        return X, Y

    nx, ny, nz = config.CASES[case]["nx"], config.CASES[case]["ny"], config.CASES[case]["nz"]
    if orientation == "horizontal":
        n = nz
        for kk in range(n):
            i_field = np.zeros((nx, ny), np.float32)
            if kk == jj or n == 1:
                i_field[ii, :] = 1.0
            X, Y = one((nx, ny), phi[:, :, kk], perm[:, :, kk], i_field,
                       sg[:, :, kk], sw[:, :, kk], hys[:, :, kk],
                       None if rt is None else rt[:, :, kk])
            if n_ch >= 6:
                X[4] = kk / (n - 1) if n > 1 else 0.0
            Xs.append(X); Ys.append(Y)
    else:                                               # vertical (per j)
        n = ny
        for jslice in range(n):
            i_field = np.zeros((nx, nz), np.float32)
            i_field[ii, jj] = 1.0
            X, Y = one((nx, nz), phi[:, jslice, :], perm[:, jslice, :], i_field,
                       sg[:, jslice, :], sw[:, jslice, :], hys[:, jslice, :],
                       None if rt is None else rt[:, jslice, :])
            if n_ch >= 6:
                X[4] = jslice / (n - 1) if n > 1 else 0.0
            Xs.append(X); Ys.append(Y)
    return np.stack(Xs), np.stack(Ys)


def scenario_step_indices(scenario, n_steps):
    lo, hi = config.SCENARIOS[scenario]["start"], config.SCENARIOS[scenario]["end"]
    return [i for i, d in enumerate(config.ALL_TIMESTEPS) if lo <= d <= hi and i < n_steps]


def build_realization(case, orientation, scenario, paths):
    """All slices/steps for one realization -> (X, Y)."""
    nx, ny, nz = config.CASES[case]["nx"], config.CASES[case]["ny"], config.CASES[case]["nz"]
    sg_all = np.load(paths["SG"])                       # (T, n_cells)
    sw_all = np.load(paths["SW"])
    phi = _static(paths["POROS"]).reshape(nx, ny, nz)
    perm = _static(paths["PERM"]).reshape(nx, ny, nz)
    rt = classify_rock_types(phi, perm) if config.CASES[case]["n_rock_types"] > 1 else None
    hys_all = identify_patterns(sw_all).reshape(-1, nx, ny, nz)
    steps = scenario_step_indices(scenario, sg_all.shape[0])
    Xs, Ys = [], []
    for i in steps:
        tnorm = i / (len(config.ALL_TIMESTEPS) - 1)
        X, Y = _slice_stack(case, orientation,
                            sg_all[i].reshape(nx, ny, nz), sw_all[i].reshape(nx, ny, nz),
                            phi, perm, hys_all[i], rt,
                            config.INJECTOR[case][orientation], tnorm)
        Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


def build_case(npy_dir, out_dir, case, physics, orientation, scenario, test_frac=0.2, seed=0):
    """Build and write X_/Y_{train,test}.npy for one configuration."""
    runs = find_realizations(npy_dir)
    if not runs:
        raise FileNotFoundError(f"no SG_*.npy realizations under {npy_dir}")
    keys = list(runs)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    n_test = max(1, int(round(test_frac * len(keys))))
    test_keys = {keys[i] for i in order[:n_test]}

    split = {"train": [], "test": []}
    for key in keys:
        X, Y = build_realization(case, orientation, scenario, runs[key])
        split["test" if key in test_keys else "train"].append((X, Y))

    os.makedirs(out_dir, exist_ok=True)
    for name, items in split.items():
        X = np.concatenate([x for x, _ in items]).astype(np.float32)
        Y = np.concatenate([y for _, y in items]).astype(np.float32)
        np.save(os.path.join(out_dir, f"X_{name}.npy"), X)
        np.save(os.path.join(out_dir, f"Y_{name}.npy"), Y)
        print(f"  {name}: X {X.shape}  Y {Y.shape}")
    print(f"{len(keys)} realizations ({n_test} test) -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description="Build 2-D-slice datasets from CMG output")
    ap.add_argument("--npy", required=True, help="dir with per-realization SG_/SW_/POROS_/PERMK_ .npy")
    ap.add_argument("--out", required=True, help="output dir for X_/Y_{train,test}.npy")
    ap.add_argument("--case", required=True, choices=["F", "D", "M"])
    ap.add_argument("--physics", default="RP", choices=["RP", "RPC"])
    ap.add_argument("--orientation", default="vertical", choices=["vertical", "horizontal"])
    ap.add_argument("--scenario", default="both", choices=list(config.SCENARIOS))
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()
    build_case(args.npy, args.out, args.case, args.physics, args.orientation,
               args.scenario, args.test_frac)


if __name__ == "__main__":
    main()
