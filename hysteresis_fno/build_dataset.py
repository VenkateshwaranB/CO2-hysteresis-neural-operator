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


def scenario_step_indices(scenario, n_steps, hold_out=None):
    """Report-step indices inside a scenario window.

    `hold_out` selects the temporal partition:
      None      every step in the window (no temporal holdout);
      "train"   the window minus config.TEST_TIMESTEPS[scenario];
      "test"    only config.TEST_TIMESTEPS[scenario].

    Passing None reproduces the original behaviour. A claim that a model was
    evaluated on unseen report steps requires "train"/"test" to have been used;
    with None, every step is seen during training and no such claim is supported.
    """
    lo, hi = config.SCENARIOS[scenario]["start"], config.SCENARIOS[scenario]["end"]
    idx = [i for i, d in enumerate(config.ALL_TIMESTEPS)
           if lo <= d <= hi and i < n_steps]
    if hold_out is None:
        return idx
    held = {config.ALL_TIMESTEPS.index(t) for t in config.TEST_TIMESTEPS[scenario]}
    if hold_out == "train":
        return [i for i in idx if i not in held]
    if hold_out == "test":
        return [i for i in idx if i in held]
    raise ValueError(f"hold_out must be None, 'train' or 'test'; got {hold_out!r}")


def build_realization(case, orientation, scenario, paths, hold_out=None):
    """All slices/steps for one realization -> (X, Y)."""
    nx, ny, nz = config.CASES[case]["nx"], config.CASES[case]["ny"], config.CASES[case]["nz"]
    sg_all = np.load(paths["SG"])                       # (T, n_cells)
    sw_all = np.load(paths["SW"])
    phi = _static(paths["POROS"]).reshape(nx, ny, nz)
    perm = _static(paths["PERM"]).reshape(nx, ny, nz)
    rt = classify_rock_types(phi, perm) if config.CASES[case]["n_rock_types"] > 1 else None
    hys_all = identify_patterns(sw_all).reshape(-1, nx, ny, nz)
    steps = scenario_step_indices(scenario, sg_all.shape[0], hold_out)
    Xs, Ys = [], []
    for i in steps:
        tnorm = i / (len(config.ALL_TIMESTEPS) - 1)
        X, Y = _slice_stack(case, orientation,
                            sg_all[i].reshape(nx, ny, nz), sw_all[i].reshape(nx, ny, nz),
                            phi, perm, hys_all[i], rt,
                            config.INJECTOR[case][orientation], tnorm)
        Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


def channel_stats(X):
    """Per-channel mean/std over a training array (N, C, H, W).

    Input channels arrive on wildly different scales: porosity is O(0.1),
    log10-permeability is O(1), and the rock-type index is an integer 1-5, so the
    categorical channel enters a linear lifting layer with 20-50x the amplitude of
    the porosity channel. Standardising removes that confound, so a comparison
    between a 6-channel and a 7-channel model measures the information the extra
    channel carries rather than its amplitude.
    """
    mean = X.mean(axis=(0, 2, 3), dtype=np.float64)
    std = X.std(axis=(0, 2, 3), dtype=np.float64)
    std[std < 1e-8] = 1.0            # constant channels (e.g. kv/kh) pass through
    return mean.astype(np.float32), std.astype(np.float32)


def build_case(npy_dir, out_dir, case, physics, orientation, scenario,
               test_frac=None, val_frac=None, seed=None, hold_out=None):
    """Build and write X_/Y_{train,val,test}.npy for one configuration.

    The split is three-way and by realization. A validation partition is required
    so the training checkpoint can be selected without consulting the test
    partition; selecting on test and reporting on test is leakage.
    """
    test_frac = config.TEST_FRAC if test_frac is None else test_frac
    val_frac = config.VAL_FRAC if val_frac is None else val_frac
    seed = config.SEED if seed is None else seed

    runs = find_realizations(npy_dir)
    if not runs:
        raise FileNotFoundError(f"no SG_*.npy realizations under {npy_dir}")
    keys = sorted(runs)                      # sorted: the split is reproducible
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    n_test = max(1, int(round(test_frac * len(keys))))
    n_val = max(1, int(round(val_frac * (len(keys) - n_test))))
    test_keys = {keys[i] for i in order[:n_test]}
    val_keys = {keys[i] for i in order[n_test:n_test + n_val]}

    split = {"train": [], "val": [], "test": []}
    for key in keys:
        name = "test" if key in test_keys else ("val" if key in val_keys else "train")
        # temporal holdout: training realizations also drop the held-out
        # report steps, so 'unseen report step' means what it says.
        ho = None if hold_out is None else ("test" if name == "test" else "train")
        X, Y = build_realization(case, orientation, scenario, runs[key], ho)
        split[name].append((X, Y))

    os.makedirs(out_dir, exist_ok=True)
    arrays = {}
    for name, items in split.items():
        arrays[name] = (
            np.concatenate([x for x, _ in items]).astype(np.float32),
            np.concatenate([y for _, y in items]).astype(np.float32))

    # normalisation is fit on TRAIN only and applied to all three partitions
    mean, std = channel_stats(arrays["train"][0])
    np.savez(os.path.join(out_dir, "norm_stats.npz"), mean=mean, std=std,
             channels=np.array(config.CHANNELS[config.CASES[case]["in_channels"]]))
    for name, (X, Y) in arrays.items():
        Xn = (X - mean[None, :, None, None]) / std[None, :, None, None]
        np.save(os.path.join(out_dir, f"X_{name}.npy"), Xn.astype(np.float32))
        np.save(os.path.join(out_dir, f"Y_{name}.npy"), Y)
        print(f"  {name}: X {Xn.shape}  Y {Y.shape}")
    n_tr = len(keys) - n_test - n_val
    print(f"{len(keys)} realizations -> train {n_tr} / val {n_val} / test {n_test}"
          f"  ->  {out_dir}")
    print("  channel mean:", np.round(mean, 4))
    print("  channel std :", np.round(std, 4))
    return out_dir


def main():
    ap = argparse.ArgumentParser(description="Build 2-D-slice datasets from CMG output")
    ap.add_argument("--npy", required=True, help="dir with per-realization SG_/SW_/POROS_/PERMK_ .npy")
    ap.add_argument("--out", required=True, help="output dir for X_/Y_{train,test}.npy")
    ap.add_argument("--case", required=True, choices=["F", "D", "M"])
    ap.add_argument("--physics", default="RP", choices=["RP", "RPC"])
    ap.add_argument("--orientation", default="vertical", choices=["vertical", "horizontal"])
    ap.add_argument("--scenario", default="both", choices=list(config.SCENARIOS))
    ap.add_argument("--test-frac", type=float, default=config.TEST_FRAC)
    ap.add_argument("--val-frac", type=float, default=config.VAL_FRAC)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--hold-out-timesteps", action="store_true",
                    help="also hold out config.TEST_TIMESTEPS from training, "
                         "so temporal-generalisation claims are supported")
    args = ap.parse_args()
    build_case(args.npy, args.out, args.case, args.physics, args.orientation,
               args.scenario, args.test_frac, args.val_frac, args.seed,
               hold_out="split" if args.hold_out_timesteps else None)


if __name__ == "__main__":
    main()
