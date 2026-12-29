"""Training slices from the extracted arrays.

    python -m hysteresis_fno.build_dataset --families M_RP --channels 6 7 --root cubes --out tensors
    python -m hysteresis_fno.build_dataset --families F_RP --channels 5 --orientation vertical --root cubes --out tensors

Every slice of a realization lands in one partition, so the test set is geology that no model
has seen. The split is stratified by scenario (P10, P50, P90). The withheld report steps of the
training and validation realizations go to a fourth partition, test_time.

X is (slices, channels, H, W), not normalized. Y is (slices, 3, H, W): gas saturation,
trapped-gas saturation and hysteresis class. Slices are ordered by realization, then position,
then report step.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from .config import (CHANNELS, FAMILIES, HYS_THRESHOLD, NT, SPLIT_SEED, TARGETS, TEST_FRAC,
                     VAL_FRAC, WITHHELD_STEPS)


def identify_patterns(sw):
    """Hysteresis class of every cell and report step from the water-saturation history (T, N).

    0 brine, 1 primary drainage, 2 first imbibition, 3 second drainage, 4 second imbibition.
    """
    T, N = sw.shape
    out = np.zeros((T, N), np.int8)
    cur = np.zeros(N, np.int8)
    prev = sw[0].copy()
    for t in range(T):
        dw = sw[t] - prev
        brine = sw[t] > (1.0 - HYS_THRESHOLD)
        drain = (~brine) & (dw < -HYS_THRESHOLD)
        imb = (~brine) & (dw > HYS_THRESHOLD)
        cur = np.where(brine, 0, cur)
        cur = np.where(drain & (cur == 0), 1, cur)
        cur = np.where(drain & ((cur == 2) | (cur == 4)), 3, cur)
        cur = np.where(imb & (cur == 1), 2, cur)
        cur = np.where(imb & (cur == 3), 4, cur)
        out[t] = cur
        prev = sw[t]
    return out


def realization_slices(d, channels, orientation="horizontal", steps=None):
    """(X, Y) of one realization. Horizontal slices are layers, vertical slices are i-k sections."""
    nx, ny, nz = d["phi"].shape
    sg, sgd, nt = d["sg"], d["sgdthy"], d["sg"].shape[-1]
    phi = d["phi"].astype(np.float32)
    logk = np.log10(np.maximum(d["perm"], 1e-6)).astype(np.float32)
    kvkh = (d["permk"] / np.maximum(d["perm"], 1e-9)).astype(np.float32)
    rt = d["rtype"].astype(np.float32) if "rtype" in d else np.zeros_like(phi)
    hys = identify_patterns(d["sw"].reshape(-1, nt).T).reshape(nt, nx, ny, nz)

    horizontal = orientation == "horizontal"
    H, W, count = (nx, ny, nz) if horizontal else (nx, nz, ny)
    injector = np.zeros((H, W), np.float32)
    if horizontal:
        injector[nx // 2, ny // 2] = 1.0
    else:
        injector[nx // 2, :] = 1.0

    Xs, Ys = [], []
    for s in range(count):
        cut = (slice(None), slice(None), s) if horizontal else (slice(None), s, slice(None))
        for t in (range(nt) if steps is None else steps):
            X = np.empty((channels, H, W), np.float32)
            X[0], X[1], X[2], X[3] = phi[cut], logk[cut], injector, kvkh[cut]
            if channels > 5:
                X[4] = s / max(count - 1, 1)
            X[4 if channels == 5 else 5] = t / (nt - 1)
            if channels == 7:
                X[6] = rt[cut]
            Xs.append(X)
            Ys.append(np.stack([sg[..., t][cut], sgd[..., t][cut], hys[t][cut].astype(np.float32)]))
    return np.stack(Xs), np.stack(Ys)


def split(names, seed=SPLIT_SEED):
    """{index: partition}, stratified by the scenario at the end of the name."""
    rng = np.random.default_rng(seed)
    scenario = [re.search(r"_(P\d+)$", n).group(1) for n in names]
    part = {}
    for sc in sorted(set(scenario)):
        idx = [i for i, x in enumerate(scenario) if x == sc]
        idx = [idx[j] for j in rng.permutation(len(idx))]
        n_test = max(1, int(round(TEST_FRAC * len(idx))))
        n_val = max(1, int(round(VAL_FRAC * (len(idx) - n_test))))
        for r, i in enumerate(idx):
            part[i] = "test" if r < n_test else "val" if r < n_test + n_val else "train"
    return part


def complete_realizations(root, fam):
    """Files with all report steps; a run that stopped early is left out."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, fam, "*.npz"))):
        with np.load(f) as z:
            if z["sg"].shape[-1] == NT:
                out.append(f)
    if not out:
        raise SystemExit("no complete realizations of %s under %s" % (fam, root))
    return out


def build(fam, channels, root, out, orientation="horizontal"):
    files = complete_realizations(root, fam)
    names = [os.path.basename(f)[:-4] for f in files]
    part = split(names)
    kept = [t for t in range(NT) if t not in set(WITHHELD_STEPS)]
    buf = {"train": [], "val": [], "test": [], "test_time": []}
    for i, f in enumerate(files):
        with np.load(f) as z:
            d = {k: z[k] for k in z.files if k not in ("hys", "days")}
        if part[i] == "test":
            buf["test"].append(realization_slices(d, channels, orientation))
        else:
            buf[part[i]].append(realization_slices(d, channels, orientation, kept))
            buf["test_time"].append(realization_slices(d, channels, orientation, WITHHELD_STEPS))

    os.makedirs(out, exist_ok=True)
    tag = "%s_%dch_%s" % (fam, channels, orientation[:3])
    counts = {}
    for p in buf:
        X = np.concatenate([x for x, _ in buf[p]])
        Y = np.concatenate([y for _, y in buf[p]])
        buf[p] = None
        if p == "train":                            # normalization comes from the training set only
            mean = X.mean(axis=(0, 2, 3), dtype=np.float64)
            std = X.std(axis=(0, 2, 3), dtype=np.float64)
            std[std < 1e-8] = 1.0
            np.savez(os.path.join(out, tag + "_norm.npz"), mean=mean.astype(np.float32),
                     std=std.astype(np.float32), channels=np.array(CHANNELS[channels]))
        np.save(os.path.join(out, "%s_%s_X.npy" % (tag, p)), X)
        np.save(os.path.join(out, "%s_%s_Y.npy" % (tag, p)), Y)
        counts[p] = len(X)
        print("  %-9s X %s  Y %s" % (p, X.shape, Y.shape), flush=True)
    meta = dict(family=fam, channels=channels, orientation=orientation, channel_names=CHANNELS[channels],
                targets=TARGETS, withheld_steps=WITHHELD_STEPS, counts=counts,
                split={p: [names[i] for i in part if part[i] == p] for p in ("train", "val", "test")})
    with open(os.path.join(out, tag + "_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", required=True, choices=list(FAMILIES))
    ap.add_argument("--channels", type=int, nargs="+", default=[6], choices=list(CHANNELS))
    ap.add_argument("--orientation", default="horizontal", choices=["horizontal", "vertical"])
    ap.add_argument("--root", required=True, help="folder written by extract.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for fam in a.families:
        for ch in a.channels:
            print("%s, %d channels, %s slices" % (fam, ch, a.orientation), flush=True)
            build(fam, ch, a.root, a.out, a.orientation)


if __name__ == "__main__":
    main()
