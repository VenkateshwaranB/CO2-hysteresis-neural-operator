"""Scores of a trained model by period, and grid transfer.

    python -m hysteresis_fno.evaluate --checkpoint runs/M_RP_7ch_hor_ufno_b12_r2_norm1_s0.pth --root tensors

prints the scores of the test set during injection, after shut-in and over both periods.
The row "both" is the score of Table 3.

Grid transfer (Tables 4 and S9) applies a model to the data of another grid. The geology is the
training geology of both cases, so that only the grid changes:

    python -m hysteresis_fno.evaluate --checkpoint runs/M_RP_6ch_ver_ufno_b12_r2_norm1_s0.pth \\
           --root tensors --tag T_RP_6ch_ver --partition train

The .json written by train.py must lie beside the checkpoint. The normalization is always that of
the data the model was trained on.
"""
import argparse
import json
import os

import numpy as np
import torch

from .config import INJ_END_STEP, NT, WITHHELD_STEPS
from .models import build
from .train import predict, scores


def load_model(checkpoint, dev="cpu"):
    with open(checkpoint[:-4] + ".json") as fh:
        rec = json.load(fh)
    net = build(rec["arch"], *rec["modes"], rec["width"], rec["in_channels"])
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.to(dev).eval(), rec


def report_steps(partition, n):
    """Report step of each of the n slices of a partition."""
    steps = {"test": range(NT), "test_time": WITHHELD_STEPS}.get(
        partition, [t for t in range(NT) if t not in set(WITHHELD_STEPS)])
    return np.resize(np.array(list(steps)), n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True, help="folder written by build_dataset.py")
    ap.add_argument("--tag", help="data to score; default: the data set of the model")
    ap.add_argument("--partition", default="test", choices=["test", "test_time", "train", "val"])
    ap.add_argument("--out", help="write the scores to this .json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, rec = load_model(a.checkpoint, dev)
    tag = a.tag or rec["tag"]
    z = np.load(os.path.join(a.root, rec["tag"] + "_norm.npz"))
    X, Y = (np.load(os.path.join(a.root, "%s_%s_%s.npy" % (tag, a.partition, k))) for k in "XY")
    sat, cls = predict(net, X, dev, z["mean"], z["std"])
    step = report_steps(a.partition, len(X))

    print("%s on %s, %s partition" % (os.path.basename(a.checkpoint), tag, a.partition))
    print("%-15s %9s %9s %9s %11s %9s %9s" % ("period", "gas R2", "RMSE", "MAE", "trapped R2", "accuracy", "majority"))
    out = {}
    for name, sel in (("injection", step <= INJ_END_STEP), ("post-injection", step > INJ_END_STEP),
                      ("both", step >= 0)):
        s = out[name] = scores(sat[sel], cls[sel], Y[sel])
        print("%-15s %9.4f %9.4f %9.4f %11.4f %9.4f %9.4f" % (
            name, s["r2_SG_plume"], s["rmse_SG_plume"], s["mae_SG"], s["r2_SGDTHY_plume"], s["accuracy"],
            s["majority_baseline_acc"]))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(checkpoint=os.path.basename(a.checkpoint), tag=tag, partition=a.partition, scores=out),
                      fh, indent=1)


if __name__ == "__main__":
    main()
