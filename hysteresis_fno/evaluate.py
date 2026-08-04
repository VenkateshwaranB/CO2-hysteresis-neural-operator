"""Evaluate a checkpoint on the held-out test set.

Reports R2, MAE and RMSE for gas and water saturation, and accuracy for the
5-class hysteresis state.
"""
import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import load_split
from .models import build_model


def _metrics(p, t):
    r2 = 1.0 - ((p - t) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-9)
    return dict(r2=round(float(r2), 4),
                mae=round(float(np.abs(p - t).mean()), 6),
                rmse=round(float(np.sqrt(((p - t) ** 2).mean())), 6))


def run(ckpt_path, data_root, scenario=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scenario = scenario or ckpt.get("scenario", "both")
    model = build_model(ckpt["arch"], ckpt["in_channels"], *ckpt["modes"], ckpt["width"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    # three-way split: the last element is the held-out test partition, which the
    # training loop never consulted for model selection
    *_, test_ds = load_split(data_root, ckpt["case"], ckpt["physics"],
                            ckpt["orientation"], scenario)
    loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)
    sg_p, sg_t, sw_p, sw_t, hy_p, hy_t = [], [], [], [], [], []
    with torch.no_grad():
        for X, Y in loader:
            sat, hys = model(X.to(device))
            sg_p.append(sat[:, 0].cpu().numpy()); sg_t.append(Y[:, 0].numpy())
            sw_p.append(sat[:, 1].cpu().numpy()); sw_t.append(Y[:, 1].numpy())
            hy_p.append(hys.argmax(1).cpu().numpy()); hy_t.append(Y[:, 2].numpy())
    sg = _metrics(np.concatenate(sg_p).ravel(), np.concatenate(sg_t).ravel())
    sw = _metrics(np.concatenate(sw_p).ravel(), np.concatenate(sw_t).ravel())
    hys_acc = float((np.concatenate(hy_p).ravel()
                     == np.concatenate(hy_t).ravel().astype(int)).mean())

    rows = [dict(field="SG", **sg), dict(field="SW", **sw),
            dict(field="hysteresis", r2=round(hys_acc, 4), mae="", rmse="")]
    for r in rows:
        print(r)
    out = ckpt_path.replace("best.pt", "eval.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["field", "r2", "mae", "rmse"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--scenario", default=None, choices=list(config.SCENARIOS),
                    help="defaults to the scenario the checkpoint was trained on")
    args = ap.parse_args()
    run(args.ckpt, args.data, args.scenario)


if __name__ == "__main__":
    main()
