"""Training. The defaults are the settings of Table 3.

    python -m hysteresis_fno.train --tag M_RP_7ch_hor --arch ufno --seeds 0 1 2 3 4 --root tensors --out runs

The loss is the mean squared error of the two saturations, with a larger weight in the plume,
plus the cross-entropy of the hysteresis class. The checkpoint with the best plume-restricted R2
of gas saturation on the validation set is kept and then scored on the test set. Each run writes
its weights (.pth) and a record of settings and scores (.json).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .models import NETWORKS, build


def load(root, tag):
    z = np.load(os.path.join(root, tag + "_norm.npz"))
    data = {p: tuple(np.load(os.path.join(root, "%s_%s_%s.npy" % (tag, p, a))) for a in "XY")
            for p in ("train", "val", "test")}
    return data, z["mean"], z["std"]


def batches(X, Y, size, dev, mean, std, rng=None):
    order = np.arange(len(X)) if rng is None else rng.permutation(len(X))
    m = torch.from_numpy(mean[None, :, None, None]).to(dev)
    s = torch.from_numpy(std[None, :, None, None]).to(dev)
    for i in range(0, len(X), size):
        j = np.sort(order[i:i + size])
        x = (torch.from_numpy(X[j]).to(dev) - m) / s
        y = torch.from_numpy(Y[j]).to(dev)
        yield x, y[:, :2], y[:, 2].long()


def r2(p, t, mask=None):
    if mask is not None:
        p, t = p[mask], t[mask]
    ss = float(((t - t.mean()) ** 2).sum()) if t.size else 0.0
    return 1.0 - float(((t - p) ** 2).sum()) / ss if ss > 0 else float("nan")


def scores(sat, cls, Y):
    """Scores of predicted saturations (n, 2, H, W) and classes (n, H, W) against Y (n, 3, H, W)."""
    true = Y[:, 2].astype(np.int8)
    plume = Y[:, 0] > C.PLUME
    out = {}
    for i, name in enumerate(C.TARGETS[:2]):
        p, t = sat[:, i], Y[:, i]
        out["r2_%s_plume" % name] = r2(p, t, plume)
        out["r2_%s_whole" % name] = r2(p, t)
        out["rmse_%s_plume" % name] = float(np.sqrt(((p - t)[plume] ** 2).mean())) if plume.any() else float("nan")
        out["mae_%s" % name] = float(np.abs(p - t).mean())
    out["accuracy"] = float((cls == true).mean())
    out["majority_baseline_acc"] = float(np.bincount(true.ravel()).max() / true.size)
    out["f1_per_class"] = []
    for k in range(len(C.CLASSES)):
        tp, n = float(((cls == k) & (true == k)).sum()), float((cls == k).sum() + (true == k).sum())
        out["f1_per_class"].append(2 * tp / n if (true == k).any() else float("nan"))
    return out


@torch.no_grad()
def predict(net, X, dev, mean, std, size=256):
    net.eval()
    sat, cls = [], []
    for x, _, _ in batches(X, np.zeros((len(X), 3, 1, 1), np.float32), size, dev, mean, std):
        s, h = net(x)
        sat.append(s.cpu().numpy())
        cls.append(h.argmax(1).cpu().numpy().astype(np.int8))
    return np.concatenate(sat), np.concatenate(cls)


def run(tag, arch, seed, root, out, epochs=C.EPOCHS, batch=C.BATCH, width=None, modes=C.MODES,
        beta=C.PLUME_BETA, class_weight=False, dev="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    data, mean, std = load(root, tag)
    _, channels, H, W = data["train"][0].shape
    m1, m2 = max(min(modes, H // 2), 1), max(min(modes, W // 2), 1)     # Nyquist limit of each axis
    width = width or C.WIDTH[arch]
    net = build(arch, m1, m2, width, channels).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=C.LR)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=max(3, C.PATIENCE // 3), factor=0.5)
    weight = None
    if class_weight:                                # inverse frequency, at most 6
        n = np.bincount(data["train"][1][:, 2].astype(np.int64).ravel(), minlength=5).astype(np.float64)
        w = np.where(n > 0, n.sum() / np.maximum(n, 1), 1.0)
        weight = torch.tensor(np.clip(w / w.min(), 1.0, 6.0), dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss(weight=weight)

    def loss_of(x, y, c):
        sat, logits = net(x)
        w = 1.0 + beta * (y[:, 0:1] > C.PLUME).float()
        return (w * (sat - y) ** 2).mean() + ce(logits, c)

    best, state, bad, t0 = -1e9, None, 0, time.time()
    for ep in range(epochs):
        net.train()
        for x, y, c in batches(*data["train"], batch, dev, mean, std, rng):
            opt.zero_grad()
            loss_of(x, y, c).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(np.mean([float(loss_of(*b)) for b in batches(*data["val"], batch, dev, mean, std)]))
        score = scores(*predict(net, data["val"][0], dev, mean, std), data["val"][1])["r2_SG_plume"]
        sch.step(val)
        if score > best + 1e-6:
            best, bad = score, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0:
            print("  epoch %3d  validation loss %.5f  plume R2 %.4f" % (ep, val, score), flush=True)
        if bad >= C.PATIENCE:
            break
    if state:
        net.load_state_dict(state)

    rec = scores(*predict(net, data["test"][0], dev, mean, std), data["test"][1])
    rec.update(tag=tag, arch=arch, seed=seed, in_channels=channels, width=width, modes=[m1, m2], batch=batch,
               plume_beta=beta, class_weight=class_weight, params=sum(p.numel() for p in net.parameters()),
               epochs_run=ep + 1, minutes=round((time.time() - t0) / 60, 1))
    name = "%s_%s_b%d_r2_norm1_s%d" % (tag, arch, batch, seed)      # the names of the data deposit
    for suffix, changed in (("_m%d" % modes, modes != C.MODES), ("_w%d" % width, width != C.WIDTH[arch]),
                            ("_b%g" % beta, beta != C.PLUME_BETA), ("_cw", class_weight)):
        name += suffix if changed else ""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name + ".json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    torch.save(net.state_dict(), os.path.join(out, name + ".pth"))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="data set, for example M_RP_7ch_hor")
    ap.add_argument("--arch", required=True, choices=list(NETWORKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--root", required=True, help="folder written by build_dataset.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch", type=int, default=C.BATCH)
    ap.add_argument("--width", type=int, help="default 32, and 36 for the U-Net")
    ap.add_argument("--modes", type=int, default=C.MODES)
    ap.add_argument("--plume-beta", type=float, default=C.PLUME_BETA)
    ap.add_argument("--class-weight", action="store_true", help="used for the grid-transfer models of Table 4")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in a.seeds:
        print("%s  %s  seed %d  on %s" % (a.tag, a.arch, seed, dev), flush=True)
        r = run(a.tag, a.arch, seed, a.root, a.out, a.epochs, a.batch, a.width, a.modes, a.plume_beta,
                a.class_weight, dev)
        print("  test: plume R2 of gas %.4f, of trapped gas %.4f, accuracy %.4f (majority class %.4f)"
              % (r["r2_SG_plume"], r["r2_SGDTHY_plume"], r["accuracy"], r["majority_baseline_acc"]), flush=True)


if __name__ == "__main__":
    main()
