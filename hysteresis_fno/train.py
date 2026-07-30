"""Train one surrogate: case x physics x orientation x scenario x architecture."""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import load_split
from .losses import SaturationHysteresisLoss
from .models import build_model


def _r2(pred, true):
    ss_res = ((pred - true) ** 2).sum()
    ss_tot = ((true - true.mean()) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-9))


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, n = 0.0, 0
    sg_p, sg_t, sw_p, sw_t, hy_p, hy_t = [], [], [], [], [], []
    with torch.no_grad():
        for X, Y in loader:
            X, Y = X.to(device), Y.to(device)
            sat, hys = model(X)
            loss, _, _ = criterion(sat, hys, Y)
            loss_sum += float(loss) * X.shape[0]
            n += X.shape[0]
            sg_p.append(sat[:, 0].cpu().numpy()); sg_t.append(Y[:, 0].cpu().numpy())
            sw_p.append(sat[:, 1].cpu().numpy()); sw_t.append(Y[:, 1].cpu().numpy())
            hy_p.append(hys.argmax(1).cpu().numpy()); hy_t.append(Y[:, 2].cpu().numpy())
    sg_p, sg_t = np.concatenate(sg_p).ravel(), np.concatenate(sg_t).ravel()
    sw_p, sw_t = np.concatenate(sw_p).ravel(), np.concatenate(sw_t).ravel()
    hy_p, hy_t = np.concatenate(hy_p).ravel(), np.concatenate(hy_t).ravel()
    return dict(val_loss=loss_sum / max(n, 1),
                r2_sg=_r2(sg_p, sg_t), r2_sw=_r2(sw_p, sw_t),
                hys_acc=float((hy_p == hy_t.astype(int)).mean()))


def run(data_root, case, physics, orientation, arch, scenario="both",
        out_root="runs", epochs=config.EPOCHS, width=config.WIDTH, smoke=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, test_ds = load_split(data_root, case, physics, orientation, scenario)
    H, W = train_ds.X.shape[-2:]
    m1, m2 = config.modes_for(H, W)
    in_ch = config.CASES[case]["in_channels"]
    if smoke:
        epochs, width = 1, 16

    model = build_model(arch, in_ch, m1, m2, width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{case}/{physics}/{orientation}/{arch}: {n_params/1e6:.2f}M params, "
          f"grid {H}x{W}, modes ({m1},{m2}), {len(train_ds)} train, {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, config.LR_STEP, config.LR_GAMMA)
    criterion = SaturationHysteresisLoss()
    tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True)
    vl = DataLoader(test_ds, batch_size=config.BATCH_SIZE)
    out = os.path.join(out_root, f"{case}_{physics}_{orientation}_{scenario}_{arch}")
    os.makedirs(out, exist_ok=True)

    best, history = float("inf"), []
    for epoch in range(epochs):
        model.train()
        losses = []
        for X, Y in tl:
            if torch.isnan(X).any() or torch.isnan(Y).any():
                continue
            X, Y = X.to(device), Y.to(device)
            opt.zero_grad()
            sat, hys = model(X)
            loss, _, _ = criterion(sat, hys, Y)
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss))
            if smoke:
                break
        sched.step()
        metrics = evaluate(model, vl, criterion, device)
        tr = float(np.mean(losses)) if losses else float("inf")
        history.append(dict(epoch=epoch, train_loss=tr, **metrics))
        print(f"  epoch {epoch:3d}  train {tr:.4f}  val {metrics['val_loss']:.4f}  "
              f"R2_SG {metrics['r2_sg']:.3f}  R2_SW {metrics['r2_sw']:.3f}  "
              f"hys_acc {metrics['hys_acc']:.3f}")
        if metrics["val_loss"] < best:
            best = metrics["val_loss"]
            torch.save(dict(model=model.state_dict(), case=case, physics=physics,
                            orientation=orientation, scenario=scenario, arch=arch,
                            width=width, modes=(m1, m2), in_channels=in_ch),
                       os.path.join(out, "best.pt"))

    with open(os.path.join(out, "history.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    print(f"  best val {best:.4f} -> {out}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--case", required=True, choices=["F", "D", "M"])
    ap.add_argument("--physics", default="RP", choices=["RP", "RPC"])
    ap.add_argument("--orientation", default="vertical", choices=["vertical", "horizontal"])
    ap.add_argument("--arch", required=True, choices=config.ARCHITECTURES)
    ap.add_argument("--scenario", default="both", choices=list(config.SCENARIOS))
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.data, args.case, args.physics, args.orientation, args.arch,
        scenario=args.scenario, epochs=args.epochs, smoke=args.smoke)


if __name__ == "__main__":
    main()
