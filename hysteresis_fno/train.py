"""Train one surrogate: case x physics x orientation x scenario x architecture."""
import argparse
import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import load_split
from .losses import SaturationHysteresisLoss
from .models import build_model


PLUME_THRESHOLD = 0.02       # a cell counts as invaded once S_g exceeds this


def _r2(pred, true):
    ss_res = ((pred - true) ** 2).sum()
    ss_tot = ((true - true.mean()) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-9))


def evaluate(model, loader, criterion, device, n_classes=config.N_HYS_CLASSES):
    """Metrics over a partition.

    Both whole-domain and plume-restricted figures are returned. Most cells in a
    centre-injection domain never see CO2 over 150 years, so a whole-domain R2 is
    largely measuring "did you correctly predict zero", and a classifier that
    answers "brine" everywhere scores the brine fraction. The plume-restricted
    figures, the majority-class baseline, and macro-F1 are what separate a useful
    model from a trivial one.
    """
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
    hy_p = np.concatenate(hy_p).ravel()
    hy_t = np.concatenate(hy_t).ravel().astype(int)

    m = sg_t > PLUME_THRESHOLD                     # invaded cells only
    out = dict(val_loss=loss_sum / max(n, 1),
               r2_sg=_r2(sg_p, sg_t), r2_sw=_r2(sw_p, sw_t),
               mae_sg=float(np.abs(sg_p - sg_t).mean()),
               rmse_sg=float(np.sqrt(((sg_p - sg_t) ** 2).mean())),
               plume_frac=float(m.mean()),
               hys_acc=float((hy_p == hy_t).mean()))
    out["r2_sg_plume"] = _r2(sg_p[m], sg_t[m]) if m.any() else float("nan")
    out["mae_sg_plume"] = float(np.abs(sg_p[m] - sg_t[m]).mean()) if m.any() else float("nan")

    # classification against the trivial baseline
    counts = np.bincount(hy_t, minlength=n_classes)
    out["hys_majority_baseline"] = float(counts.max() / max(counts.sum(), 1))
    nb = hy_t != 0                                  # non-brine: the informative part
    out["hys_acc_plume"] = float((hy_p[nb] == hy_t[nb]).mean()) if nb.any() else float("nan")
    f1s = []
    for c in range(n_classes):
        tp = float(((hy_p == c) & (hy_t == c)).sum())
        fp = float(((hy_p == c) & (hy_t != c)).sum())
        fn = float(((hy_p != c) & (hy_t == c)).sum())
        if tp + fn == 0:
            continue                                # class absent from this split
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out["hys_macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    return out


def confusion(model, loader, device, n_classes=config.N_HYS_CLASSES):
    """Hysteresis confusion matrix, rows = true class, columns = predicted."""
    model.eval()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.no_grad():
        for X, Y in loader:
            pred = model(X.to(device))[1].argmax(1).cpu().numpy().ravel()
            true = Y[:, 2].numpy().ravel().astype(int)
            np.add.at(cm, (true, pred), 1)
    return cm


def set_seed(seed):
    """Seed every RNG the run depends on, so a run is reproducible."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(data_root, case, physics, orientation, arch, scenario="both",
        out_root="runs", epochs=config.EPOCHS, width=config.WIDTH, smoke=False,
        seed=config.SEED):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    train_ds, val_ds, test_ds = load_split(data_root, case, physics, orientation, scenario)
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
    # selection runs on VALIDATION. The test loader is built here but is not
    # consulted until training has finished, so the checkpoint is never chosen
    # using the partition it is later scored on.
    vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)
    testl = DataLoader(test_ds, batch_size=config.BATCH_SIZE)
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

    # Final scoring: reload the checkpoint selected on validation and score it
    # once on the held-out test partition.
    ck = torch.load(os.path.join(out, "best.pt"), map_location=device)
    model.load_state_dict(ck["model"])
    test_metrics = evaluate(model, testl, criterion, device)
    cm = confusion(model, testl, device)
    np.savetxt(os.path.join(out, "confusion_test.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(out, "test_metrics.json"), "w") as fh:
        json.dump(dict(n_params=n_params, seed=seed, epochs=epochs, width=width,
                       modes=[m1, m2], best_val_loss=best, **test_metrics), fh, indent=1)

    print(f"  best val {best:.4f} (selected on validation) -> {out}")
    print(f"  TEST  R2_SG {test_metrics['r2_sg']:.4f} "
          f"(plume {test_metrics['r2_sg_plume']:.4f}, "
          f"{100*test_metrics['plume_frac']:.1f}% of cells invaded)")
    print(f"  TEST  hys acc {test_metrics['hys_acc']:.4f} "
          f"(majority baseline {test_metrics['hys_majority_baseline']:.4f}, "
          f"plume {test_metrics['hys_acc_plume']:.4f}, "
          f"macro-F1 {test_metrics['hys_macro_f1']:.4f})")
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
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.data, args.case, args.physics, args.orientation, args.arch,
        scenario=args.scenario, epochs=args.epochs, smoke=args.smoke,
        seed=args.seed)


if __name__ == "__main__":
    main()
