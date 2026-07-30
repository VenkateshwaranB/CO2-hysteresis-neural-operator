"""Training objective.

A single data loss combines the two output heads: mean-squared error on the
continuous saturations at full weight, and cross-entropy on the 5-class
hysteresis state at half weight.

    L = MSE(SG, SW) + 0.5 * CE(hysteresis)

The half weight on the classification term speeds convergence while still
training the saturation regression and the hysteresis classification together.
The target tensor is (B, 3, H, W): channels 0-1 are SG and SW, channel 2 is the
integer hysteresis class.
"""
import torch.nn as nn


class SaturationHysteresisLoss(nn.Module):
    def __init__(self, saturation_weight=1.0, hysteresis_weight=0.5):
        super().__init__()
        self.saturation_weight = saturation_weight
        self.hysteresis_weight = hysteresis_weight
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, pred_saturations, pred_hysteresis_logits, target):
        target_saturations = target[:, :2, :, :]
        target_hysteresis = target[:, 2, :, :].long()

        loss_sat = self.mse(pred_saturations, target_saturations)

        pred_hys_flat = pred_hysteresis_logits.permute(0, 2, 3, 1).reshape(-1, 5)
        target_hys_flat = target_hysteresis.reshape(-1)
        loss_hys = self.ce(pred_hys_flat, target_hys_flat)

        total = self.saturation_weight * loss_sat + self.hysteresis_weight * loss_hys
        return total, loss_sat, loss_hys
