"""Model construction. Architecture is unchanged from the v6 notebook --
this audit found no defect in the architecture itself, only in how it was
used at inference time (see inference.py, AUDIT FIX C1)."""

from __future__ import annotations

import torch
from monai.losses import DiceCELoss, DiceFocalLoss, DiceLoss, FocalLoss
from monai.networks.layers import Norm
from monai.networks.nets import UNet

from .config import ModelConfig


def build_model(cfg: ModelConfig, device: torch.device | str = "cpu") -> UNet:
    return UNet(
        spatial_dims=cfg.spatial_dims,
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        channels=cfg.channels,
        strides=cfg.strides,
        num_res_units=cfg.num_res_units,
        norm=Norm.BATCH,
        dropout=cfg.dropout,
    ).to(device)


def build_loss(loss_name: str):
    if loss_name == "dice_focal":
        return DiceFocalLoss(
            to_onehot_y=True, softmax=True, include_background=False,
            gamma=2.0, lambda_dice=0.5, lambda_focal=0.5,
        )
    if loss_name == "dice_ce":
        return DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
    if loss_name == "focal":
        return FocalLoss(to_onehot_y=True, gamma=2.0, use_softmax=True)
    if loss_name == "dice":
        return DiceLoss(to_onehot_y=True, softmax=True)
    raise ValueError(f"Unknown loss: {loss_name}")


def count_dropout_modules(model: torch.nn.Module) -> int:
    """Sanity helper used by tests and by inference.py's assertions --
    confirms the model actually has dropout layers to enable before anyone
    trusts an MC-dropout run built on it."""
    return sum(
        1 for m in model.modules()
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d))
    )
