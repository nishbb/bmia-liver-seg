"""
Inference: deterministic baseline + corrected Monte Carlo dropout.

AUDIT FIX (C1) -- the most severe defect found in the v6 submission
---------------------------------------------------------------------
The original MC-dropout function did:

    def mc_dropout_inference(model, image_tensor, n_passes=N_MC_PASSES):
        model.train()   # INTENTIONAL: keeps dropout active
        ...

`model.train()` is not a dropout switch -- it sets *every* submodule to
training mode, including the network's BatchNorm3d layers. That changes two
things at once, only one of which was intended:

  1. Dropout becomes stochastic (intended, needed for MC sampling).
  2. BatchNorm stops using its learned running_mean / running_var and
     instead normalizes using the statistics of whatever's in the current
     mini-batch -- here, a 160^3 sliding-window sub-patch, frequently mostly
     background/air (unintended, and not mentioned anywhere in the docs).

`torch.no_grad()` does not prevent this: BatchNorm updates its running
statistics via a plain tensor op inside forward(), which has nothing to do
with autograd. So every MC-dropout call in the original notebook was also
silently overwriting the trained checkpoint's normalization statistics in
memory, and because the evaluation loop reused one `model` object across
all five test patients without reloading, the corruption compounded across
the patient list.

The original numbers are consistent with this (validation liver Dice 0.91 at
the selected checkpoint under model.eval(), test liver Dice 0.38 to 0.53 under
model.train()), but they do not prove it: the two sets hold different patients.
Re-evaluating the real checkpoint is what would settle it.

The fix is the standard MC-dropout idiom: put the whole model in eval mode
(so BatchNorm, and anything else with train/eval-dependent behavior, uses
its learned statistics), then re-enable only the dropout modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference

from .config import InferenceConfig


def enable_mc_dropout(model: nn.Module) -> None:
    """eval() everything, then re-enable only Dropout* submodules.

    This is the C1 fix. BatchNorm layers stay in eval mode (use running
    stats); only dropout becomes stochastic.
    """
    model.eval()
    n_enabled = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()
            n_enabled += 1
    if n_enabled == 0:
        raise RuntimeError(
            "enable_mc_dropout found no Dropout modules in the model -- "
            "MC dropout inference would be deterministic and silently "
            "meaningless. Check the model was built with dropout > 0."
        )


@dataclass
class InferenceResult:
    mean_prob: np.ndarray          # [C, D, H, W] mean softmax prob over MC passes
    predictive_entropy: np.ndarray  # [D, H, W] H[E[p]]  -- total uncertainty
    epistemic_uncertainty: np.ndarray  # [D, H, W] mutual information -- E[H[p]] subtracted
    final_mask: np.ndarray          # [D, H, W] argmax(mean_prob)
    n_passes: int
    seed: int | None


def deterministic_inference(
    model: nn.Module,
    image: torch.Tensor,
    cfg: InferenceConfig,
    device: torch.device | str,
) -> np.ndarray:
    """Standard single-pass, model.eval(), no dropout, sliding-window
    inference. This is the missing baseline (M5): every number in the
    original submission was produced under MC-dropout inference (and,
    pre-fix, under corrupted BatchNorm). There was never a plain
    deterministic test-set number to compare against.

    Returns argmax class mask, shape [D, H, W].
    """
    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            image.to(device),
            cfg.sw_roi_size,
            cfg.sw_batch_size,
            model,
            overlap=cfg.sw_overlap,
        )
        probs = torch.softmax(logits, dim=1)
    return probs.argmax(dim=1)[0].cpu().numpy()


def mc_dropout_inference(
    model: nn.Module,
    image: torch.Tensor,
    cfg: InferenceConfig,
    device: torch.device | str,
    n_passes: int | None = None,
    seed: int | None = None,
) -> InferenceResult:
    """Corrected MC-dropout inference.

    Parameters
    ----------
    seed : if given, torch's RNG is seeded once before the pass loop, so a
        run is reproducible and repeat calls with different seeds give the
        across-seed variance that was never reported in v6 (audit finding
        M4). Dropout masks still differ *within* the n_passes loop (that's
        the point of MC dropout) -- the seed fixes which n_passes draws you
        get, not the fact that there are n_passes distinct draws.
    """
    n_passes = cfg.n_mc_passes if n_passes is None else n_passes
    if n_passes < 1:
        raise ValueError("n_passes must be at least 1")
    if seed is not None:
        torch.manual_seed(seed)

    enable_mc_dropout(model)  # <-- C1 fix, replaces `model.train()`

    # Running sums, not a stack of all passes: 50 stacked passes on a
    # 255 x 188 x 331 volume would need about 9.5 GB, twice that while stacking.
    eps = 1e-8
    prob_sum: torch.Tensor | None = None
    entropy_sum: torch.Tensor | None = None
    with torch.no_grad():
        x = image.to(device)
        for _ in range(n_passes):
            logits = sliding_window_inference(
                x, cfg.sw_roi_size, cfg.sw_batch_size, model, overlap=cfg.sw_overlap,
            )
            probs = torch.softmax(logits, dim=1)[0].cpu().double()  # [C, D, H, W]
            entropy = -(probs * torch.log(probs + eps)).sum(dim=0)
            prob_sum = probs if prob_sum is None else prob_sum + probs
            entropy_sum = entropy if entropy_sum is None else entropy_sum + entropy

    mean = prob_sum / n_passes
    # Total (predictive) entropy H[E[p]] mixes epistemic and aleatoric
    # uncertainty (audit note D4; v6 reported only this, unqualified).
    total = -(mean * torch.log(mean + eps)).sum(dim=0)
    # Mutual information, total minus mean per-pass entropy, is the epistemic
    # part. It is non-negative in theory; clamp rounding error.
    epistemic = (total - entropy_sum / n_passes).clamp_min(0.0)

    mean_prob = mean.float().numpy()
    predictive_entropy = total.float().numpy()
    epistemic_uncertainty = epistemic.float().numpy()

    final_mask = mean_prob.argmax(axis=0)

    return InferenceResult(
        mean_prob=mean_prob,
        predictive_entropy=predictive_entropy,
        epistemic_uncertainty=epistemic_uncertainty,
        final_mask=final_mask,
        n_passes=n_passes,
        seed=seed,
    )
