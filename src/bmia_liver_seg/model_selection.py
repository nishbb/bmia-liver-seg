"""
AUDIT FIX (M1) -- the reported 0.6104 is a single-epoch spike, not a
stable performance estimate.
------------------------------------------------------------------------
The v6 log has 100 validation checkpoints. The selected one (epoch 400, tumor
Dice 0.6104) is an isolated peak: its neighbours score 0.5214 (epoch 395) and
0.4830 (epoch 405), and the last 20 checkpoints average 0.4739. Taking the
maximum of 100 noisy values on a 6-volume validation set is expected to be
optimistic. The log is in tests/data/v6_validation_history.json.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckpointSelectionReport:
    best_epoch: int
    best_value: float
    window_epochs: list[int]
    window_values: list[float]
    windowed_mean: float
    windowed_std: float
    n_checkpoints_evaluated: int

    def summary(self) -> str:
        return (
            f"Single-best checkpoint : epoch {self.best_epoch}, tumor Dice = {self.best_value:.4f} "
            f"(selected out of {self.n_checkpoints_evaluated} validation checkpoints -- "
            f"an order-statistic selection, expected to be optimistic)\n"
            f"Stable estimate        : {self.windowed_mean:.4f} +/- {self.windowed_std:.4f} "
            f"(mean +/- std over the last {len(self.window_epochs)} checkpoints: "
            f"epochs {self.window_epochs[0]}-{self.window_epochs[-1]})\n"
            f"-> Report the stable estimate as the headline number. Report the "
            f"single-best value only labeled explicitly as a maximum, never as "
            f"'the model achieves X'."
        )


def select_checkpoint(
    tumor_dice_history: list[float],
    val_interval: int,
    window_epochs: int = 100,
) -> CheckpointSelectionReport:
    if not tumor_dice_history:
        raise ValueError("empty tumor_dice_history")

    n = len(tumor_dice_history)
    epochs = [(i + 1) * val_interval for i in range(n)]

    best_idx = max(range(n), key=lambda i: tumor_dice_history[i])
    best_epoch, best_value = epochs[best_idx], tumor_dice_history[best_idx]

    n_window_ckpts = max(1, window_epochs // val_interval)
    start = max(0, n - n_window_ckpts)
    window_vals = tumor_dice_history[start:]
    window_eps = epochs[start:]

    mean = sum(window_vals) / len(window_vals)
    var = sum((v - mean) ** 2 for v in window_vals) / len(window_vals)
    std = var ** 0.5

    return CheckpointSelectionReport(
        best_epoch=best_epoch,
        best_value=best_value,
        window_epochs=window_eps,
        window_values=window_vals,
        windowed_mean=mean,
        windowed_std=std,
        n_checkpoints_evaluated=n,
    )
