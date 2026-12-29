"""
Evaluation metrics.

AUDIT FIX (C3) -- the reported "HD95" was not HD95
------------------------------------------------------
The original function:

    def hausdorff_95(pred, gt, label=2):
        pp, gg = np.argwhere(pred==label), np.argwhere(gt==label)
        return float(max(directed_hausdorff(pp,gg)[0], directed_hausdorff(gg,pp)[0]))

`scipy.spatial.distance.directed_hausdorff` returns the *maximum* directed
distance (i.e. the ordinary/100th-percentile Hausdorff distance), not a
95th-percentile distance -- there is no percentile truncation anywhere in
that function. It also operates on raw voxel indices, which are anisotropic
here (1.5mm x 1.5mm x 2.0mm spacing), so the returned number is in a
mixed unit. The v6 results table reports "hd95" values like 226.5, which are
neither HD95 nor in millimeters.

Fixed here using MONAI's compute_hausdorff_distance with percentile=95 and
physical spacing, reported in millimeters.

AUDIT FIX (M3) -- Dice on empty masks
------------------------------------------
The original dice_coefficient() returned 1.0 whenever both prediction and
ground truth were empty for the class (denom == 0). That is defensible in
isolation (correctly predicting "no tumor" should not be penalized) but is
dangerous when averaged blindly into a headline Dice: a handful of correctly
-predicted tumor-free cases can inflate a mean that is otherwise driven by a
few genuinely hard cases. dice_coefficient() is unchanged (the design choice
can be defended on tumor-free cases), but evaluate.py now must classify and
report each patient's case type instead of pooling everyone into a single
mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance


def dice_coefficient(pred: np.ndarray, gt: np.ndarray, label: int = 2) -> float:
    """Voxel-wise Dice for one class. Returns 1.0 if both masks are empty
    for this class (by convention: correctly predicting "absent" is a
    perfect score) -- see the M3 note above for why callers must not just
    average this blindly across a mixed cohort."""
    p, g = (pred == label), (gt == label)
    inter = (p & g).sum()
    denom = p.sum() + g.sum()
    return float(2.0 * inter / denom) if denom > 0 else 1.0


def evaluation_roi(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Voxels used to score uncertainty: true or predicted liver/tumor.

    Using the ground-truth organ alone would leave out false positives
    outside the liver, which are errors the uncertainty map should flag.
    Using the whole volume would inflate AUROC with trivially easy air.
    """
    return (gt > 0) | (pred > 0)


def hausdorff_distance_95mm(
    pred: np.ndarray,
    gt: np.ndarray,
    label: int,
    spacing: tuple[float, float, float],
) -> float:
    """95th-percentile Hausdorff distance in millimeters (C3 fix).

    Returns NaN if either mask is empty for this class (HD is undefined
    without two nonempty point sets -- same convention MONAI uses).
    """
    p = (pred == label)
    g = (gt == label)
    if p.sum() == 0 or g.sum() == 0:
        return float("nan")

    p_t = torch.from_numpy(p.astype(np.uint8))[None, None]  # [1,1,D,H,W]
    g_t = torch.from_numpy(g.astype(np.uint8))[None, None]
    hd = compute_hausdorff_distance(
        p_t, g_t, include_background=True, percentile=95, spacing=spacing
    )
    return float(hd.item())


@dataclass
class PatientCaseType:
    """Classifies what kind of test case this is, so a headline mean isn't
    computed across incompatible case types (fixes the ambiguity in M3)."""
    gt_tumor_voxels: int
    pred_tumor_voxels: int

    @property
    def is_tumor_bearing(self) -> bool:
        return self.gt_tumor_voxels > 0

    @property
    def label(self) -> str:
        if self.gt_tumor_voxels > 0 and self.pred_tumor_voxels > 0:
            return "tumor_bearing_detected"
        if self.gt_tumor_voxels > 0 and self.pred_tumor_voxels == 0:
            return "tumor_bearing_MISSED"          # false negative case
        if self.gt_tumor_voxels == 0 and self.pred_tumor_voxels > 0:
            return "tumor_free_FALSE_POSITIVE"      # hallucination
        return "tumor_free_correct"                 # true negative


def classify_case(pred: np.ndarray, gt: np.ndarray, label: int = 2) -> PatientCaseType:
    return PatientCaseType(
        gt_tumor_voxels=int((gt == label).sum()),
        pred_tumor_voxels=int((pred == label).sum()),
    )


# ---------------------------------------------------------------------------
# AUDIT FIX (B5) -- the uncertainty was never validated as uncertainty.
# ---------------------------------------------------------------------------

def error_uncertainty_auroc(
    pred: np.ndarray, gt: np.ndarray, uncertainty: np.ndarray, roi_mask: np.ndarray | None = None
) -> float:
    """AUROC of using per-voxel uncertainty as a misclassification detector.

    Label = 1 where pred != gt (voxel is wrong), 0 where pred == gt.
    Score = uncertainty at that voxel.
    AUROC = 0.5 -> uncertainty carries no information about where errors are.
    AUROC = 1.0 -> uncertainty perfectly ranks errors above correct voxels.
    """
    if roi_mask is None:
        roi_mask = np.ones_like(gt, dtype=bool)

    y = (pred != gt)[roi_mask].astype(np.int64)
    s = uncertainty[roi_mask].astype(np.float64)

    n_pos, n_neg = y.sum(), (1 - y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")  # undefined: no errors, or no correct voxels, in ROI

    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # handle ties by average rank
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sum_ranks_per_val = np.zeros(len(counts))
    np.add.at(sum_ranks_per_val, inv, ranks)
    avg_rank = (sum_ranks_per_val / counts)[inv]

    sum_ranks_pos = avg_rank[y == 1].sum()
    auroc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auroc)


@dataclass
class SparsificationCurve:
    fractions_removed: np.ndarray  # x-axis: fraction of voxels removed, most-uncertain first
    error_rate: np.ndarray         # y-axis: error rate among remaining voxels
    oracle_error_rate: np.ndarray  # best-possible curve: remove actual errors first
    sparsification_error: float    # area between the two curves (lower is better; 0 = oracle)


def sparsification_curve(
    pred: np.ndarray, gt: np.ndarray, uncertainty: np.ndarray,
    roi_mask: np.ndarray | None = None, n_bins: int = 20,
) -> SparsificationCurve:
    """Sparsification error: progressively remove the most-uncertain voxels
    and track how the error rate among the remaining voxels falls. Compared
    against an oracle that removes actual errors first.
    """
    if roi_mask is None:
        roi_mask = np.ones_like(gt, dtype=bool)

    y_err = (pred != gt)[roi_mask].astype(np.float64)
    s = uncertainty[roi_mask].astype(np.float64)
    n = len(y_err)

    order_by_uncertainty = np.argsort(-s)          # most uncertain first
    order_oracle = np.argsort(-y_err, kind="stable")  # actual errors first

    fracs = np.linspace(0, 1, n_bins + 1)[:-1]  # exclude 1.0 (0 voxels left -> undefined rate)
    err_curve = np.empty(n_bins)
    oracle_curve = np.empty(n_bins)
    for i, f in enumerate(fracs):
        n_remove = int(f * n)
        remaining_unc = order_by_uncertainty[n_remove:]
        remaining_oracle = order_oracle[n_remove:]
        err_curve[i] = y_err[remaining_unc].mean() if len(remaining_unc) else 0.0
        oracle_curve[i] = y_err[remaining_oracle].mean() if len(remaining_oracle) else 0.0

    # Manual trapezoidal integration rather than np.trapz/np.trapezoid:
    # np.trapz was removed in NumPy 2.0 (renamed np.trapezoid); avoid
    # depending on either name so this works whichever side of a numpy pin
    # the environment lands on.
    diff = err_curve - oracle_curve
    sparsification_error = float(np.sum((diff[:-1] + diff[1:]) / 2.0 * np.diff(fracs)))
    return SparsificationCurve(
        fractions_removed=fracs,
        error_rate=err_curve,
        oracle_error_rate=oracle_curve,
        sparsification_error=sparsification_error,
    )
