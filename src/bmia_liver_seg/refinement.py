"""
Uncertainty-guided morphological refinement -- the project's novel
contribution -- plus the control arm needed to actually support that
novelty claim.

AUDIT FIX (D1) -- no ablation existed to isolate the contribution
-----------------------------------------------------------------
The v6 submission measured "uncertainty-guided refinement" against "no
refinement" and reported the gap as the contribution. But the diagnostic
printed in the same notebook cell -- 945 voxels removed, 20 added -- shows
the refinement is doing almost entirely one thing: removing small
false-positive blobs via morphological opening. A FIXED-radius opening
applied uniformly, with no entropy conditioning at all, could plausibly
remove the same voxels. `morphology_only_refinement()` below is that
missing control. Two further controls complete the picture:
`entropy_only_refinement()` (entropy, no morphology) and
`component_filter_refinement()` (the usual small-component cleanup).

Known side effect: a radius-4 opening on the 1.5 x 1.5 x 2.0 mm grid deletes any
structure that cannot contain the 9-voxel-wide ball (about 13.5 x 13.5 x 18 mm),
which includes real small lesions. The guided variant does this only where entropy is high.

AUDIT FIX (D3) -- refined-away tumor voxels were mislabeled
-------------------------------------------------------------
Original code:
    refined_mask[refined_mask == 2] = 0   # -> background

In LiTS, every tumor voxel is, by construction, inside the liver (label 1
surrounds label 2). A tumor voxel that the refinement step decides is a
false positive is anatomically still liver tissue, not background/air. The
fix reassigns removed tumor voxels to label 1 (liver) rather than label 0. A
false positive predicted outside the liver would still be wrong after this.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .config import RefinementConfig


def _entropy_to_sitk(entropy_arr: np.ndarray) -> sitk.Image:
    return sitk.GetImageFromArray(entropy_arr.astype(np.float32))


def _reassign_removed_tumor_to_liver(mask_arr: np.ndarray, refined_binary: np.ndarray) -> np.ndarray:
    """D3 fix: voxels that were tumor (2) and are no longer tumor after
    refinement become liver (1), not background (0)."""
    out = mask_arr.copy()
    was_tumor = (mask_arr == 2)
    still_tumor = (refined_binary == 1)
    out[was_tumor & ~still_tumor] = 1   # removed -> liver, not background
    out[still_tumor] = 2
    return out


def uncertainty_guided_refinement(
    mask_arr: np.ndarray,
    entropy_arr: np.ndarray,
    cfg: RefinementConfig,
) -> np.ndarray:
    """The novel step: low-entropy tumor voxels get a mild closing (fills
    small holes, trusts the prediction); high-entropy tumor voxels get an
    aggressive opening (removes small blobs, distrusts the prediction).
    """
    tumor_binary = (mask_arr == 2).astype(np.uint8)
    mask_sitk = sitk.GetImageFromArray(tumor_binary)
    entropy_sitk = _entropy_to_sitk(entropy_arr)

    high_unc = sitk.BinaryThreshold(
        entropy_sitk,
        lowerThreshold=cfg.uncertainty_threshold,
        upperThreshold=float("inf"),
        insideValue=1,
        outsideValue=0,
    )
    low_unc = sitk.Not(high_unc)

    mild_refined = sitk.BinaryMorphologicalClosing(
        mask_sitk, kernelRadius=(cfg.mild_closing_radius,) * 3, kernelType=sitk.sitkBall
    )
    aggr_refined = sitk.BinaryMorphologicalOpening(
        mask_sitk, kernelRadius=(cfg.aggressive_opening_radius,) * 3, kernelType=sitk.sitkBall
    )

    combined = sitk.Or(sitk.Mask(mild_refined, low_unc), sitk.Mask(aggr_refined, high_unc))
    refined_binary = sitk.GetArrayFromImage(combined).astype(np.uint8)

    return _reassign_removed_tumor_to_liver(mask_arr, refined_binary)


def morphology_only_refinement(
    mask_arr: np.ndarray,
    cfg: RefinementConfig,
) -> np.ndarray:
    """CONTROL ARM (D1 fix). Fixed-radius binary opening applied uniformly
    to the whole tumor mask -- no entropy map, no per-voxel conditioning.
    """
    tumor_binary = (mask_arr == 2).astype(np.uint8)
    mask_sitk = sitk.GetImageFromArray(tumor_binary)

    opened = sitk.BinaryMorphologicalOpening(
        mask_sitk, kernelRadius=(cfg.baseline_radius,) * 3, kernelType=sitk.sitkBall
    )
    refined_binary = sitk.GetArrayFromImage(opened).astype(np.uint8)

    return _reassign_removed_tumor_to_liver(mask_arr, refined_binary)


def entropy_only_refinement(
    mask_arr: np.ndarray, entropy_arr: np.ndarray, cfg: RefinementConfig,
) -> np.ndarray:
    """CONTROL ARM. Drop every tumor voxel whose entropy reaches the threshold,
    with no morphology."""
    keep = (mask_arr == 2) & (entropy_arr < cfg.uncertainty_threshold)
    return _reassign_removed_tumor_to_liver(mask_arr, keep.astype(np.uint8))


def component_filter_refinement(mask_arr: np.ndarray, cfg: RefinementConfig) -> np.ndarray:
    """CONTROL ARM. Drop 26-connected tumor components smaller than
    `min_component_voxels`. Uses no entropy and leaves large lesions intact."""
    labels, n = ndimage.label(mask_arr == 2, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep_label = sizes >= cfg.min_component_voxels
    keep_label[0] = False
    return _reassign_removed_tumor_to_liver(mask_arr, keep_label[labels].astype(np.uint8))


def no_refinement(mask_arr: np.ndarray) -> np.ndarray:
    """Identity arm, included so every condition can be produced by one loop in evaluate.py rather
    than special-cased."""
    return mask_arr.copy()
