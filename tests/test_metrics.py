import numpy as np
from scipy.spatial.distance import directed_hausdorff

from bmia_liver_seg.metrics import (
    classify_case,
    dice_coefficient,
    error_uncertainty_auroc,
    evaluation_roi,
    hausdorff_distance_95mm,
    sparsification_curve,
)


def test_dice_both_empty_is_one():
    a = np.zeros((5, 5, 5), dtype=int)
    assert dice_coefficient(a, a, label=2) == 1.0


def test_dice_missed_tumor_is_zero():
    pred = np.zeros((5, 5, 5), dtype=int)
    gt = pred.copy()
    gt[0, 0, 0] = 2
    assert dice_coefficient(pred, gt, label=2) == 0.0


def test_dice_perfect_match():
    pred = np.zeros((5, 5, 5), dtype=int)
    pred[0, 0, 0] = 2
    gt = pred.copy()
    assert dice_coefficient(pred, gt, label=2) == 1.0


def test_case_classification_covers_all_four_types():
    gt_pos, gt_neg = np.zeros((3, 3, 3), int), np.zeros((3, 3, 3), int)
    gt_pos[0, 0, 0] = 2
    pred_pos, pred_neg = np.zeros((3, 3, 3), int), np.zeros((3, 3, 3), int)
    pred_pos[0, 0, 0] = 2

    assert classify_case(pred_pos, gt_pos).label == "tumor_bearing_detected"
    assert classify_case(pred_neg, gt_pos).label == "tumor_bearing_MISSED"
    assert classify_case(pred_pos, gt_neg).label == "tumor_free_FALSE_POSITIVE"
    assert classify_case(pred_neg, gt_neg).label == "tumor_free_correct"


def test_hd95_identical_masks_is_zero():
    a = np.zeros((20, 20, 20), dtype=int)
    a[5:10, 5:10, 5:10] = 2
    assert hausdorff_distance_95mm(a, a, 2, spacing=(1.0, 1.0, 1.0)) == 0.0


def test_hd95_far_apart_masks_is_large_and_finite():
    a = np.zeros((20, 20, 20), dtype=int)
    b = np.zeros((20, 20, 20), dtype=int)
    a[5:10, 5:10, 5:10] = 2
    b[15:20, 15:20, 15:20] = 2
    d = hausdorff_distance_95mm(a, b, 2, spacing=(1.0, 1.0, 1.0))
    assert d > 5 and np.isfinite(d)


def test_c3_hd95_uses_millimetres_per_axis():
    """A 4-voxel shift is 4 x 1.5 mm in plane but 4 x 2.0 mm along z."""
    a = np.zeros((30, 30, 30), dtype=int)
    a[10:16, 10:16, 10:16] = 2
    spacing = (1.5, 1.5, 2.0)
    assert np.isclose(hausdorff_distance_95mm(a, np.roll(a, 4, axis=0), 2, spacing), 6.0)
    assert np.isclose(hausdorff_distance_95mm(a, np.roll(a, 4, axis=2), 2, spacing), 8.0)


def test_c3_hd95_ignores_a_stray_voxel_that_dominates_hd100():
    gt = np.zeros((60, 60, 60), dtype=int)
    gt[10:20, 10:20, 10:20] = 2
    pred = gt.copy()
    pred[55, 55, 55] = 2
    v6 = max(directed_hausdorff(np.argwhere(pred == 2), np.argwhere(gt == 2))[0],
             directed_hausdorff(np.argwhere(gt == 2), np.argwhere(pred == 2))[0])
    assert v6 > 60
    assert hausdorff_distance_95mm(pred, gt, 2, spacing=(1.0, 1.0, 1.0)) == 0.0


def test_b5_roi_contains_false_positives_outside_the_liver():
    gt, pred = np.zeros((4, 4, 4), int), np.zeros((4, 4, 4), int)
    gt[0], pred[3] = 1, 2
    roi = evaluation_roi(pred, gt)
    assert roi[0].all() and roi[3].all() and not roi[1:3].any()


def test_hd95_empty_gt_is_nan():
    a = np.zeros((10, 10, 10), dtype=int)
    a[0:3, 0:3, 0:3] = 2
    empty = np.zeros((10, 10, 10), dtype=int)
    assert np.isnan(hausdorff_distance_95mm(a, empty, 2, spacing=(1.0, 1.0, 1.0)))


def test_auroc_matches_bruteforce_rank_statistic():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 2, size=(20, 20, 1))
    flip = rng.random(gt.shape) < 0.2
    pred = np.where(flip, 1 - gt, gt)
    unc = rng.random(gt.shape) * 0.5 + flip.astype(float) * 0.5

    auroc = error_uncertainty_auroc(pred, gt, unc)

    y = (pred != gt).ravel()
    s = unc.ravel()
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :])
    assert abs(auroc - brute) < 1e-9


def test_auroc_uninformative_uncertainty_near_half():
    rng = np.random.default_rng(1)
    gt = rng.integers(0, 2, size=(30, 30, 1))
    pred = rng.integers(0, 2, size=(30, 30, 1))
    unc = rng.random(gt.shape)
    auroc = error_uncertainty_auroc(pred, gt, unc)
    assert 0.3 < auroc < 0.7


def test_sparsification_error_lower_for_informative_uncertainty():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 2, size=(30, 30, 30))
    flip = rng.random(gt.shape) < 0.1
    pred = np.where(flip, 1 - gt, gt)
    informative_unc = rng.random(gt.shape) * 0.5 + flip.astype(float) * 0.5
    random_unc = rng.random(gt.shape)

    sc_informative = sparsification_curve(pred, gt, informative_unc)
    sc_random = sparsification_curve(pred, gt, random_unc)
    assert sc_informative.sparsification_error < sc_random.sparsification_error
