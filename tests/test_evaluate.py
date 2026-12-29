"""Aggregation rules, on hand-made rows."""

import pytest

from bmia_liver_seg.config import DEFAULT_CONFIG
from bmia_liver_seg.evaluate import REFINEMENT_CONDITIONS, UNCERTAINTY_MAPS, aggregate, summarize


def _rows():
    """Patient 0 bears tumor; patient 1 is tumor-free with a false positive."""
    rows = []
    for patient, gt_vox, dices in ((0, 100, (0.6, 0.8)), (1, 0, (0.0, 0.0))):
        ids = dict(patient=patient, case_id=10 + patient)
        for seed, dice in (("deterministic", 0.7 if gt_vox else 0.0), (0, dices[0]), (1, dices[1])):
            for condition in ("raw",) if seed == "deterministic" else REFINEMENT_CONDITIONS:
                gain = 0.1 if condition == "uncertainty_guided" and gt_vox else 0.0
                for cls in ("tumor", "liver", "liver_whole"):
                    rows.append(dict(ids, seed=seed, condition=condition, cls=cls, dice=dice + gain,
                                     hd95_mm=4.0 if gt_vox else float("nan")))
                rows.append(dict(ids, seed=seed, condition=condition, cls="case_type", case_label="x",
                                 gt_tumor_voxels=gt_vox, pred_tumor_voxels=50))
            if seed != "deterministic":
                for name in UNCERTAINTY_MAPS:
                    rows.append(dict(ids, seed=seed, condition="uncertainty_quality", cls=name,
                                     error_uncertainty_auroc=0.9, sparsification_error=0.1))
    return rows


def test_m3_headline_excludes_tumor_free_cases():
    raw = aggregate(_rows())["mc_dropout"]["raw"]
    assert raw["tumor_dice_tumor_bearing"] == pytest.approx(0.7)
    assert raw["tumor_dice_all_cases"] == pytest.approx(0.35)


def test_undefined_hd95_is_left_out_and_counted():
    raw = aggregate(_rows())["mc_dropout"]["raw"]
    assert raw["tumor_hd95_mm"] == pytest.approx(4.0)
    assert raw["tumor_hd95_n_defined"] == 1


def test_d1_difference_is_paired_and_counts_patients_not_seeds():
    gap = aggregate(_rows())["guided_minus_control"]["morphology_only"]
    assert gap["n_patients"] == 1
    assert gap["mean_difference"] == pytest.approx(0.1)


def test_m4_seed_spread_is_reported():
    assert aggregate(_rows())["mc_seed_sd_raw_tumor_dice"][0] == pytest.approx(0.1414, abs=1e-4)


def test_summary_says_so_when_the_checkpoint_has_no_history():
    """The v6 *_best.pt file has no tumor_history; the report must not vanish."""
    text = summarize(_rows(), {"tumor_dice": 0.61}, DEFAULT_CONFIG)
    assert "[M1]" in text and "not available" in text
