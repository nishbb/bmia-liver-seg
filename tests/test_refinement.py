import numpy as np
import SimpleITK as sitk

from bmia_liver_seg.config import RefinementConfig
from bmia_liver_seg.refinement import (
    component_filter_refinement,
    entropy_only_refinement,
    morphology_only_refinement,
    no_refinement,
    uncertainty_guided_refinement,
)


def _synthetic_case():
    vol = np.zeros((40, 40, 40), dtype=np.uint8)
    vol[5:35, 5:35, 5:35] = 1  # liver
    vol[15:25, 15:25, 15:25] = 2  # real solid tumor block
    vol[30, 30, 30] = 2  # 1-voxel false-positive speck
    entropy = np.full(vol.shape, 0.1, dtype=np.float32)
    entropy[28:33, 28:33, 28:33] = 0.9  # high entropy around the FP speck
    return vol, entropy


def test_no_refinement_is_identity():
    vol, _ = _synthetic_case()
    assert np.array_equal(no_refinement(vol), vol)


def test_d3_removed_tumor_voxels_become_liver_not_background():
    vol, entropy = _synthetic_case()
    cfg = RefinementConfig()
    refined = uncertainty_guided_refinement(vol, entropy, cfg)

    was_tumor = vol == 2
    now_not_tumor = refined != 2
    removed = was_tumor & now_not_tumor
    assert removed.sum() > 0, "expected the FP speck to be removed"
    assert (refined[removed] == 1).all(), "removed tumor voxels must become liver, never background"


def test_solid_low_entropy_tumor_survives_refinement():
    vol, entropy = _synthetic_case()
    refined = uncertainty_guided_refinement(vol, entropy, RefinementConfig())
    assert refined[18, 18, 18] == 2


def test_d1_control_arm_also_removes_fp_speck_without_entropy():
    vol, _ = _synthetic_case()
    morph_only = morphology_only_refinement(vol, RefinementConfig())
    assert morph_only[30, 30, 30] != 2


def test_d1_control_arm_and_guided_can_differ():
    vol, entropy = _synthetic_case()
    cfg = RefinementConfig()
    guided = uncertainty_guided_refinement(vol, entropy, cfg)
    morph_only = morphology_only_refinement(vol, cfg)
    # Low entropy: guided keeps the cube's corners, uniform opening rounds them.
    assert guided[15, 15, 15] == 2
    assert morph_only[15, 15, 15] == 1


def test_guided_deletes_a_small_uncertain_lesion():
    """Documents a limitation: opening removes real small lesions as well."""
    vol = np.ones((30, 30, 30), dtype=np.uint8)
    vol[12:17, 12:17, 12:17] = 2
    entropy = np.full(vol.shape, 0.9, dtype=np.float32)
    assert not (uncertainty_guided_refinement(vol, entropy, RefinementConfig()) == 2).any()


def test_entropy_only_drops_exactly_the_uncertain_tumor_voxels():
    vol, entropy = _synthetic_case()
    out = entropy_only_refinement(vol, entropy, RefinementConfig())
    assert np.array_equal(out == 2, (vol == 2) & (entropy < 0.5))
    assert (out[(vol == 2) & (out != 2)] == 1).all()


def test_component_filter_drops_the_speck_and_keeps_the_lesion_intact():
    vol, _ = _synthetic_case()
    out = component_filter_refinement(vol, RefinementConfig())
    assert out[30, 30, 30] == 1
    assert (out[15:25, 15:25, 15:25] == 2).all()


def test_component_threshold_equals_the_opening_ball():
    """min_component_voxels is derived from the opening radius, not tuned."""
    cfg = RefinementConfig()
    point = np.zeros((15, 15, 15), dtype=np.uint8)
    point[7, 7, 7] = 1
    ball = sitk.BinaryDilate(sitk.GetImageFromArray(point), (cfg.baseline_radius,) * 3, sitk.sitkBall)
    assert int(sitk.GetArrayFromImage(ball).sum()) == cfg.min_component_voxels
