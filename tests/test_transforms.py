"""C2: what the crop sampler treats as positive."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from monai.utils import set_determinism

from bmia_liver_seg.config import DataConfig, TrainConfig
from bmia_liver_seg.synthetic import make_synthetic_volume_pair
from bmia_liver_seg.transforms import DeriveTumorMaskd, build_transforms


def _label(with_tumor):
    label = torch.zeros(1, 8, 8, 8)
    label[0, 2:6, 2:6, 2:6] = 1
    if with_tumor:
        label[0, 3, 3, 3] = 2
    return label


def test_sampling_mask_is_tumor_only():
    label = _label(True)
    mask = DeriveTumorMaskd()({"label": label})["tumor_mask"]
    assert torch.equal(mask, label == 2)


def test_sampling_mask_falls_back_to_liver_without_tumor():
    label = _label(False)
    mask = DeriveTumorMaskd()({"label": label})["tumor_mask"]
    assert torch.equal(mask, label == 1)


def _tumor_patch_fraction(tmp_path, target, patch):
    vol, seg = make_synthetic_volume_pair(str(tmp_path), 0, shape=(96, 96, 96), seed=0)
    cfg = TrainConfig(patch_size=patch, sampling_target=target, augmentation="none",
                      num_samples_per_volume=60)
    tx, _ = build_transforms(DataConfig(spacing_mm=(1.5, 1.5, 2.0)), cfg)
    set_determinism(0)
    patches = tx({"image": vol, "label": seg})
    assert "tumor_mask" not in patches[0], "the helper key must not reach the batch"
    return np.mean([bool((p["label"] == 2).any()) for p in patches])


def test_c2_matters_when_the_patch_is_small_relative_to_the_liver(tmp_path):
    fixed = _tumor_patch_fraction(tmp_path, "tumor", (16, 16, 16))
    original = _tumor_patch_fraction(tmp_path, "foreground", (16, 16, 16))
    assert fixed > 0.75
    assert original < 0.5


def test_c2_hardly_matters_when_the_patch_covers_the_liver(tmp_path):
    """The regime of the two real volumes measured in CORRECTIONS.md."""
    fixed = _tumor_patch_fraction(tmp_path, "tumor", (64, 64, 64))
    original = _tumor_patch_fraction(tmp_path, "foreground", (64, 64, 64))
    assert abs(fixed - original) < 0.15


def test_unknown_sampling_target_is_rejected():
    with pytest.raises(ValueError, match="sampling_target"):
        build_transforms(DataConfig(), replace(TrainConfig(), sampling_target="liver"))
