"""
Synthetic CT/label volume generator, for tests and CI only.

The real LiTS17 archive is CC BY-NC-ND 4.0 licensed (non-commercial, no
derivatives) and is not redistributed here (see DATA.md). This module generates small,
clearly-fake volumes with the right label semantics (0=background,
1=liver, 2=tumor) and NIfTI format so the full pipeline -- data loading,
transforms, inference, refinement, metrics -- can be exercised end-to-end
in CI without any real patient data. Never use these volumes to report a
metric that gets compared to anything trained on real data; they exist
purely to prove the code runs and is wired correctly.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np


def make_synthetic_volume_pair(
    out_dir: str,
    index: int,
    shape: tuple[int, int, int] = (64, 64, 32),
    with_tumor: bool = True,
    seed: int = 0,
) -> tuple[str, str]:
    """Write a synthetic volume-N.nii / segmentation-N.nii pair to out_dir.
    Returns (volume_path, segmentation_path).
    """
    rng = np.random.default_rng(seed + index)
    os.makedirs(out_dir, exist_ok=True)

    image = rng.normal(loc=-50, scale=20, size=shape).astype(np.float32)
    label = np.zeros(shape, dtype=np.uint8)

    d, h, w = shape
    cz, cy, cx = d // 2, h // 2, w // 2
    zz, yy, xx = np.mgrid[0:d, 0:h, 0:w]
    liver_r = min(d, h, w) // 3
    liver_mask = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) < liver_r ** 2
    label[liver_mask] = 1
    image[liver_mask] = rng.normal(loc=60, scale=10, size=liver_mask.sum())

    if with_tumor:
        # Random direction from the centre, so the lesion is not always in one place.
        direction = rng.normal(size=3)
        direction *= (liver_r / 2) / np.linalg.norm(direction)
        tz, ty, tx = np.round(np.array([cz, cy, cx]) + direction).astype(int)
        tumor_r = max(2, liver_r // 4)
        tumor_mask = ((zz - tz) ** 2 + (yy - ty) ** 2 + (xx - tx) ** 2) < tumor_r ** 2
        tumor_mask &= liver_mask
        label[tumor_mask] = 2
        image[tumor_mask] = rng.normal(loc=20, scale=8, size=tumor_mask.sum())

    affine = np.diag([1.5, 1.5, 2.0, 1.0])
    vol_path = os.path.join(out_dir, f"volume-{index}.nii")
    seg_path = os.path.join(out_dir, f"segmentation-{index}.nii")
    nib.save(nib.Nifti1Image(image, affine), vol_path)
    nib.save(nib.Nifti1Image(label, affine), seg_path)
    return vol_path, seg_path


def make_synthetic_dataset(out_dir: str, n_patients: int = 6, seed: int = 0,
                           shape: tuple[int, int, int] = (64, 64, 32)) -> str:
    """Create n_patients synthetic pairs; the last one is deliberately
    tumor-free, to exercise the M3 case-classification path."""
    for i in range(n_patients):
        with_tumor = i != (n_patients - 1)
        make_synthetic_volume_pair(out_dir, i, shape=shape, with_tumor=with_tumor, seed=seed)
    return out_dir
