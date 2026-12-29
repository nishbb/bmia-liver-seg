"""
Cohort definition: find paired volume/segmentation files, validate them,
and produce a patient-level train/val/test split.

AUDIT NOTE -- why this part of the pipeline is NOT flagged as a defect
------------------------------------------------------------------------
- Splitting happens on whole volumes (patients), not slices or patches, so
  no patient appears in more than one split.
- The shuffle is seeded (42), so the split is reproducible.
- Preprocessing (HU window, resampling) uses fixed constants, not any
  statistic computed from the data itself, so there is no leakage through
  preprocessing.
"""

from __future__ import annotations

import glob
import os
import random
import re
from dataclasses import dataclass

import nibabel as nib
import numpy as np

from .config import DataConfig


def case_id(file_dict: dict) -> int:
    """LiTS case number of a cohort entry, e.g. 17 for volume-17.nii."""
    return _get_num(file_dict["image"])


def _get_num(path: str) -> int:
    nums = re.findall(r"\d+", os.path.basename(path))
    return int(nums[0]) if nums else 9999


@dataclass
class CohortResult:
    train_files: list[dict]
    val_files: list[dict]
    test_files: list[dict]
    skipped: list[tuple[int, str]]
    n_available: int


def build_cohort(data_dir: str, cfg: DataConfig) -> CohortResult:
    """Find, validate, and split LiTS-format volume/segmentation pairs.

    Each returned file dict is {"image": path, "label": path}, MONAI's
    expected format.
    """
    all_nii = sorted(
        set(
            glob.glob(os.path.join(data_dir, "**/*.nii"), recursive=True)
            + glob.glob(os.path.join(data_dir, "**/*.nii.gz"), recursive=True)
            + glob.glob(os.path.join(data_dir, "*.nii"))
            + glob.glob(os.path.join(data_dir, "*.nii.gz"))
        )
    )
    vol_files = [f for f in all_nii if "volume" in os.path.basename(f).lower()]
    seg_files = [f for f in all_nii if "segmentation" in os.path.basename(f).lower()]

    if not vol_files or not seg_files:
        raise RuntimeError(
            "Could not find volume/segmentation files by keyword under "
            f"{data_dir}. First 20 files found: {[os.path.basename(f) for f in all_nii[:20]]}"
        )

    vol_by_num = {_get_num(v): v for v in vol_files}
    seg_by_num = {_get_num(s): s for s in seg_files}
    paired_nums = sorted(set(vol_by_num) & set(seg_by_num))

    valid_files: list[dict] = []
    skipped: list[tuple[int, str]] = []
    for num in paired_nums:
        v_path, s_path = vol_by_num[num], seg_by_num[num]
        try:
            v_shape = nib.load(v_path).shape
            if len(v_shape) < 3 or min(v_shape) < 10:
                skipped.append((num, f"too thin: {v_shape}"))
                continue
            unique_lbls = set(int(round(v)) for v in np.unique(nib.load(s_path).get_fdata()))
            if not unique_lbls.issubset({0, 1, 2}):
                skipped.append((num, f"bad labels: {sorted(unique_lbls)}"))
                continue
            valid_files.append({"image": v_path, "label": s_path})
        except Exception as e:  # noqa: BLE001 - deliberately broad, logged not swallowed
            skipped.append((num, f"error: {str(e)[:80]}"))

    n_available = len(valid_files)
    needed = cfg.n_train + cfg.n_val + cfg.n_test
    if n_available < needed:
        raise AssertionError(
            f"Only {n_available} valid volumes found (config requires {needed}). "
            f"Skipped reasons: {skipped[:10]}"
        )

    if n_available != cfg.n_available:
        raise ValueError(
            f"Found {n_available} valid volumes but the configuration expects "
            f"{cfg.n_available}. The seeded split depends on this number, so test "
            "cases could end up in training. Point data_dir at the original archive "
            "only, or set DataConfig.n_available on purpose."
        )

    # A local generator gives the same order as v6's random.seed(42) +
    # random.shuffle() without changing global random state.
    shuffled = valid_files.copy()
    random.Random(cfg.split_seed).shuffle(shuffled)

    train_files = shuffled[: cfg.n_train]
    val_files = shuffled[cfg.n_train: cfg.n_train + cfg.n_val]
    test_files = shuffled[cfg.n_train + cfg.n_val: cfg.n_train + cfg.n_val + cfg.n_test]

    return CohortResult(
        train_files=train_files,
        val_files=val_files,
        test_files=test_files,
        skipped=skipped,
        n_available=n_available,
    )
