import random

import pytest

from bmia_liver_seg.config import DataConfig
from bmia_liver_seg.data import build_cohort, case_id
from bmia_liver_seg.synthetic import make_synthetic_dataset


def test_cohort_split_is_patient_level_and_disjoint(tmp_path):
    data_dir = str(tmp_path)
    make_synthetic_dataset(data_dir, n_patients=8, seed=0)

    cfg = DataConfig(n_available=8, n_train=4, n_val=2, n_test=2, split_seed=42)
    cohort = build_cohort(data_dir, cfg)

    assert len(cohort.train_files) == 4
    assert len(cohort.val_files) == 2
    assert len(cohort.test_files) == 2

    def image_paths(files):
        return {f["image"] for f in files}

    train_p, val_p, test_p = (image_paths(f) for f in (cohort.train_files, cohort.val_files, cohort.test_files))
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)


def test_cohort_split_reproducible_with_fixed_seed(tmp_path):
    data_dir = str(tmp_path)
    make_synthetic_dataset(data_dir, n_patients=8, seed=0)
    cfg = DataConfig(n_available=8, n_train=4, n_val=2, n_test=2, split_seed=123)

    c1 = build_cohort(data_dir, cfg)
    c2 = build_cohort(data_dir, cfg)
    assert [f["image"] for f in c1.train_files] == [f["image"] for f in c2.train_files]


def test_cohort_raises_if_not_enough_volumes(tmp_path):
    data_dir = str(tmp_path)
    make_synthetic_dataset(data_dir, n_patients=3, seed=0)
    cfg = DataConfig(n_available=8, n_train=4, n_val=2, n_test=2, split_seed=42)
    with pytest.raises(AssertionError):
        build_cohort(data_dir, cfg)


def test_split_order_matches_v6(tmp_path):
    """The local generator must reproduce random.seed(42) + random.shuffle()."""
    make_synthetic_dataset(str(tmp_path), n_patients=8, seed=0)
    c = build_cohort(str(tmp_path), DataConfig(n_available=8, n_train=4, n_val=2, n_test=2))
    expected = list(range(8))
    random.seed(42)
    random.shuffle(expected)
    assert [case_id(f) for f in c.train_files + c.val_files + c.test_files] == expected


def test_cohort_rejects_extra_volumes(tmp_path):
    """Extra volumes (e.g. LiTS part 2 attached too) would silently change the split."""
    make_synthetic_dataset(str(tmp_path), n_patients=5, seed=0)
    with pytest.raises(ValueError, match="split"):
        build_cohort(str(tmp_path), DataConfig(n_available=4, n_train=2, n_val=1, n_test=1))
