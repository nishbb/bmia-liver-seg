"""How often does a training patch contain tumor, under each sampling target?

    python scripts/measure_sampling.py --data-dir /path/to/lits --output sampling.csv

Quantifies audit finding C2 on the training split. CPU only.
"""

import argparse
import csv

import numpy as np
from monai.transforms import RandCropByPosNegLabeld
from monai.utils import set_determinism

from bmia_liver_seg.config import DEFAULT_CONFIG
from bmia_liver_seg.data import build_cohort, case_id
from bmia_liver_seg.transforms import SAMPLING_LABEL_KEYS, DeriveTumorMaskd, build_transforms


def measure(file_dict: dict, n_patches: int, cfg=DEFAULT_CONFIG) -> list[dict]:
    _, val_tx = build_transforms(cfg.data, cfg.train)
    data = DeriveTumorMaskd()(val_tx(file_dict))
    label = data["label"]
    rows = []
    for target, key in SAMPLING_LABEL_KEYS.items():
        set_determinism(0)
        crop = RandCropByPosNegLabeld(
            keys=["label"], label_key=key, spatial_size=cfg.train.patch_size, pos=cfg.train.pos_ratio,
            neg=cfg.train.neg_ratio, num_samples=n_patches, image_key="image", image_threshold=0)
        tumor = np.array([int((p["label"] == 2).sum()) for p in crop(data)])
        rows.append(dict(case_id=case_id(file_dict), sampling_target=target, n_patches=n_patches,
                         liver_voxels=int((label == 1).sum()), tumor_voxels=int((label == 2).sum()),
                         fraction_with_tumor=float((tumor > 0).mean()), mean_tumor_voxels=float(tumor.mean())))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-patches", type=int, default=120)
    args = p.parse_args()
    files = build_cohort(args.data_dir, DEFAULT_CONFIG.data).train_files
    rows = [r for f in files for r in measure(f, args.n_patches)]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for target in SAMPLING_LABEL_KEYS:
        sel = [r for r in rows if r["sampling_target"] == target and r["tumor_voxels"] > 0]
        print(f"{target:10s}: {np.mean([r['fraction_with_tumor'] for r in sel]):.3f} of patches contain tumor "
              f"({len(sel)} tumor-bearing training volumes)")


if __name__ == "__main__":
    main()
