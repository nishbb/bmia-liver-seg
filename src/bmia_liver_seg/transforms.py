"""
MONAI transform pipelines.

AUDIT FIX (C2) -- positive sampling was targeting the wrong class
-------------------------------------------------------------------
The v6 notebook called:

    RandCropByPosNegLabeld(keys=["image","label"], label_key="label",
                            pos=6, neg=1, num_samples=6, ...)

`RandCropByPosNegLabeld` defines a "positive" voxel as any voxel in
`label_key` that is *nonzero*. Because the label volume has classes
{0=background, 1=liver, 2=tumor}, "positive" here means "liver or tumor" --
essentially the whole liver, which occupies a large fraction of most slices.
So the 6:1 ratio oversampled patches centred on liver, not on tumor.

How much this mattered is an open question. A 96^3 patch at 1.5 x 1.5 x 2.0 mm
spans 144 x 144 x 192 mm, most of a liver, so a liver-centred patch usually
contains the tumor anyway. See C2 in CORRECTIONS.md for measurements.

Fix: derive a separate sampling mask and point RandCropByPosNegLabeld at it.
The 3-class `label` key used for supervision is unchanged. Volumes without
tumor fall back to liver voxels; otherwise MONAI would sample them only from
arbitrary body voxels.
"""

from __future__ import annotations

from monai.transforms import (
    Compose,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from .config import DataConfig, TrainConfig

SAMPLING_LABEL_KEYS = {"tumor": "tumor_mask", "foreground": "label"}


class DeriveTumorMaskd(MapTransform):
    """Add a binary key marking the voxels that count as positive crop centres.

    Tumor voxels if the volume has any, else liver voxels.
    """

    def __init__(self, label_key: str = "label", tumor_key: str = "tumor_mask",
                 tumor_class: int = 2, liver_class: int = 1):
        super().__init__(keys=[label_key])
        self.label_key = label_key
        self.tumor_key = tumor_key
        self.tumor_class = tumor_class
        self.liver_class = liver_class

    def __call__(self, data):
        d = dict(data)
        label = d[self.label_key]
        mask = label == self.tumor_class
        if not bool(mask.any()):
            mask = label == self.liver_class
        d[self.tumor_key] = mask
        return d


def build_transforms(
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    augmentation: str | None = None,
):
    """Build (train_transforms, val_transforms).

    `augmentation` overrides train_cfg.augmentation if given, so callers
    (e.g. an ablation runner) can vary it without constructing a new config.
    """
    augmentation = augmentation or train_cfg.augmentation
    hu_min, hu_max = data_cfg.hu_min, data_cfg.hu_max
    spacing = data_cfg.spacing_mm
    patch_size = train_cfg.patch_size
    if train_cfg.sampling_target not in SAMPLING_LABEL_KEYS:
        raise ValueError(
            f"Unknown sampling_target {train_cfg.sampling_target!r}; "
            f"expected one of {sorted(SAMPLING_LABEL_KEYS)}"
        )
    sampling_key = SAMPLING_LABEL_KEYS[train_cfg.sampling_target]

    base = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
        ScaleIntensityRanged(
            keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
        # C2: sample on a derived key instead of the 3-class label.
        DeriveTumorMaskd(label_key="label", tumor_key="tumor_mask", tumor_class=2),
        RandCropByPosNegLabeld(
            keys=["image", "label", "tumor_mask"],
            label_key=sampling_key,  # v6 used "label"
            spatial_size=patch_size,
            pos=train_cfg.pos_ratio,
            neg=train_cfg.neg_ratio,
            num_samples=train_cfg.num_samples_per_volume,
            image_key="image",
            image_threshold=0,
        ),
        DeleteItemsd(keys=["tumor_mask"]),
    ]

    aug = []
    if augmentation != "none":
        aug += [
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        ]
    if augmentation in ("flip_intensity", "full"):
        aug += [
            RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.7),
            RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.7),
            RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.05),
        ]
    if augmentation == "full":
        aug += [
            RandAffined(
                keys=["image", "label"],
                prob=0.4,
                rotate_range=(0.26, 0.26, 0.26),
                scale_range=(0.15, 0.15, 0.15),
                mode=("bilinear", "nearest"),
            ),
        ]

    val_tx = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            ScaleIntensityRanged(
                keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    train_tx = Compose(base + aug + [EnsureTyped(keys=["image", "label"])])
    return train_tx, val_tx
