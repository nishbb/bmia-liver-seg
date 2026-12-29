"""
Single source of truth for all project configuration.

Why this file exists
---------------------
The v6 submission had the same numbers reported differently in the README
(0.5838 / +10.2%), the notebook output (0.5868 / +10.8%), and the presentation
scripts (0.4255 / 0.6104 / other older run numbers). None of that was
malicious -- it's what happens when config lives as inline constants copy-pasted
into five documents. This module is the only place run parameters are allowed
to be defined. Every script imports from here; nothing hardcodes these values
again. If a run parameter changes, it changes once.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class DataConfig:
    # The Kaggle archive andrewmvd/liver-tumor-segmentation holds 51 CT volumes
    # and 131 segmentations, so 51 pairs can be formed (v6 notebook output:
    # "Volumes: 51 | Segmentations: 131"). The cohort size is a property of
    # that archive, not a subsample chosen by the experimenter.
    n_available: int = 51
    n_train: int = 40
    n_val: int = 6
    n_test: int = 5
    split_seed: int = 42

    hu_min: float = -200.0
    hu_max: float = 300.0
    spacing_mm: tuple[float, float, float] = (1.5, 1.5, 2.0)

    def __post_init__(self):
        total = self.n_train + self.n_val + self.n_test
        if total > self.n_available:
            raise ValueError(
                f"train+val+test ({total}) exceeds available volumes "
                f"({self.n_available})"
            )


@dataclass(frozen=True)
class ModelConfig:
    spatial_dims: int = 3
    in_channels: int = 1
    out_channels: int = 3  # background / liver / tumor
    channels: tuple[int, ...] = (32, 64, 128, 256, 512)
    strides: tuple[int, ...] = (2, 2, 2, 2)
    num_res_units: int = 2
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainConfig:
    patch_size: tuple[int, int, int] = (96, 96, 96)
    batch_size: int = 2
    num_samples_per_volume: int = 6  # RandCropByPosNegLabeld num_samples
    # What counts as a "positive" crop centre (audit finding C2):
    #   "tumor"      tumor voxels; liver voxels if the volume has no tumor
    #   "foreground" liver or tumor voxels, the original v6 behaviour, kept so
    #                the effect of the change can be measured by a paired retrain
    sampling_target: str = "tumor"
    pos_ratio: int = 6
    neg_ratio: int = 1
    max_epochs: int = 500
    val_interval: int = 5
    lr_base: float = 2e-4
    warmup_epochs: int = 15
    weight_decay: float = 1e-5
    loss_name: str = "dice_focal"
    augmentation: str = "full"
    seed: int = 42

    # Model selection policy. The v6 run selected the checkpoint at the
    # single epoch with the highest validation tumor Dice out of 100
    # validation checkpoints (every val_interval=5 epochs over 500 epochs).
    # That is an order-statistic-of-100 selection on a 6-volume validation
    # set and is expected to be optimistic relative to the model's stable
    # performance. selection_window_epochs controls an alternative,
    # less-biased policy: average validation Dice over the last N
    # checkpoints instead of taking the single best. See
    # model_selection.select_checkpoint().
    selection_window_epochs: int = 100  # average of last 20 val checkpoints


@dataclass(frozen=True)
class InferenceConfig:
    sw_roi_size: tuple[int, int, int] = (160, 160, 160)
    sw_overlap: float = 0.75
    sw_batch_size: int = 2

    n_mc_passes: int = 50
    # MC dropout is stochastic; a single seed gives you a single draw from
    # that stochastic process, and per-patient delta-Dice numbers computed
    # from a single draw carry sampling noise that was never quantified in
    # the original submission. Running the full N-pass inference at each of
    # these seeds and reporting the spread is the fix (see evaluate.py).
    mc_seeds: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class RefinementConfig:
    uncertainty_threshold: float = 0.5  # nats; ln(3) = 1.0986 is the max
    mild_closing_radius: int = 2
    aggressive_opening_radius: int = 4
    # Control-arm radius for the morphology-only baseline (no entropy
    # conditioning at all -- see refinement.morphology_only_refinement).
    # Uses the aggressive radius uniformly, since that is the operation
    # actually responsible for removing false-positive voxels (see the
    # AUDIT note in refinement.py).
    baseline_radius: int = 4
    # Component-filter control: drop connected tumor components smaller than
    # this many voxels. 389 is the size of SimpleITK's radius-4 ball, i.e. the
    # smallest object the opening can keep, so this adds no newly tuned parameter.
    min_component_voxels: int = 389


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    refinement: RefinementConfig = field(default_factory=RefinementConfig)

    def to_dict(self) -> dict:
        """Plain nested dict, stored in checkpoints and result files."""
        return asdict(self)


DEFAULT_CONFIG = ProjectConfig()
