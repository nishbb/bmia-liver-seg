"""
End-to-end demo on synthetic data, CPU only, no downloads:

    python -m bmia_liver_seg.demo --output-dir demo_output

Generates synthetic volumes, trains a tiny network for a few epochs, runs the
full corrected evaluation and saves a figure. It shows that the pipeline runs.
The numbers say nothing about performance on CT.
"""

from __future__ import annotations

import argparse
import os

import torch

from .config import (
    DataConfig,
    InferenceConfig,
    ModelConfig,
    ProjectConfig,
    RefinementConfig,
    TrainConfig,
)
from .data import build_cohort
from .evaluate import evaluate_checkpoint
from .inference import mc_dropout_inference
from .model import build_model
from .refinement import uncertainty_guided_refinement
from .synthetic import make_synthetic_dataset
from .train import train
from .transforms import build_transforms

DEMO_CONFIG = ProjectConfig(
    data=DataConfig(n_available=8, n_train=4, n_val=2, n_test=2),
    model=ModelConfig(channels=(8, 16, 32), strides=(2, 2), num_res_units=1, dropout=0.2),
    train=TrainConfig(patch_size=(32, 32, 32), num_samples_per_volume=4, max_epochs=80,
                      val_interval=10, lr_base=5e-3, warmup_epochs=3, augmentation="flip",
                      selection_window_epochs=20),
    inference=InferenceConfig(sw_roi_size=(32, 32, 32), sw_overlap=0.25, sw_batch_size=4,
                              n_mc_passes=8, mc_seeds=(0, 1)),
    # Radii shrunk to match the small synthetic lesions.
    refinement=RefinementConfig(mild_closing_radius=1, aggressive_opening_radius=1,
                                baseline_radius=1, min_component_voxels=7),
)


def save_figure(checkpoint: str, data_dir: str, cfg: ProjectConfig, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = build_model(cfg.model)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    _, val_tx = build_transforms(cfg.data, cfg.train)
    items = [val_tx(f) for f in build_cohort(data_dir, cfg.data).test_files]
    item = max(items, key=lambda d: int((d["label"] == 2).sum()))
    gt = item["label"].numpy()[0]
    res = mc_dropout_inference(model, item["image"].unsqueeze(0), cfg.inference, "cpu", seed=0)
    refined = uncertainty_guided_refinement(res.final_mask, res.predictive_entropy, cfg.refinement)

    z = int((gt == 2).sum(axis=(0, 1)).argmax())
    panels = [("Synthetic image", item["image"].numpy()[0], "gray", 0, 1),
              ("Ground truth", gt, "viridis", 0, 2),
              ("Prediction", res.final_mask, "viridis", 0, 2),
              ("Predictive entropy (nats)", res.predictive_entropy, "magma", 0, 1.0986),
              ("After guided refinement", refined, "viridis", 0, 2)]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.6), layout="constrained")
    for ax, (title, arr, cmap, lo, hi) in zip(axes, panels, strict=True):
        im = ax.imshow(arr[:, :, z].T, cmap=cmap, vmin=lo, vmax=hi, origin="lower")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if cmap == "magma":
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Synthetic data, tiny model: pipeline demo, not a result", fontsize=11)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_demo(output_dir: str, cfg: ProjectConfig = DEMO_CONFIG) -> dict:
    data_dir = os.path.join(output_dir, "synthetic_data")
    make_synthetic_dataset(data_dir, n_patients=cfg.data.n_available, seed=0, shape=(64, 64, 64))
    train(build_cohort(data_dir, cfg.data), cfg, output_dir, "cpu")
    checkpoint = os.path.join(output_dir, "last.pt")
    result = evaluate_checkpoint(checkpoint, data_dir, output_dir, cfg, "cpu")
    save_figure(checkpoint, data_dir, cfg, os.path.join(output_dir, "demo.png"))
    print(f"SYNTHETIC DATA ONLY. Files written to {output_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic end-to-end demo")
    p.add_argument("--output-dir", default="demo_output")
    run_demo(p.parse_args(argv).output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
