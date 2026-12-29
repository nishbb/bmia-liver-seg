"""
Training. A script version of the v6 notebook's loop, for the retrain that
audit finding C2 calls for:

    python -m bmia_liver_seg.train --data-dir /path/to/lits --output-dir runs/tumor

Same model, loss, optimizer, schedule and validation as v6. Differences:
  - crop sampling follows `sampling_target` ("foreground" restores v6);
  - both checkpoints store the validation history and the configuration, so the
    M1 stability report works on either (v6's best checkpoint had no history);
  - `--max-hours` stops cleanly before a session limit, and `--resume` goes on.

Resuming restores weights, optimizer, schedule and history, but not the random
state, so a resumed run is not bit-identical to an uninterrupted one.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import replace

import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from monai.utils import set_determinism

from .config import DEFAULT_CONFIG, ProjectConfig, TrainConfig
from .data import CohortResult, build_cohort, case_id
from .model import build_loss, build_model
from .transforms import SAMPLING_LABEL_KEYS, build_transforms

VAL_SW_BATCH_SIZE = 4  # as in v6


def lr_factor(epoch: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to zero."""
    if epoch < cfg.warmup_epochs:
        return (epoch + 1) / cfg.warmup_epochs
    progress = (epoch - cfg.warmup_epochs) / max(1, cfg.max_epochs - cfg.warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def validate(model, loader, cfg: ProjectConfig, device) -> tuple[float, float]:
    """Mean (liver, tumor) Dice. MONAI leaves out cases where a class is absent
    from the ground truth, so tumor-free volumes do not count for tumor Dice."""
    n_classes = cfg.model.out_channels
    to_pred = AsDiscrete(argmax=True, to_onehot=n_classes)
    to_label = AsDiscrete(to_onehot=n_classes)
    metric = DiceMetric(include_background=False, reduction="mean_batch")
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = sliding_window_inference(
                batch["image"].to(device), cfg.inference.sw_roi_size, VAL_SW_BATCH_SIZE,
                model, overlap=cfg.inference.sw_overlap,
            )
            metric(
                y_pred=[to_pred(p) for p in decollate_batch(out)],
                y=[to_label(t) for t in decollate_batch(batch["label"].to(device))],
            )
    liver, tumor = metric.aggregate().tolist()
    return liver, tumor


def _save(path: str, state: dict) -> None:
    """Write then rename, so an interrupted session cannot leave half a file."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(
    cohort: CohortResult,
    cfg: ProjectConfig,
    output_dir: str,
    device: torch.device | str,
    resume: str | None = None,
    max_hours: float | None = None,
    num_workers: int = 0,
) -> dict:
    """Train and return the final state. Writes best.pt, last.pt and
    train_log.csv to `output_dir`."""
    started = time.time()
    tc = cfg.train
    set_determinism(seed=tc.seed)
    os.makedirs(output_dir, exist_ok=True)
    best_path = os.path.join(output_dir, "best.pt")
    last_path = os.path.join(output_dir, "last.pt")
    log_path = os.path.join(output_dir, "train_log.csv")

    model = build_model(cfg.model, device)
    loss_fn = build_loss(tc.loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr_base, weight_decay=tc.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_factor(e, tc))

    history: dict[str, list[float]] = {"loss": [], "liver": [], "tumor": []}
    best_tumor, best_epoch, start_epoch = -1.0, -1, 0
    if resume:
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["config"] != cfg.to_dict():
            raise ValueError("The checkpoint to resume was trained with a different configuration.")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        history = {"loss": state["loss_history"], "liver": state["liver_history"],
                   "tumor": state["tumor_history"]}
        best_tumor, best_epoch = state["best_tumor_dice"], state["best_epoch"]
        start_epoch = state["epoch"]
        # New draws for the remaining epochs instead of repeating the first ones.
        set_determinism(seed=tc.seed + start_epoch)

    train_tx, val_tx = build_transforms(cfg.data, tc)
    cache = dict(cache_rate=1.0, num_workers=num_workers, progress=False)
    train_loader = DataLoader(CacheDataset(cohort.train_files, train_tx, **cache),
                              batch_size=tc.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(CacheDataset(cohort.val_files, val_tx, **cache), batch_size=1)

    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "liver_dice", "tumor_dice", "lr", "seconds"])

    def state_at(epoch: int) -> dict:
        return {
            "epoch": epoch,  # epochs completed
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_tumor_dice": best_tumor,
            "best_epoch": best_epoch,
            "loss_history": history["loss"],
            "liver_history": history["liver"],
            "tumor_history": history["tumor"],
            "config": cfg.to_dict(),
            "split": {name: [case_id(f) for f in files] for name, files in
                      (("train", cohort.train_files), ("val", cohort.val_files),
                       ("test", cohort.test_files))},
        }

    state = state_at(start_epoch)
    for epoch in range(start_epoch + 1, tc.max_epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch["image"].to(device)), batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
        history["loss"].append(total / len(train_loader))
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        liver = tumor = None
        is_best = False
        if epoch % tc.val_interval == 0:
            liver, tumor = validate(model, val_loader, cfg, device)
            history["liver"].append(liver)
            history["tumor"].append(tumor)
            is_best = tumor > best_tumor
            if is_best:
                best_tumor, best_epoch = tumor, epoch

        state = state_at(epoch)
        if is_best:
            _save(best_path, state)
        _save(last_path, state)

        seconds = time.time() - t0
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, history["loss"][-1], liver, tumor, lr, round(seconds, 1)])
        line = f"Ep {epoch}/{tc.max_epochs} | loss {history['loss'][-1]:.4f}"
        if tumor is not None:
            line += f" | liver {liver:.4f} | tumor {tumor:.4f}" + (" <-- best" if is_best else "")
        print(f"{line} [{seconds:.0f}s]", flush=True)

        if max_hours is not None and (time.time() - started) / 3600 >= max_hours:
            print(f"Stopped at the {max_hours} h limit after epoch {epoch}. "
                  f"Continue with --resume {last_path}", flush=True)
            break
    return state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the liver tumor segmentation model")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sampling-target", choices=sorted(SAMPLING_LABEL_KEYS), default="tumor")
    p.add_argument("--max-epochs", type=int, default=DEFAULT_CONFIG.train.max_epochs)
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG.train.seed)
    p.add_argument("--resume", default=None, help="path to a last.pt")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args(argv)

    cfg = replace(DEFAULT_CONFIG, train=replace(
        DEFAULT_CONFIG.train, sampling_target=args.sampling_target,
        max_epochs=args.max_epochs, seed=args.seed,
    ))
    cohort = build_cohort(args.data_dir, cfg.data)
    train(cohort, cfg, args.output_dir, args.device, resume=args.resume,
          max_hours=args.max_hours, num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
