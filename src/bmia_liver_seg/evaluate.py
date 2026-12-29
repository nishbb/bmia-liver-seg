"""
Corrected evaluation pipeline. Run as:

    python -m bmia_liver_seg.evaluate --data-dir /path/to/lits --checkpoint best.pt \
        --output-dir results/my_run [--device cuda] [--n-mc-passes 50] [--seeds 0 1 2]

Produces:
  - per_patient_results.csv   long format: patient x seed x condition x class
  - summary.json              aggregated numbers plus provenance (checkpoint
                              hash, configuration, versions, date, split)
  - summary.txt               the same for humans

Averages are taken over patients. The MC seeds of one patient are repeat
measurements, not extra patients, so they are averaged within patient first.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import fields, replace

import monai
import numpy as np
import torch

from . import __version__
from .config import DEFAULT_CONFIG, ModelConfig, ProjectConfig
from .data import build_cohort, case_id
from .inference import deterministic_inference, mc_dropout_inference
from .metrics import (
    classify_case,
    dice_coefficient,
    error_uncertainty_auroc,
    evaluation_roi,
    hausdorff_distance_95mm,
    sparsification_curve,
)
from .model import build_model
from .model_selection import select_checkpoint
from .refinement import (
    component_filter_refinement,
    entropy_only_refinement,
    morphology_only_refinement,
    no_refinement,
    uncertainty_guided_refinement,
)
from .transforms import build_transforms

REFINEMENT_CONDITIONS = (
    "raw", "morphology_only", "entropy_only", "component_filter", "uncertainty_guided",
)
CONTROLS = tuple(c for c in REFINEMENT_CONDITIONS if c != "uncertainty_guided")
UNCERTAINTY_MAPS = ("predictive_entropy", "epistemic_uncertainty")


def _apply_condition(name: str, mask: np.ndarray, entropy: np.ndarray, cfg: ProjectConfig) -> np.ndarray:
    if name == "raw":
        return no_refinement(mask)
    if name == "morphology_only":
        return morphology_only_refinement(mask, cfg.refinement)
    if name == "entropy_only":
        return entropy_only_refinement(mask, entropy, cfg.refinement)
    if name == "component_filter":
        return component_filter_refinement(mask, cfg.refinement)
    if name == "uncertainty_guided":
        return uncertainty_guided_refinement(mask, entropy, cfg.refinement)
    raise ValueError(name)


def _segmentation_rows(pred: np.ndarray, gt: np.ndarray, cfg: ProjectConfig, **ids) -> list[dict]:
    """Dice and HD95 per class. `liver_whole` counts tumor as part of the liver,
    as the LiTS challenge does; `liver` is label 1 only, as v6 did."""
    whole_pred, whole_gt = (pred > 0).astype(np.int64), (gt > 0).astype(np.int64)
    rows = []
    for cls, p, g, label in (("liver", pred, gt, 1), ("tumor", pred, gt, 2),
                             ("liver_whole", whole_pred, whole_gt, 1)):
        rows.append(dict(
            ids, cls=cls, dice=dice_coefficient(p, g, label),
            hd95_mm=hausdorff_distance_95mm(p, g, label, cfg.data.spacing_mm),
        ))
    case = classify_case(pred, gt, label=2)
    rows.append(dict(ids, cls="case_type", case_label=case.label,
                     gt_tumor_voxels=case.gt_tumor_voxels,
                     pred_tumor_voxels=case.pred_tumor_voxels))
    return rows


def evaluate_patient(
    model: torch.nn.Module,
    file_dict: dict,
    val_transforms,
    cfg: ProjectConfig,
    device: torch.device,
    patient_idx: int,
    seeds: list[int],
) -> list[dict]:
    """Returns flat result rows (one per seed x condition x class)."""
    data_item = val_transforms(file_dict)
    image = data_item["image"].unsqueeze(0)          # [1,1,D,H,W]
    gt = data_item["label"].numpy()[0].astype(np.int64)  # [D,H,W]
    ids = dict(patient=patient_idx, case_id=case_id(file_dict))

    # M5: deterministic baseline, no dropout, no refinement.
    det_mask = deterministic_inference(model, image, cfg.inference, device)
    rows = _segmentation_rows(det_mask, gt, cfg, **ids, seed="deterministic", condition="raw")

    for seed in seeds:  # M4
        result = mc_dropout_inference(model, image, cfg.inference, device, seed=seed)
        roi = evaluation_roi(result.final_mask, gt)
        for name in UNCERTAINTY_MAPS:
            unc = getattr(result, name)
            curve = sparsification_curve(result.final_mask, gt, unc, roi_mask=roi)
            rows.append(dict(
                ids, seed=seed, condition="uncertainty_quality", cls=name,
                error_uncertainty_auroc=error_uncertainty_auroc(result.final_mask, gt, unc, roi_mask=roi),
                sparsification_error=curve.sparsification_error,
            ))
        for condition in REFINEMENT_CONDITIONS:
            refined = _apply_condition(condition, result.final_mask, result.predictive_entropy, cfg)
            rows += _segmentation_rows(refined, gt, cfg, **ids, seed=seed, condition=condition)
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    fieldnames = sorted({k for r in rows for k in r})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values) -> float | None:
    """Mean of the finite values; None if there are none."""
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def _by_patient(rows: list[dict], key: str, **match) -> dict[int, float | None]:
    """Seed-averaged value of `key` per patient, over rows matching `match`."""
    out: dict[int, list] = {}
    for r in rows:
        if key in r and all(r.get(k) == v for k, v in match.items()):
            out.setdefault(r["patient"], []).append(r[key])
    return {p: _mean(v) for p, v in out.items()}


def aggregate(rows: list[dict]) -> dict:
    """Patient-level aggregation of the long-format rows."""
    mc = [r for r in rows if r["seed"] != "deterministic"]
    det = [r for r in rows if r["seed"] == "deterministic"]
    cases = [{k: r[k] for k in ("patient", "case_id", "case_label", "gt_tumor_voxels", "pred_tumor_voxels")}
             for r in det if r["cls"] == "case_type"]
    bearing = {c["patient"] for c in cases if c["gt_tumor_voxels"] > 0}

    def stats(source, condition):
        tumor = _by_patient(source, "dice", condition=condition, cls="tumor")
        hd = _by_patient(source, "hd95_mm", condition=condition, cls="tumor")
        return {
            # M3: the headline is over tumor-bearing cases. Dice on a
            # tumor-free case is 0 or 1 by convention, not a measurement.
            "tumor_dice_tumor_bearing": _mean(tumor[p] for p in tumor if p in bearing),
            "tumor_dice_all_cases": _mean(tumor.values()),
            "tumor_hd95_mm": _mean(hd.values()),
            "tumor_hd95_n_defined": sum(v is not None for v in hd.values()),
            "liver_dice": _mean(_by_patient(source, "dice", condition=condition, cls="liver").values()),
            "liver_whole_dice": _mean(_by_patient(source, "dice", condition=condition, cls="liver_whole").values()),
            "tumor_dice_per_patient": tumor,
        }

    conditions = {c: stats(mc, c) for c in REFINEMENT_CONDITIONS}
    guided = conditions["uncertainty_guided"]["tumor_dice_per_patient"]
    novelty = {}
    for control in CONTROLS:
        other = conditions[control]["tumor_dice_per_patient"]
        diffs = {p: guided[p] - other[p] for p in sorted(guided) if p in bearing}
        novelty[control] = {
            "mean_difference": _mean(diffs.values()),
            "n_better": sum(d > 0 for d in diffs.values()),
            "n_patients": len(diffs),
            "per_patient": diffs,
        }

    seed_sd = {}
    for p in sorted(guided):
        v = [r["dice"] for r in mc if r["patient"] == p and r["condition"] == "raw" and r["cls"] == "tumor"]
        seed_sd[p] = statistics.stdev(v) if len(v) > 1 else None

    return {
        "n_patients": len(cases),
        "n_tumor_bearing": len(bearing),
        "cases": cases,
        "deterministic": stats(det, "raw"),
        "mc_dropout": conditions,
        "guided_minus_control": novelty,
        "mc_seed_sd_raw_tumor_dice": seed_sd,
        "uncertainty_quality": {
            name: {
                "auroc": _mean(_by_patient(mc, "error_uncertainty_auroc", cls=name).values()),
                "sparsification_error": _mean(_by_patient(mc, "sparsification_error", cls=name).values()),
            } for name in UNCERTAINTY_MAPS
        },
    }


def _fmt(value: float | None, spec: str = ".4f") -> str:
    return "n/a" if value is None else format(value, spec)


def summarize(rows: list[dict], checkpoint: dict | None, cfg: ProjectConfig) -> str:
    agg = aggregate(rows)
    lines = ["=" * 78, "CORRECTED EVALUATION SUMMARY", "=" * 78,
             f"{agg['n_patients']} test patients, {agg['n_tumor_bearing']} with tumor. "
             "Seeds averaged within patient."]

    lines.append("\n[M1] Checkpoint stability:")
    if checkpoint and checkpoint.get("tumor_history"):
        lines.append(select_checkpoint(
            checkpoint["tumor_history"], val_interval=cfg.train.val_interval,
            window_epochs=cfg.train.selection_window_epochs,
        ).summary())
    else:
        lines.append("  not available: this checkpoint has no tumor_history "
                     "(v6 stored it only in the *_last.pt file; pass --history-from)")

    header = "  {:20s} {:>17s} {:>15s} {:>9s} {:>11s}".format(
        "condition", "Dice (tumor pts)", "Dice (all pts)", "HD95 mm", "liver Dice")

    def row(name, s):
        return (f"  {name:20s} {_fmt(s['tumor_dice_tumor_bearing']):>17s} {_fmt(s['tumor_dice_all_cases']):>15s} "
                f"{_fmt(s['tumor_hd95_mm'], '.1f'):>9s} {_fmt(s['liver_whole_dice']):>11s}")

    lines += ["\n[M5] Deterministic baseline (no dropout, no refinement):", header,
              row("raw", agg["deterministic"])]
    lines += ["\n[C1, C3] MC dropout with BatchNorm in eval mode, by refinement:", header]
    lines += [row(c, s) for c, s in agg["mc_dropout"].items()]
    lines.append("  (liver Dice counts tumor as liver, as in LiTS; HD95 is over cases where it is defined)")

    lines.append("\n[D1] Novelty check: uncertainty_guided minus each control, tumor Dice, tumor-bearing patients:")
    for control, d in agg["guided_minus_control"].items():
        lines.append(f"  vs {control:17s}: mean {_fmt(d['mean_difference'], '+.4f')}, "
                     f"better in {d['n_better']}/{d['n_patients']} patients")
    lines.append("  (the novelty claim needs a consistent gain over every control; "
                 "a handful of patients cannot establish significance)")

    lines.append("\n[B5] Uncertainty as an error detector (AUROC, 0.5 = uninformative):")
    for name, q in agg["uncertainty_quality"].items():
        lines.append(f"  {name:22s}: AUROC {_fmt(q['auroc'])}, sparsification error {_fmt(q['sparsification_error'])}")

    sds = [v for v in agg["mc_seed_sd_raw_tumor_dice"].values() if v is not None]
    lines.append("\n[M4] SD of raw tumor Dice across MC seeds, largest over patients: "
                 + _fmt(max(sds) if sds else None))

    lines.append("\n[M3] Case-type breakdown (deterministic baseline):")
    for c in agg["cases"]:
        lines.append(f"  case {c['case_id']}: {c['case_label']} "
                     f"(gt_tumor_voxels={c['gt_tumor_voxels']}, pred_tumor_voxels={c['pred_tumor_voxels']})")
    return "\n".join(lines) + "\n"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> str | None:
    """Commit of this code: written into _commit.txt by `git archive`, else asked
    from git, but only if this very file is tracked there."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "_commit.txt")) as f:
            archived = f.read().strip()
        if not archived.startswith("$Format"):
            return archived
        for args in (["ls-files", "--error-unmatch", "evaluate.py"], ["rev-parse", "HEAD"]):
            out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _model_config(ckpt: dict) -> ModelConfig:
    """Architecture stored with the checkpoint, or the default for v6 files."""
    stored = ckpt.get("config", {}).get("model")
    if stored is None:
        return DEFAULT_CONFIG.model
    names = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: tuple(v) if isinstance(v, (list, tuple)) else v
                          for k, v in stored.items() if k in names})


def evaluate_checkpoint(
    checkpoint_path: str,
    data_dir: str,
    output_dir: str,
    cfg: ProjectConfig,
    device: torch.device | str,
    history_from: str | None = None,
) -> dict:
    """Evaluate one checkpoint on the test split and write the result files."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = replace(cfg, model=_model_config(ckpt))
    model = build_model(cfg.model, device=device)
    model.load_state_dict(ckpt["model_state_dict"])

    history = ckpt
    if history_from:
        history = torch.load(history_from, map_location="cpu", weights_only=True)

    cohort = build_cohort(data_dir, cfg.data)
    split = {"train": [case_id(f) for f in cohort.train_files],
             "val": [case_id(f) for f in cohort.val_files],
             "test": [case_id(f) for f in cohort.test_files]}
    if "split" in ckpt and set(split["test"]) & set(ckpt["split"]["train"] + ckpt["split"]["val"]):
        raise ValueError("Leakage: a test case was used to train or select this checkpoint.")

    _, val_transforms = build_transforms(cfg.data, cfg.train)
    rows: list[dict] = []
    for i, fd in enumerate(cohort.test_files):
        print(f"Evaluating patient {i + 1}/{len(cohort.test_files)} (case {case_id(fd)})...",
              file=sys.stderr, flush=True)
        rows += evaluate_patient(model, fd, val_transforms, cfg, device, i, list(cfg.inference.mc_seeds))
        # Rewritten after every patient so a killed session keeps its results.
        write_csv(rows, os.path.join(output_dir, "per_patient_results.csv"))

    result = {
        "provenance": {
            "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "checkpoint": os.path.basename(checkpoint_path),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "checkpoint_epoch": ckpt.get("epoch"),
            # None for v6 files, which did not store their configuration.
            "training_config": ckpt.get("config", {}).get("train"),
            "evaluation_config": {k: v for k, v in cfg.to_dict().items() if k != "train"},
            "split": split,
            "package_version": __version__,
            "git_commit": _git_commit(),
            "torch": torch.__version__, "monai": monai.__version__, "python": platform.python_version(),
            "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else str(device),
        },
        "results": aggregate(rows),
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    summary = summarize(rows, history, cfg)
    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Corrected LiTS evaluation pipeline")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--history-from", default=None,
                        help="checkpoint to read tumor_history from (for v6: the *_last.pt file)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-mc-passes", type=int, default=DEFAULT_CONFIG.inference.n_mc_passes)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_CONFIG.inference.mc_seeds))
    args = parser.parse_args(argv)

    cfg = replace(DEFAULT_CONFIG, inference=replace(
        DEFAULT_CONFIG.inference, n_mc_passes=args.n_mc_passes, mc_seeds=tuple(args.seeds),
    ))
    evaluate_checkpoint(args.checkpoint, args.data_dir, args.output_dir, cfg, args.device, args.history_from)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
