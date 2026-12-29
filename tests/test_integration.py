"""End-to-end test of the corrected pipeline: cohort -> transforms -> model
-> deterministic + MC-dropout inference -> all three refinement conditions
-> metrics -> CSV. Runs on tiny synthetic data with an untrained model on
CPU, purely to prove the wiring is correct end-to-end; the metric values
themselves are meaningless (random weights) and must never be quoted as a
result.
"""

import warnings

import torch

from bmia_liver_seg.config import (
    DataConfig,
    InferenceConfig,
    ModelConfig,
    ProjectConfig,
    RefinementConfig,
    TrainConfig,
)
from bmia_liver_seg.data import build_cohort
from bmia_liver_seg.evaluate import evaluate_patient, summarize, write_csv
from bmia_liver_seg.model import build_model
from bmia_liver_seg.synthetic import make_synthetic_dataset
from bmia_liver_seg.transforms import build_transforms

warnings.filterwarnings("ignore")


def _tiny_cfg() -> ProjectConfig:
    return ProjectConfig(
        data=DataConfig(n_available=6, n_train=3, n_val=1, n_test=2, split_seed=42),
        model=ModelConfig(channels=(4, 8, 16), strides=(2, 2), dropout=0.2),
        train=TrainConfig(patch_size=(32, 32, 16)),
        inference=InferenceConfig(
            sw_roi_size=(32, 32, 16), sw_overlap=0.5, sw_batch_size=1,
            n_mc_passes=3, mc_seeds=(0, 1),
        ),
        refinement=RefinementConfig(),
    )


def test_full_pipeline_runs_end_to_end(tmp_path):
    data_dir = str(tmp_path / "data")
    make_synthetic_dataset(data_dir, n_patients=6, seed=1)

    cfg = _tiny_cfg()
    device = torch.device("cpu")
    model = build_model(cfg.model, device=device)
    ckpt = {"model_state_dict": model.state_dict(), "tumor_history": [0.1, 0.2, 0.15, 0.22, 0.19]}

    cohort = build_cohort(data_dir, cfg.data)
    assert len(cohort.test_files) == 2

    _, val_tx = build_transforms(cfg.data, cfg.train)

    all_rows = []
    for i, fd in enumerate(cohort.test_files):
        rows = evaluate_patient(model, fd, val_tx, cfg, device, i, seeds=list(cfg.inference.mc_seeds))
        all_rows.extend(rows)

    assert len(all_rows) > 0

    out_csv = str(tmp_path / "out" / "per_patient_results.csv")
    write_csv(all_rows, out_csv)
    import os
    assert os.path.exists(out_csv)

    summary = summarize(all_rows, ckpt, cfg)
    assert "CORRECTED EVALUATION SUMMARY" in summary
    assert "[M1] Checkpoint stability" in summary
    assert "[D1] Novelty check" in summary
    assert "[M3] Case-type breakdown" in summary

    conditions_seen = {r["condition"] for r in all_rows if "condition" in r}
    assert {"raw", "morphology_only", "uncertainty_guided", "uncertainty_quality"}.issubset(conditions_seen)
