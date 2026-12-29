"""Training loop on tiny synthetic data: wiring, checkpoints and resume."""

import csv
import importlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from bmia_liver_seg.config import DEFAULT_CONFIG, DataConfig, InferenceConfig, ModelConfig, ProjectConfig, TrainConfig
from bmia_liver_seg.data import build_cohort
from bmia_liver_seg.synthetic import make_synthetic_dataset
from bmia_liver_seg.train import lr_factor, train

train_module = importlib.import_module("bmia_liver_seg.train")
evaluate_module = importlib.import_module("bmia_liver_seg.evaluate")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    make_synthetic_dataset(str(data), n_patients=4, seed=0)
    cfg = ProjectConfig(
        data=DataConfig(n_available=4, n_train=2, n_val=1, n_test=1),
        model=ModelConfig(channels=(4, 8), strides=(2,), num_res_units=1),
        train=TrainConfig(patch_size=(16, 16, 16), num_samples_per_volume=2, max_epochs=4,
                          val_interval=2, warmup_epochs=1, augmentation="flip"),
        inference=InferenceConfig(sw_roi_size=(32, 32, 32), sw_overlap=0.25),
    )
    return build_cohort(str(data), cfg.data), cfg


def test_checkpoints_carry_history_config_and_split(setup, tmp_path):
    cohort, cfg = setup
    train(cohort, cfg, str(tmp_path), "cpu")
    for name in ("best.pt", "last.pt"):
        state = torch.load(tmp_path / name, weights_only=True)
        assert state["tumor_history"], "M1 needs the history in every checkpoint"
        assert state["config"] == cfg.to_dict()
        assert set(state["split"]) == {"train", "val", "test"}
    assert state["epoch"] == 4 and len(state["loss_history"]) == 4
    with open(tmp_path / "train_log.csv") as f:
        assert [r["epoch"] for r in csv.DictReader(f)] == ["1", "2", "3", "4"]


def test_time_limit_then_resume_completes_the_schedule(setup, tmp_path):
    cohort, cfg = setup
    first = train(cohort, cfg, str(tmp_path), "cpu", max_hours=0.0)
    assert first["epoch"] == 1
    last = str(tmp_path / "last.pt")
    final = train(cohort, cfg, str(tmp_path), "cpu", resume=last)
    assert final["epoch"] == 4
    assert len(final["loss_history"]) == 4 and len(final["tumor_history"]) == 2
    assert final["scheduler_state_dict"]["last_epoch"] == 4


def test_resume_refuses_a_different_configuration(setup, tmp_path):
    cohort, cfg = setup
    train(cohort, cfg, str(tmp_path), "cpu", max_hours=0.0)
    other = replace(cfg, train=replace(cfg.train, sampling_target="foreground"))
    with pytest.raises(ValueError, match="different configuration"):
        train(cohort, other, str(tmp_path), "cpu", resume=str(tmp_path / "last.pt"))


def test_schedule_matches_the_rates_logged_by_v6():
    """v6 printed the rate after scheduler.step(), i.e. for the next epoch."""
    cfg = DEFAULT_CONFIG.train
    logged = {1: 2.7e-05, 5: 8.0e-05, 14: 2.0e-04, 463: 2.9e-06, 480: 8.4e-07, 500: 0.0}
    for epoch, rate in logged.items():
        assert float(f"{cfg.lr_base * lr_factor(epoch, cfg):.1e}") == pytest.approx(rate, abs=1e-9)


def test_command_lines_train_then_evaluate(setup, tmp_path, monkeypatch):
    """The two commands in the README, with the default config swapped for a tiny one."""
    cohort, cfg = setup
    data = str(Path(cohort.test_files[0]["image"]).parent)
    monkeypatch.setattr(train_module, "DEFAULT_CONFIG", cfg)
    monkeypatch.setattr(evaluate_module, "DEFAULT_CONFIG", cfg)
    run, out = str(tmp_path / "run"), tmp_path / "eval"
    assert train_module.main(["--data-dir", data, "--output-dir", run, "--device", "cpu", "--max-epochs", "2",
                              "--sampling-target", "foreground", "--num-workers", "0"]) == 0
    assert evaluate_module.main(["--data-dir", data, "--checkpoint", f"{run}/best.pt", "--output-dir", str(out),
                                 "--device", "cpu", "--n-mc-passes", "2", "--seeds", "0"]) == 0
    provenance = json.loads((out / "summary.json").read_text())["provenance"]
    assert provenance["training_config"]["sampling_target"] == "foreground"


def test_evaluation_refuses_a_checkpoint_trained_on_a_test_case(setup, tmp_path):
    cohort, cfg = setup
    train(cohort, cfg, str(tmp_path), "cpu", max_hours=0.0)
    state = torch.load(tmp_path / "last.pt", weights_only=True)
    state["split"]["train"] = state["split"]["test"]
    torch.save(state, tmp_path / "leaky.pt")
    data = str(Path(cohort.test_files[0]["image"]).parent)
    with pytest.raises(ValueError, match="Leakage"):
        evaluate_module.evaluate_checkpoint(str(tmp_path / "leaky.pt"), data, str(tmp_path), cfg, "cpu")
