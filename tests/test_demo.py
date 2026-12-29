"""The README quick start, end to end, with a shortened schedule."""

import json
from dataclasses import replace

import pytest

from bmia_liver_seg.demo import DEMO_CONFIG, run_demo


def test_demo_runs_and_writes_provenance(tmp_path):
    pytest.importorskip("matplotlib")
    cfg = replace(DEMO_CONFIG, train=replace(DEMO_CONFIG.train, max_epochs=2, val_interval=1),
                  inference=replace(DEMO_CONFIG.inference, n_mc_passes=2))
    run_demo(str(tmp_path), cfg)
    for name in ("demo.png", "summary.txt", "per_patient_results.csv", "best.pt", "last.pt"):
        assert (tmp_path / name).stat().st_size > 0
    prov = json.loads((tmp_path / "summary.json").read_text())["provenance"]
    assert len(prov["checkpoint_sha256"]) == 64
    assert prov["training_config"]["sampling_target"] == "tumor"
    assert not set(prov["split"]["test"]) & set(prov["split"]["train"])
