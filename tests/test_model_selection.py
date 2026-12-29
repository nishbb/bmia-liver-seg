import json
from pathlib import Path

import pytest

from bmia_liver_seg.model_selection import select_checkpoint


def test_select_checkpoint_basic():
    history = [0.1, 0.2, 0.15, 0.5, 0.2, 0.22, 0.19]  # 0.5 is a one-off spike
    report = select_checkpoint(history, val_interval=5, window_epochs=15)
    assert report.best_value == 0.5
    assert report.best_epoch == 20  # 4th checkpoint * 5
    assert report.windowed_mean < report.best_value


def test_select_checkpoint_empty_raises():
    with pytest.raises(ValueError):
        select_checkpoint([], val_interval=5)


def test_m1_v6_headline_is_a_spike():
    """Audit finding M1 against the validation log of the v6 notebook."""
    log = json.loads((Path(__file__).parent / "data" / "v6_validation_history.json").read_text())
    assert len(log["tumor_dice"]) == 100
    report = select_checkpoint(log["tumor_dice"], val_interval=5, window_epochs=100)
    assert report.best_value == pytest.approx(0.6104, abs=1e-4)
    assert report.best_epoch == 400
    assert report.windowed_mean == pytest.approx(0.4739, abs=1e-4)
    assert report.windowed_std == pytest.approx(0.0147, abs=1e-4)
