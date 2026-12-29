import numpy as np
import pytest
import torch
from monai.inferers import sliding_window_inference

from bmia_liver_seg.config import InferenceConfig, ModelConfig
from bmia_liver_seg.inference import enable_mc_dropout, mc_dropout_inference
from bmia_liver_seg.model import build_model, count_dropout_modules


def _tiny_model():
    cfg = ModelConfig(channels=(4, 8, 16), strides=(2, 2), dropout=0.2)
    return build_model(cfg, device="cpu")


def test_model_has_dropout_modules():
    model = _tiny_model()
    assert count_dropout_modules(model) > 0


def test_c1_enable_mc_dropout_does_not_touch_batchnorm_running_stats():
    """The core regression test for the most severe audit finding: the
    original `model.train()` MC-dropout call silently overwrote BatchNorm
    running statistics during inference. enable_mc_dropout() must not."""
    torch.manual_seed(0)
    model = _tiny_model()

    bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm3d))
    with torch.no_grad():
        bn.running_mean.fill_(5.0)
        bn.running_var.fill_(9.0)
    before_mean, before_var = bn.running_mean.clone(), bn.running_var.clone()

    x = torch.randn(1, 1, 32, 32, 32) * 0.01 + 50.0  # batch stats far from "trained" stats

    enable_mc_dropout(model)
    with torch.no_grad():
        _ = model(x)

    assert torch.allclose(bn.running_mean, before_mean), "C1 regression: running_mean was modified"
    assert torch.allclose(bn.running_var, before_var), "C1 regression: running_var was modified"


def test_plain_train_mode_DOES_corrupt_batchnorm_stats_documenting_the_original_bug():
    """Not a test of our code -- a permanent, executable record of the bug
    this project audited."""
    torch.manual_seed(0)
    model = _tiny_model()
    bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm3d))
    with torch.no_grad():
        bn.running_mean.fill_(5.0)
        bn.running_var.fill_(9.0)
    before_mean = bn.running_mean.clone()

    x = torch.randn(1, 1, 32, 32, 32) * 0.01 + 50.0
    model.train()  # the original, buggy call
    with torch.no_grad():
        _ = model(x)

    assert not torch.allclose(bn.running_mean, before_mean)


def test_dropout_remains_stochastic_under_the_fix():
    torch.manual_seed(0)
    model = _tiny_model()
    enable_mc_dropout(model)
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert (out1 - out2).abs().mean().item() > 1e-6


def test_enable_mc_dropout_raises_if_model_has_no_dropout():
    cfg = ModelConfig(channels=(4, 8, 16), strides=(2, 2), dropout=0.0)
    model = build_model(cfg, device="cpu")
    # MONAI's UNet uses plain torch.nn.Dropout internally (not Dropout3d)
    # even for 3D data, and inserts it even at p=0.0 -- confirmed by
    # inspection. Simulate "no dropout at all" by stripping them.
    dropout_types = (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)
    for name, module in list(model.named_modules()):
        if isinstance(module, dropout_types):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, torch.nn.Identity())
    with pytest.raises(RuntimeError):
        enable_mc_dropout(model)


def test_mc_running_sums_match_the_stacked_definition():
    cfg = InferenceConfig(sw_roi_size=(16, 16, 16), sw_overlap=0.25, n_mc_passes=5)
    model = _tiny_model()
    x = torch.randn(1, 1, 20, 20, 20)
    res = mc_dropout_inference(model, x, cfg, "cpu", seed=3)

    torch.manual_seed(3)
    with torch.no_grad():
        p = torch.stack([
            torch.softmax(sliding_window_inference(x, cfg.sw_roi_size, cfg.sw_batch_size, model,
                                                   overlap=cfg.sw_overlap), dim=1)[0]
            for _ in range(5)
        ]).double().numpy()
    mean = p.mean(0)
    total = -(mean * np.log(mean + 1e-8)).sum(0)
    per_pass = -(p * np.log(p + 1e-8)).sum(1).mean(0)
    np.testing.assert_allclose(res.mean_prob, mean, atol=1e-6)
    np.testing.assert_allclose(res.predictive_entropy, total, atol=1e-6)
    np.testing.assert_allclose(res.epistemic_uncertainty, total - per_pass, atol=1e-6)


def test_same_seed_reproduces_and_other_seed_differs():
    cfg = InferenceConfig(sw_roi_size=(16, 16, 16), n_mc_passes=2)
    model, x = _tiny_model(), torch.randn(1, 1, 16, 16, 16)
    a, b, c = (mc_dropout_inference(model, x, cfg, "cpu", seed=s).mean_prob for s in (0, 0, 1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_architecture_has_the_v6_parameter_count():
    """v6 printed 9.4M in one cell and 19,223,664 in another; the latter is right."""
    assert sum(p.numel() for p in build_model(ModelConfig()).parameters()) == 19_223_664
