"""Size of the C1 bug on a small network trained on synthetic data.

    python -m bmia_liver_seg.demo && python scripts/c1_effect_synthetic.py demo_output

Compares MC dropout with the v6 `model.train()` call and with the fix, reusing
one model across patients as v6 did. Synthetic data: shows what the bug can do,
not what it did to the course results.
"""

import copy
import sys

import torch
from monai.inferers import sliding_window_inference

from bmia_liver_seg.data import build_cohort
from bmia_liver_seg.demo import DEMO_CONFIG as CFG
from bmia_liver_seg.inference import enable_mc_dropout
from bmia_liver_seg.metrics import dice_coefficient
from bmia_liver_seg.model import build_model
from bmia_liver_seg.transforms import build_transforms


def main(run_dir: str) -> None:
    state = torch.load(f"{run_dir}/last.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    base = build_model(CFG.model)
    base.load_state_dict(state)
    _, val_tx = build_transforms(CFG.data, CFG.train)
    cohort = build_cohort(f"{run_dir}/synthetic_data", CFG.data)
    items = [val_tx(f) for f in cohort.val_files + cohort.test_files]
    inf = CFG.inference
    for name, switch in (("v6 model.train()", torch.nn.Module.train), ("fixed", enable_mc_dropout)):
        model = copy.deepcopy(base)
        torch.manual_seed(0)
        for i, item in enumerate(items):
            switch(model)
            with torch.no_grad():
                prob = sum(torch.softmax(sliding_window_inference(
                    item["image"][None], inf.sw_roi_size, inf.sw_batch_size, model, overlap=inf.sw_overlap), 1)
                    for _ in range(10))
            pred, gt = prob.argmax(1)[0].numpy(), item["label"].numpy()[0]
            print(f"{name:17s} volume {i}: liver Dice {dice_coefficient(pred, gt, 1):.3f}, "
                  f"tumor Dice {dice_coefficient(pred, gt, 2):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
