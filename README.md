# Liver tumor segmentation on CT with a 3D U-Net and Monte Carlo dropout uncertainty

> **Status: code audited, corrected and tested on synthetic data. Not validated
> on real data.** The corrected retrain and evaluation on LiTS17 are pending a
> GPU run. The test results of the original submission are invalid and are not
> presented as results here.

A research pipeline, not a medical device. Not for clinical use.

## The problem

Outlining liver tumors on CT by hand is slow, and readers disagree most at the
tumor boundary. A segmentation network gives an answer everywhere but does not
say where it is unsure. This project asks two questions: does Monte Carlo (MC)
dropout show where the network is wrong, and can that information clean up the
prediction?

It began as a graduate course project (CMU BMIA 16-725). An audit then found
errors serious enough to invalidate its test results. This repository contains
the corrected pipeline and the full record: **[CORRECTIONS.md](CORRECTIONS.md)**.

## The idea being tested

After segmentation, tumor voxels are treated according to their uncertainty.
Where entropy is low, small holes are filled. Where it is high, small structures
are removed.

The original submission compared this only with doing nothing. Here it has to
beat four controls: no refinement, the same clean-up applied everywhere, the
uncertainty threshold alone, and the usual removal of small components. If it
does not, that will be reported. The comparison was
[fixed in advance](docs/EVALUATION_PROTOCOL.md).

## Results

| Quantity (LiTS17) | Value | Source |
|---|---|---|
| Test tumor Dice, corrected | TODO: REQUIRES GPU RUN | |
| Guided refinement against the controls | TODO: REQUIRES GPU RUN | |
| Test HD95 in mm | TODO: REQUIRES GPU RUN | |
| Uncertainty as an error detector (AUROC) | TODO: REQUIRES GPU RUN | |
| Validation tumor Dice, original model | 0.47 ± 0.01 | original training log: mean and SD over the last 20 of 100 checkpoints, 6 patients |

The original submission reported 0.61 for the last row. That was the best single
checkpoint of 100, an optimistic choice ([M1](CORRECTIONS.md)).

What the audit established so far:

| Finding | Evidence |
|---|---|
| The original MC dropout code altered the network's normalisation layers during inference | reproduced in a test; on a small synthetic model it cuts tumor Dice from above 0.8 to nearly 0 |
| The original "HD95" was a maximum distance in voxels | tests with known distances |
| Training patches were centred on liver instead of tumor, but this probably mattered little | on two real volumes about 92% of patches contain tumor either way |

## Quick start

No GPU and no data needed. Python 3.10 or newer.

```bash
git clone https://github.com/nishbb/bmia-liver-seg.git
cd bmia-liver-seg
python -m venv .venv && source .venv/bin/activate
pip install -e ".[demo]"
python -m bmia_liver_seg.demo
```

On Windows, activate with `.venv\Scripts\activate`. The demo takes under a
minute on a laptop after installation. It generates synthetic volumes, trains a
tiny network, runs the full evaluation and writes `demo_output/`:

![Synthetic image, ground truth, prediction, entropy and refined prediction](docs/demo.png)

*Synthetic data. It shows that the pipeline runs, not how well it performs.*

Tests:

```bash
pip install -e ".[dev]"
pytest
```

All tests use synthetic data, hand-made arrays or the original validation log.
`requirements-test.txt` lists the exact versions used, and `docker build -t
bmia-liver-seg . && docker run --rm bmia-liver-seg` runs the tests in a
container.

## Method

- **Preprocessing:** resampling to 1.5 x 1.5 x 2.0 mm, intensity window -200 to
  300 HU.
- **Network:** MONAI 3D residual U-Net, 19.2 million parameters, dropout 0.2,
  three classes (background, liver, tumor), Dice plus focal loss.
- **Uncertainty:** 50 stochastic passes. Total uncertainty is the entropy of the
  mean prediction; the epistemic part is the mutual information.
- **Refinement:** closing with radius 2 where entropy is below 0.5 nats, opening
  with radius 4 elsewhere.
- **Evaluation:** Dice, HD95 in mm, uncertainty quality and all controls,
  averaged per patient.

## Reproducing the real results

You need your own copy of LiTS17 ([DATA.md](DATA.md)) and a GPU with about 16 GB.
The original log puts training at about 9 hours on a Tesla T4, and evaluation at
about 4 hours for 5 patients and 3 seeds.

```bash
python -m bmia_liver_seg.train --data-dir /path/to/lits --output-dir runs/tumor
python -m bmia_liver_seg.evaluate --data-dir /path/to/lits \
    --checkpoint runs/tumor/best.pt --output-dir results/tumor
```

`--max-hours` and `--resume` split training over several sessions.
`--sampling-target foreground` trains the control with the original patch
sampling. `notebooks/kaggle_train_evaluate.ipynb` runs all of this on Kaggle; it
has not been run there yet.

## Repository structure

```
src/bmia_liver_seg/
    config.py           all run parameters
    data.py             cohort checks and patient-level split
    transforms.py       preprocessing and patch sampling (C2)
    model.py, train.py  network, loss, training with resume
    inference.py        deterministic and MC dropout inference (C1)
    refinement.py       guided refinement and its controls (D1, D3)
    metrics.py          Dice, HD95 in mm, uncertainty quality (C3, B5)
    model_selection.py  checkpoint stability report (M1)
    evaluate.py         evaluation and provenance record
    synthetic.py        synthetic volumes for tests and demo
    demo.py             the quick start
scripts/                measurements behind CORRECTIONS.md
notebooks/              synthetic demo, Kaggle runner
docs/                   evaluation protocol
results/                empty until the GPU run
```

## Data and licence of the data

No patient data, patient images or trained weights are included. LiTS17 is
licensed CC BY-NC-ND 4.0, separately from this code. See [DATA.md](DATA.md).

## Limitations

- No corrected result on real data yet. The first four rows of the
  results table are open.
- Five test and six validation patients. Even a consistent effect cannot be
  shown to be significant, and one difficult case moves the mean a lot.
- One dataset and one training seed. No external validation.
- The refinement can delete real small lesions: opening removes uncertain
  structures below roughly 13.5 x 13.5 x 18 mm.
- Its threshold and radii were set by hand in the original project and are kept.
- Metrics are computed on the resampled grid, not on the original scans, so they
  are not comparable with the LiTS leaderboard.
- MC dropout is an approximation of model uncertainty and can be confidently
  wrong.
- The importance of the patch sampling fix is unknown beyond two volumes.

## Citation

See [CITATION.cff](CITATION.cff). If you use LiTS17, also cite Bilic et al., "The
Liver Tumor Segmentation Benchmark (LiTS)", *Medical Image Analysis* 84:102680,
2023, [doi:10.1016/j.media.2022.102680](https://doi.org/10.1016/j.media.2022.102680).
The pipeline builds on [MONAI](https://monai.io) and
[SimpleITK](https://simpleitk.org).

## License

Code: [MIT](LICENSE). Data: not included, see [DATA.md](DATA.md).
