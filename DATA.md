# Data

This repository contains **no CT volumes, segmentations, crops, renderings of
patient images or trained weights**, and none may be added.

## Licence of LiTS17

The Kaggle listing of the archive used here states **CC BY-NC-ND 4.0**
(checked on 2026-12-29). In short: attribution, non-commercial use only, and no
sharing of modified versions. Cropped, resampled or annotated volumes are
modified versions. The licence does allow sharing unmodified copies for
non-commercial purposes, but this project chooses not to: the code is
MIT-licensed and may be used commercially, the data may not, and keeping them
apart avoids confusion. The two sample volumes and the CT figures of the
original course submission are left out for the same reason.

This is a summary, not legal advice. Read the licence before using the data.

## Getting the data

- Kaggle archive used in this project:
  [andrewmvd/liver-tumor-segmentation](https://www.kaggle.com/datasets/andrewmvd/liver-tumor-segmentation)
- Challenge page: [CodaLab 17094](https://competitions.codalab.org/competitions/17094)
- Paper: Bilic et al., "The Liver Tumor Segmentation Benchmark (LiTS)",
  *Medical Image Analysis* 84:102680, 2023,
  [doi:10.1016/j.media.2022.102680](https://doi.org/10.1016/j.media.2022.102680)

The Kaggle archive holds 51 CT volumes and 131 segmentations, which gives 51
usable pairs: 40 training, 6 validation, 5 test. Use this archive alone. The
code stops if it finds a different number of pairs, because the seeded split
would change and test cases could end up in training.

Files must be named `volume-N.nii` and `segmentation-N.nii` (or `.nii.gz`).
Labels: 0 background, 1 liver, 2 tumor.

## What the tests and the demo use

`src/bmia_liver_seg/synthetic.py` generates noise volumes with a spherical
"liver" and a spherical "tumor". They exercise the code and look nothing like
CT. Numbers computed on them are never results.

`tests/data/v6_validation_history.json` holds the 100 validation Dice values
printed by the original notebook. It contains no image data.

## Safety net

`.gitignore` excludes imaging and weight formats, and
`tests/test_repo_hygiene.py` fails if such a file appears anywhere in the git
history.
