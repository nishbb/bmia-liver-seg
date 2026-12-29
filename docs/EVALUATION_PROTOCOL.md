# Evaluation protocol

Written on 2026-12-29, before any corrected run on real data, so that the
choices below cannot be fitted to the results. Record later changes here with a
date and a reason.

## Runs

| Run | Checkpoint | Purpose |
|---|---|---|
| A | original v6 `best.pt`, if it still exists | effect of the inference and metric fixes alone (C1, C3) |
| B | retrain, `--sampling-target tumor` | the corrected pipeline |
| C | retrain, `--sampling-target foreground` | control for B: is the sampling change (C2) worth anything? |

B and C use the same code, seed and split. C is optional, but without it a
difference between A and B cannot be attributed to C2.

## Fixed choices

- **Split:** 40/6/5 volumes, seed 42, as in v6. Refinement settings are the v6
  values and are not tuned on the test set.
- **Checkpoint:** `best.pt` (highest validation tumor Dice, the v6 rule).
  `last.pt` is evaluated as a sensitivity check.
- **Primary outcome:** tumor Dice averaged over tumor-bearing test patients, MC
  dropout with 50 passes, averaged over seeds 0, 1, 2 within each patient.
- **Novelty question (D1):** paired per-patient difference between guided
  refinement and each control: no refinement, uniform opening, entropy
  threshold alone, small-component filter. The claim is supported only if the
  mean difference is positive against every control and most patients improve.
- **Secondary:** HD95 in mm, liver Dice, and AUROC and sparsification error of
  both uncertainty maps.

## What this design cannot show

Five test patients are too few for a significance claim: even if every patient
improves, a two-sided sign test gives p = 0.0625. Results are reported per
patient, without p-values. One training seed per arm means that a difference
between B and C may be training noise.
