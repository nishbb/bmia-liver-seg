# Corrections to the v6 course submission

What was wrong with the original submission, what was changed, and how strong
the evidence is. "v6" is the submitted notebook `BMIA_Final_v6.ipynb`, which is
not in this repository because its outputs contain CT images.

**No corrected number on real data exists yet.** Items marked
`TODO: REQUIRES GPU RUN` need the LiTS17 cohort and a GPU.

Evidence levels:

- **tested**: shown by an automated test in `tests/`
- **synthetic**: measured on generated volumes, says nothing about CT
- **v6 record**: read from the notebook's saved outputs
- **real, n = 2**: measured on the two LiTS volumes that came with the submission

| ID | Defect | Status of the fix | Effect on real results |
|---|---|---|---|
| C1 | BatchNorm in training mode during MC dropout | tested | TODO: REQUIRES GPU RUN |
| C2 | Crops centred on liver, not on tumor | tested; **importance downgraded** | TODO: REQUIRES GPU RUN (retrain) |
| C3 | "HD95" was the maximum distance, in voxels | tested | TODO: REQUIRES GPU RUN |
| D1 | No control for the refinement step | tested, four controls | TODO: REQUIRES GPU RUN |
| D3 | Removed tumor voxels became background | tested | TODO: REQUIRES GPU RUN |
| B5 | Uncertainty never checked against errors | tested | TODO: REQUIRES GPU RUN |
| M1 | Headline Dice was a single-epoch peak | done, from the v6 record | none needed |
| M2, M8 | Reported numbers and descriptions disagree | done, from the v6 record | none needed |
| M3 | Tumor-free case mixed into the mean | tested | TODO: REQUIRES GPU RUN |
| M4 | MC sampling noise not measured | tested | TODO: REQUIRES GPU RUN |

## Defects that affect the reported test numbers

### C1: `model.train()` during MC dropout changed BatchNorm

v6 switched dropout on with `model.train()`. That also puts every `BatchNorm3d`
layer in training mode. Each layer then normalises with the statistics of the
current window instead of the learned ones, and overwrites the learned ones,
even under `torch.no_grad()`. v6 reused one model for all test patients, so the
change accumulated.

**Fix:** `inference.enable_mc_dropout()` calls `model.eval()` and re-enables only
the dropout modules.

**Evidence**
- *Tested:* one test reproduces the overwriting, one shows the fix prevents it.
  In the audit's example a running mean of 5.0 became 2.4171 after one forward
  pass, and stayed 5.0 with the fix.
- *Synthetic:* on the small network of the demo, the v6 call lowers liver Dice
  from 0.99 to 0.94 and tumor Dice from 0.80-0.86 to 0.00-0.02
  (`scripts/c1_effect_synthetic.py`). So the bug can do serious damage.
- *v6 record:* liver Dice was 0.91 in validation at the selected epoch (eval
  mode) but 0.38 to 0.53 on the test patients (train mode). The same patient also
  gave "HD95" 3.16 in one cell and 226.5 in a later one. Both fit the bug. They
  do not prove it was the cause, since validation and test are different
  patients and MC dropout was unseeded. The first audit stated this as a fact;
  it is a hypothesis until the checkpoint is re-evaluated.

Every v6 test-set number was produced this way and should not be used.

### C2: positive crops were centred on liver, not on tumor

v6 passed the 3-class label to `RandCropByPosNegLabeld`, which treats every
nonzero voxel as positive. The intended 6:1 oversampling of tumor was an
oversampling of liver.

**Fix:** `transforms.DeriveTumorMaskd` builds a tumor-only sampling mask. For
volumes without tumor it falls back to liver; without that, MONAI would crop
them at arbitrary body positions, which the first version of the fix did.

**The importance was overstated.** The first audit rated this critical, based on
4% (v6) against 98% (fixed) of patches containing tumor. That came from a
synthetic volume with a tumor-to-liver ratio of 0.0275%, described as
realistic. The two real volumes have 0.47% and 1.11%, 17 to 40 times more. On
those volumes, with the real patch size (360 patches each):

| Volume | Patches with tumor, v6 | Patches with tumor, fixed | Mean tumor voxels per patch, v6 / fixed |
|---|---|---|---|
| 0 | 92.2% | 91.4% | 686 / 731 |
| 1 | 92.2% | 92.2% | 1953 / 1897 |

*(real, n = 2)* A 96 x 96 x 96 patch covers 144 x 144 x 192 mm, most of a liver,
so a liver-centred patch nearly always contains the tumor. The fix matters only
where patches are small relative to the liver, which a test demonstrates. The
defect may therefore have had little effect, and it is not an established cause
of the slow start of tumor learning in v6.

**TODO: REQUIRES GPU RUN.** `scripts/measure_sampling.py` repeats the
measurement on all 40 training volumes (CPU, minutes). Whether the fix changes
Dice needs two retrains that differ only in `--sampling-target`.

### C3: "HD95" was the maximum distance, in voxels

v6 used `scipy.spatial.distance.directed_hausdorff`, which returns the maximum,
not the 95th percentile, on voxel indices of a 1.5 x 1.5 x 2.0 mm grid. One
stray voxel sets the value.

**Fix:** `metrics.hausdorff_distance_95mm()`, 95th percentile in millimetres.

**Evidence** *(tested)*: known shifts give the right distance along each axis,
and a stray voxel that puts the v6 metric above 60 leaves HD95 at 0.

## Defects that affect the claims

### D1: the refinement step had no control

v6 compared uncertainty-guided refinement with no refinement only. On the
printed example it removed 945 voxels and added 20, so it acts almost purely as
a clean-up, which simpler methods also do.

**Fix:** every evaluation reports four comparisons:

| Control | What it isolates |
|---|---|
| `raw` | refinement at all |
| `morphology_only` | the same opening everywhere, no uncertainty |
| `entropy_only` | the uncertainty threshold, no morphology |
| `component_filter` | the usual removal of small components |

The last two were added in this release. Uniform opening alone is a weak
opponent, because it also erodes confident tumors. A test in the first version
claimed to show that guided and uniform refinement differ but compared only
array shapes; it now checks the voxels.

A known drawback of the method *(tested)*: opening with radius 4 deletes any
uncertain lesion that cannot contain a ball about 13.5 x 13.5 x 18 mm in size.
Real small tumors can be lost.

**TODO: REQUIRES GPU RUN.** A result close to zero would mean that the
uncertainty adds nothing, and will be reported as such.

### D3: removed tumor voxels were labelled background

They are now labelled liver *(tested)*. A false positive outside the liver is
still wrong after this change.

### B5: the uncertainty map was never checked

v6 reported only that entropy ranged from 0 to 1.0986. That is ln 3, the maximum
of the formula for three classes, not a finding.

**Fix:** AUROC of uncertainty as an error detector, and sparsification error,
for total entropy and for its epistemic part. The first version of this fix
scored only voxels inside the true liver and so ignored false positives outside
it. The region is now the union of true and predicted liver and tumor. It also
computed the epistemic map without ever evaluating it.

**TODO: REQUIRES GPU RUN.**

## Reporting errors

### M1: the headline validation Dice was a peak

*(v6 record, tested)* The reported 0.6104 is the highest of 100 validation
checkpoints, at epoch 400. The neighbours score 0.5214 and 0.4830.

| | Validation tumor Dice |
|---|---|
| Mean of the last 20 checkpoints (epochs 405 to 500) | **0.4739 ± 0.0147** |
| Maximum over 100 checkpoints | 0.6104 |

The ± is the standard deviation across checkpoints, not a confidence interval.
Both values come from 6 patients. The v6 best checkpoint did not store its
validation history, so this report would have been silently missing for it;
training now stores the history in every checkpoint, and `evaluate.py` says so
when there is none.

### M2, M8: numbers and descriptions that disagree

- README and history document: mean refined Dice 0.5838 (+10.2%). The notebook
  and the per-patient table give 0.5868 (+10.8%).
- The history document says the tumor-free patient was left out of the mean and
  gives 0.5298 as the raw mean over 4 patients. 0.5298 is the mean over all 5,
  counting that patient as 0. Over 4 patients the same table gives 0.6623 raw
  and 0.7335 refined. Neither is valid, because of C1.
- The history document lists tumor voxel counts per test patient. No saved v6
  output contains them.
- The README describes sample volume 1 as "liver only". Its segmentation has
  7,194 tumor voxels.
- One notebook cell prints 9.4M parameters, another 19,223,664. The second is
  right *(tested)*.
- A code comment in the first audit spoke of 131 volume pairs. The archive holds
  51 volumes and 131 segmentations, hence 51 pairs.

### M3: a tumor-free case in the mean

Dice for a patient without tumor is 0 or 1 by convention. The headline is now
the mean over tumor-bearing patients, with the mean over all patients beside it
and every case classified (detected, missed, false positive, correctly empty).

### M4: MC sampling noise

Inference is seeded and repeated with several seeds. Seeds are averaged within a
patient before averaging over patients. The first version counted 5 patients x 3
seeds as 15 observations.

## Other changes

- **Memory:** v6 kept all 50 probability volumes, about 9.5 GB for one test
  patient and twice that while stacking. Running sums give the same result
  *(tested)*.
- **Cohort check:** the code stops if the number of pairs is not the expected
  one, because the seeded split would change silently.
- **torch pin:** torch 2.16.0 breaks `import monai` (MONAI 1.6.2 needs
  `torch.jit.interface`, which was removed). 2.13.0 and 2.15.0 work.

## Checked and found sound

- The split is by patient, so no patient is in two sets *(tested)*.
- Preprocessing uses fixed constants, no statistics from the data.
- The network architecture is unchanged.
