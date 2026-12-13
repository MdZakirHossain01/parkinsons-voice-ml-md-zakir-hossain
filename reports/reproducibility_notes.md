# Reproducibility notes

## Verdict

The paper's results were **not reproduced**. No claim of exact reproduction is made: the data
split, seed, model parameters, feature-selection settings and SMOTE placement are not stated
completely enough to match.

## What was verified by running it

- Data: 195 rows, 22 predictors, no missing values, no duplicate rows, 32 speaker codes.
- Three protocols, five seeds, ten models, two feature sets (tables 6 to 10).
- Figures 1 to 8 drawn from those results.

## LightGBM against the paper (selected features, held-out, mean of 5 seeds, percent)

| Metric | Paper | A: row split | B: speaker split | Leaky: SMOTE first |
|---|---|---|---|---|
| Accuracy | 98.0 | 91.8 | 79.0 | 94.6 |
| Sensitivity | 100.0 | 94.5 | 91.3 | 94.0 |
| Specificity | 95.5 | 84.0 | 38.3 | 95.2 |
| F1 | 91.0 | 94.5 | 86.7 | 94.6 |
| ROC-AUC | 97.0 | 97.9 | 74.7 | 98.1 |

## Likely causes of the differences

1. **Speaker overlap.** A row split puts 22 to 27 speakers in both train and test. Removing the
   overlap (protocol B) is the largest change observed.
2. **SMOTE placement.** The paper's workflow figure shows oversampling before the split. Doing that
   lets synthetic neighbours of training rows into the test set, and raises specificity towards the
   reported value. This is consistent with, but does not prove, how the paper's numbers arose.
3. **Seed and split.** With 39 test rows one recording is 2.6 points.
4. **Unreported settings.** Model parameters, number of features kept and the RFE ranker.

## Arithmetic check on the reported values

A stratified 20% hold-out of 195 rows has 39 rows, so a single-split accuracy must be a multiple of
1/39. The paper's 98.00% is not one (38/39 = 97.44%, 39/39 = 100%). The reported values may be
cross-validation averages or come from a different split; the authors should confirm which, ideally
from saved predictions.

## Choices made where the paper is silent

- **Features kept by RFE: 8.** A first run used 12, but only 10 or 11 features survive the 0.85
  correlation filter, so RFE removed nothing. It was lowered so that the step has an effect. The
  value was not tuned against test scores.
- One random-forest ranker (50 trees) for every model.
- Default library parameters apart from those in `configs/models.yaml`.
- The `smote_before_split` protocol was added beyond the specification, as a diagnostic.

## Not available

- External validation data.
- The authors' original split, predictions and trained models.
- A confirmed mapping of speaker codes to the 31 people in the UCI description.

## Software

Versions are pinned in `requirements.txt` and recorded in the data manifest.
`SVC(probability=True)` is deprecated in scikit-learn 1.9; the pinned version still supports it.
