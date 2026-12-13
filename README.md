# Speech-Based Detection of Parkinson's Disease: reproduction and leakage-aware evaluation

A reproducible implementation of the voice-biomarker classification study coauthored by
**Md Zakir Hossain** (College of Engineering and Technology, Grand Canyon University), using the
[UCI Parkinsons dataset](https://archive.ics.uci.edu/dataset/174/parkinsons).

Maintainer: [Md Zakir Hossain](https://github.com/MdZakirHossain01)

> **Not for clinical use.** This is an exploratory research model. It must not be used for
> diagnosis or treatment decisions.

## Headline finding

The data holds about six recordings per person. When recordings are split by row, the same person
appears in both training and test. When the split is by speaker, performance falls sharply,
mostly in specificity.

Held-out test, 8 selected features, mean over 5 seeds (percent):

| Model | Row split: accuracy | Row split: specificity | Speaker split: accuracy | Speaker split: specificity | Speaker split: ROC-AUC |
|---|---|---|---|---|---|
| LightGBM | 91.8 | 84.0 | 79.0 | 38.3 | 74.7 |
| Random Forest | 92.8 | 88.0 | 77.5 | 28.3 | 81.4 |
| XGBoost | 92.8 | 86.0 | 81.6 | 43.3 | 79.6 |
| AdaBoost | 86.2 | 82.0 | 75.3 | 43.3 | 74.4 |
| Bagging | 91.3 | 90.0 | 75.2 | 36.7 | 69.0 |
| Decision Tree | 90.3 | 84.0 | 77.5 | 28.3 | 59.9 |
| Logistic Regression | 75.4 | 76.0 | 71.2 | 45.0 | 74.7 |
| Support Vector Machine | 86.7 | 90.0 | 72.0 | 30.0 | 69.1 |
| K-Nearest Neighbor | 87.2 | 92.0 | 74.3 | 41.7 | 64.8 |
| Naive Bayes | 74.4 | 88.0 | 69.1 | 41.7 | 72.7 |
| *Paper, LightGBM* | *98.0* | *95.5* | | | |

Always predicting "Parkinson's" scores 75.4% accuracy on this dataset (147 of 195 recordings).
Speaker-aware accuracy is close to that line, and there are only 8 healthy speakers, so the
estimates are unstable. The paper's reported figures were **not reproduced** under either valid
protocol.

![ROC-AUC by protocol](figures/figure_03_auc_comparison.png)

## Paper

Md Abubakkar, Md Munsur Khan, Md Zakir Hossain, Raqibul Islam, Nazrul Islam Khan, Kamrun Nahar.
*AI in Neurology: Speech-Based Detection of Parkinson's Disease using Machine Learning Models.*
(Manuscript; the publication venue is not recorded here.)

## Quick start

Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,app,notebook]"

python -m parkinsons_voice_ml.cli download    # fetch the UCI file (not stored in this repository)
python -m parkinsons_voice_ml.cli validate    # schema checks and data manifest
python -m parkinsons_voice_ml.cli reproduce --protocol row_level --seed 7
python -m parkinsons_voice_ml.cli run-all     # all protocols, seeds, tables and figures
pytest -q
streamlit run app.py                          # optional results viewer
```

`reproduce` overwrites the result tables with that single run. Use `run-all` to restore the full set.

## Data

| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset 174 (CC BY 4.0) |
| Creator | M. A. Little et al. |
| Recordings | 195 (147 Parkinson's, 48 healthy) |
| Predictors | 22 acoustic measures |
| Target | `status`: 1 = Parkinson's disease (positive class), 0 = healthy |
| Speaker identifier | parsed from the `name` column (`phon_R01_S01_1` is speaker `S01`) |
| Speaker codes | 32 (24 Parkinson's, 8 healthy) |

The paper and the UCI description give 31 people and the paper gives 23 predictors. The file
itself has 32 distinct speaker codes and 22 predictors. The checksum and retrieval time are in
[artifacts/manifests/data_manifest.json](artifacts/manifests/data_manifest.json).

## Method

```
split (by row or by speaker)
  -> [training rows only] correlation filter (|r| > 0.85) -> RFE (8 features)
  -> Min-Max scaling -> SMOTE -> classifier
  -> test rows are transformed only, never resampled
```

![Workflow](figures/figure_02_workflow.png)

**Models:** LightGBM, Random Forest, XGBoost, AdaBoost, Bagging, Decision Tree, Logistic
Regression, Support Vector Machine, K-Nearest Neighbor, Gaussian Naive Bayes. Parameters are in
[configs/models.yaml](configs/models.yaml); library defaults apply where nothing is listed.

Each model is run with all 22 features and with the selected 8. One random-forest ranker drives
RFE for every model. Seeds are 7, 17, 27, 37 and 47.

| Protocol | Split | Purpose |
|---|---|---|
| `row_level` (A) | stratified 80/20 by rows, 10-fold CV | comparable with the paper's description; leaks speakers |
| `speaker_aware` (B) | grouped by speaker, stratified, one fifth held out; grouped CV | preferred estimate of generalisation |
| `smote_before_split` | scaling and SMOTE on all rows, then split | **deliberately leaky diagnostic**, to show what that order does |

In protocol B the number of CV folds is capped by the number of healthy speakers in training, so
it is below 10. The actual count is in table 7.

**Metrics** (positive class = Parkinson's): accuracy; sensitivity TP/(TP+FN); specificity
TN/(TN+FP); precision; F1; ROC-AUC and PR-AUC from continuous scores. Held-out accuracy,
sensitivity and specificity carry 95% Wilson intervals. These treat recordings as independent and
so understate the uncertainty.

## Outputs

| Table | Content |
|---|---|
| `table_01` to `table_05` | provenance, schema, class distribution, descriptives, correlated pairs |
| `table_06_selected_features.csv` | retained features per protocol, seed and model |
| `table_07_cross_validation_metrics.csv` | CV mean and SD |
| `table_08_held_out_test_metrics.csv` | test metrics, confusion counts, intervals, class counts before and after SMOTE |
| `table_09_confusion_matrices.csv` | TN, FP, FN, TP |
| `table_10_paper_vs_recomputed_metrics.csv` | paper value beside each recomputed value |

Figures 1 to 8 are in [figures/](figures/), each with a JSON sidecar holding its source data and
checksum. They are drawn from this repository's results; none is copied from the paper. A full
summary of every model is in [reports/results_summary.md](reports/results_summary.md), and the
differences from the paper are discussed in
[reports/reproducibility_notes.md](reports/reproducibility_notes.md).

## Project layout

```
app.py              results viewer
configs/            project and model settings
src/parkinsons_voice_ml/   config, data, eda, preprocessing, features, models,
                           evaluation, plots, reporting, cli
tests/              offline tests on a synthetic fixture
tables/ figures/ reports/ artifacts/   generated results
notebooks/          overview of the saved tables
```

## Limitations

- 195 recordings from about 31 people, only 8 of them healthy.
- Sustained-vowel features from one recording setup; no external validation cohort.
- A speaker-aware test set holds 6 or 7 people, so one person moves the result a lot.
- No hyperparameter tuning was done, and the paper does not report its settings.

## Attribution and licence

This repository was prepared for Md Zakir Hossain's research project with AI assistance. The
project owner is responsible for reviewing the source data, executing the pipeline, validating the
results, and approving the repository contents.

Code is released under the [MIT License](LICENSE). The dataset is CC BY 4.0 and is downloaded from
UCI, not redistributed here. The licence does not extend to the paper.
