# Experiments and results

A record of every model result and every Zindi submission. The newest entry goes at the top of each table.
Background: [PLAN.md](PLAN.md) · [DATA.md](DATA.md) · [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)

**Conventions**
- **Positive class = stressed** (`liquidity_stress_next_30d = 1`). Scores are for predicting stress.
- **Primary metric: ROC-AUC.** Decided on 2026-12-18. Models are chosen on ROC-AUC, reported as the cross-validation mean ± std across folds once the CV framework exists. Zindi's official metric is still to be confirmed; if it differs, we revisit this.
- Precision and recall at a 0.5 threshold are *not* used to choose models, because they depend on the threshold. Accuracy is not used, since a constant "not stressed" prediction scores 0.85.
- Secondary metrics (proposed, not yet decided): PR-AUC, log loss, Brier score, calibration, precision/recall in the top 10%/20%, and ROC-AUC per segment.
- Each entry states its validation setup. Scores are only comparable within the same setup.

## Summary

| ID | Date | Model | Features | Validation | ROC-AUC | Public LB | Notes |
|---|---|---|---|---|---|---|---|
| E000 | 2026-12-18 | Logistic regression (Zindi starter) | 189 (raw + one-hot) | Single 80/20 stratified row split, seed 42 | **0.7532** | not submitted | Reference baseline |

## Submissions to Zindi

| Date | File | Experiment | Local score | Public LB | Notes |
|---|---|---|---|---|---|
| – | – | – | – | – | None yet. `submissions/starter_baseline_lr.csv` (E000) is ready but has not been submitted |

---

## E000: Zindi starter baseline (logistic regression)

**Purpose:** reproduce Zindi's starter notebook without changing it, to get a reference score.

**Notebook:** [notebooks/starter_baseline.ipynb](../notebooks/starter_baseline.ipynb), an executed copy of `StarterNotebook.ipynb`. It needed two compatibility changes to run; neither affects the model, split or scoring:
1. Seaborn isn't installed, so its 3 plotting calls were replaced with matplotlib.
2. `pd.set_option("future.infer_string", False)`. Our env has pandas 3, and the notebook detects categorical columns with `dtype == "object"`.

**Setup**
| Item | Value |
|---|---|
| Features | All 182 raw features; the 5 categoricals are one-hot encoded (`drop_first=True`), giving **189 columns** |
| Preprocessing | Median imputation (does nothing, since there are no missing values), then `StandardScaler` |
| Model | `LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=100)` |
| Validation | One `train_test_split(test_size=0.2, stratify=y, random_state=42)`: 32,000 train / 8,000 validation rows. **Split by row, so a customer's rows can fall on both sides** |
| Final model | Refit on all 40,000 train rows to predict the test set |
| Runtime | About 14 s for the whole notebook |

**Validation results (8,000 rows: 6,800 not stressed, 1,200 stressed)**

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.7532** |
| PR-AUC (average precision) | 0.3555 (base rate 0.15) |
| Log loss | 0.5948 |
| Train ROC-AUC (same split, training rows) | 0.7698 |

At a 0.5 threshold (for reference only; submissions are raw probabilities):

| | Predicted not stressed | Predicted stressed |
|---|---|---|
| **Actually not stressed** (6,800) | 4,680 (TN) | 2,120 (FP) |
| **Actually stressed** (1,200) | 360 (FN) | 840 (TP) |

- Recall (stressed) = 0.70. Precision (stressed) = 0.28. Accuracy = 0.69.

**Submission file:** `submissions/starter_baseline_lr.csv` has 30,000 rows, IDs that match `SampleSubmission.csv`, and no NaNs. Predictions range from 0.0 to 1.0, with a mean of 0.43.

**Observations**
- **Train and validation AUC are close (0.770 vs. 0.753),** so the model isn't overfitting much. It is limited by being linear on raw, skewed features.
- **The probabilities are not calibrated.** The mean prediction is 0.43 on validation against a true rate of 0.15, because of `class_weight="balanced"`. This doesn't affect ROC-AUC, but it explains the high log loss and would matter if the metric is log loss.
- **The permutation importance in the notebook uses accuracy, not AUC.** That's the default when no `scoring` is given. It ranks `m5/m4/m6_daily_avg_bal` highest, then `segment_MVC` and the m1–m3 withdrawal counts. Correlated features make this ranking unreliable, so treat it as a hint only.

**Limitations of this score**
- **A single split** means we don't know how much the score varies. Cross-validation is needed to get a mean ± std.
- **The row-level split puts the same customers in both train and validation** (each customer has 4 train rows). That mirrors the real test set, where every test customer is also in train. But it includes some "recognise the customer" effect; see DATA.md section 5.1.
