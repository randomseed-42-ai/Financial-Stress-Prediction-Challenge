# Experiments and results

A record of every model result and every Zindi submission. The newest entry goes at the top of each table.
Background: [PLAN.md](PLAN.md) · [DATA.md](DATA.md) · [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)

**Conventions**
- **Positive class = stressed** (`liquidity_stress_next_30d = 1`). Scores are for predicting stress.
- **Primary metric: ROC-AUC.** Decided on 2026-12-18. Models are chosen on ROC-AUC, reported as the cross-validation mean ± std across folds once the CV framework exists. Zindi's official metric is still to be confirmed; if it differs, we revisit this.
- Precision and recall at a 0.5 threshold are *not* used to choose models, because they depend on the threshold. Accuracy is not used, since a constant "not stressed" prediction scores 0.85.
- Secondary metrics (proposed, not yet decided): PR-AUC, log loss, Brier score, calibration, precision/recall in the top 10%/20%, and ROC-AUC per segment.
- Each entry states its validation setup. Scores are only comparable within the same setup.
- **Standard validation (from E001):** "CV 5×3" means row-level `StratifiedKFold`, 5 folds × seeds 42/43/44 (15 folds), reported as the fold mean ± std. "Grouped" is the same with `StratifiedGroupKFold` by customer. With a fold std of about 0.005, differences below about 0.003 are noise.

## Summary

| ID | Date | Model | Features | Validation | ROC-AUC | Public LB | Notes |
|---|---|---|---|---|---|---|---|
| E003 | 2026-12-18 | XGBoost defaults (depth 6), lr 0.1 + early stopping | 221 = raw + B1 + B2 | CV 5×3 | 0.8814 ± 0.0052 (grouped 0.8809) | not submitted | −0.0051 vs LightGBM E002c, **0/15 folds better**; train AUC 0.997 |
| E002c | 2026-12-18 | LightGBM (as E001) | 221 = raw + B1 + B2 | CV 5×3 | 0.8865 ± 0.0051 (grouped 0.8868) | not submitted | Δ +0.0047 vs E001, 14/15 folds |
| E002b | 2026-12-18 | LightGBM (as E001) | 192 = raw + B2 (liquidity buffer) | CV 5×3 | 0.8795 ± 0.0062 | – | Δ −0.0023, 5/15 folds: **worse** |
| E002a | 2026-12-18 | LightGBM (as E001) | 211 = raw + B1 (cash flow) | CV 5×3 | **0.8874 ± 0.0053** | – | **Δ +0.0056, 15/15 folds**: best so far |
| E001 | 2026-12-18 | LightGBM, default params + early stopping | 182 raw (native categoricals) | CV 5×3 | **0.8818 ± 0.0045** (grouped 0.8823 ± 0.0046) | not submitted | Tree baseline; train AUC 0.990 |
| E000-CV | 2026-12-18 | Logistic regression (Zindi starter) | 189 (raw + one-hot) | CV 5×3 | 0.7561 ± 0.0075 (grouped 0.7560 ± 0.0067) | not submitted | Starter re-scored on the standard folds |
| E000 | 2026-12-18 | Logistic regression (Zindi starter) | 189 (raw + one-hot) | Single 80/20 stratified row split, seed 42 | **0.7532** | not submitted | Reference baseline |

## Submissions to Zindi

| Date | File | Experiment | Local score | Public LB | Notes |
|---|---|---|---|---|---|
| – | – | – | – | – | None yet. Ready but not submitted: `submissions/e001_lgbm_baseline.csv` (E001), `submissions/e002c_lgbm_b1_b2.csv` (E002c), `submissions/e003_xgb_b1_b2.csv` (E003) and `submissions/starter_baseline_lr.csv` (E000) |

---

## E003: XGBoost on raw + B1 + B2

**Purpose:** compare XGBoost with LightGBM on the same features, at the user's request (2026-12-18).
**Notebook:** [notebooks/04_xgb_b1_b2.ipynb](../notebooks/04_xgb_b1_b2.ipynb). It runs in about 170 s.

**Model:** XGBoost 3.4.2 with library defaults:
- `max_depth=6`, `min_child_weight=1`, no subsampling
- `learning_rate=0.1` (as LightGBM; XGBoost's own default is 0.3)
- `tree_method="hist"`, `n_estimators=2000`, early stopping after 100 rounds on the validation-fold AUC
- native categoricals and NaN handling
- `random_state` = CV seed, `n_jobs=4`

A rerun gives identical predictions. The validation folds are the same row CV 5×3 as E001 and E002, so the comparison is paired.

**Results**
| Comparison | ROC-AUC | E003 − other (paired mean ± std) | Folds E003 better | p (paired t) |
|---|---|---|---|---|
| E003 XGBoost raw + B1 + B2 | 0.8814 ± 0.0052 | – | – | – |
| vs E002c LightGBM raw + B1 + B2 | 0.8865 ± 0.0051 | −0.0051 ± 0.0018 | **0/15** | < 0.001 |
| vs E001 LightGBM raw | 0.8818 ± 0.0045 | −0.0004 ± 0.0029 | 7/15 | 0.59 |

E003 grouped: 0.8809 ± 0.0048.

**Observations**
- **With default settings, XGBoost is clearly below LightGBM on the same features**, and level with LightGBM on raw features only.
- **XGBoost overfits more:** train AUC 0.997 vs. 0.988, and 282 trees vs. 183. Depth-6 trees with `min_child_weight=1` aren't tuned. **Tuning wasn't tested** and could change the ranking.
- **Same feature reliance as LightGBM:** the top 4 are `bal_max_drawdown` and `out_in_ratio_m1/m3/m2`. Gain shares: B1 32.6%, B2 14.8%, raw 52.6% (LightGBM: 35.4 / 15.0 / 49.6).
- **The predictions differ somewhat from LightGBM's:** out-of-fold Pearson 0.93–0.94. A simple average of the two scored about +0.001 to +0.002 above LightGBM on pooled out-of-fold predictions. This is an illustration only: ensembling isn't decided or validated.
- **Prediction scale varies across folds:** XGBoost's pooled out-of-fold AUC (0.874–0.882) is below its per-fold mean, especially for seed 44.

**Decision pending (user):** how to treat XGBoost:
- **(a)** keep LightGBM as the main model and park XGBoost (Claude's recommendation for now), or
- **(b)** tune XGBoost later in the tuning phase, or
- **(c)** keep XGBoost as an ensemble candidate.

**Files:** `submissions/e003_xgb_b1_b2.csv` (not submitted). OOF predictions and fold scores are in `outputs/e003_*`.

---

## E002: Feature blocks 1 (cash-flow health) and 2 (liquidity buffer)

**Purpose:** test the first two approved feature blocks against E001.
**Notebook:** [notebooks/03_fe_block1_2.ipynb](../notebooks/03_fe_block1_2.ipynb). Definitions are in `src/features.py`. It runs in about 140 s.

**Features**
- **B1, cash-flow health (29):** inflow (received + deposit + bank transfer) and outflow (withdraw + send + paybill + merchant), using `total_value`.
  - Per month: inflow, outflow, net flow, outflow/inflow.
  - Over 6 months: totals, cumulative net flow, outflow/inflow, number of negative-net months.
- **B2, liquidity buffer (10):** runway (balance ÷ outflow) per month and over 6 months, minimum balance, maximum balance drawdown (m6 → m1), balance CV.
- Ratios with a zero denominator are NaN.

**Model:** identical to E001 (LightGBM defaults + early stopping), on the same row CV 5×3 folds. The comparison is paired, fold by fold.

**Results**
| Experiment | Features | ROC-AUC | Δ vs E001 (paired mean ± std) | Folds improved | p (paired t) |
|---|---|---|---|---|---|
| E002a raw + B1 | 211 | **0.8874 ± 0.0053** | **+0.0056 ± 0.0022** | **15/15** | < 0.001 |
| E002b raw + B2 | 192 | 0.8795 ± 0.0062 | −0.0023 ± 0.0039 | 5/15 | 0.037 |
| E002c raw + B1 + B2 | 221 | 0.8865 ± 0.0051 | +0.0047 ± 0.0026 | 14/15 | < 0.001 |

E002c grouped: 0.8868 ± 0.0047.

**Observations**
- **B1 is a clear gain. B2 slightly hurts,** even though `bal_max_drawdown` is the strongest single feature (univariate AUC 0.637, versus 0.427 for the best raw feature) and ranks #1 by gain in E002c. The trees can already approximate it from the 6 raw balances, and the runway features mix flows with balances, which don't reconcile (net flow vs. balance change: Spearman ≈ 0).
- In E002c, the new features take 50% of the total gain (B1 35%, B2 15%). The top ones are `bal_max_drawdown`, then `out_in_ratio_m1/m3/m2`.
- **The direction flips between recent and older months.** A high outflow/inflow, low net flow or low runway in **m1–m3** goes with *more* stress, while in **m4–m6** the effect is weakly reversed. Inflow matters only in m1–m3. So the signal is a recent change relative to earlier months, which motivates block 3 (trend).

**Decision pending (user):** keep B1 only, or B1 plus `bal_max_drawdown`/`bal_cv`, then go on to block 3.
**Files:** `submissions/e002c_lgbm_b1_b2.csv` (not submitted). OOF predictions are in `outputs/`.

---

## E001: LightGBM baseline on raw features

**Purpose:** a tree-model reference score before any feature engineering, under the approved validation scheme.

**Notebook:** [notebooks/02_lgbm_baseline.ipynb](../notebooks/02_lgbm_baseline.ipynb), using `src/` (config, data, cv). It runs in about 60 s.

**Setup**
| Item | Value |
|---|---|
| Features | All 182 raw columns, with `ID` dropped. The 5 categoricals use pandas `category` with fixed levels and LightGBM's native categorical handling. No transforms, no clipping |
| Model | `LGBMClassifier` with defaults (learning rate 0.1, 31 leaves) and `n_estimators=2000`. Early stopping after 100 rounds on the validation fold's AUC. `deterministic=True`, `force_row_wise=True`, `n_jobs=4`, `random_state` = CV seed |
| Validation | CV 5×3 (row), plus grouped by customer as a check |
| Test predictions | Average of the 15 row-scheme fold models |
| Reproducibility | Rerunning a fold gives identical predictions (verified) |

**Results**
| Model | Validation | ROC-AUC mean ± std (15 folds) | Min – max | OOF AUC | Train AUC | Trees (mean) |
|---|---|---|---|---|---|---|
| **LightGBM** | row | **0.8818 ± 0.0045** | 0.8746 – 0.8908 | 0.8817 | 0.990 | 195 |
| LightGBM | grouped | 0.8823 ± 0.0046 | 0.8692 – 0.8895 | 0.8820 | 0.991 | 202 |
| Starter LR | row | 0.7561 ± 0.0075 | 0.7368 – 0.7649 | 0.7560 | 0.769 | – |
| Starter LR | grouped | 0.7560 ± 0.0067 | 0.7402 – 0.7668 | 0.7560 | 0.769 | – |

**Submission file:** `submissions/e001_lgbm_baseline.csv` has 30,000 rows and IDs that match the sample submission. Raw probabilities have a mean of 0.141 and range 0.002–0.994. Not yet submitted.

**Observations**
- **+0.126 AUC over the starter LR** on the same folds.
- **Row and grouped CV agree** (0.8818 vs. 0.8823). The model doesn't rely on recognising customers, and row-level CV is a safe estimate.
- **The predictions are well scaled without any rebalancing:** the mean test prediction is 0.141, against a 15% base rate.
- **Large overfitting gap** (train 0.990 vs. validation 0.882). The default LightGBM settings fit the training folds almost perfectly, so regularisation and tuning should help.
- **Gain importance:**
  - By group: balances 32%, deposits 18%, withdrawals 13%, money received 13%, bank transfers 6%, sending 5%, paybill 5%, merchant 4%, profile 2%.
  - By metric: `total_value` 38%, balance 32%, `highest_amount` 12.5%, `volume` 10.5%, counterparties 4.8%.
  - By month: m1–m3 about 19% each, m4–m6 13–15% each.
- **Caveat:** early stopping picks the tree count on the validation fold, which is slightly optimistic. The effect is small at about 200 trees, but should be removed (fixed tree count or an inner split) before final model selection.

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
