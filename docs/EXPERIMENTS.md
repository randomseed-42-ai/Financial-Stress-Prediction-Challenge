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
| E006 | 2026-12-18 | **LightGBM tuned** (Optuna, 60 trials): lr 0.0234, 11 leaves, min_child_samples 14 | 239 = kept set (raw + B1 + B3 + B4 + B5) | CV 5×3 | **0.9159 ± 0.0043** (grouped 0.9157) | not submitted | **Best so far.** +0.0026 vs E004b, 15/15 folds; +0.0024 on the seeds not used for tuning |
| E005c | 2026-12-18 | LightGBM (as E001) | 291 = kept set + B7a + B7b + B7c | CV 5×3 | 0.9140 ± 0.0045 (grouped 0.9135) | not submitted | +0.0007 vs E004b, 9/15 folds: inside noise |
| E005b | 2026-12-18 | LightGBM (as E001) | 275 = kept set + B7a + B7b | CV 5×3 | 0.9138 ± 0.0044 | – | +0.0006 vs E004b, 13/15 folds (p = 0.012): tiny |
| E005a | 2026-12-18 | LightGBM (as E001) | 256 = kept set + B7a (windows) | CV 5×3 | 0.9133 ± 0.0039 | – | +0.0001, 7/15 folds: no gain |
| E004c | 2026-12-18 | LightGBM (as E001) | 250 = raw + B1 + B3 + B4 + B5 + B6 | CV 5×3 | 0.9132 ± 0.0042 | – | B6 red flags add nothing: −0.0001 vs E004b, 7/15 folds |
| E004b | 2026-12-18 | LightGBM (as E001) | 239 = raw + B1 + B3 + B4 + B5 | CV 5×3 | **0.9132 ± 0.0042** (grouped 0.9134) | not submitted | **Best so far.** +0.0258 vs E002a, 15/15 folds; train AUC 0.955, about 62 trees |
| E004a | 2026-12-18 | LightGBM (as E001) | 227 = raw + B1 + B3 (trend) | CV 5×3 | 0.9104 ± 0.0044 | – | **+0.0230 vs E002a, 15/15 folds** |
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
| – | – | – | – | – | None yet. Ready but not submitted: `submissions/e001_lgbm_baseline.csv` (E001), `submissions/e002c_lgbm_b1_b2.csv` (E002c), `submissions/e003_xgb_b1_b2.csv` (E003), `submissions/e004b_lgbm_b1_to_b5.csv` (E004b), `submissions/e005c_lgbm.csv` (E005c), `submissions/e006_lgbm_tuned.csv` (E006, best) and `submissions/starter_baseline_lr.csv` (E000) |

---

## E006: LightGBM tuning with Optuna

**Purpose:** tune LightGBM on the kept feature set (239 features). Approved 2026-12-18.
**Notebook:** [notebooks/07_tune_lgbm_optuna.ipynb](../notebooks/07_tune_lgbm_optuna.ipynb).
- The search takes about 31 minutes. The study is stored in `outputs/optuna/e006_lgbm.db` (gitignored).
- A re-run reloads the study and takes about 2 minutes. Without the database it repeats the same seeded search.

**Setup**
- **Search space:** `learning_rate` 0.01–0.1 (log), `num_leaves` 7–127 (log), `min_child_samples` 10–300 (log), `feature_fraction` 0.3–1.0, `bagging_fraction` 0.5–1.0 (`bagging_freq` 1), `lambda_l1`/`lambda_l2` 0.001–10 (log).
- **Search:** TPE sampler `seed=42`, run sequentially, 60 trials, median pruner (none pruned). Trial 0 is the default setup.
- **Scoring:** each trial = mean AUC over the 5 folds of seed 42. The best setting is confirmed on all 15 folds, paired with E004b.
- **Fixed:** `n_estimators` 5000, **early stopping after 200 rounds** (was 100), deterministic, `n_jobs` 4.

**Best parameters (trial 57):** `learning_rate` 0.02337, `num_leaves` 11, `min_child_samples` 14, `feature_fraction` 0.8479, `bagging_fraction` 0.9872, `lambda_l1` 0.27411, `lambda_l2` 1.66538.

**Results**
| Folds | E004b (defaults) | E006 (tuned) | Δ (paired mean ± std) | Folds improved |
|---|---|---|---|---|
| All 15 | 0.9132 | **0.9159 ± 0.0043** | +0.0026 ± 0.0010 (p < 0.001) | 15/15 |
| Seed 42 (used for tuning) | 0.9132 | 0.9163 | +0.0031 | 5/5 |
| Seeds 43 + 44 (not used for tuning) | 0.9132 | 0.9157 | +0.0024 | 10/10 |

- E006 grouped: 0.9157 ± 0.0044.
- Train AUC 0.944 (E004b 0.955); 663 trees on average (E004b 62).

**Observations**
- **A flat optimum:** the top 10 trials are within 0.0003 (0.9160–0.9163). The search had settled by about trial 25.
- **fANOVA importance:** `min_child_samples` 42%, `num_leaves` 35%; the other five parameters 2–7% each.
- **Best region:** 10–15 leaves, 10–30 rows per leaf, lr 0.02–0.03 (500–760 trees). Large leaf sizes (> 50) or large trees (> 30 leaves) score worse.
- **About +0.0003 of the gain comes from the longer early-stopping patience** (trial 0: 0.9135 vs. E004b seed 42: 0.9132). The rest comes from the parameters.
- **Remaining gap to the 0.95 target: 0.034.** More tuning is unlikely to close it.

**Decision pending (user):** adopt the tuned parameters as the new standard model, and the next step.
**Files:** `submissions/e006_lgbm_tuned.csv` (not submitted). OOF predictions, fold scores and the trials table are in `outputs/e006_*` and `outputs/optuna/`.

---

## E005: Finer trend features (B7)

**Purpose:** test more trend features on top of the kept set, raw + B1 + B3 + B4 + B5 (E004b). Approved 2026-12-18.
**Notebook:** [notebooks/06_fe_block7_trends.ipynb](../notebooks/06_fe_block7_trends.ipynb). It runs in about 100 s.
**Features:**
- **B7a windows (17):** inflow, outflow and balance compared as m1 vs m2, m1 vs mean(m2–6), mean(m1–2) vs mean(m3–6), plus slopes over m3→m1 and over 6 months; changes in burn rate and net flow.
- **B7b channel trends (19):** value trends for all 7 channels.
- **B7c activity trends (16):** trends in counts and counterparties.

**Model:** identical to E001–E004, cumulative, paired with E004b. The E004b re-run matched the stored run exactly.

**Results**
| Experiment | Features | ROC-AUC | Δ vs E004b (paired mean ± std) | Folds better | Step vs previous |
|---|---|---|---|---|---|
| E004b kept set | 239 | 0.9132 ± 0.0042 | – | – | – |
| E005a + B7a | 256 | 0.9133 ± 0.0039 | +0.0001 ± 0.0009 | 7/15 | +0.0001 |
| E005b + B7a + B7b | 275 | 0.9138 ± 0.0044 | +0.0006 ± 0.0008 | 13/15 (p = 0.012) | +0.0005, 11/15 |
| E005c + B7a + B7b + B7c | 291 | 0.9140 ± 0.0045 | +0.0007 ± 0.0012 | 9/15 | +0.0001, 6/15 (p = 0.58) |

E005c grouped: 0.9135 ± 0.0043.

**Observations**
- **The trend features have plateaued.** All gains are inside the ±0.003 noise band.
- **The signal sits in the 3-vs-3 split.** Single-feature strength |AUC − 0.5| for inflow and balance:
  - m1 vs m2 and the slope over m3→m1: **≤ 0.003** (none)
  - m1 vs mean(m2–6): about 0.11
  - m1–2 vs m3–6: about 0.17
  - **m1–3 vs m4–6: about 0.22**
  - So months within each half look interchangeable, and stress goes with a shift in level between the halves. That's consistent with a synthetic generator (an inference, not confirmed). B3 already uses this split.
- **Gain share (E005c):** B3 67%, raw 11%, B7c 8%, B1 7%, B7b 3%, B5 3%, B7a 2%.

**Decision (user, 2026-12-18):** B7 is dropped. The next step is Optuna tuning of LightGBM (E006).
**Files:** `submissions/e005c_lgbm.csv` (not submitted). OOF predictions and fold scores are in `outputs/e005*`.

---

## E004: Finance and accounting blocks B3–B6

**Purpose:** test the approved B3 (trend / deterioration), B4 (income quality), B5 (obligations and cash-out) and B6 (red flags) cumulatively on top of the current best, raw + B1 (E002a). B2 is left out.
**Notebook:** [notebooks/05_fe_block3_6.ipynb](../notebooks/05_fe_block3_6.ipynb). It runs in about 90 s. Definitions are in `src/features.py` and [FEATURES.md](FEATURES.md).
**Model:** identical to E001 and E002 (LightGBM defaults + early stopping), same row CV 5×3 folds, paired with E002a. The E002a re-run matched the stored run exactly.

**Results**
| Experiment | Features | ROC-AUC | Δ vs E002a (paired mean ± std) | Folds improved | Train AUC | Trees |
|---|---|---|---|---|---|---|
| E002a raw + B1 | 211 | 0.8874 ± 0.0053 | – | – | 0.988 | 180 |
| E004a + B3 | 227 | 0.9104 ± 0.0044 | +0.0230 ± 0.0038 | 15/15 | 0.960 | 70 |
| **E004b + B3 + B4 + B5** | **239** | **0.9132 ± 0.0042** | **+0.0258 ± 0.0038** | **15/15** | 0.955 | 62 |
| E004c + B3 + B4 + B5 + B6 | 250 | 0.9132 ± 0.0042 | +0.0258 ± 0.0039 | 15/15 | 0.955 | 63 |

- **Step by step:**
  - E004b − E004a = +0.0028 ± 0.0012, 15/15 folds.
  - E004c − E004b = −0.0001 ± 0.0006, 7/15 folds (p = 0.67).
- **E004b grouped: 0.9134 ± 0.0043.**

**Observations**
- **B3 (trend) is the largest gain so far**, about 4× the gain from B1. The signal is a deterioration in m1–3 relative to m4–6: balance, income and burn rate.
- **B4 + B5 add a small but consistent +0.0028.** B4 alone takes only 0.4% of the gain, so B5 probably carries most of it (not measured separately).
- **B6 red flags add nothing to the model**, because the trees find the thresholds themselves. The flags are still useful for explanation: stress rate 2.8% at 0 flags vs. 64% at 8.
- **Gain share (E004c):** B3 63%, raw 16%, B6 9%, B1 7%, B5 4%, B4 0.4%. `bal_trend` alone takes 27%.
- **Early stopping now ends at about 62 trees** (lr 0.1), and train AUC fell to 0.955 from 0.988. That suggests room for a lower learning rate or regularisation tuning.
- **Since E001: +0.0314.** 1 − AUC fell from 11.8% to 8.7%. Reaching the 0.95 target needs another 0.037.

**Decision pending (user):** which feature set to keep (Claude recommends E004b = raw + B1 + B3 + B4 + B5, dropping B6 from the model), and the next step towards 0.95.
**Files:** `submissions/e004b_lgbm_b1_to_b5.csv` (not submitted). OOF predictions and fold scores are in `outputs/e004*`.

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

**Decision (user, 2026-12-18):** stick with LightGBM as the main model. XGBoost is parked until tuning and ensembling.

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
