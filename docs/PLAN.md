# Project Plan: Financial Stress Prediction Challenge

Background: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) (problem and rules) and [DATA.md](DATA.md) (data).

## 0. Goal and working assumptions

**Goal:** estimate, for each of the 30,000 test customers, the probability of liquidity stress in the next 30 days. We want the best **private** leaderboard score, using a pipeline that reproduces exactly and passes Zindi's code review.

**Assumptions until confirmed:**
- **Primary metric: ROC-AUC** (decided 2026-12-18). If Zindi's official metric turns out to be log loss, add a calibration step to phase 6 and drop rank-based blending.
- **We select models on local CV,** using 5-fold stratified CV repeated over 3 seeds. The public leaderboard is only a sanity check.
- **Rules that shape everything** (see the rules in PROJECT_CONTEXT): no AutoML, no external data, raw probabilities only, fixed seeds, no custom packages, only free tools.
- **Tuning:** we tune hyperparameters ourselves, by hand and with Optuna. We assume Optuna counts as an ordinary optimisation library rather than AutoML; confirm on the discussion board.

## 1. Workstreams at a glance

| # | Phase | Output | Done when |
|---|---|---|---|
| 1 | Setup | venv, `requirements.txt`, folder structure, seed utility | `python -c "import lightgbm, catboost, xgboost"` works and seeds are set in one place |
| 2 | EDA and data audit | `notebooks/01_eda.ipynb` + findings added to DATA.md | We know which channels and months carry signal, whether train and test differ, and any data quirks |
| 3 | Validation framework | `src/cv.py`: folds, OOF saving, scoring, experiment log | Any model can be plugged in and returns CV mean ± std plus saved OOF and test predictions |
| 4 | Baselines | Starter LR, LR on log1p features, LightGBM on raw features | Reference CV scores recorded; first submission made |
| 5 | Feature engineering | `src/features.py`, built in blocks and checked one at a time | Each feature block is kept or dropped based on its measured CV gain |
| 6 | Model development | Tuned LightGBM, CatBoost and XGBoost, plus one or more models of a different kind | Each model has a CV score and saved OOF predictions |
| 7 | Ensembling | Weighted blend or stacking tuned on OOF predictions | The blend beats the best single model on CV |
| 8 | Final selection and reproducibility | Single entry point that writes `submission.csv`; documentation | A clean rerun gives the same file hash; code-review package ready |
| 9 | Insights (for the course/report) | SHAP analysis and the early-warning signals it reveals | Business-readable summary of what drives stress |

## 2. Phase details

### Phase 1: Setup
- Create a Python venv. pandas isn't installed in the system Python, so it is needed anyway. Install and pin pandas, numpy, scikit-learn, lightgbm, xgboost, catboost, optuna, shap, matplotlib, seaborn and jupyter.
- Proposed folder structure:
  ```
  data/            Train.csv, Test.csv, SampleSubmission.csv, data_dictionary.csv
  notebooks/       01_eda.ipynb, 02_baselines.ipynb, ...
  src/             config.py (paths, SEED), features.py, cv.py, models/, blend.py
  outputs/oof/     out-of-fold predictions per experiment
  outputs/test/    test predictions per experiment
  submissions/     submission CSVs + submissions_log.csv
  docs/            these documents
  ```
- Add `.gitignore` entries for `outputs/`, `.venv/`, `.DS_Store` and `catboost_info/`.

### Phase 2: EDA and data audit
Purpose: understand how stress shows up in the data before building features.

1. **Sanity and consistency checks** (could reveal synthetic artefacts or leakage)
   - `highest_amount ≤ total_value`; `volume = 0 ⇒ total_value = 0`; `counterparties ≤ volume`
   - Whether `arpu` and `x_90_d_activity_rate` can be rebuilt from the monthly columns
   - Rounding or value patterns that differ between classes
2. **Signal by feature:** the AUC of each raw feature on its own, ranked. This gives a quick view of which channels, metrics and months matter.
3. **Signal over time:** the average path from m6 to m1 for stressed and non-stressed customers, for each channel and for balance. *Main hypothesis:* stress shows up as falling inflows and balance and rising cash-out in m1–m2.
4. **Zero inflation:** stress rate by number of inactive months for each channel.
5. **Segments:** how the patterns differ by `segment` and `earning_pattern`. For example, an irregular earner with no income in m1 may be normal, while a monthly earner with none is alarming.
6. **Redundancy:** correlation between volume, value and highest amount within each channel and month.
7. **Train/test shift (adversarial validation):** train a classifier to tell train rows from test rows. AUC ≈ 0.5 means CV can be trusted; a higher AUC means checking which features drift.

### Phase 3: Validation framework
- **Decided 2026-12-18; implemented in `src/cv.py`.** `StratifiedKFold(n_splits=5, shuffle=True)` repeated over seeds 42/43/44 at the row level, plus `StratifiedGroupKFold` by customer as a check. Folds keep the natural ~15% stress rate, with no rebalancing. Folds are generated deterministically from the seeds, so every model uses the same folds and blending stays fair.
- For every experiment, save its OOF predictions and its fold-averaged test predictions.
- Document each experiment in `docs/EXPERIMENTS.md`: id, date, feature set, model, params, CV ROC-AUC mean ± std, and notes.
- Submissions go in a separate log `submissions/submissions_log.csv`: date, file, experiment id, CV, public LB. Use it to check that CV and LB move together.

### Phase 4: Baselines
| Model | Why |
|---|---|
| Starter logistic regression (as given) | Reference score from Zindi's own notebook |
| LR + `log1p` on money columns | Shows how much fixing skew alone gains |
| LightGBM, default params, raw features | Strong reference for tabular data; the bar to beat in phase 5 |

### Phase 5: Feature engineering
Add one block at a time and keep it only if it improves CV by more than the fold noise (about 1 std).

| Block | Features | Signal it targets |
|---|---|---|
| A. Monthly aggregates per metric | mean, std, min, max, CV (std/mean), last (m1), sum over 6 months | Level and stability |
| B. Recency and trend | m1 / mean(m2–m6), m1 − m2, mean(m1–m3) / mean(m4–m6), slope of a linear fit over the 6 months | **Early warning**: deterioration |
| C. Cash-flow balance | total inflow (received + deposit + bank transfer), total outflow (withdraw + send + paybill + merchant), net flow, outflow / inflow, per month and trended | Spending more than earning |
| D. Liquidity buffer | balance / outflow (months of coverage), balance trend, size of the balance drop, min balance / mean balance | Running out of cushion |
| E. Cash-out behaviour | withdraw / inflow, withdraw share of total outflow, rising withdraw agents, quick cash-out after receiving | Liquidating to cope |
| F. Activity and engagement | number of active channels per month, zero-month counts, current inactivity streak, months since last inflow | Disengagement |
| G. Transaction shape | average ticket (value / volume), highest / total (concentration), counterparties per transaction, change in counterparty diversity | Smaller, more frequent payments; borrowing from many people |
| H. Relative scaling | amounts / `arpu`, amounts / average balance, percentile rank within `segment` | Compare each customer with themselves and their peers |
| I. Interactions | earning_pattern × recent-inflow drop, segment × net flow | Context-dependent signals |

The EDA (phase 2) will decide which blocks to try first.

### Phase 6: Model development
| Model | Role | Notes |
|---|---|---|
| **LightGBM** | Main model | Tune with Optuna on CV; early stopping inside each fold |
| **CatBoost** | Main model | Handles categoricals natively; often the strongest out of the box |
| **XGBoost** | Ensemble diversity | |
| **Logistic regression / ElasticNet** on engineered and log features | Diversity, interpretability | Weak on its own but helps blends |
| **Sequence NN (optional)** | Diversity | Reshape the data to 6 months × 29 features and model it with a small GRU or 1D-CNN plus static features. Try it only if time allows and GBDTs plateau |

- **Class imbalance (15%):** AUC doesn't depend on class weights, so start without resampling. Try `scale_pos_weight` / `is_unbalance` as a hyperparameter. Avoid SMOTE.
- **Stability:** average each final model over several seeds (seeds fixed in the config).

### Phase 7: Ensembling
- Rank-average the top models as a simple, robust starting point.
- Tune blend weights on OOF predictions (non-negative weights summing to 1), or stack with a logistic-regression meta-model trained on OOF.
- Keep only blends that beat the best single model on CV by more than the noise.

### Phase 8: Final selection and reproducibility
- Pick the final submission(s) by CV: **one best-CV blend and one more conservative model**. Check how Zindi lets us choose final submissions.
- One entry point (`python -m src.run_all` or a single notebook) that runs raw data → features → models → blend → `submission.csv`.
- Check: two clean runs produce the same file hash. The submission is checked to have 30,000 rows, the right IDs, and raw probabilities in [0, 1].
- Write the code-review documentation: environment, run order, runtime, hardware.

### Phase 9: Insights
- Use SHAP on the final GBDT to show the most important early-warning signals, both overall and by segment.
- Translate them into plain business language, e.g. "a drop of more than X% in inflows, combined with rising cash-out, raises the stress probability".
- This is useful for the MBA report or presentation. It is not needed for the leaderboard.

## 3. Submission budget
10 submissions a day, 200 in total. Planned use:
- Phases 4–5: about 1–2 submissions a day to check that CV agrees with the leaderboard
- Phases 6–7: submit only when CV improves
- Keep 20–30 submissions in reserve for the final stretch

## 4. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Overfitting the public LB (only 30% of test) | Select on repeated-CV; check CV and LB move together |
| Undetected duplicate customers across rows inflating CV | Phase 2 audit (near-duplicate profile/trajectory search); watch the gap between CV and LB |
| Train/test shift | Adversarial validation in phase 2 |
| Results not exactly reproducible | One config file, seeds in every model, fixed `n_jobs`, `deterministic=True`, pinned versions |
| Metric isn't AUC | Confirm early; the pipeline saves probabilities, so it can switch to log loss and calibration |
| Running out of time | Phases 1–4 and 8 are the minimum viable path; 5–7 add improvements; 9 is optional |

## 5. Immediate next steps
1. Confirm the evaluation metric and the close date on the Zindi page.
2. Phase 1: set up the environment, folder structure and `.gitignore`.
3. Phase 2: EDA notebook, starting with consistency checks, per-feature AUC and trajectory plots.
4. Phase 3–4: CV framework and three baselines, then the first submission.
