# CLAUDE.md

Zindi challenge: predict the probability that a mobile money customer has **liquidity stress in the next 30 days** (`liquidity_stress_next_30d`), using 6 months of transaction history. Part of an MBA Advanced AI/ML course.

Read these before starting work:
- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md): problem, competition rules, submission format
- [docs/DATA.md](docs/DATA.md): dataset structure, feature groups, initial data profile
- [docs/PLAN.md](docs/PLAN.md): phased plan (setup → EDA → validation → baselines → features → models → ensembling → reproducibility → insights)
- [docs/FEATURES.md](docs/FEATURES.md): derived feature blocks (definitions, status, evidence) and **pending decisions**
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): every experiment and Zindi submission, with CV scores

## Keeping context across sessions

A new chat session starts with no memory of earlier ones, so it knows only what is written in these files. **Write every decision and its context into the `.md` files as soon as it is made**, not at the end of the session. Don't leave a decision or result only in the chat.

| What | Where |
|---|---|
| Modelling decision approved by the user (validation, encoding, transforms, model choice, tuning budget, ...) | "Approved modelling decisions" table below, with the date |
| Derived feature block: definition, status (proposed / approved / tested / kept / dropped), evidence, and keep/drop decision | [docs/FEATURES.md](docs/FEATURES.md) |
| Experiment or Zindi submission: setup, CV mean ± std, paired Δ, observations | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| New data finding (EDA result, data quirk, leakage check) | [docs/DATA.md](docs/DATA.md) |
| Change to the plan, or a phase completed | [docs/PLAN.md](docs/PLAN.md) |
| Open question or decision waiting on the user, with Claude's recommendation | "Pending decisions" in [docs/FEATURES.md](docs/FEATURES.md) (or the relevant doc). Remove it once decided. |

- Record what was decided, the date, the reason or evidence, and what was rejected.
- When reporting results, the docs must already show them, so the next session can carry on from the files alone.
- At the start of a session, read the pending decisions before proposing anything new.

## Python environment

- Conda env: **`Zindi-Financial-Stress`**
- Run code with `conda run -n Zindi-Financial-Stress python ...`, or activate it with `conda activate Zindi-Financial-Stress`.
- Never install packages into the system Python or the conda `base` env.
- Python 3.11, with packages from conda-forge. Versions are pinned in `requirements.txt` (top-level packages) and `environment.yml` (full export from `conda env export --no-builds`).
- Ask before adding a new dependency. When one is added, pin it in `requirements.txt` and re-export `environment.yml`.

## Working style: iterative, user approves decisions

This project runs in small iterations. **The user makes the modelling decisions.** Claude proposes, the user approves, and only then does Claude implement.

**Must be run by the user before implementing:**
- **EDA:** which analyses to run and in what order, and any conclusions that change the plan
- **Feature engineering:** every new feature block, and keeping or dropping one
- **Normalization / scaling / transforms:** log1p, standardisation, clipping or winsorising, encoding of categoricals, outlier handling
- **Model development:** model choice, validation scheme, hyperparameter search space and budget, class-imbalance handling, ensembling or stacking
- **Submissions:** what to submit to Zindi, and the final submission selection
- Any change to the plan in `docs/PLAN.md`

**How to propose:** give a short list of options with a recommendation and the reasoning. Then **stop and wait for approval**. Don't build several options "to compare" unless asked.

**After running something:** report the results as they are (CV mean ± std, the plots, what was and wasn't tested). Point out surprises and possible leakage. Then propose the next step and wait.

Claude may go ahead without asking on: reading data, running sanity checks the user already approved, fixing bugs in approved code, and housekeeping such as `.gitignore` and folder layout already set out in PLAN.md.

## Data visualization rules

Use **matplotlib** only. Don't use seaborn styling or themes (the starter notebook uses seaborn, but we don't). Every chart must show exactly what the data says, with nothing exaggerated.

- **Honest axes:** bar charts start at zero. If a line chart's y-axis doesn't start at zero, state that. No broken or truncated axes that make differences look bigger than they are.
- **Label everything:** axis labels with units or currency, a title that says what is plotted, and a legend when there is more than one series.
- **Show the denominator:** give sample sizes (n) for groups. Stress rates are shown with the 15% base rate as a reference line.
- **Uncertainty:** show confidence intervals or error bars for rates and CV scores where they matter, e.g. per-category stress rates and fold-to-fold variation.
- **Skewed money data:** use a log scale when needed, and say so on the axis label (e.g. "Total value (log scale)"). Don't silently drop outliers. If the plot is clipped (e.g. at the 99th percentile), state that in the title or a note.
- **Comparisons:** use the same axis scales across panels that are compared side by side (`sharey=True`). Use the same colour for the same class or group in every figure (e.g. stressed vs. not stressed).
- **No chart junk:** no 3D, no pie charts, no dual y-axes, no smoothing that hides the raw pattern.
- **Colour:** use colourblind-safe colours (e.g. matplotlib `tab10` or a carefully chosen two-colour pair).
- **Conclusions match the chart:** a short written takeaway under each figure. It says only what the chart shows (correlation, not causation) and notes caveats.

## Competition rules that affect the code

- Use only open-source packages. **No AutoML.** No paid services.
- Use **only the provided data** (`Train.csv`, `Test.csv`). No external data.
- Submit **raw probabilities**: no thresholding, no rounding.
- **Reproducibility is mandatory:** one global `SEED`, passed to numpy, random, CV splits and every model. Use deterministic settings and pinned versions. A rerun must give an identical `submission.csv`.
- No custom or private packages imported by the submission notebook.
- Select models on local CV, not on the public leaderboard (30% of test).

## Evaluation metric

- **Primary metric: ROC-AUC**, decided by the user on 2026-12-18. Choose models on cross-validation ROC-AUC (mean ± std), positive class = stressed (`1`).
- Don't compare models on accuracy or on precision/recall at a fixed 0.5 threshold.
- Zindi's official metric is still unconfirmed. If it turns out to be something else, raise it with the user.

## Approved modelling decisions

Each of these was decided by the user. Don't change one without asking.

| Date | Decision |
|---|---|
| 2026-12-18 | **Validation:** row-level `StratifiedKFold` 5 folds × seeds 42/43/44 (main), plus `StratifiedGroupKFold` by customer (check). Use `src/cv.py` (`make_folds`, `run_cv`). Folds keep the natural ~15% stress rate; **no rebalancing** (no SMOTE or undersampling). |
| 2026-12-18 | **Categoricals for tree models:** native categorical handling (`src/data.to_category`, fixed levels; `segment` ordered LVC, MVC, HVC). Label encoding is the fallback. One-hot only for linear models. |
| 2026-12-18 | **Transforms for tree models:** none. `arpu` and money columns stay raw, with no clipping or winsorising. `log1p` only if a linear model or NN is added. |
| 2026-12-18 | **Primary metric:** ROC-AUC (see above). |
| 2026-12-18 | **Main model: LightGBM.** All feature work is tested on LightGBM (E001 settings). XGBoost (E003: 0.8814 vs. 0.8865, defaults) is parked; reconsider it in tuning and as an ensemble candidate. |
| 2026-12-18 | **Target set by the user: CV ROC-AUC > 0.95.** Progress is tracked in the summary table of docs/EXPERIMENTS.md; the current best is in docs/FEATURES.md ("Current feature set"). Features are framed in finance and accounting terms. |

## Code layout

- `src/config.py`: paths, `SEED`, `CV_SEEDS`, column names. `src/data.py`: loading, customer ids, category casting. `src/cv.py`: folds and the CV runner. `src/features.py`: derived feature blocks (`BLOCKS`, `add_blocks`), documented in docs/FEATURES.md.
- Notebooks add the repo root to `sys.path` and import from `src`. Execute them with the `notebooks/` folder as the working directory.

## Data facts (see DATA.md for details)

- Data files are currently in the repo root: `Train.csv` (40,000 × 184), `Test.csv` (30,000 × 183), `SampleSubmission.csv`, `data_dictionary.csv`.
- `ID` identifies a snapshot. There is no customer ID or date column, but **customers can be reconstructed from the 8 profile columns: 10,000 customers × (4 train + 3 test rows)**. Every test customer is in train. This affects validation and features; see DATA.md section 5.1.
- Transaction columns are internally inconsistent (likely synthetic). `segment` is an ARPU band, and amounts scale about 10× from one segment to the next.
- Monthly columns are named `m{k}_{channel}_{metric}`, where **m1 is the most recent month and m6 the oldest**.
- Target rate is 15%. There are no missing values. Money columns are heavily right-skewed and contain many zeros.

## Repo conventions

- Notebooks go in `notebooks/` and are numbered (`01_eda.ipynb`, ...). Reusable code goes in `src/`.
- Document every experiment and every Zindi submission in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), which is tracked in git. Record the ID, setup, validation scheme, metrics and observations. A machine-readable `outputs/experiments.csv` (gitignored) can be added with the CV framework.
- Update `docs/DATA.md` with new data findings, `docs/FEATURES.md` with feature blocks and their status, and `docs/PLAN.md` when the user approves a change to the plan (see "Keeping context across sessions").
- Commit only when the user asks.
