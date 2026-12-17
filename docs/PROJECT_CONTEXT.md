# Project Context: Financial Stress Prediction Challenge (Zindi)

## 1. Problem statement

**Can mobile money transactions show early signs of financial hardship?**

Across Africa, mobile money is a core part of everyday financial life. Millions of households and small businesses use it to receive income, send money, pay bills, access services and manage daily expenses.

When financial pressure starts to build, customers often show warning signs in how they transact before any formal default happens. If those signs are caught early, financial institutions can offer support sooner and lower the risk of deeper hardship.

**Objective:** build a machine learning model that predicts which customers are likely to experience **financial (liquidity) stress in the next 30 days**, using **six months of mobile money transaction history**.

- **Task type:** binary classification. The submission is a probability for each customer.
- **Target column:** `liquidity_stress_next_30d` (1 = stress, 0 = no stress)

## 2. Competition rules

| Rule | Detail |
|---|---|
| Languages and tools | Open-source languages and tools only |
| Eligibility | Open to all |
| Submission limits | 10 per day, 200 in total |
| Team size | Up to 4 members |
| Leaderboard split | Public leaderboard ≈ 30% of the test set. Private leaderboard = the remaining 70%, revealed when the challenge closes |
| Data license | CC-BY SA 4.0 |
| Code review | The top 10 on the private leaderboard are emailed for their code and have **48 hours** to send it |
| Code sharing | Multiple accounts are not allowed. Sharing code or information across accounts outside a team is not allowed. Either leads to disqualification |

Entering the challenge means accepting the official rules.

### 2.1 Teams and collaboration
- **Team size:** you can compete alone or in a team of up to 4.
- **Submission budget for a team:** when the team forms, its members' combined submissions must not exceed the challenge maximum. The team then gets the maximum (200) minus the submissions its members had already made.
- **Prizes** go to individual players or to the team leader.
- **One account per person** and **one team per person**. Using multiple accounts leads to immediate disqualification from the platform.
- **Code sharing:** code must not be shared privately outside the team. Code that is shared must be posted publicly to all participants on the Zindi discussion boards.
- **Team leader:** the person who creates the team is the leader by default, and can hand leadership to another member. The leader sends invitations, which invitees can accept or reject. Until a second person accepts, the creator still appears on the leaderboard as an individual.
- **Adding members:** no one can join a team in the **final 5 days** of the challenge.
- **Merging teams:** a team leader can invite another team to merge, and only that team's leader can accept. The inviting leader becomes leader of the merged team. Merges are allowed only if the combined team has at most 4 members.
- **Disbanding:** a team can be disbanded only if it has made no submissions. After the first submission, members cannot leave.
- **Points:** every team member gets the full points for the team's ranking. Points are not split.

### 2.2 Datasets, packages and general principles
- Use **only publicly available, open-source packages**.
- Use **only the datasets provided for this challenge**. No external data.
- **Pretrained models** are allowed if they are openly available to everyone.
- **AutoML tools are not allowed.**
- **Raw probabilities only:** if the metric uses probabilities, do not threshold or round predictions to gain leaderboard places. Zindi needs raw probabilities so the client can choose their own thresholds.
- **Data license:** challenge data can be accessed, used and shared for commercial, non-commercial, research or education purposes under CC-BY SA 4.0.
- **Data security:** tell Zindi immediately about any unauthorised transmission of, or access to, the challenge data, and work with Zindi to fix it.
- **Intellectual property:** the solution must not infringe third-party rights. We must be legally able to assign copyright in the winning code to Zindi.

### 2.3 Reproducibility of submitted code
- **Score adjustment:** if the submitted code does not reproduce our leaderboard score, Zindi can move our rank to the score the code actually produces.
- **Code that doesn't run:** we are dropped from the top 10. Check that the code runs before handing it in.
- **Always set the seed:** rerunning the model must give the same leaderboard position. If randomness moves us down, Zindi can adjust our rank to the closest score the submission reproduces.
- **No custom packages** in the submission notebook.
- **Only tools available to everyone:** no paid services, and no free trials that need a credit card.
- Zindi links two articles, one on preparing documentation and one on passing code review. The links weren't in the pasted text; *find them on the challenge page and add them here.*

### 2.4 What the rules mean for this project
- Use only open-source libraries (for example scikit-learn, LightGBM, XGBoost, CatBoost or PyTorch). **No AutoML** (e.g. AutoGluon, H2O AutoML, auto-sklearn, TPOT) and no paid APIs. Tune hyperparameters ourselves; a library like Optuna is our assumption of what's acceptable, so confirm on the discussion board if unsure.
- Use only `Train.csv` and `Test.csv`. Do not add external or macroeconomic data.
- Submit the **raw `predict_proba` output**: no clipping to 0/1, no rounding, no thresholds.
- The private leaderboard decides the final ranking. Select models on a robust local cross-validation score, not on the public leaderboard (it uses only 30% of the test set and is easy to overfit).
- **Reproducibility is required, not optional:**
  - Use one global seed and pass it everywhere: `numpy`, `random`, CV fold splits, and every model (`random_state` / `seed`). For GPU or multithreaded training, also set the deterministic flags (e.g. LightGBM `deterministic=True`, fixed `n_jobs`).
  - Pin package versions in `requirements.txt`.
  - Before every submission we might use as a final pick, rerun the whole pipeline from a clean state and check that it produces an identical submission file (compare file hashes).
  - Keep the code in plain open-source packages plus our own scripts or notebook. Don't write private helper packages that the notebook imports. Free Colab or Kaggle is fine; nothing that needs payment or a credit card.
  - The final code must run from start to finish without manual steps, and come with short documentation. It has to be ready to hand in within 48 hours if we reach the top 10.
- Use the 10 submissions a day deliberately and log each one (see section 6). If we form a team, submissions already made count against the team's 200.
- Form the team before the last 5 days, ideally before anyone submits. Members cannot leave after the first submission.
- Write all code ourselves or with open-source packages, so we can assign its copyright to Zindi.

## 3. Repository contents

| File | Description |
|---|---|
| `Train.csv` | 40,000 rows × 184 columns (ID, 182 features, target) |
| `Test.csv` | 30,000 rows × 183 columns (no target) |
| `SampleSubmission.csv` | Submission template: `ID`, `Target` (default 0.5) |
| `data_dictionary.csv` | Description of every column (see [DATA.md](DATA.md)) |
| `StarterNotebook.ipynb` | Zindi's baseline: one-hot encoding, median imputation (does nothing because there are no missing values), scaled logistic regression (`class_weight="balanced"`), ROC-AUC on a stratified 80/20 hold-out |

## 4. Data overview

The full data documentation is in **[DATA.md](DATA.md)**. In brief:
- Each row is a customer snapshot taken at an observation date, covering the 6 months before it. `m1` is the most recent month and `m6` the oldest.
- There are 182 features: 7 profile fields, a 90-day activity rate, 6 monthly balances, and 168 transaction columns (7 channels × 4 metrics × 6 months).
- The target is `liquidity_stress_next_30d`, with 15% positives (imbalanced).
- There are no missing values, and money amounts are heavily right-skewed.

## 5. Submission format

```
ID,Target
ID_ED91AC7A28,0.73
...
```
- One row for each of the 30,000 test IDs.
- `Target` is a **raw probability between 0 and 1**, not a hard 0/1 label. The rules forbid thresholding or rounding it.
- **Evaluation metric:** not stated in the challenge text above. The starter notebook reports ROC-AUC and the submission asks for probabilities, so we assume a probability-based metric (AUC or log loss). *To be confirmed on the Zindi challenge page.*

## 6. Working approach

The detailed phased plan (EDA, validation, features, models, ensembling, reproducibility) is in **[PLAN.md](PLAN.md)**.

## 7. Open items
- [ ] Confirm the official evaluation metric on Zindi
- [ ] Confirm the team members (maximum 4) and form the team before anyone submits, and no later than 5 days before the close
- [ ] Find the challenge close date and add it here
- [ ] Add the links to Zindi's articles on documentation and on passing code review (section 2.3)
- [x] Set up the project `CLAUDE.md`
- [x] Create the conda env `Zindi-Financial-Stress` (Python 3.11; see `requirements.txt` / `environment.yml`)
