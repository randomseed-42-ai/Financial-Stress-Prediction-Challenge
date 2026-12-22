# Data: Financial Stress Prediction Challenge

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the problem statement and rules. The full list of variables is in [`data_dictionary.csv`](../data_dictionary.csv).

## 1. Official description (Zindi)

The dataset contains mobile money records over the previous six months. Each row represents a customer's recent activity at a specific date. Features include:

- Mobile money inflows and revenue
- Cash withdrawals and cash-out behaviour
- Balance levels and stability
- Merchant and bill payment activity
- Transaction frequency and account engagement

The target variable indicates whether a customer experiences liquidity stress in the 30 days following the observation date.

## 2. Files

| File | Rows | Columns | Notes |
|---|---|---|---|
| `Train.csv` | 40,000 | 184 | `ID`, 182 features, target `liquidity_stress_next_30d` |
| `Test.csv` | 30,000 | 183 | `ID` + 182 features (no target) |
| `SampleSubmission.csv` | 30,000 | 2 | `ID`, `Target` |
| `data_dictionary.csv` | 184 | 4 | `column_name`, `data_type`, `feature_group`, `description` |

- **Unit of observation:** each row is a customer snapshot at an observation date, and `ID` identifies that snapshot.
- **No customer ID and no date column, but customers can be reconstructed.** The 8 profile columns (`arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`, `x_90_d_activity_rate`) are constant per customer and unique across customers. Grouping by them gives **10,000 customers, each with exactly 4 train rows and 3 test rows**. Every test customer is also in train. See section 5.1.
- No `ID` appears in both train and test. The snapshot dates are unknown.

## 3. Target

`liquidity_stress_next_30d` is binary: 1 means the customer experiences liquidity stress in the 30 days after the observation date, 0 means they don't.

**How "stress" is defined is not published.** The data dictionary says only "1 indicates liquidity stress for that customer snapshot entry". In finance, liquidity stress means not having enough cash to cover the payments due in the short term (cash in + cash held < cash out). Fintechs usually turn this into events such as a balance near zero for several days, failed payments, overdraft or digital-loan use, or missed bills. None of these can be seen in the data. So stress has to be inferred from flow and balance patterns. Our working framework (discussed 2026-12-18) has four drivers:
1. **Income:** level and regularity.
2. **Spending vs. income.**
3. **Buffer:** the balance.
4. **Direction:** whether things are getting worse recently.

See [FEATURES.md](FEATURES.md).

| Class | Count | Share |
|---|---|---|
| 0 | 34,000 | 85% |
| 1 | 6,000 | 15% |

## 4. Feature groups

| Group (`feature_group`) | # cols | Columns |
|---|---|---|
| identifier | 1 | `ID` |
| customer_profile | 7 | `arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern` |
| activity | 1 | `x_90_d_activity_rate` |
| balance | 6 | `m1_daily_avg_bal` … `m6_daily_avg_bal` |
| behaviour | 168 | 7 transaction channels × 4 metrics × 6 months |
| target | 1 | `liquidity_stress_next_30d` |

**Month convention:** `m1` is the **most recent** month before the observation date and `m6` is the **oldest**.

### 4.1 Customer profile and activity

| Column | Type | Description | Values / range (train) |
|---|---|---|---|
| `arpu` | float | Average revenue per user over the observation window | 101 – 299,815 (median 7,071) |
| `age` | int | Age in years | 18 – 70 (median 44) |
| `gender` | cat | Gender | F 59.8%, M 40.2% |
| `region` | cat | Region | 7 regions: Coastal & Eastern Corridor, Southern Highlands, Northern Highlands, Lake Zone (Northwest), Central Zone, Western Zone, Islander |
| `smartphone` | cat | Uses a smartphone | Yes 54.9%, No 45.1% |
| `segment` | cat | Business-defined customer segment | MVC 51.3%, LVC 39.3%, HVC 9.3% |
| `earning_pattern` | cat | How regular the customer's income is | Weekly 60.3%, Monthly 24.6%, Irregular 15.1% |
| `x_90_d_activity_rate` | float | Share of days with mobile money activity in the last 90 days | 0 – 1 (median 0.51) |

### 4.2 Monthly balance
`m{k}_daily_avg_bal` is the average daily balance in month k. In month 1 it ranges from 140 to 529,537 (median 5,083).

### 4.3 Monthly transaction behaviour
Each of the 7 channels has 4 metrics for every month k = 1…6:

| Metric suffix | Meaning |
|---|---|
| `_volume` | Number of transactions |
| `_total_value` | Total value of transactions |
| `_highest_amount` | Largest single transaction |
| counterparty column | Number of unique counterparties (see table below) |

| Channel | Direction | Counterparty column | Theme in the official description |
|---|---|---|---|
| `received` | Inflow | `received_senders` | Mobile money inflows |
| `deposit` | Inflow (cash-in at agent) | `deposit_agents` | Mobile money inflows |
| `transfer_from_bank` | Inflow | `transfer_from_bank_banks` | Mobile money inflows |
| `withdraw` | Outflow (cash-out at agent) | `withdraw_agents` | Cash withdrawals and cash-out behaviour |
| `mm_send` | Outflow (P2P send) | `mm_send_recipients` | Outflows / transfers |
| `paybill` | Outflow | `paybill_companies` | Bill payment activity |
| `merchantpay` | Outflow | `merchantpay_merchants` | Merchant payment activity |

Column name pattern: `m{k}_{channel}_{metric}`, e.g. `m3_withdraw_total_value` or `m1_paybill_companies`. The Direction column is our own reading of the channel names; the dictionary doesn't label direction.

## 5. Initial data profile

- **No missing values** in train or test. The median imputation in the starter notebook does nothing.
- **No negative values** in any of the 174 monthly columns, train or test (checked 2026-12-18; the minimum is 0). Every channel is a gross one-way amount. Negative values appear only in derived features such as `net_flow`.
- **The balance is never zero:** the minimum `daily_avg_bal` is 97.33 (train) and 137.00 (test). There's no visible overdraft. "Balance hit zero" can't be a signal, because only the monthly average is given.
- **There are no liability or obligation columns:** no payables, loans, overdrafts, credit limits or due dates. Every behavioural column is money already moved (like a cash-flow statement plus a cash balance). `paybill` records bills **paid**, not bills owed. It could stand in for recurring obligations (proposal only, not approved).
- **No duplicate feature rows** in train.
- **Heavy right skew** in money columns. In month 1, `received_total_value` has a median of 3,178 but a maximum of 5.5M, and `withdraw_total_value` has a median of 6,082 but a maximum of 10.2M.
- **Many zeros:** in month 1, 40.6% of customers received nothing, 34.2% withdrew nothing, and 52.7% made no paybill payment.
- **Stress rate by category (train):**

| Feature | Stress rate |
|---|---|
| segment | HVC 19.0%, LVC 17.2%, MVC 12.6% |
| earning_pattern | Monthly 14.5%, Weekly 15.2%, Irregular 15.1% |
| smartphone | Yes 15.0%, No 15.0% |
| gender | F 14.8%, M 15.3% |
| region | 13.4% (Islander) – 15.5% (Southern Highlands) |

  `segment` is the only category with a clear difference in stress rate. The others are close to the 15% base rate, so most of the signal is likely in the behavioural columns.
- **Train and test look alike** in their category mix (e.g. segment MVC/LVC/HVC is 51/39/9% in both).

## 5.1 Findings from the data overview (`notebooks/00_data_overview.ipynb`)

**Customer structure**
- 70,000 rows = 10,000 customers × (4 train + 3 test snapshots).
- A customer's rows sit next to each other, in the same customer order in both files.
- Snapshots of the same customer don't overlap in time: only 18 of 420,000 monthly balance values repeat within a customer. So one snapshot's m2 is *not* another snapshot's m1, and the snapshots can't be put in order or chained.
- Labels vary within a customer. Of the 10,000 customers, 5,260 are never stressed in their 4 train snapshots, 3,629 once, 973 twice, 127 three times and 11 in all four.

**Segments are ARPU bands, and amounts scale with segment**
| Segment | Customers | ARPU range | Median m1 balance |
|---|---|---|---|
| LVC | 3,933 | 101 – 4,999 | 1,199 |
| MVC | 5,133 | 1,002 – 29,990 | 8,522 |
| HVC | 934 | 30,025 – 299,815 | 85,898 |

Money amounts rise about 10× from each segment to the next. The several peaks in the money histograms are largely these three bands.

**ARPU and segment**
- Across all customers, `arpu` rises with 6-month transaction value, inflows and balance (rank correlation about 0.74). **Within each segment the correlation is about 0** (between −0.02 and 0.04). ARPU says which tier a customer is in, but not how much they transact within that tier.
- In the 1,000–5,000 ARPU range where LVC and MVC overlap, MVC customers are about twice as active (median 90-day activity rate 0.60 vs. 0.30).
- Meaning of ARPU (the provider's revenue per user, or the customer's own revenue) is unresolved; the dictionary wording allows both.
- **ARPU EDA** ([notebooks/01_eda_arpu.ipynb](../notebooks/01_eda_arpu.ipynb)):
  - Skew is 3.55. Within each segment, ARPU is **uniform** on the band (KS p = 0.76 / 0.78 / 0.89), which points to synthetic data.
  - There are no erroneous values. The raw-scale IQR "outliers" are 869 HVC customers.
  - The link to stress is U-shaped by segment: LVC deciles 15–18%, MVC about 12.6–13%, top decile 18.6%. The AUC of ARPU alone is 0.482, and within each segment 0.49–0.50. All of its signal comes from segment.
  - Box-Cox λ = −0.04, so the best power transform is about a log.

**Smartphone and region:** both have the same split in train and test, since the customers are the same. Neither shows a stress signal on its own: smartphone 15.0% vs. 15.0%; region 14.8–15.5% except Islander at 13.4% (customer-level 95% CI 12.2–14.7%), chi-square p = 0.23 across regions. Their segment and earning-pattern mixes are similar across levels.

**Other profile columns**
- `age` is close to uniform from 18 to 70.
- `x_90_d_activity_rate` is centred around 0.5, with spikes at exactly 0 (90 customers) and 1 (161 customers).

**Monthly columns**
- In a given month, each channel is inactive in 34% (withdraw) to 73% (bank transfer) of snapshots.
- When a channel is inactive, its volume, value, highest amount and counterparty count are all zero together.
- The population medians are flat from m6 to m1, so there is no overall trend across the population.

**The transaction columns are internally inconsistent.** Checked over active channel-months:
| Rule | Broken in |
|---|---|
| `highest_amount ≤ total_value` | 0% |
| `total_value ≤ highest_amount × volume` | 35–50% |
| `counterparties ≤ volume` | 16–77% (bank transfers worst) |

Counterparty counts are capped (5 agents, 8 companies, 15 merchants, 20 senders/recipients/banks). Highest amounts stop just below round values (≈37.5k, 50k, 75k, 87.5k, 112.5k, 125k, 150k).
*Our reading:* the data is likely synthetic or perturbed, with each metric generated somewhat independently. Ratio features that assume consistency, such as average ticket size or counterparties per transaction, may not mean what their names suggest.

**Recent vs. older months (from E002, `notebooks/03_fe_block1_2.ipynb`)**
- Per-month cash-flow features point in **opposite directions** for m1–m3 and m4–m6. High outflow/inflow in m1–m3 goes with more stress (AUC about 0.60), but in m4–m6 with slightly less (0.46–0.47). Net flow and runway flip the same way. Inflow carries signal only in m1–m3 (AUC 0.41), not in m4–m6 (0.50).
- Balance shape over the 6 months is strongly linked to stress. The stress rate rises from about 7% to 27% across deciles of maximum balance drawdown, and from 9% to 24% across deciles of balance CV.
- Flows and balances don't reconcile: a month's net flow is uncorrelated with that month's balance change (Spearman ≈ 0), and the median balance covers only about 4 days of monthly outflow.

**Train vs test:** the summary statistics of the monthly columns are very close. The profiles are identical because the customers are the same.

## 5.2 Channel-by-channel review (started 2026-12-18)

One channel at a time: what it is financially, how it behaves, and how it fits into the derived features. All numbers are from train.

**`paybill`: customer pays out, to a registered business or organisation.**
- **What it usually covers:** utilities, TV, school fees, government and loan repayments. That's our reading; the dictionary only says "paybill payments … unique paybill companies".
- **Activity:** active in about 47% of rows each month. Over 6 months, 5.2% of rows are never active and 3.7% are active in all 6.
- **Size when active (m1):** median 14,210 and 5 transactions. Median by segment: LVC 1,059, MVC 16,853, HVC 287,603.
- **`paybill_companies` is spread evenly** over 1–8 when active (12.2–12.8% each), another sign the data is synthetic.
- **Share of 6-month outflow:** median 9.8%, mean 12%. For comparison: withdraw 45%, mm_send 34%, merchantpay 5%. So block 1's outflow and outflow/inflow ratio are driven mostly by withdraw and mm_send.
- **Signal is weak:** single-column AUC is 0.502–0.511 in m1–m3 and 0.475–0.488 in m4–m6, the same direction flip seen elsewhere. Stress rate is 15.5% when active vs. 14.5% when not (m1).
- **Paybill-specific signals** (exploratory, single-column AUC; a random feature gives 0.493–0.508):
  - **New bills are the strongest signal.** Rows that paid bills in m1–m3 but **not at all in m4–m6** have a stress rate of **22.0%** (n=5,263). Rows that paid only in m4–m6 have 12.8% (n=5,345). Rows active in both have 13.9%, and rows never active 16.9%.
  - **"Stopped paying bills" is not a distress signal.** Rows that paid in at least 2 of m4–m6 but nothing in m1 have 13.3% stress, vs. 15.5% for the rest.
  - **Trend** (recent − older) / (recent + older): AUC 0.549. Almost all of it comes from the "only recent" group; the other buckets are 12.9–14.2%. Within segment: LVC 0.571, MVC 0.535, HVC 0.493.
  - **Burden** = paybill ÷ inflow over 6 months: AUC 0.541. Within segment 0.539–0.563, so it isn't driven by segment.
  - **Smaller signals:** change in the number of billers (recent − older), AUC 0.533. Balance ÷ typical paybill, AUC 0.466 (lower coverage goes with more stress).
  - **No signal:** months active, paybill share of outflow, average number of billers (0.48–0.49).
  - **Reading (correlation only):** stress goes with **taking on new or larger obligations recently**, not with skipping bills. This fits new loan repayments or new commitments, but we can't see what the bills are.
  - **Untested:** whether the tree can already build these from the 24 raw paybill columns.

## 5.3 Finance and accounting feature screen (2026-12-18, single-feature only)

About 46 candidate features and 10 threshold flags were screened against the target, with no model. All use `total_value` and the balance. "Recent" = m1–m3, "older" = m4–m6, and trend(x) = (recent − older) / (recent + older).

- **Recent-vs-older trend features are by far the strongest signals found so far.** Strength |AUC − 0.5| is 0.20–0.23, vs. 0.137 for the previous best (`bal_max_drawdown`):
  - `bal_trend` 0.274
  - `out_in_ratio_change` 0.724
  - `inflow_trend` 0.277
  - `out_in_ratio_rec3` 0.711
  - `bal_slope_norm` 0.298
  - **Reading:** stress goes with income falling, spending rising relative to income, and the balance falling in the recent 3 months compared with the 3 before.
- **Strongest in LVC, weaker in HVC:**
  - `out_in_ratio_change`: LVC 0.766, MVC 0.712, HVC 0.614.
  - `bal_max_drawdown` is the exception, strongest in HVC (0.722).
- **Other useful signals:**
  - cash-out ÷ inflow (m1–3): 0.673
  - deficit months in m1–3: 0.656
  - P2P sends ÷ inflow (m1–3): 0.641
  - consecutive deficit months ending at m1: 0.627
  - paybill ÷ inflow (m1–3): 0.612
  - zero-inflow months in m1–3: 0.610
  - inflow CV: 0.588
- **No signal** (|AUC − 0.5| < 0.03):
  - income source mix (external, bank or P2P share, concentration)
  - outflow mix (shares by channel)
  - outflow CV
  - balance-decline streak
  - change in number of active channels
- **Threshold flags** (thresholds set in advance from finance practice, not tuned to the target):

| Flag | Rows flagged | Stress if flagged | Stress if not | Lift |
|---|---|---|---|---|
| F1 dissaving: outflow > inflow (m1–3) | 49.9% | 22.1% | 8.0% | 1.5 |
| F2 persistent deficit: ≥ 2 of m1–3 negative | 51.2% | 20.8% | 8.9% | 1.4 |
| F3 income shock: inflow m1–3 < 70% of m4–6 | 32.6% | 28.6% | 8.4% | 1.9 |
| F4 expense surge: outflow m1–3 > 130% of m4–6 | 34.5% | 19.2% | 12.8% | 1.3 |
| F5 balance erosion: bal m1 < 70% of mean m4–6 | 34.4% | 23.9% | 10.3% | 1.6 |
| F6 balance at its 6-month low in m1 | 16.8% | 20.5% | 13.9% | 1.4 |
| F7 debt service: paybill > 40% of inflow (m1–3) | 9.4% | 37.7% | 12.6% | 2.5 |
| F8 new obligations: paybill in m1–3, none in m4–6 | 13.2% | 22.0% | 13.9% | 1.5 |
| F9 hand-to-mouth: cash-out > 90% of inflow (m1–3) | 22.4% | 30.1% | 10.6% | 2.0 |
| F10 income gap: a zero-inflow month in m1–3 | 33.7% | 22.0% | 11.5% | 1.5 |

- **Red-flag count (0–10):** AUC 0.748; within segment LVC 0.792, MVC 0.731, HVC 0.673. Stress rate by count:

| Flags | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stress rate | 2.8% | 6.4% | 8.4% | 11.1% | 14.2% | 23.6% | 35.3% | 48.9% | 63.7% | 72.9% | 77.8% |
| n | 4,850 | 6,481 | 7,011 | 6,265 | 5,628 | 4,478 | 2,966 | 1,540 | 630 | 133 | 18 |

- **Caveat:** these are single-feature correlations. Whether the model gains depends on how much LightGBM already builds from the raw monthly columns (as with `bal_max_drawdown`, which was strong alone but gave no model gain).

## 5.4 Which time window carries the signal (from E005, 2026-12-18)

Single-feature strength |AUC − 0.5| by comparison window:

| Window | Inflow | Balance | Outflow |
|---|---|---|---|
| m1 vs m2 | 0.001 | 0.001 | 0.003 |
| slope m3→m1 | 0.001 | 0.000 | 0.003 |
| m1 vs mean(m2–6) | 0.113 | 0.111 | 0.035 |
| mean(m1–2) vs mean(m3–6) | 0.174 | 0.172 | 0.058 |
| **m1–3 vs m4–6** | **0.223** | **0.226** | **0.081** |
| 6-month slope | 0.198 | 0.202 | 0.072 |

**Reading:**
- Months **within** each 3-month half look interchangeable.
- Stress is linked to a **shift in level between m4–6 and m1–3**, not to month-to-month movement.
- This is consistent with a synthetic generator that changes the last 3 months of stressed customers. That's an inference, not confirmed.

## 6. What this means for modelling

> ⚠️ **The validation and feature points below were written before we found the customer structure (section 5.1). They need a decision; see "Open decisions" below.**

### Open decisions raised by the data overview
1. ~~**Validation scheme.**~~ **Decided 2026-12-18:** row-level `StratifiedKFold` 5 × 3 seeds as the main scheme, with `StratifiedGroupKFold` by customer as a check. In E001 both gave the same AUC (0.8818 vs. 0.8823), so the model doesn't rely on recognising customers. See EXPERIMENTS.md.
2. **Customer-level features.** Possible features include each customer's other snapshots, their stress rate in train (target encoding, computed out-of-fold), and their test snapshots. These could be very strong signals. They use only the provided data, but whether they are appropriate, and how to compute them without leaking labels, needs a decision.
3. **Scaling within segment.** Since amounts scale ~10× by segment, normalise amounts by `arpu`, by the customer's own average, or by segment.
4. **Trust in ratio features.** Given the inconsistencies, test ratio features empirically rather than assuming their meaning.

### Earlier notes

- ~~**Validation:** use stratified K-fold on the target. There is no date or customer column, so group or time splits aren't possible.~~ *Superseded:* see open decision 1 above. Watch the gap between CV and the public leaderboard either way.
- **Skew:** apply a `log1p` transform to money columns for linear or neural models. Tree models don't need it.
- **Zeros matter:** a zero month means no activity, which is itself a signal. Add features such as counts of zero months and inactivity streaks.
- **Feature engineering on the time dimension** (m1 is the most recent):
  - Trends: m1 vs. the m2–m6 average, the slope across the 6 months, and the change from the previous month
  - Net flow: inflows (`received` + `deposit` + `transfer_from_bank`) minus outflows (`withdraw` + `mm_send` + `paybill` + `merchantpay`)
  - Cash-out intensity: withdrawals as a share of inflows
  - Balance stability: coefficient of variation of `daily_avg_bal`, and the size of the recent drop
  - Concentration: value divided by volume (average ticket), the highest amount as a share of the total, and changes in counterparty counts
  - Values relative to the customer's own level: amounts divided by `arpu` or by the average balance
- **Categoricals:** there are only 5 low-cardinality columns, so one-hot or native categorical handling (LightGBM or CatBoost) is fine.
