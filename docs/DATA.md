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
- **No customer ID and no date column.** We can't tell whether the same customer appears in several rows, or which date a row was taken. That rules out time-based and customer-grouped CV splits (see section 6).
- No `ID` appears in both train and test.

## 3. Target

`liquidity_stress_next_30d` is binary: 1 means the customer experiences liquidity stress in the 30 days after the observation date, 0 means they don't.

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
- **No negative values** in the numeric columns we checked.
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

## 6. What this means for modelling

- **Validation:** use stratified K-fold on the target. There is no date or customer column, so group or time splits aren't possible. Watch the gap between CV and the public leaderboard in case the test set comes from a different period.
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
