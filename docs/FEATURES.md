# Derived features

The list of every derived feature block: its definition, its status, and the evidence for that status. The code is in [src/features.py](../src/features.py) (`BLOCKS`, `add_blocks`). Experiment details are in [EXPERIMENTS.md](EXPERIMENTS.md).

**Status values:**
- **proposed:** not yet approved
- **approved:** approved for building, not yet tested
- **tested:** built and tested, keep/drop decision pending
- **kept:** in the current feature set
- **dropped:** removed, kept here for the record

## Conventions (all blocks)

- Months: `m1` is the most recent month and `m6` the oldest. "Chronological" means m6 → m1.
- Inflow and outflow use `total_value` only. Volumes and counterparty counts are internally inconsistent (see [DATA.md](DATA.md) section 5.1).
  - **Inflow channels:** `received`, `deposit`, `transfer_from_bank`
  - **Outflow channels:** `withdraw`, `mm_send`, `paybill`, `merchantpay`
- A ratio with a zero denominator is NaN, not 0 or inf. LightGBM handles NaN natively.
- No transforms or scaling (approved 2026-12-18 for tree models).

## Current feature set

**Raw + B1 + B3 + B4 + B5, 239 features** (E004b, CV **0.9132 ± 0.0042**, grouped 0.9134). Kept by the user's decision of 2026-12-18. B2 and B6 are dropped from the model; B6 stays in `src/features.py` for explanation only.

## Blocks

| Block | Features | Approved | Status | Evidence (paired, 15 folds) |
|---|---|---|---|---|
| B1 cash-flow health (`B1_cash_flow`) | 29 | 2026-12-18 | **kept** | E002a: 0.8874 ± 0.0053, Δ +0.0056 ± 0.0022, better on 15/15 folds |
| B2 liquidity buffer (`B2_liquidity_buffer`) | 10 | 2026-12-18 | **dropped** | E002b: 0.8795, Δ −0.0023, better on 5/15 folds. B1 + B2 together (E002c): 0.8865, Δ +0.0047 |
| B3 trend / deterioration (`B3_trend`) | 16 | 2026-12-18 | **kept** | E004a: 0.9104, Δ **+0.0230** vs E002a, 15/15 folds. Largest gain so far. |
| B4 income quality (`B4_income_quality`) | 5 | 2026-12-18 | **kept** | Together with B5 (E004b): Δ +0.0028 vs E004a, 15/15 folds. B4 takes only 0.4% of the gain. |
| B5 obligations and cash-out (`B5_obligations`) | 7 | 2026-12-18 | **kept** | See B4 (tested together). 4% of the gain. |
| B6 red flags + count (`B6_red_flags`) | 11 | 2026-12-18 | **dropped** (from the model) | E004c − E004b = −0.0001, 7/15 folds: **no model gain**. Useful for explanation (stress 2.8% → 64% from 0 to 8 flags). |
| B7a windows (`B7a_windows`) | 17 | 2026-12-18 | **dropped** | E005a: +0.0001 vs E004b, 7/15 folds: **no gain** |
| B7b channel trends (`B7b_channel_trends`) | 19 | 2026-12-18 | **dropped** (re-test after tuning is possible) | E005b: +0.0006 vs E004b, 13/15 folds: tiny |
| B7c activity trends (`B7c_activity_trends`) | 16 | 2026-12-18 | **dropped** (re-test after tuning is possible) | E005c: +0.0001 vs E005b, 6/15 folds: no gain |

Proposed definitions for B3–B6 are below, after B2.

### B1: cash-flow health (29 features)

| Feature | Definition |
|---|---|
| `inflow_m{k}`, `outflow_m{k}` | Sum of `total_value` over the inflow / outflow channels in month k |
| `net_flow_m{k}` | inflow − outflow |
| `out_in_ratio_m{k}` | outflow / inflow (NaN if there is no inflow) |
| `inflow_6m`, `outflow_6m`, `net_flow_6m` | 6-month sums |
| `out_in_ratio_6m` | outflow_6m / inflow_6m |
| `neg_net_months` | Number of months with net flow < 0 (0 to 6) |

**Signal:**
- Single-feature AUC: `out_in_ratio_m1`–`m3` about 0.60, `out_in_ratio_6m` 0.591, `neg_net_months` 0.577.
- Stress rate rises from 9% (0 negative months) to 24% (6 negative months).
- In E002c, B1 features took 35% of the split gain. Much of that moved over from the raw `total_value` columns, so the gain share overstates B1's added value. The paired Δ AUC measures that value.

### B2: liquidity buffer (10 features)

| Feature | Definition |
|---|---|
| `runway_m{k}` | balance_m{k} / outflow_m{k} (NaN if there is no outflow) |
| `runway_6m` | mean balance / mean outflow |
| `bal_min` | Lowest monthly `daily_avg_bal` |
| `bal_max_drawdown` | Largest fall from an earlier peak, as a fraction of that peak, in chronological order |
| `bal_cv` | Population std / mean of the 6 balances |

**Signal:**
- `bal_max_drawdown` is the strongest single feature found so far: AUC 0.637, stress about 7% → 27% from the lowest to the highest decile. `bal_cv` has AUC 0.591.
- The runway features carry no signal (`runway_6m` AUC 0.501). Flows and balances don't reconcile, and the median runway is 0.13 months.
- B2 lowers the model's CV AUC even though its single-feature signal is strong. The trees can probably already derive drawdown and volatility from the raw balances.

## B3–B6 (approved and built 2026-12-18; results in EXPERIMENTS.md E004)

**Notation:**
- R = m1–m3 (recent), O = m4–m6 (older).
- trend(x) = (Σ_R x − Σ_O x) / (Σ_R x + Σ_O x), from −1 to 1 (scale-free, NaN if both are 0).
- **Inflow** = received + transfer_from_bank + deposit, of which **external income** = received + transfer_from_bank.
- **Cash-out** = withdraw. **Spending** = paybill + merchantpay + mm_send.
- AUC in brackets is from the single-feature screen.

### B3: trend / deterioration (16), the "direction" driver

| Feature | Definition | Finance meaning |
|---|---|---|
| `inflow_trend`, `ext_income_trend`, `deposit_trend` | trend of each | Income falling or rising (0.277, 0.364, 0.339) |
| `outflow_trend`, `cashout_trend`, `spend_trend` | trend of each | Expenses rising (0.581, 0.581, 0.546) |
| `out_in_ratio_rec3`, `out_in_ratio_old3` | Σ_R outflow / Σ_R inflow; same for O | Recent and earlier burn rate (0.711, 0.439) |
| `out_in_ratio_change` | rec3 − old3 | Worsening burn rate (0.724) |
| `net_flow_change` | (Σ_R net − Σ_O net) / Σ_6m inflow | Change in cash generation (0.296) |
| `bal_trend` | trend of the balance | Cash position falling (0.274) |
| `bal_m1_vs_old3` | bal_m1 / mean bal m4–6 | Current vs. earlier cash level (0.339) |
| `bal_m1_vs_max` | bal_m1 / max balance | How far below the peak right now (0.372) |
| `bal_slope_norm` | Least-squares slope of the balance (m6 → m1) / mean balance | Rate of balance erosion (0.298) |
| `deficit_months_rec3` | Number of m1–3 months with net < 0 | Recent deficits (0.656) |
| `deficit_streak` | Consecutive deficit months ending at m1 | Ongoing deficit run (0.627) |

**Not included:** the savings rate is exactly 1 − out_in_ratio, so it would be a duplicate.

### B4: income quality (5), the "income" driver

| Feature | Definition | Finance meaning |
|---|---|---|
| `inflow_cv` | std / mean of the 6 monthly inflows | Income volatility (0.588) |
| `zero_inflow_months`, `zero_inflow_months_rec3` | Number of months with no inflow (6m, m1–3) | Income gaps (0.576, 0.610) |
| `inflow_max_month_share` | Largest month / 6-month total | Lumpy income (0.583) |
| `inflow_m1_vs_avg` | inflow_m1 / mean monthly inflow | Latest month vs. normal (0.387) |

**Dropped after the screen (no signal):** income-source shares and concentration (HHI).

### B5: obligations and cash-out (7), the "spending vs. income" driver

| Feature | Definition | Finance meaning |
|---|---|---|
| `cashout_to_inflow_rec3`, `cashout_to_inflow_6m` | withdraw / inflow | Hand-to-mouth: cash taken out as soon as it comes in (0.673, 0.570) |
| `send_to_inflow_rec3` | mm_send / inflow (m1–3) | Supporting others or repaying informally (0.641) |
| `paybill_burden_rec3`, `paybill_burden_6m` | paybill / inflow | Debt-service / fixed-obligation ratio (0.612, 0.541) |
| `paybill_new_recent` | paybill in m1–3 and none in m4–6 | New obligations (0.536) |
| `bal_to_inflow_rec3` | bal_m1 / mean monthly inflow (m1–3) | Cash cover in months of income (0.587) |

**Dropped after the screen (no signal):** outflow shares by channel, outflow CV.

### B6: red flags (10 binary) + `red_flag_count`, an early-warning scorecard

The thresholds are set in advance from finance practice, **not tuned on the target**. They are F1–F10 in DATA.md 5.3:
- dissaving
- persistent deficit
- income shock (< 70%)
- expense surge (> 130%)
- balance erosion (< 70%)
- balance at its 6-month low
- debt service > 40% of inflow
- new obligations
- hand-to-mouth > 90%
- income gap

The count's stress rate goes from 2.8% (0 flags) to 77.8% (10 flags).

### B7: finer trends (approved and built 2026-12-18; results in EXPERIMENTS.md E005)

sym(a, b) = (a − b) / (a + b).

- **B7a windows (17):**
  - For inflow, outflow and balance: `{x}_m1_vs_m2`, `{x}_m1_vs_rest` (m1 vs mean m2–6), `{x}_2v4` (mean m1–2 vs mean m3–6), `{x}_slope_rec3` (normalised slope m3→m1).
  - `inflow_slope6`, `outflow_slope6` (normalised 6-month slope).
  - `out_in_ratio_m1_minus_old3`, `out_in_ratio_2v4`, `net_flow_2v4` (net-flow change ÷ mean inflow).
- **B7b channel trends (19):** for every channel, `{c}_2v4` and `{c}_m1_vs_rest`, plus `{c}_trend` (3v3) for received, transfer_from_bank, mm_send, paybill and merchantpay.
- **B7c activity trends (16):** `{c}_vol_trend` and `{c}_cp_trend` (3v3 trend of transaction counts and counterparties) per channel; `volume_trend`, `counterparty_trend`.
- **Key finding:** single-feature signal is zero within the recent months (m1 vs m2, slope m3→m1) and peaks at the 3-vs-3 split, which B3 already uses.

## Findings that motivate later blocks

- **Recent vs. older months flip direction.** A high outflow/inflow ratio, net flow and runway in m1–m3 point one way; in m4–m6 they point the other way. Inflow matters only in m1–m3. This motivates B3 (trend).

## Pending decisions (user)

1. ~~Feature set to keep~~: **decided 2026-12-18**, raw + B1 + B3 + B4 + B5.
2. **Next step towards the 0.95 target:**
   - **(a) More trend features:** approved and built as B7 (E005). Result: a plateau at about 0.914, with all gains inside the noise. **Decided 2026-12-18: B7 dropped**; the code is kept in `src/features.py`.
   - **(b) Tuning: approved 2026-12-18**, Optuna, 60 trials (E006 in EXPERIMENTS.md): learning rate, leaves, leaf size, subsampling and L1/L2 regularisation. Motivation: early stopping ended at about 62 trees.
   - **(c) Pruning:** drop raw columns and weak blocks (B4) to reduce noise.
3. **Open ideas from before:**
   - an ablation inside B1
   - the 4-group flow split, partly covered by B3's channel trends
   - B2's `bal_max_drawdown`/`bal_cv` on top of the new set (untested)
