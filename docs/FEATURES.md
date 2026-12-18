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

**Raw 182 columns.** This is E001 (CV 0.8818), the approved baseline. No block is marked **kept** yet (see the pending decision below).

## Blocks

| Block | Features | Approved | Status | Evidence (paired vs E001, 15 folds) |
|---|---|---|---|---|
| B1 cash-flow health (`B1_cash_flow`) | 29 | 2026-12-18 | **tested** | E002a: 0.8874 ± 0.0053, Δ +0.0056 ± 0.0022, better on 15/15 folds |
| B2 liquidity buffer (`B2_liquidity_buffer`) | 10 | 2026-12-18 | **tested** | E002b: 0.8795, Δ −0.0023, better on 5/15 folds. B1 + B2 together (E002c): 0.8865, Δ +0.0047 |
| B3 trend (recent vs. earlier months) | – | – | **proposed** | Motivated by the m1–m3 vs. m4–m6 direction flip (see below) |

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

## Findings that motivate later blocks

- **Recent vs. older months flip direction.** A high outflow/inflow ratio, net flow and runway in m1–m3 point one way; in m4–m6 they point the other way. Inflow matters only in m1–m3. This motivates B3 (trend).

## Pending decisions (user)

1. **B1 and B2:**
   - keep B1 only (Claude's recommendation; the best measured), or
   - keep B1 plus `bal_max_drawdown` and `bal_cv` from B2 (untested).
2. **Next block:** B3 trend features (Claude's recommendation).
3. **Optional:** an ablation inside B1, to see which features carry the gain.
4. **Proposed ideas, not approved:**
   - **4-group flow split:** outside income (`received` + `transfer_from_bank`), own deposits (`deposit`), spending (`paybill` + `merchantpay` + `mm_send`), cash-out (`withdraw`).
   - **"Obligations" features from `paybill`** (exploratory evidence in DATA.md 5.2):
     - `paybill_new_recent`: paid in m1–m3, none in m4–m6. Stress 22.0% vs. 13.9% for steady payers.
     - `paybill_trend`: (recent − older) / (recent + older), AUC 0.549.
     - `paybill_burden_6m`: paybill ÷ inflow, AUC 0.541.
     - `paybill_companies_trend`: AUC 0.533.
     - **Dropped idea:** "stopped paying" showed no distress signal.
