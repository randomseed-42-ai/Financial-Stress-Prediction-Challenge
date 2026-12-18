"""Derived features, organised in approved blocks.

Conventions
- Months: m1 = most recent, m6 = oldest. "Chronological" order is m6 -> m1.
- Inflow / outflow use `total_value` only (the most reliable metric; volumes and
  counterparty counts are internally inconsistent, see DATA.md 5.1).
- Ratios with a zero denominator are NaN (undefined), not 0 or inf.
  LightGBM handles NaN natively.

Block 1 (cash-flow health) and block 2 (liquidity buffer) approved 2026-12-18.
"""
import numpy as np
import pandas as pd

MONTHS = range(1, 7)
INFLOW_CHANNELS = ["received", "deposit", "transfer_from_bank"]
OUTFLOW_CHANNELS = ["withdraw", "mm_send", "paybill", "merchantpay"]


def _safe_div(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def monthly_flows(df):
    """Inflow, outflow and average daily balance per month, as (n_rows x 6) arrays (column 0 = m1)."""
    inflow = np.column_stack([df[[f"m{k}_{c}_total_value" for c in INFLOW_CHANNELS]].sum(axis=1) for k in MONTHS])
    outflow = np.column_stack([df[[f"m{k}_{c}_total_value" for c in OUTFLOW_CHANNELS]].sum(axis=1) for k in MONTHS])
    balance = df[[f"m{k}_daily_avg_bal" for k in MONTHS]].to_numpy(dtype=float)
    return inflow, outflow, balance


def block1_cash_flow(df):
    """Block 1: cash-flow health (29 features).

    Per month k:  inflow_m{k}, outflow_m{k}, net_flow_m{k} = inflow - outflow,
                  out_in_ratio_m{k} = outflow / inflow (NaN if no inflow)
    Over 6 months: inflow_6m, outflow_6m, net_flow_6m (cumulative),
                   out_in_ratio_6m = outflow_6m / inflow_6m, neg_net_months (count of months with net < 0)
    """
    inflow, outflow, _ = monthly_flows(df)
    net = inflow - outflow
    feats = {}
    for i, k in enumerate(MONTHS):
        feats[f"inflow_m{k}"] = inflow[:, i]
        feats[f"outflow_m{k}"] = outflow[:, i]
        feats[f"net_flow_m{k}"] = net[:, i]
        feats[f"out_in_ratio_m{k}"] = _safe_div(outflow[:, i], inflow[:, i])
    feats["inflow_6m"] = inflow.sum(axis=1)
    feats["outflow_6m"] = outflow.sum(axis=1)
    feats["net_flow_6m"] = net.sum(axis=1)
    feats["out_in_ratio_6m"] = _safe_div(outflow.sum(axis=1), inflow.sum(axis=1))
    feats["neg_net_months"] = (net < 0).sum(axis=1)
    return pd.DataFrame(feats, index=df.index)


def block2_liquidity_buffer(df):
    """Block 2: liquidity buffer (10 features).

    Per month k:  runway_m{k} = balance_m{k} / outflow_m{k} (months of spending covered; NaN if no outflow)
    Over 6 months: runway_6m = mean balance / mean outflow,
                   bal_min = lowest monthly balance,
                   bal_max_drawdown = largest fall from an earlier peak, as a fraction of that peak (m6 -> m1),
                   bal_cv = std / mean of the 6 balances (population std)
    """
    _, outflow, balance = monthly_flows(df)
    feats = {}
    for i, k in enumerate(MONTHS):
        feats[f"runway_m{k}"] = _safe_div(balance[:, i], outflow[:, i])
    feats["runway_6m"] = _safe_div(balance.mean(axis=1), outflow.mean(axis=1))
    feats["bal_min"] = balance.min(axis=1)
    chrono = balance[:, ::-1]                      # m6, m5, ..., m1
    running_peak = np.maximum.accumulate(chrono, axis=1)
    feats["bal_max_drawdown"] = ((running_peak - chrono) / running_peak).max(axis=1)
    feats["bal_cv"] = balance.std(axis=1) / balance.mean(axis=1)
    return pd.DataFrame(feats, index=df.index)


BLOCKS = {"B1_cash_flow": block1_cash_flow, "B2_liquidity_buffer": block2_liquidity_buffer}


def add_blocks(df, blocks):
    """Return df with the named feature blocks appended as new columns."""
    return pd.concat([df] + [BLOCKS[b](df) for b in blocks], axis=1)
